"""Recover the short edge created where a larger bevel ends at a flat face."""
import numpy as np


def finish_bevels(mesh, features):
    """Match two-triangle bevel strips between perpendicular support faces."""
    groups = [f for f in features if f["type"] == "chamfer" and not f.get("vertical")
              and f["size"] == f["size2"] and not f.get("inner")]
    if len(groups) < 2 or (mesh.twin < 0).any():
        return
    n, v = mesh.N, mesh.V
    starts = mesh.F.ravel()
    twin = mesh.twin
    # The strip shares a diagonal. Both long sides meet their supports at 45 degrees.
    h = np.arange(len(twin))
    h = h[h < twin]
    diagonals = h[(n[h//3]*n[twin[h]//3]).sum(1) > 1-1e-9]
    if not len(diagonals):
        return
    pair = np.column_stack((diagonals, twin[diagonals]))
    edges = 3*(pair[:,:,None]//3) + (pair[:,:,None]+[1,2])%3
    normals = n[twin[edges]//3]
    match = abs((normals*n[diagonals//3,None,None,:]).sum(3) - np.sqrt(.5)) < .0001
    for k in np.flatnonzero((match.sum(2) == 1).all(1)):
        a,b = edges[k][match[k]]
        u,w = n[twin[[a,b]]//3]
        if abs(u@w) > .0002:
            continue
        x,y = v[starts[[a,b]]],v[starts[twin[[a,b]]]]
        if min(np.linalg.norm(y-x,axis=1)) < .2:
            continue
        delta = (x[0]+y[0]-x[1]-y[1])/2
        size = delta@u
        if size < .1 or abs(size+delta@w) > .002:
            continue
        # Project the midpoint of the shorter side back to the pre-cut edge.
        side = int(np.argmin(np.linalg.norm(y-x,axis=1)))
        p = (x[side]+y[side])/2 + size*(w if side == 0 else u)
        check = p - (u+w)*size/2
        for j, small in enumerate(groups):
            if not j or abs(small["size"]-size) > .002:
                continue
            if any(np.linalg.norm(p-e["p"]) < .01 for e in small["edges"]):
                continue
            parent = next((edge for large in groups[:j]
                           if large["size"] >= 2*size and large.get("body") == small.get("body")
                           for edge in large["edges"] if supports(edge, large["size"], p, u, w)), None)
            if parent is not None:
                e = dict(p=p.tolist(), check=check.tolist())
                if "host" in parent:
                    e["host"] = parent["host"]
                small["edges"].append(e)
                break


def supports(edge, width, p, u, w):
    """The first chamfer must have its witness on a support and its old edge offset from it."""
    if edge.get("check") is None or np.linalg.norm(edge["p"]-p) >= 6*width:
        return False
    return any(abs(np.dot(edge["p"]-p, normal)-width/np.sqrt(2)) < .003 and
               abs(np.dot(edge["check"]-p, normal)) < .003 for normal in (u, w))
