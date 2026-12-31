"""Recover the short edge created where a larger bevel ends at a flat face."""
import numpy as np


def strips(mesh):
    """Infer a sharp edge from a connected planar strip and two convex side rails."""
    twin, starts, n = mesh.twin, mesh.F.ravel(), mesh.N
    if (twin < 0).any():
        return
    dot = np.einsum("ij,ij->i", np.repeat(n, 3, axis=0), n[twin//3])
    ids = np.flatnonzero(abs(dot - np.sqrt(.5)) < .0002)
    if not len(ids):
        return
    label = mesh.components(dot < 1 - 1e-9)
    delta = mesh.V[starts[twin[ids]]] - mesh.V[starts[ids]]
    signed = np.einsum("ij,ij->i", delta, np.cross(n[ids//3], n[twin[ids]//3]))
    rails = {}
    for h in ids[signed > 1e-8]:
        rails.setdefault(label[h//3], {}).setdefault(label[twin[h]//3], []).append(h)
    for face, sides in rails.items():
        if len(sides) != 2 or face in sides:
            continue
        first, second = sides.values()
        u, w = n[twin[first[0]]//3], n[twin[second[0]]//3]
        if abs(u @ w) > .0002:
            continue
        direction = np.cross(u, w)
        direction /= np.linalg.norm(direction)
        # Use an origin near the patch to avoid cancellation on offset assemblies.
        origin = mesh.V[starts[first[0]]]
        boundary = []
        for edges, normal in ((first, u), (second, w)):
            x = mesh.V[starts[edges]] - origin
            y = mesh.V[starts[twin[edges]]] - origin
            ends = np.stack((x, y), axis=1)
            levels = ends @ direction
            spans = np.sort(levels, axis=1)
            spans = spans[spans[:, 0].argsort()]
            if (np.any(abs(spans[1:, 0]-spans[:-1, 1]) > .002)
                    or np.ptp(ends @ normal) > .002
                    or np.ptp(ends @ np.cross(direction, normal)) > .002):
                break
            boundary.append((spans[0, 0], spans[-1, 1], x[0]))
        if len(boundary) != 2:
            continue
        low = max(b[0] for b in boundary)
        high = min(b[1] for b in boundary)
        if high-low < .2:
            continue
        # Intersect both support planes at the middle of their common span.
        station = (low+high)/2
        corner = np.linalg.solve([u, w, direction], [0., w @ boundary[1][2], station])
        a,b = [x + direction*(station-x@direction) for _,_,x in boundary]
        widths = np.linalg.norm([corner-a, corner-b], axis=1)
        if min(widths) < .1 or np.ptp(widths) > .002:
            continue
        check = (a+b)/2
        if (corner-check) @ n[first[0]//3] <= 0:
            continue
        yield origin+corner, origin+check, widths.mean(), u, w


def finish_bevels(mesh, features):
    """Only add a strip when an earlier bevel created the supporting face."""
    groups = [f for f in features if f["type"] == "chamfer" and not f.get("vertical")
              and f["size"] == f["size2"] and not f.get("inner")]
    if len(groups) < 2:
        return
    for p, check, size, u, w in strips(mesh):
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
