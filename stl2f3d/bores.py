"""Round holes, read straight off the surface: a wall that curves inwards all the way round is one, however small it is.

A search that weighs how much of the surface comes out right stops before them, because a hole for a screw is next to nothing of a
large part. But it is the first thing anybody misses. So those the history does not have yet are drilled at the end."""
import numpy as np

from .mesh import frame


def bores(m, least=290.0):
    """[(axis, a point on it, radius, where it begins, where it ends)] of all round holes with a clean rim"""
    from .faces import label
    face = label(m, 0.0)
    order = np.argsort(face, kind="stable")
    cut = np.flatnonzero(np.diff(face[order])) + 1
    out = []
    for g in np.split(order, cut):
        if len(g) < 8 or face[g[0]] < 0:
            continue
        N, A = m.N[g], m.area[g]
        w, U = np.linalg.eigh((N * A[:, None]).T @ N / A.sum())
        if w[0] > 4e-4 or w[1] < 0.15:            # its normals do not all lie in one plane, or it hardly turns
            continue
        a = U[:, 0] * np.sign(U[np.abs(U[:, 0]).argmax(), 0])
        u, v = frame(a)
        X = m.V[np.unique(m.F[g])]
        x = np.c_[X @ u, X @ v]
        s = np.linalg.lstsq(np.c_[2 * x, np.ones(len(x))], (x ** 2).sum(1), rcond=None)[0]
        r = float(np.sqrt(max(s[2] + s[:2] @ s[:2], 0)))
        if r < 0.25 or np.abs(np.hypot(*(x - s[:2]).T) - r).max() > max(0.02, 0.01 * r):
            continue
        C = m.V[m.F[g]].mean(1)
        d = np.c_[C @ u, C @ v] - s[:2]
        if ((N @ u) * d[:, 0] + (N @ v) * d[:, 1] > 0).any():        # a pin, not a hole
            continue
        t = np.sort(np.degrees(np.arctan2(*(x - s[:2]).T[::-1])))
        if 360 - max(np.diff(t).max(initial=0), t[0] + 360 - t[-1]) < least:
            continue
        z = X @ a
        r = round(r, 2) if abs(round(r, 2) - r) < 0.006 else r
        out.append((a, s[0] * u + s[1] * v, r, float(z.min()), float(z.max())))
    return out


def lacking(holes, H):
    """Those of them that are filled in the body H"""
    out = []
    for a, c, r, lo, hi in holes:
        u, v = frame(a)
        w = np.arange(8) * np.pi / 4
        ring = np.r_[[[0.0, 0.0]], 0.6 * r * np.c_[np.cos(w), np.sin(w)]]
        P = np.vstack([c + q[0] * u + q[1] * v + a * z for z in lo + (hi - lo) * np.array([0.15, 0.4, 0.6, 0.85]) for q in ring])
        if (np.asarray(H.winding_number(np.ascontiguousarray(P))) != 0).mean() > 0.3:
            out.append((a, c, r, lo, hi))
    return out


def drill(feats, m, least=0.0):
    """The history with the holes it lacks, equal ones that begin and end alike in one sketch"""
    from .loops import Loop
    from .verify import simulate
    blends = ("fillet", "chamfer", "thread")
    k = max((i for i, f in enumerate(feats) if f["type"] not in blends), default=-1) + 1
    body, tail = list(feats[:k]), list(feats[k:])      # an edge that is rounded in between stays there: a shell needs it so
    try:
        holes = bores(m)
        holes = lacking(holes, simulate([f for f in body if f["type"] not in blends], 1)[0]) if holes else []
    except (ValueError, RuntimeError, IndexError, KeyError, TypeError, np.linalg.LinAlgError):
        return feats
    if not holes:
        return feats
    groups = []
    for q in sorted(holes, key=lambda q: -q[2]):
        g = next((g for g in groups if abs(g[0][0] @ q[0]) > 0.99999 and max(abs(g[0][k] - q[k]) for k in (2, 3, 4)) < 0.03), None)
        if g:
            g.append(q)
        else:
            groups.append([q])
    t = lambda x: [float(y) for y in x]
    for g in groups:
        a, _, r, lo, hi = g[0]
        u, v = frame(a)
        w = np.arange(48) * np.pi / 24
        loops = [Loop([dict(t="circle", c=np.array([c @ u, c @ v]), r=r, ccw=True)], np.array([c @ u, c @ v]) + r * np.c_[np.cos(w), np.sin(w)]) for _, c, *_ in g]
        body.append(dict(type="extrude", op="cut", body=0, loops=loops, plane=dict(n=t(a), u=t(u), v=t(v), o=t(a * lo), offset=lo), dir=1, distance=hi - lo,
                         on_face=False, piece=0, name="Extrude Cut"))
    return body + tail
