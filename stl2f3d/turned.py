"""Turned parts: one profile, revolved, and then whatever was drilled, milled or added afterwards.

The axis shows in the normals: on a surface of revolution every line along a normal meets the axis. With the line written
in Pluecker coordinates that is linear in the axis, so it is found without fitting a single cylinder or cone (ICAD finds
the axes of its revolved solids this way; see the README)."""
import numpy as np

from . import air
from .mesh import area2, frame

NEAR = 0.04                                       # mm a normal may miss the axis by, and a share of the facet's width


def meets(m, C, a, c):
    """How far the line along each facet's normal misses the axis"""
    n = m.N
    w = np.cross(n, a)
    s = np.linalg.norm(w, axis=1)
    d = np.abs(((C - c) * w).sum(1)) / np.maximum(s, 1e-9)
    return np.where(s < 0.01, 0.0, d)             # flat across the axis: turned as well


def axis(m, least=0.45):
    """(direction, a point on it, share of the surface that was turned about it) or None"""
    T = m.V[m.F]
    C = T.mean(1)
    # the normal of a facet meets the axis from the middle of its chord; its centre lies up to a sixth of the chord beside that
    near = NEAR + np.minimum(0.2 * np.linalg.norm(np.roll(T, -1, 1) - T, axis=2).min(1), 0.4)
    o = m.V.mean(0)
    size = float(np.ptp(m.V, axis=0).max())
    Q = np.c_[np.cross((C - o) / size, m.N), m.N]
    best = None
    starts = [np.ones(len(C), bool)]
    for a in np.eye(3):                           # and about each of the main directions by itself: a flange or handle may outweigh the rest
        starts.append(np.abs(m.N @ a) < 0.999)
    fixed = [None, *np.eye(3)]
    for first, a0 in zip(starts, fixed):
        w, a, c = m.area * first, a0, None
        for k in range(12):
            M = (Q * w[:, None]).T @ Q / max(w.sum(), 1e-12)
            A, B, D = M[:3, :3], M[:3, 3:], M[3:, 3:]
            G = np.linalg.pinv(D, 1e-7)
            if a0 is None or k > 3:
                e, U = np.linalg.eigh(A - B @ G @ B.T)
                a = U[:, 0]
            mo = -G @ B.T @ a
            c = np.cross(a, mo) * size + o
            d = meets(m, C, a, c)
            w = m.area / (1 + (d / (near * max(1.0, 20 * 0.6 ** k))) ** 2) ** 2
        i = int(np.abs(a).argmax())
        a = a * np.sign(a[i])
        a = np.eye(3)[i] if a[i] > 1 - 1e-6 else a
        on = meets(m, C, a, c) < near
        round_ = on & (np.linalg.norm(np.cross(m.N, a), axis=1) > 0.05)
        share, curved = m.area[on].sum() / m.area.sum(), m.area[round_].sum() / m.area.sum()
        # all the way round, not one rounded corner
        u, v = frame(a)
        t = np.arctan2(m.N[round_] @ v, m.N[round_] @ u)
        turn = (np.bincount(((t + np.pi) / (2 * np.pi) * 24).astype(int) % 24, m.area[round_], 24) > 0.002 * max(m.area[round_].sum(), 1e-12)).sum() if round_.any() else 0
        if share > least and curved > 0.12 and turn >= 18 and (best is None or share > best[2] + 0.01):
            best = a, c, float(share)
    if best is None:
        return None
    a, c, share = best
    u, v = frame(a)
    q = np.array([c @ u, c @ v])
    q = np.array([round(float(x), 2) if abs(x - round(float(x), 2)) < 4e-3 else float(x) for x in q])
    return a, q[0] * u + q[1] * v, share


def profile(m, a, c, n=16, thin=0.0):
    """The half section most sections agree with, its corners where the mesh has them -> [outline as (radius, height)],
    the largest first: more than one where rings are held together by spokes. thin: crusts up to twice this are left out"""
    import manifold3d as md
    b, (u, v) = air.solid_of(m), frame(a)
    r, z = np.linalg.norm(np.cross(m.V - c, a), axis=1), m.V @ a
    half = md.CrossSection([np.array([[0, z.min() - 1], [r.max() + 1, z.min() - 1], [r.max() + 1, z.max() + 1], [0, z.max() + 1]])])
    S = []
    for t in 2 * np.pi * (np.arange(n) + 0.317) / n:
        e = np.cos(t) * u + np.sin(t) * v
        k = np.cross(e, a)
        A = np.array([e, a, k])
        s = b.transform(np.c_[A, [-(c @ e), 0, -(c @ k)]].astype(float)).slice(0.0) ^ half
        J = md.JoinType.Miter
        S.append(s.offset(-thin, J, 4.0).offset(thin, J, 4.0) if thin else s)
    far = [sum((p - q).area() + (q - p).area() for q in S) for p in S]
    s = S[int(np.argmin(far))]
    polys = sorted((p for p in (np.asarray(p, float) for p in s.to_polygons()) if area2(p) > 0.05), key=area2, reverse=True)
    # facets cut the corner between two points of the mesh: the points are on the true surface
    from scipy.spatial import cKDTree
    V = np.unique(np.c_[r, z].round(5), axis=0)
    tree, found = cKDTree(V * [1, 4]), []
    for P in polys:
        out = []
        for p in P:
            i = np.array(tree.query_ball_point(p * [1, 4], 0.08 + 0.012 * p[0]))
            i = i[(np.abs(V[i, 1] - p[1]) < 0.012) & (V[i, 0] > p[0] - 0.02)] if len(i) else i
            if len(i):
                out.append(V[i[np.argmin(np.abs(V[i, 0] - p[0]))]])
            elif p[0] < 0.02:
                out.append(np.array([0.0, p[1]]))
        if len(out) < 3:
            continue
        out = np.array(out)
        out[out[:, 0] < 0.02, 0] = 0.0
        r2 = out.round(2)                         # a radius of 8.09992 beside a bore of 8.1: no kernel can join those
        out = np.where(np.abs(out - r2) < 0.003, r2, out)
        out = out[np.linalg.norm(out - np.roll(out, 1, 0), axis=1) > 2e-3]
        if len(out) > 2 and area2(out) > 0.5 * area2(P):
            found.append(out)
    return found


def within(X, P, by):
    """Which of these points (radius, height) lie in the outline P, further than `by` from its edge?"""
    A, d = P, np.roll(P, -1, 0) - P
    inside, near = np.zeros(len(X), bool), np.full(len(X), 9e9)
    for a, e in zip(A, d):
        w = X - a
        t = np.clip((w @ e) / max(e @ e, 1e-18), 0, 1)
        if a[0] > 1e-6 or (a + e)[0] > 1e-6:      # the axis is no edge
            near = np.minimum(near, np.hypot(*(w - t[:, None] * e).T))
        up = (a[1] > X[:, 1]) != (a[1] + e[1] > X[:, 1])
        inside ^= up & (X[:, 0] < a[0] + (X[:, 1] - a[1]) * e[0] / (e[1] if e[1] else 1.0))
    return inside & (near > by)


def body(m):
    """The part as it came off the lathe: [revolve feature], solid; or None"""
    from . import verify
    got = axis(m)
    if got is None:
        return None
    a, c, share = got
    fs = [f for f in (ring(P, a, c) for P in profile(m, a, c)) if f]
    return (fs, verify.simulate([dict(fs[0], op="new"), *fs[1:]], 1)[0]) if fs else None


def outline(P, shift):
    """The plainest lines and arcs through a section, moved by shift -> Loop or None"""
    from . import loops as L
    # a long side is a straight one: with points along it, so that no arc is led through its two ends and bulges in between
    d = np.hypot(*(np.roll(P, -1, 0) - P).T)
    long = d > max(0.4, 3 * np.median(d))
    k = np.where(long, np.clip(np.ceil(d / max(0.3, d.max() / 12)), 3, 10), 1).astype(int)
    i = np.repeat(np.arange(len(P)), k)
    t = np.concatenate([np.arange(q) / q for q in k])
    P = P[i] + t[:, None] * (np.roll(P, -1, 0) - P)[i]
    E = L.plainest(P, 0.012)
    if not E:
        return None
    put = lambda p: np.asarray(p, float) + shift
    g = L.Loop([{k: put(v) if k in ("a", "b", "c", "pts") else v for k, v in q.items()} for q in E], P + shift).tidy()
    return g if g.area >= 0 else None


def ring(P, a, c):
    """One outline revolved"""
    e, _ = frame(a)
    n = np.cross(e, a)
    off, c0 = float(c @ n), float(c @ e)
    P = np.asarray(P, float)
    g = outline(P, [c0, 0])
    if g is None:
        return None
    z = P[:, 1]
    return dict(type="revolve", op="join", body=0, plane=dict(n=n.tolist(), u=e.tolist(), v=a.tolist(), o=(n * off).tolist(), offset=off), loops=[g],
             axis2d=[[c0, float(z.min())], [c0, float(z.max())]], axis=a.tolist(), point=c.tolist(), on_face=False)
