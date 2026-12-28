"""Files with several bodies: is this one the mirror image, or a copy, of one that is solved already?

Left and right hand parts often come in one file, sometimes with a small difference, a hole or a letter. Then the
second body is Fusion's Mirror (or Copy) of the first, followed by just that difference. It stays a body of its own."""
import itertools
import time
import numpy as np
from . import air, shells
from .mesh import Mesh, frame
from .overshoot import overshoot
from .retell import Teller, ways


def moments(m):
    """Centre of the surface and its second moments."""
    T = m.V[m.F]
    c = (T.mean(1) * m.area[:, None]).sum(0) / m.area.sum()
    X = np.concatenate([T.mean(1)] + [T[:, k] for k in range(3)]) - c
    w = np.concatenate([m.area * 0.75] + [m.area / 12] * 3)
    return c, (X * w[:, None]).T @ X / w.sum()


def motions(A, B):
    """Rigid motions and reflections that may take the mesh A to the mesh B: [3x4], plain ones first."""
    (ca, Ma), (cb, Mb) = moments(A), moments(B)
    R = [np.diag(s) for s in ((-1, 1, 1), (1, -1, 1), (1, 1, -1), (1, 1, 1), (-1, -1, 1), (-1, 1, -1), (1, -1, -1), (-1, -1, -1))]
    turn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    R += [turn @ r for r in R] + [turn @ r @ np.diag([1, -1, 1]) for r in R[:4]]
    (wa, Ea), (wb, Eb) = np.linalg.eigh(Ma), np.linalg.eigh(Mb)
    if np.abs(wa - wb).max() < 0.05 * wa.max():   # in any direction: line up the main axes of both
        R += [Eb @ np.diag(s) @ Ea.T for s in itertools.product((1, -1), repeat=3)]
    la, ha = A.V.min(0), A.V.max(0)
    out = []
    for r in R:
        W = A.V @ r.T
        lo, hi = W.min(0), W.max(0)
        if np.abs((hi - lo) - (B.V.max(0) - B.V.min(0))).max() > 0.12 * (ha - la).max() + 0.5:
            continue
        for t in (cb - r @ ca, (B.V.min(0) + B.V.max(0)) / 2 - (lo + hi) / 2, B.V.min(0) - lo, B.V.max(0) - hi):
            if not any(np.abs(r - q[:, :3]).max() < 1e-6 and np.abs(t - q[:, 3]).max() < 1e-3 for q in out):
                out.append(np.c_[r, t])
    return out


def settle(A, B, M):
    """Fine adjustment: the shift that brings most points of A right onto B, and a clean rotation."""
    from .verify import closest
    X = A.V[:: max(1, len(A.V) // 400)]
    for _ in range(3):
        Y = X @ M[:, :3].T + M[:, 3]
        d, f = closest(Y, B)
        near = d < max(np.percentile(d, 60), 0.01)
        N = B.N[f[near]]
        gap = ((B.V[B.F[f[near], 0]] - Y[near]) * N).sum(1)
        t, *_ = np.linalg.lstsq(np.vstack([N, 1e-3 * np.eye(3)]), np.r_[gap, np.zeros(3)], rcond=None)
        M = np.c_[M[:, :3], M[:, 3] + t]
    return M


def thick(d, least):
    """The pieces of a difference that are more than a film."""
    return [q for q in d.decompose() if q.volume() > least and 2 * q.volume() > 0.05 * q.surface_area()] if not d.is_empty() else []


def compare(A, B):
    """How is the mesh B made from the mesh A? -> (motion 3x4, what to cut, what to add) or None if they are different parts"""
    from .verify import closest
    if not 0.8 < A.volume / B.volume < 1.25:
        return None
    X = A.V[:: max(1, len(A.V) // 300)]
    rank = []
    for M in motions(A, B):
        d = closest(X @ M[:, :3].T + M[:, 3], B)[0]
        rank.append((float(np.percentile(d, 70)), len(rank), M))
    a, b = air.solid_of(A), air.solid_of(B)
    best = None
    for off, _, M in sorted(rank, key=lambda x: (round(x[0], 2), x[1]))[:4]:
        if off > 0.02 * A.diag:
            break
        M = settle(A, B, M)
        t = a.transform(M)
        least = 2e-5 * B.volume
        cut, add = thick(t - b, least), thick(b - t, least)
        size = sum(q.volume() for q in cut + add)
        if best is None or size < best[0]:
            best = size, M, cut, add
        if size == 0:
            break
    if best is None or best[0] > 0.12 * B.volume or len(best[2]) + len(best[3]) > 16:
        return None
    return best[1:]


def steps(M):
    """A motion as Fusion's tools do it -> (mirror plane or None, move 3x4 or None)"""
    neat = lambda x: round(x, 2) if abs(x - round(x, 2)) < 4e-3 else float(x)
    R, t = M[:, :3], M[:, 3]
    plane = None
    if np.linalg.det(R) < 0:
        n = np.linalg.eigh((np.eye(3) - (R + R.T) / 2) / 2)[1][:, -1]
        if np.abs(R - np.eye(3) + 2 * np.outer(n, n)).max() > 1e-4:
            n = np.array([1.0, 0, 0])             # turned as well: mirror first, then turn
        k = int(np.argmax(np.abs(n)))
        n = n * np.sign(n[k])
        n = np.eye(3)[k] if n[k] > 1 - 1e-7 else n
        S = np.eye(3) - 2 * np.outer(n, n)
        R = R @ S
        off = neat(float(t @ n) / 2) if np.abs(R - np.eye(3)).max() < 1e-4 else 0.0
        t = t - R @ (2 * off * n)
        u, v = frame(n)
        plane = dict(n=n.tolist(), u=u.tolist(), v=v.tolist(), o=(n * off).tolist(), offset=float(off))
    if np.abs(R - np.eye(3)).max() < 1e-4:
        R = np.eye(3)
        t = np.array([neat(x) for x in t])
    still = np.abs(R - np.eye(3)).max() < 1e-9 and np.abs(t).max() < 5e-3
    return plane, None if still else np.c_[R, t].tolist()


def twin(rec, A, B, source, limit, make, budget=60):
    """Body B told as a mirror image or copy of the solved body A -> recipe or None. rec: the recipe of A;
    source: its number; make(features, deviation): turns raw features into a recipe."""
    from .recognize import Recognizer
    from .verify import closest, compare as measure, simulate
    got = compare(A, B)
    if got is None:
        return None
    M, cut, add = got
    plane, move = steps(M)
    first = dict(type="copy", op="new", source=source, mirror=plane, move=move, name="Mirror Body" if plane else "Copy Body", body=0)
    if not cut and not add:
        return make([first], rec["deviation"], rec["complete"])
    r = Recognizer(B, 31.0, lambda s: None, "first", 0)
    r.tol, r.solid_volume, r.bodies, r.body = max(1e-3, 2e-5 * B.diag), B.volume, 1, 0
    teller = Teller(r, B, r.tol)
    teller.missed = 0.0
    ds = list(np.eye(3)) + [d for d in ways(B, 8, 0.03) if np.abs(d).max() < 1 - 1e-9]
    end, feats = time.time() + budget, []
    for op, pieces in (("cut", cut), ("join", add)):
        for q in pieces:
            fs = teller.solve(air.mesh_of(q, r.tol), op) if op == "cut" and air.mesh_of(q, r.tol) is not None else None
            feats += fs or shells.details(teller, q, op, ds, end)
    if not feats or teller.missed > 0.15 * sum(q.volume() for q in cut + add):
        return None
    overshoot(feats, B)
    for f in feats:
        f["body"] = 0
    # the difference is built on the exact first body, so only the difference itself has to be checked
    done = simulate(feats, 1, start=[air.solid_of(A).transform(M)])
    if not done:
        return None
    g = done[0].to_mesh64()
    dev = measure(B, Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int)), limit=limit)
    if rec["deviation"] is None or dev["max"] > max(limit, 1.5 * rec["deviation"]["max"]):
        return None
    worst = max(dev["max"], rec["deviation"]["max"])
    return make([first] + feats, dict(rec["deviation"], max=worst, within=min(dev["within"], rec["deviation"]["within"])), rec["complete"] and worst <= limit)
