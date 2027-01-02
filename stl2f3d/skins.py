"""Shapes that are not a plain extrusion or turning: a profile led around an outline, a bar
along a curve, lofts through several sections, and twisted extrusions."""
import numpy as np
from . import loops as L2
from .mesh import area2


def spread(P):
    """Corners and points between them, about evenly spaced."""
    Q = np.roll(P, -1, 0)
    L = np.hypot(*(Q - P).T)
    n = np.maximum(1, np.minimum(8, (L / max(np.median(L), L.sum() / 200)).astype(int)))
    return np.vstack([p + (q - p) * np.linspace(0, 1, k, endpoint=False)[:, None] for p, q, k in zip(P, Q, n)])


def gap(X, P):
    """Distance of the points X from the closed outline P."""
    if len(X) * len(P) > 4e6:                     # a gigabyte at once is more than there may be
        k = max(1, int(4e6 // len(P)))
        return np.concatenate([gap(X[i:i + k], P) for i in range(0, len(X), k)])
    d = np.roll(P, -1, 0) - P
    w = X[:, None] - P[None]
    t = np.clip((w * d[None]).sum(2) / np.maximum((d * d).sum(1), 1e-18), 0, 1)
    return np.linalg.norm(w - t[..., None] * d[None], axis=2).min(1)


def drift(B, M, reach=8, share=100):
    """Like gap() for each pair of outlines whose points are in step: only the stretch beside each point is looked at.
    -> the largest distance per outline, or the one that so many % of its points keep"""
    best = np.full(B.shape[:2], np.inf)
    for j in range(-reach, reach):
        a, b = np.roll(M, -j, 1), np.roll(M, -j - 1, 1)
        d, w = b - a, B - a
        t = np.clip((w * d).sum(2) / np.maximum((d * d).sum(2), 1e-18), 0, 1)
        best = np.minimum(best, ((w - t[..., None] * d) ** 2).sum(2))
    return np.sqrt(best.max(1) if share > 99 else np.percentile(best, share, axis=1))


def border(plan, z):
    """Outlines of the flat faces at a height, with the wall beside each stretch. Exact, unlike a
    cut just next to the face where a tangent rounding has already moved away."""
    from .recognize import region_loops
    m, out = plan.m, []
    flat = [l for l, c in plan.cls.items() if c == "cap" and abs(plan.ext[l][0] - z) < 4 * plan.tol]
    if not flat:
        return []
    keep = m.label
    try:
        m.label = np.where(np.isin(keep, flat), -1, keep)
        rings = region_loops(m).get(-1, [])
    finally:
        m.label = keep
    start = m.F.reshape(-1)
    up = (m.N[np.isin(keep, flat)] @ plan.a).mean() > 0
    for lp in rings:
        V = m.V[start[lp]]
        P, L = np.c_[V @ plan.u, V @ plan.v], keep[m.twin[lp] // 3].tolist()
        if not up:                                # seen from the other side
            P, L = P[::-1], L[-2::-1] + L[-1:]
        out.append((P, [int(x) for x in L]))
    return out


def rims(plan, z0, z1):
    """A slab whose outlines grow or shrink evenly all the way round: straight walls plus one
    edge profile. -> (height of the smallest outline, loops there, {loop number: profile curve})"""
    h = z1 - z0
    e = max(2 * plan.tol, 0.001 * h)
    zs = np.r_[z0, z0 + e + (h - 2 * e) * (1 - np.cos(np.linspace(0, np.pi, 15))) / 2, z1]
    whole = [border(plan, z0)] + [plan.cut(z) for z in zs[1:-1]] + [border(plan, z1)]
    n = len(whole[1])
    if not n or any(len(c) != n for c in whole[1:-1]):
        return None
    if len(whole[0]) != n:
        whole, zs = whole[1:], zs[1:]
    if len(whole[-1]) != n:
        whole, zs = whole[:-1], zs[:-1]
    cuts = [[p for p, _ in c] for c in whole]
    order = [list(range(n))]
    for c in cuts[1:]:                            # the same loop at the next height
        last = [cuts[len(order) - 1][i] for i in order[-1]]
        k = [min(range(n), key=lambda j: np.hypot(*(c[j].mean(0) - q.mean(0))) + abs(abs(area2(c[j])) ** .5 - abs(area2(q)) ** .5)) for q in last]
        if len(set(k)) != n or any(np.sign(area2(c[j])) != np.sign(area2(q)) for j, q in zip(k, last)):
            return None
        order.append(k)
    size = np.array([[abs(area2(cuts[k][order[k][i]])) for i in range(n)] for k in range(len(zs))])
    change = np.ptp(size, axis=0) > 0.002 * size.max(0) + 0.02
    if not change.any():
        return None
    base = {int(np.argmin(size[:, i])) for i in np.nonzero(change)[0]}
    if len(base) != 1:                            # one outline grows upwards, the other downwards
        base = {0} if min(base) == 0 and size[0].sum() <= size[-1].sum() else {len(zs) - 1}
    base = base.pop()
    hints = []                                    # round surfaces in this slab: height of the centre, radius
    for l, c in plan.cls.items():
        s = plan.regs[l].surf
        if c in ("wall", "cap") or plan.ext[l][0] > z1 - plan.tol or plan.ext[l][1] < z0 + plan.tol:
            continue
        if s.kind == "cyl" and abs(s.a @ plan.a) < 1e-3 or s.kind == "torus" and abs(s.a @ plan.a) > 0.99999:
            hints.append((float(s.c @ plan.a), float(s.r)))
    out = {}
    for i in np.nonzero(change)[0]:
        P0, W = cuts[base][order[base][i]], []
        for k in range(len(zs)):
            P = cuts[k][order[k][i]]
            d = gap(spread(P), P0)
            w = float(np.median(d))
            if np.percentile(d, 95) - np.percentile(d, 5) > 0.1 + 0.06 * w:
                return None                       # not the same all round: a loft
            W.append(w * (1 if size[k, i] >= size[base, i] else -1))
        c = profile(np.array(W), zs, z0, z1, plan.tol, hints)
        if c is None:
            return None
        out[i] = c
    from . import loops
    ls = []
    for i in range(n):
        P, L = whole[base][order[base][i]]
        q = loops.build(P, L, lambda l: plan.curve(l, zs[base]), plan.tol, wall=plan.wall_points)
        if q is None:
            return None
        ls.append(q)
    return zs[base], ls, {int(i): c for i, c in out.items()}


def profile(w, z, z0, z1, tol, hints=()):
    """Clean curve through offsets measured at several heights, extended to both ends."""
    P = np.c_[w, z]
    if len(z) < 2 or min(z[1] - z[0], z[-1] - z[-2]) < 1e-9:
        return None                               # too thin to have a profile
    if z[0] > z0 + 1e-9:
        P = np.vstack([[w[0] + (w[0] - w[1]) / (z[1] - z[0]) * (z[0] - z0), z0], P[1:]])
    if z[-1] < z1 - 1e-9:
        P = np.vstack([P[:-1], [w[-1] + (w[-1] - w[-2]) / (z[-1] - z[-2]) * (z1 - z[-1]), z1]])
    for cz, r in sorted(set((round(a, 3), round(b, 3)) for a, b in hints), key=lambda h: -sum(abs(a - h[0]) < .01 and abs(b - h[1]) < .01 for a, b in hints)):
        h = np.sqrt(np.maximum(r * r - (P[:, 1] - cz) ** 2, 0))
        for s in (1, -1):                         # the wall itself says which arc this is
            i0 = int(np.argmin(np.abs(P[:, 0])))
            cx = P[i0, 0] + s * h[i0]
            x = cx - s * h
            miss = np.abs(x - P[:, 0])
            if miss.max() < 0.3 and np.percentile(miss, 75) < 0.1:
                a, b = np.array([x[0], P[0, 1]]), np.array([x[-1], P[-1, 1]])
                m = np.array([cx, cz])
                return [dict(t="arc", a=a, b=b, c=m, r=r, ccw=bool((a - m)[0] * (b - a)[1] - (a - m)[1] * (b - a)[0] > 0))]
    f = L2.as_arc(P, 0.03)
    if f is not None and f["r"] < 40 * np.ptp(P, 0).max():
        c, r = np.array(f["c"], float), f["r"]
        q = round(r * 4) / 4                      # radii are round numbers; rims often start level
        if abs(q - r) < 0.04 + 0.01 * r and q > 0:
            for cz in (c[1], z0 + q, z1 - q, z0, z1, z0 - q, z1 + q):
                if abs(cz - c[1]) > 0.1 + 0.03 * q:
                    continue
                s = np.sign(c[0] - P[:, 0].mean()) or 1
                h = np.sqrt(np.maximum(q * q - (P[:, 1] - cz) ** 2, 0))
                cx = float(np.median(P[:, 0] + s * h))
                if np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cz) - q).max() < 0.045:
                    c, r = np.array([cx, cz]), q
                    if cz != f["c"][1]:
                        break
        for k, i in (("a", 0), ("b", -1)):        # exact ends on the two levels
            zz = P[i, 1]
            h = np.sqrt(max(r * r - (zz - c[1]) ** 2, 0))
            x = c[0] + (h if P[i, 0] >= c[0] else -h)
            f[k] = np.array([0.0 if abs(x) < 0.03 else x, zz])
        f["c"], f["r"] = c, r
        return [f]
    S = L2.simplify_open(P, 0.03)
    if len(S) <= 4:
        return [dict(t="line", a=a, b=b) for a, b in zip(S, S[1:])]
    if np.abs(np.diff(P[:, 0], 2)).max() > 0.5 * np.ptp(P[:, 0]):
        return None                               # jumps: not one smooth profile
    return [dict(t="spline", pts=L2.thin(P, 0.02), tol=0.02)]


def rim_sweep(plan, loop, curve, z, op, make_plane):
    """The feature that adds the profile to a straight wall. loop: the wall's outline."""
    E = [dict(e) for e in loop.ents]
    solid = loop.area > 0
    lines = [i for i, e in enumerate(E) if e["t"] == "line"]
    if lines:                                     # begin in the middle of a straight stretch
        k = max(lines, key=lambda i: np.hypot(*(E[i]["b"] - E[i]["a"])))
        e, m = E[k], (E[k]["a"] + E[k]["b"]) / 2
        E = [dict(e, a=m)] + E[k + 1:] + E[:k] + [dict(e, b=m)]
        at, d = m, L2_unit(e["b"] - e["a"])
    elif len(E) == 1 and E[0]["t"] != "spline":
        e = E[0]
        r = e["r"] if e["t"] == "circle" else e["ra"]
        ax = np.array([1.0, 0]) if e["t"] == "circle" else np.asarray(e["d"])
        at, d = e["c"] + r * ax, L2.rot(ax) * (1 if e.get("ccw", True) else -1)
    else:
        e = E[0]
        if e["t"] == "arc":
            q = L2.rot(L2_unit(e["a"] - e["c"]))
            at, d = e["a"], q if e.get("ccw", True) else -q
        else:
            Q = L2.spline_curve(np.asarray(e["pts"]), 8, e.get("closed", False))
            at, d = Q[0], L2_unit(Q[1] - Q[0])
    out = np.array([d[1], -d[0]]) if solid else np.array([-d[1], d[0]])      # where the outline grows
    W = out[0] * plan.u + out[1] * plan.v
    n = np.cross(W, plan.a)
    o = at[0] * plan.u + at[1] * plan.v
    za, zb = curve[0], curve[-1]
    p0 = za["a"] if "a" in za else np.asarray(za["pts"][0])
    p1 = zb["b"] if "b" in zb else np.asarray(zb["pts"][-1])
    back = min(0.5, 0.3 * min([e["r"] for e in loop.ents if e["t"] in ("arc", "circle")] or [2.0]))
    in0, in1 = np.array([-back, p0[1]]), np.array([-back, p1[1]])
    ring = [dict(t="line", a=in0, b=p0)] + [dict(c) for c in curve] + [dict(t="line", a=p1, b=in1), dict(t="line", a=in1, b=in0)]
    lp = L2.Loop(ring, None)
    lp.raw = lp.polygon(0.05)
    path = L2.Loop(E, None)
    path.raw = path.polygon(0.05)
    t = lambda x: [float(v) for v in x]
    f = dict(type="sweep", op=op, plane=dict(n=t(n), u=t(W), v=t(plan.a), o=t(o), offset=round(float(o @ n), 7)), loops=[lp],
             path_plane=make_plane(plan, z), path_loops=[path])
    return f


def L2_unit(v):
    return v / max(np.hypot(*v), 1e-12)


# ------------------------------------------------------------- lofts, twists and curved bars

def caps(m, regs):
    """The two flat ends of a bar-like solid: [(outward normal, height, labels)], or None."""
    area = np.bincount(m.label, m.area, minlength=len(regs))
    flat = [l for l in range(len(regs)) if area[l] > 0 and regs[l].surf.kind == "plane"]
    ends = {}
    for l in flat:
        n = (m.N[m.label == l] * m.area[m.label == l][:, None]).sum(0)
        n /= np.linalg.norm(n)
        d = float((m.V[np.unique(m.F[m.label == l])] @ n).mean())
        k = next((q for q in ends if ends[q][0] @ n > 0.99999 and abs(ends[q][1] - d) < 0.01), None)
        if k is None:
            ends[l] = [n, d, [l]]
        else:
            ends[k][2].append(l)
    return sorted(ends.values(), key=lambda e: -sum(area[l] for l in e[2]))


def star(P, c, n=720):
    """Distance from c to a closed outline in n directions, or None if it is not single-valued."""
    a = np.unwrap(np.arctan2(*(np.vstack([P, P[:1]]) - c).T[::-1]))
    if a[-1] < a[0]:
        a, P = a[::-1], P[::-1]
        P = np.vstack([P[-1:], P[:-1]])
    if abs(abs(a[-1] - a[0]) - 2 * np.pi) > 1e-6 or (np.diff(a) < -1e-3).any():
        return None
    g = np.arange(n) * 2 * np.pi / n
    Q = np.vstack([P, P[:1]]) - c
    out = np.empty(n)
    k = np.searchsorted(a, a[0] + (g - a[0]) % (2 * np.pi), side="right") - 1
    k = np.clip(k, 0, len(P) - 1)
    A, B = Q[k], Q[k + 1]
    d = np.c_[np.cos(g), np.sin(g)]
    e = B - A
    det = d[:, 0] * -e[:, 1] + d[:, 1] * e[:, 0]
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    out = (A[:, 0] * -e[:, 1] + A[:, 1] * e[:, 0]) / det
    return out


def turn_between(p, q, near):
    """Rotation (radians) that carries outline p onto q, close to `near`, and what then differs."""
    n = len(p)
    step = 2 * np.pi / n
    k0 = int(round(near / step))
    K = np.arange(k0 - n // 12, k0 + n // 12 + 1)
    err = np.array([((np.roll(p, k) - q) ** 2).mean() for k in K])
    j = int(np.argmin(err))
    x = 0.0
    if 0 < j < len(K) - 1:
        a, b, c = err[j - 1:j + 2]
        x = 0.5 * (a - c) / max(a - 2 * b + c, 1e-18)
    return (K[j] + x) * step, float(np.sqrt(err[j]))


def stacked_sections(p, tol, make_loop):
    """A solid between two parallel flat ends whose outline turns or changes on the way."""
    from .mesh import frame, section
    m = p.mesh
    e = caps(m, p.regs)
    if len(e) < 2 or e[0][0] @ e[1][0] > -0.99999:
        return None
    ends = set(e[0][2]) | set(e[1][2])
    side = ~np.isin(m.label, list(ends))
    a = e[1][0] if e[1][0][np.argmax(np.abs(e[1][0]))] > 0 else e[0][0]
    if side.sum() < 8 or np.abs(m.N[side] @ a).max() > 0.98:
        return None
    H = m.V @ a
    z0, z1 = H.min(), H.max()
    lo, hi = sorted(abs(x[1]) * np.sign(x[0] @ a) * np.sign(x[1]) for x in e[:2])
    if abs(lo - z0) > 0.01 or abs(hi - z1) > 0.01:
        return None
    u, v = frame(a)
    h = z1 - z0
    zs = z0 + h * np.r_[0.002, np.linspace(0.04, 0.96, 23), 0.998]
    C = []
    for z in zs:
        s = section(m, np.zeros(3), a, u, v, z)
        if len(s) != 1:
            return None
        C.append(s[0])
    P = [c[0] for c in C]
    size = np.array([area2(q) for q in P])
    plane = lambda z: dict(n=[float(x) for x in a], u=[float(x) for x in u], v=[float(x) for x in v],
                           o=[float(x) for x in a * z], offset=round(float(z), 7))
    mid = centre(P[0])
    # turning: the same outline at every height, rotated evenly
    if np.ptp(size) < 0.02 * size.mean() and max(np.hypot(*(centre(q) - mid)) for q in P) < 0.05:
        R = [star(q, mid) for q in P]
        if all(r is not None for r in R):
            # the direction of turning first: compare neighbouring cuts
            ang, worst = [0.0], 0.0
            for r, s in zip(R, R[1:]):
                w = ang[-1] - ang[-2] if len(ang) > 2 else 0.0
                t, d = turn_between(r, s, w)
                ang.append(ang[-1] + t)
                worst = max(worst, d)
            k, b = np.polyfit(zs, ang, 1)
            bend = np.abs(np.polyval([k, b], zs) - ang).max()
            if abs(k * h) > 0.02 and bend < 0.02 + 0.02 * abs(k * h) and worst < 0.06 + 0.01 * np.sqrt(size.mean()):
                loop = make_loop(*turned(C[0], mid, -k * (zs[0] - z0)))
                if loop is not None:
                    deg = float(np.degrees(k * h))
                    deg = round(deg, 1) if abs(deg - round(deg, 1)) < 0.06 else round(deg, 3)
                    return [dict(type="twist", op=p.op, plane=plane(z0), loops=[loop], dir=1, distance=round(float(h), 5), angle=deg,
                                 center=[float(x) for x in mid[0] * u + mid[1] * v + a * z0])]
    tips = [cap_outline(m, x[2], u, v, a) for x in sorted(e[:2], key=lambda x: x[0] @ a)]
    return loft_sections(p, C, zs, z0, z1, plane, make_loop, lambda z: section(m, np.zeros(3), a, u, v, z), tips)


def centre(P):
    x, y = P[:, 0], P[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    w = x * y2 - x2 * y
    if abs(w.sum()) <= 1e-12 * max(1., abs(w).sum()):
        return np.mean(P, axis=0)
    return np.array([((x + x2) * w).sum(), ((y + y2) * w).sum()]) / (3 * w.sum())


def turned(cut, c, t):
    R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    return (cut[0] - c) @ R + c, cut[1]


def matched(P, n=240):
    """n points at equal shares of the outline's angle around its centre (for blending)."""
    c = centre(P)
    r = star(P, c, n)
    if r is None:
        return None
    g = np.arange(n) * 2 * np.pi / n
    return c + r[:, None] * np.c_[np.cos(g), np.sin(g)]


def fine(e, per=24, close=0.015, most=120):
    """How many points one side of an outline needs so that the straight pieces between them stay this close to it"""
    if e["t"] == "line":
        return per
    if e["t"] == "arc":
        from .loops import arc_angles
        turn, r = abs(arc_angles(e)[1]), e["r"]
        need = turn / np.sqrt(8 * close / max(r, 1e-9))
    elif e["t"] == "spline":
        from .loops import spline_curve
        P = np.asarray(spline_curve(np.asarray(e["pts"], float), 12, e.get("closed", False)))
        d = np.diff(P, axis=0)
        w = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        L = np.hypot(*d.T)
        bend = np.abs(np.gradient(w)) / np.maximum(L, 1e-9)
        need = L.sum() * np.sqrt(np.percentile(bend, 95) / (8 * close))
    else:
        return per
    return int(np.clip(np.ceil(need), per, most))


def needed(P, off, slices):
    """Which points of one side of a loft are enough, evenly spaced, for it to stay this close. P: section x point x 2"""
    k = P.shape[1] - 1
    d = P[:, -1] - P[:, 0]
    long = np.hypot(*d.T)
    if long.min() > 1e-6:                         # it may turn from section to section: then wide strips between them are warped
        turn = np.abs(np.angle(np.exp(1j * np.diff(np.arctan2(d[:, 1], d[:, 0]))))).sum()
        n = 1 + int(long.max() * turn / (8 * slices * off))
    else:
        n = 3
    at = np.arange(k + 1)
    while n < k:
        keep = np.round(np.linspace(0, k, n + 1)).astype(int)
        i = np.clip(np.searchsorted(keep, at, "right") - 1, 0, n - 1)
        w = ((at - keep[i]) / (keep[i + 1] - keep[i]))[None, :, None]
        if np.linalg.norm(P[:, keep[i]] * (1 - w) + P[:, keep[i + 1]] * w - P, axis=2).max() <= off:
            return keep[:-1]
        n = max(n + 1, int(1.25 * n))
    return at[:-1]


def sparse(P, off):
    """Which points of these curves, the same ones of all of them, are enough for them to stay this close. P: curve x point x 2"""
    keep, stack = {0, P.shape[1] - 1}, [(0, P.shape[1] - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        w = ((np.arange(a + 1, b) - a) / (b - a))[None, :, None]
        e = ((P[:, a:a + 1] * (1 - w) + P[:, b:b + 1] * w - P[:, a + 1:b]) ** 2).sum(2).max(0)
        k = int(e.argmax())
        if e[k] > off * off:
            keep.add(a + 1 + k)
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return np.array(sorted(keep))


def coarse(Q, side, off):
    """As few of the outlines Q of a loft, and as few points on each, as keep it this close -> (outlines, points). They lie closer together
    where it bends, which is no way to draw it: its faces could not be counted any more"""
    rows = sparse(Q.transpose(1, 0, 2), off)
    R, n = np.concatenate([Q[rows], Q[rows][:, :1]], 1), Q.shape[1]
    ends = np.r_[0, np.nonzero(np.diff(side))[0] + 1, n] if side is not None else np.r_[0, n // 3, 2 * n // 3, n]
    at = np.unique(np.concatenate([a + sparse(R[:, a:b + 1], off) for a, b in zip(ends, ends[1:])]))
    while True:                                   # a strip that turns on its way up is warped: no two triangles lie on it
        d = R[:, at[1:]] - R[:, at[:-1]]
        sag = np.hypot(*(d[1:] - d[:-1]).transpose(2, 0, 1)).max(0) / 4
        more = (sag > off) & (np.diff(at) > 1)
        if not more.any():
            return rows, at[:-1]
        at = np.sort(np.r_[at, (at[1:] + at[:-1])[more] // 2])


def in_step(loops, per=24, off=None, slices=40, sides=False):
    """The same number of points on every outline, matched the way a loft matches them: corner to
    corner where the outlines are built alike, else by direction from the centre. off: no more of them than it takes to stay this
    close. Strips a few hundredths wide make a loft slow to work with. sides: also say which side each point begins a piece of."""
    from .loops import Loop
    kinds = [[e["t"] for e in q.ents] for q in loops]
    out = []
    if len(kinds[0]) > 1 and all(sorted(k) == sorted(kinds[0]) for k in kinds):
        first = None
        same = max(max(fine(e, per) for e in q.ents) for q in loops)          # as many on all sides: which is which is only known below
        count = [same if any(e["t"] != "line" for e in loops[0].ents) else per] * len(loops[0].ents)
        for q in loops:
            E = q.ents if q.area > 0 else None
            if E is None:
                break
            rim = q.polygon(0.05)
            c, size = centre(rim), np.ptp(rim, axis=0) / 2
            starts = np.array([(e["a"] if "a" in e else np.asarray(e["pts"][0])) - c for e in E]) / size
            if first is None:
                first, k0, r = starts, [e["t"] for e in E], 0
            else:
                n = len(E)
                fit = [(sum(np.hypot(*(starts[(i + r) % n] - first[i])) for i in range(n)), r) for r in range(n)
                       if [E[(i + r) % n]["t"] for i in range(n)] == k0]
                if not fit:
                    break
                r = min(fit)[1]
            pts = []
            for i in range(len(E)):
                e = E[(i + r) % len(E)]
                t = np.linspace(0, 1, count[i], endpoint=False)[:, None]
                if e["t"] == "line":
                    pts.append(e["a"] + t * (e["b"] - e["a"]))
                elif e["t"] == "arc":
                    s, w = L2.arc_angles(e)
                    g = s + w * t[:, 0]
                    pts.append(e["c"] + e["r"] * np.c_[np.cos(g), np.sin(g)])
                else:
                    Q = L2.spline_curve(np.asarray(e["pts"]), 8, False)
                    s = np.r_[0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
                    pts.append(np.c_[np.interp(t[:, 0] * s[-1], s, Q[:, 0]), np.interp(t[:, 0] * s[-1], s, Q[:, 1])])
            out.append(np.vstack(pts))
        if len(out) == len(loops):
            M = np.array(out)
            if not np.isfinite(M).all():
                return None
            side = np.repeat(np.arange(len(count)), count)
            if off:
                ends = np.r_[0, np.cumsum(count)]
                R = np.concatenate([M, M[:, :1]], 1)
                keep = np.concatenate([a + needed(R[:, a:b + 1], off, slices) for a, b in zip(ends, ends[1:])])
                M, side = M[:, keep], side[keep]
            return (M, side) if sides else M
    out = [matched(q.polygon(0.05)) for q in loops]
    M = None if any(q is None or not np.isfinite(q).all() for q in out) else np.array(out)
    return (M, None) if sides else M              # (here nobody knows which curve meets which)


def cap_outline(m, labels, u, v, a):
    """Outline of a flat end, read from the face itself."""
    from .recognize import region_loops
    keep = m.label
    try:
        m.label = np.where(np.isin(keep, labels), -1, keep)
        rings = region_loops(m).get(-1, [])
    finally:
        m.label = keep
    if len(rings) != 1:
        return None
    V = m.V[m.F.reshape(-1)[rings[0]]]
    P, L = np.c_[V @ u, V @ v], keep[m.twin[rings[0]] // 3].tolist()
    if (m.N[np.isin(keep, labels)] @ a).mean() < 0:
        P, L = P[::-1], L[-2::-1] + L[-1:]
    return P, [int(x) for x in L]


def plain_shape(P, err=0.05):
    """Circle, rectangle, rounded rectangle or slot through a slightly wavy outline, or None."""
    from .segment import fit_circle, nice
    c = fit_circle(P)
    if c is not None and c[2] < err:
        q = L2.Loop([dict(t="circle", c=np.array([nice(x, 0.02) for x in c[0]]), r=nice(c[1], 0.03), ccw=True)], P)
        return q
    d = np.roll(P, -1, 0) - P
    L = np.hypot(*d.T)
    g = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 90
    H = np.bincount(np.round(g).astype(int) % 90, L, minlength=90)
    H = H + np.roll(H, 1) + np.roll(H, -1)
    k = int(np.argmax(H))
    near = np.abs((g - k + 45) % 90 - 45) < 2
    t = np.radians(k + np.average((g[near] - k + 45) % 90 - 45, weights=L[near])) if near.any() else 0.0
    t = 0.0 if abs(np.degrees(t)) < 0.3 or abs(np.degrees(t) - 90) < 0.3 else t
    x = np.array([np.cos(t), np.sin(t)])
    y = L2.rot(x)
    Q = np.c_[P @ x, P @ y]
    lo, hi = Q.min(0), Q.max(0)
    w, h = hi - lo
    r0 = np.sqrt(max(w * h - abs(area2(P)), 0) / (4 - np.pi))
    m = (lo + hi) / 2
    w, h, m = nice(w, 0.03), nice(h, 0.03), np.array([nice(v, 0.02) for v in m])
    lo, hi = m - [w / 2, h / 2], m + [w / 2, h / 2]
    rad = min(nice(r0, 0.08), w / 2, h / 2)
    at = lambda a, b: a * x + b * y
    if rad < 0.1:
        V = [at(lo[0], lo[1]), at(hi[0], lo[1]), at(hi[0], hi[1]), at(lo[0], hi[1])]
        E = [dict(t="line", a=a, b=b) for a, b in zip(V, V[1:] + V[:1])]
    else:
        E = []
        cx = [(hi[0] - rad, lo[1] + rad), (hi[0] - rad, hi[1] - rad), (lo[0] + rad, hi[1] - rad), (lo[0] + rad, lo[1] + rad)]
        st = [((0, -1), (1, 0)), ((1, 0), (0, 1)), ((0, 1), (-1, 0)), ((-1, 0), (0, -1))]
        arcs = [dict(t="arc", a=at(c0 + rad * p[0], c1 + rad * p[1]), b=at(c0 + rad * q[0], c1 + rad * q[1]), c=at(c0, c1), r=rad, ccw=True)
                for (c0, c1), (p, q) in zip(cx, st)]
        for i, e in enumerate(arcs):
            E.append(e)
            f = arcs[(i + 1) % 4]
            if np.hypot(*(f["a"] - e["b"])) > 1e-6:
                E.append(dict(t="line", a=e["b"], b=f["a"]))
    q = L2.Loop(E, P)
    return q if max(gap(P, q.polygon(0.05)).max(), gap(q.polygon(0.3), P).max()) < err else None


def drawn_sections(cut, z0, z1, ends, make_loop):
    """Heights where the outline is as plain as at the ends: sections somebody drew."""
    h = z1 - z0
    step = next(q for q in (0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 25.0, 50.0) if h / q <= 60)
    plain = lambda q: sum({"line": 1, "circle": 1, "arc": 1.2, "ellipse": 1.5}.get(e["t"], 6) for e in q.ents)
    limit = max(plain(q) for q in ends) + 0.1
    good = []
    for z in z0 + np.arange(1, int(h / step) + 1) * step:
        if z1 - z < 0.02 * h:
            break
        c = cut(float(z) + 1e-6)
        q = (plain_shape(c[0][0]) or make_loop(*c[0])) if len(c) == 1 else None
        if q is not None and plain(q) <= limit:
            good.append((plain(q), float(z), c[0], q))
    return good


def blend(Z, M, zs):
    """Outlines at the heights zs of a loft through the sections M at the heights Z, as Fusion
    makes it: a cubic (a parabola for three) spaced by the mean distance between sections."""
    from scipy.interpolate import CubicSpline
    Z, M = np.asarray(Z, float), np.asarray(M, float)
    if len(Z) == 2:
        t = ((zs - Z[0]) / (Z[1] - Z[0]))[:, None, None]
        return M[0] * (1 - t) + M[1] * t
    d = np.sqrt((np.diff(M, axis=0) ** 2).sum(2) + np.diff(Z)[:, None] ** 2).mean(1)
    if not d.min() > 0:
        raise ValueError("two sections of a loft in one place")
    k = np.r_[0, np.cumsum(d)]
    fine = np.linspace(0, k[-1], 2001)
    along = lambda s, Y, x: CubicSpline(s, Y)(x) if len(s) < 4 else L2.cubic(s, Y.reshape(len(s), -1))(x).reshape(len(x), *Y.shape[1:])
    h = along(k, Z, fine)
    if (np.diff(h) <= 0).any():
        return along(Z, M, np.asarray(zs, float))
    return along(k, M, np.interp(zs, h, fine))


def loft_sections(p, C, zs, z0, z1, plane, make_loop, cut=None, tips=None, close=None):
    """As few cross-sections as describe the skin when blended smoothly (to within `close`)."""
    if tips and tips[0] and tips[1]:
        C = [tips[0]] + C[1:-1] + [tips[1]]
        zs = np.r_[z0, zs[1:-1], z1]
    ends = [plain_shape(c[0]) or make_loop(*c) for c in (C[0], C[-1])]
    if any(q is None for q in ends):
        return None
    size = np.sqrt(np.ptp(C[0][0], axis=0).prod())

    def error(Z, L):
        M = in_step(L)
        if M is None:
            return None
        B = blend(Z, M, zs)
        return np.array([max(gap(b, c[0]).max(), gap(c[0], b).max()) for b, c in zip(B, C)])
    enough = close or 0.012 * size + 0.05
    e = error([z0, z1], ends)
    if e is not None and e.max() > enough and cut is not None:
        good = drawn_sections(cut, z0, z1, ends, make_loop)
        Z, L = [z0, z1], list(ends)
        for _ in range(3):
            best = None
            for _, z, _, q in good:
                if any(abs(z - w) < 0.04 * (z1 - z0) for w in Z):
                    continue
                k = sorted(range(len(Z) + 1), key=(Z + [z]).__getitem__)
                x = error([(Z + [z])[i] for i in k], [(L + [q])[i] for i in k])
                if x is not None and (best is None or x.max() < best[0]):
                    best = (x.max(), [(Z + [z])[i] for i in k], [(L + [q])[i] for i in k])
            if best is None or best[0] > 0.8 * e.max():
                break
            e, Z, L = np.array([best[0]]), best[1], best[2]
            if best[0] < 2.5 * enough:
                f = dict(type="loft", op=p.op, plane=plane(z0), loops=[L[0]], plane2=plane(z1), loops2=[L[-1]], dir=1, distance=float(z1 - z0),
                         mids=[dict(plane=plane(q), loops=[l]) for q, l in zip(Z[1:-1], L[1:-1])])
                return [f]
    n = len(zs)
    made, pick = {}, [0, n - 1]
    for _ in range(6 if close else 4):
        for k in pick:
            if k not in made:
                made[k] = make_loop(*C[k])
        L = [made[k] for k in pick]
        if any(q is None for q in L):
            return None
        M = in_step(L)
        if M is None:
            return None
        B = blend(zs[pick], M, zs)
        err = np.array([max(gap(b, c[0]).max(), gap(c[0], b).max()) for b, c in zip(B, C)])
        if err.max() < enough:
            break
        k = int(np.argmax(err))
        if k in pick:
            return None
        pick = sorted(pick + [k])
    else:
        return None
    z = [z0 if k == 0 else z1 if k == n - 1 else float(zs[k]) for k in pick]
    f = dict(type="loft", op=p.op, plane=plane(z[0]), loops=[L[0]], plane2=plane(z[-1]), loops2=[L[-1]], dir=1, distance=float(z1 - z0))
    if len(pick) > 2:
        f["mids"] = [dict(plane=plane(q), loops=[l]) for q, l in zip(z[1:-1], L[1:-1])]
    return [f]


def bent(P, r):
    """The centre line of a bar (points in its plane, r: the bar's radius) as a person sketches it: straight lines with
    round bends that touch them. None if it is not like that."""
    P = np.asarray(P, float)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    if s[-1] < 2 * r or len(P) < 5:
        return None
    cut = min(0.9 * r, 0.12 * s[-1])              # what is made on the ends of a bar disturbs its middle there
    k = np.nonzero((s >= cut) & (s <= s[-1] - cut))[0]
    if len(k) < 4:
        return None
    X = P[k]
    o = X.mean(0)
    d = np.linalg.svd(X - o, full_matrices=False)[2][0]
    if np.abs((X - o) @ np.array([-d[1], d[0]])).max() < min(0.05 + 0.02 * r, 0.12):        # simply straight
        return [dict(t="line", a=o + ((P[0] - o) @ d) * d, b=o + ((P[-1] - o) @ d) * d)]
    step, few = max(0.35 * r, s[-1] / 90), [k[0]]
    for q in k[1:]:
        if s[q] - s[few[-1]] >= step:
            few.append(q)
    if s[k[-1]] - s[few[-1]] > 0.4 * step or len(few) < 2:
        few.append(k[-1])
    else:
        few[-1] = k[-1]
    E = L2.plainest(P[few], 0.02 + 0.012 * r, False, 8.0) if len(few) > 2 else [dict(t="line", a=P[few[0]], b=P[few[-1]])]
    if any(e["t"] == "spline" for e in E):
        return None
    at = [s[few[int(np.argmin(np.hypot(*(P[few] - x).T)))]] for x in [E[0]["a"]] + [e["b"] for e in E]]
    parts = [[e["t"], u, w] for e, u, w in zip(E, at, at[1:])]

    def line(u, w):
        """Point and direction of the straight line through the points of a stretch, clear of its ends"""
        m = min(0.8 * r, 0.25 * (w - u))
        X = P[(s >= u + m) & (s <= w - m)]
        X = X if len(X) > 1 else P[(s >= u - 1e-9) & (s <= w + 1e-9)]
        o = X.mean(0)
        d = np.linalg.svd(X - o, full_matrices=False)[2][0]
        return o, d * np.sign(d @ (X[-1] - X[0]))
    k = 0
    while k < len(parts) - 1:                     # two stretches in one direction are one line
        a, b = parts[k], parts[k + 1]
        if a[0] == b[0] == "line" and abs(np.cross(np.r_[line(*a[1:])[1], 0], np.r_[line(*b[1:])[1], 0])[2]) < 0.012:
            parts[k:k + 2] = [["line", a[1], b[2]]]
        else:
            k += 1
    k = 0
    while k < len(parts) - 1:                     # a bend that was read as two arcs, or with a scrap of line in it
        a, b = parts[k], parts[k + 1]
        if a[0] == b[0] == "arc":
            if E[min(k, len(E) - 1)].get("ccw") != E[min(k + 1, len(E) - 1)].get("ccw"):
                return None                       # an S: two bends, not one
            parts[k:k + 2] = [["arc", a[1], b[2]]]
        elif a[0] == "arc" and b[0] == "line" and b[2] - b[1] < 1.2 * r and k + 2 < len(parts):
            parts[k:k + 2] = [["arc", a[1], b[2]]]
        else:
            k += 1
    G = [line(u, w) if t == "line" else None for t, u, w in parts]
    neat = lambda R: next((round(R / g) * g for g in (5.0, 1.0, 0.5, 0.1) if abs(round(R / g) * g - R) < 0.02 * R), R)
    left = lambda d: np.array([-d[1], d[0]])
    out, free = [], P[0]
    for k, (t, u, w) in enumerate(parts):
        X = P[(s >= u) & (s <= w)]
        if t == "line":
            out.append(dict(t="line", d=G[k][1], o=G[k][0]))
            continue
        before, after = G[k - 1] if k else None, G[k + 1] if k + 1 < len(parts) else None
        from .segment import fit_circle
        f = fit_circle(X)
        if f is None:
            return None
        way = np.sign(sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(np.diff(X, axis=0), np.diff(X, axis=0)[1:]))) or 1
        c, R = f[0], f[1]
        if before and after:                      # touches both lines: only its size is open
            turn = np.arctan2(before[1][0] * after[1][1] - before[1][1] * after[1][0], before[1] @ after[1])
            if abs(turn) < 0.03 or np.sign(turn) != way or abs(turn) > 3.0:       # (a hairpin has no corner to round)
                return None
            corner = before[0] + np.linalg.solve(np.c_[before[1], -after[1]], after[0] - before[0])[0] * before[1]
            half = abs(turn) / 2
            into = after[1] - before[1]
            into = into / np.hypot(*into)
            mid = X[len(X) // 4:len(X) - len(X) // 4] if len(X) > 7 else X
            rs = np.linspace(0.7, 1.4, 141) * R
            R = neat(float(rs[int(np.argmin([np.abs(np.hypot(*(mid - corner - into * q / np.cos(half)).T) - q).mean() for q in rs]))]))
            c = corner + into * R / np.cos(half)
        elif before or after:                     # touches one line, and ends freely
            o, d = before or after
            h = (c - o) @ left(d)
            R = neat(abs(h))
            c = c + left(d) * (np.sign(h) * R - h)
        elif len(parts) == 1:
            R = R if R > 200 * r else neat(R)
            c = X[len(X) // 2] + (c - X[len(X) // 2]) / np.hypot(*(c - X[len(X) // 2])) * R
        out.append(dict(t="arc", c=c, r=R, ccw=bool(way > 0)))
    foot = lambda e, x: e["o"] + ((x - e["o"]) @ e["d"]) * e["d"] if e["t"] == "line" else e["c"] + (x - e["c"]) / np.hypot(*(x - e["c"])) * e["r"]
    joints = [foot(out[0], P[0])]
    for a, b in zip(out, out[1:]):
        if a["t"] == b["t"] == "line":
            joints.append(a["o"] + np.linalg.solve(np.c_[a["d"], -b["d"]], b["o"] - a["o"])[0] * a["d"])
        else:
            q, x = (a, b) if a["t"] == "line" else (b, a)
            joints.append(foot(q, x["c"]))
    joints.append(foot(out[-1], P[-1]))
    for e, a, b in zip(out, joints, joints[1:]):
        e.update(a=np.asarray(a, float), b=np.asarray(b, float))
        if e["t"] == "line" and (e["b"] - e["a"]) @ e["d"] <= 0:
            return None                           # the bends leave no room for it
    F = np.vstack([L2.Loop([e], None).polygon(0.05) if e["t"] == "arc" else e["a"][None] for e in out] + [joints[-1][None]])
    X, d = P[(s >= cut) & (s <= s[-1] - cut)], np.diff(F, axis=0)
    w = X[:, None] - F[None, :-1]
    t = np.clip((w * d[None]).sum(2) / np.maximum((d * d).sum(1), 1e-18), 0, 1)
    miss = np.linalg.norm(w - t[..., None] * d[None], axis=2).min(1)
    return out if np.percentile(miss, 95) < min(0.03 + 0.07 * r, 0.4) and miss.max() < min(0.1 + 0.09 * r, 0.55) else None


def flat_path(Q, flat, tol, r=None):
    """A line of points in a plane as straight stretches, arcs and splines"""
    from .mesh import frame
    a, b = frame(flat)
    E = r and bent(np.c_[Q @ a, Q @ b], r) or L2.free_ents(np.c_[Q @ a, Q @ b], max(tol, 0.004))
    for q in E:
        if q["t"] == "spline":
            q["pts"] = L2.thin(np.asarray(q["pts"]), max(4 * tol, 0.015))
    up = lambda w: [float(z) for z in w[0] * a + w[1] * b + flat * (Q @ flat).mean()]
    path = []
    for q in E:
        if q["t"] == "line":
            path.append(dict(t="line", a=up(q["a"]), b=up(q["b"])))
        elif q["t"] == "arc":
            s, w = L2.arc_angles(q)
            g = s + w / 2
            path.append(dict(t="arc", a=up(q["a"]), b=up(q["b"]), mid=up(q["c"] + q["r"] * np.array([np.cos(g), np.sin(g)])),
                             c=up(q["c"]), r=float(q["r"])))
        else:
            path.append(dict(t="spline", pts=[up(w) for w in q["pts"]]))
    out = path[:1]
    for e in path[1:]:                            # stretches on one line are one line
        p = out[-1]
        if e["t"] == p["t"] == "line":
            x, y, z = np.array(p["a"]), np.array(p["b"]), np.array(e["b"])
            d = (z - x) / max(np.linalg.norm(z - x), 1e-9)
            if np.linalg.norm((y - x) - ((y - x) @ d) * d) < max(2 * tol, 0.03):
                out[-1] = dict(t="line", a=p["a"], b=e["b"])
                continue
        out.append(e)
    return out


def few_points(Q, err=0.03):
    """Fit points for a smooth space curve: as few as follow it closely."""
    from scipy.interpolate import CubicSpline
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    keep = np.r_[True, np.diff(s) > 1e-6]
    Q, s = Q[keep], s[keep]
    for m in range(4, min(len(Q), 40)):
        k = np.unique(np.round(np.interp(np.linspace(0, s[-1], m), s, np.arange(len(s)))).astype(int))
        t = np.r_[0, np.cumsum(np.sqrt(np.linalg.norm(np.diff(Q[k], axis=0), axis=1)))]
        C = CubicSpline(t, Q[k])(np.linspace(0, t[-1], 2500))
        ends = [np.degrees(np.arccos(np.clip(np.dot(*(w / np.linalg.norm(w) for w in pair)), -1, 1))) for pair in
                ((C[1] - C[0], Q[1] - Q[0]), (C[-1] - C[-2], Q[-1] - Q[-2]))]
        if np.linalg.norm(Q[:, None] - C[None], axis=2).min(1).max() < err + 0.5 * s[-1] / 2500 and max(ends) < 1.0:
            break
    return Q[k]


def curved_bar(p, tol, make_loop):
    """The same section led along a curve that lies in a plane."""
    from .mesh import frame, section
    m = p.mesh
    e = caps(m, p.regs)
    if len(e) < 2:
        return None
    A = [sum(m.area[m.label == l].sum() for l in x[2]) for x in e]
    if abs(A[0] - A[1]) > 0.02 * A[0] or m.volume < 1.5 * A[0] ** 1.5:
        return None
    c = [m.V[np.unique(m.F[np.isin(m.label, x[2])])].mean(0) for x in e[:2]]
    d = -e[0][0]                                  # walk from one end into the solid
    size = np.sqrt(A[0])
    x, d, pts, dirs = c[0], d / np.linalg.norm(d), [], []
    step = 0.25 * size
    first = None
    for k in range(min(4000, 20 + int(1.5 * m.volume / (A[0] * step)))):      # its volume says how long it can be
        u, v = frame(d)
        found = None
        for _ in range(3):                        # turn the cut until it is square to the bar
            o = x + d * (step if pts else 1e-3 * size)
            S = section(m, np.zeros(3), d, u, v, float(o @ d))
            S = [q for q in S if area2(q[0]) > 0]
            if not S:
                break
            q = min(S, key=lambda q: np.hypot(*(centre(q[0]) - [o @ u, o @ v])))
            w = centre(q[0])
            g = w[0] * u + w[1] * v + (o @ d) * d
            found = (q, g, abs(area2(q[0])))
            if not pts:
                break
            t = g - pts[-1]
            t = t / np.linalg.norm(t)
            nd = 2 * (t @ dirs[-1]) * t - dirs[-1]        # chord of an arc: mirror the old direction
            if nd @ d > 1 - 1e-9:
                break
            d = nd / np.linalg.norm(nd)
            u, v = frame(d)
        if found is None:
            break
        if abs(found[2] - A[0]) > 0.04 * A[0]:
            if np.linalg.norm(found[1] - c[1]) < 2 * step:
                break                             # the far end
            return None
        if first is None:
            first = found[0]
        x = found[1]
        pts.append(x)
        dirs.append(d)
        if (e[1][1] - x @ e[1][0]) < 1.05 * step and np.linalg.norm(x - c[1]) < 3 * step:
            break
    if len(pts) < 8 or np.linalg.norm(pts[-1] - c[1]) > 3 * step:
        return None
    Q = np.vstack([c[0], pts[1:], c[1]])
    o = Q.mean(0)
    _, sv, Vt = np.linalg.svd(Q - o, full_matrices=False)
    if sv[1] < 0.01 * sv[0]:
        return None                               # straight
    if sv[2] > 1e-3 * sv[0] + 0.02:
        flat = None
    else:
        flat = Vt[2] if Vt[2][np.argmax(np.abs(Vt[2]))] > 0 else -Vt[2]
        j = int(np.argmax(np.abs(flat)))
        if abs(flat[j]) > 0.99999:
            flat = np.eye(3)[j]
    n0 = -e[0][0]
    if flat is not None:
        path = flat_path(Q, flat, tol)
        u, v = np.cross(flat, n0), flat
        u = u / np.linalg.norm(u)
    else:
        path = [dict(t="spline", pts=[[float(z) for z in w] for w in few_points(Q)])]
        u, v = frame(n0)
    # the section as seen in the end face itself
    S = section(m, np.zeros(3), n0, u, v, float(c[0] @ n0) + 2e-3 * size)
    S = min(S, key=lambda q: np.hypot(*(centre(q[0]) - [c[0] @ u, c[0] @ v])))
    loop = make_loop(*S)
    if loop is None:
        return None
    f = lambda w: [float(z) for z in w]
    if len(loop.ents) == 1 and loop.ents[0]["t"] == "circle":
        return [dict(type="sweep", op=p.op, diameter=round(2 * loop.ents[0]["r"], 4), path=path)]
    off = float(c[0] @ n0)
    return [dict(type="sweep", op=p.op, path=path, plane=dict(n=f(n0), u=f(u), v=f(v), o=f(n0 * off), offset=round(off, 7)), loops=[loop])]
