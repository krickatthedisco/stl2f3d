"""Cuts that run into each other. A hole that breaks into a hollowed-out corner has no flat mouth there,
and what is left of the corner has a bite out of it. Two facts help: an opening whose outline is closed
somewhere can be cut in one go wherever it runs, and a cut may take any shape at all where only air is."""
from collections import namedtuple
import numpy as np
from .mesh import Mesh, section, area2, frame

PAR = 1 - 2e-6
HAIR = 0.03                                       # walls are made of facets: cut a little wider to leave no film on them


# an opening: its bar a little oversize, the stretch where its outline is closed (oversize too), and the exact
# outline P in the directions u, v with the heights along a
Window = namedtuple("Window", "wide closed a u v P lo hi")


def solid_of(m):
    import manifold3d as md
    return md.Manifold(md.Mesh64(vert_properties=m.V, tri_verts=m.F.astype(np.uint64)))


def mesh_of(b, tol):
    from .recognize import clean
    for rough in (0.0, 4 * tol, 0.01):            # a ragged one gets its shortest edges merged
        g = (b.simplify(rough) if rough else b).to_mesh64()
        m = clean(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int), tol) if len(g.tri_verts) else None
        if m is not None:
            return m
    return None


def thicker(b, by):
    """The same body with every face moved outwards by so much (inwards where it is less than nothing): meant for hundredths,
    the corners are not looked after"""
    import manifold3d as md
    g = b.to_mesh64()
    V, F = np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int)
    same = np.arange(len(V))
    if len(g.merge_from_vert):
        same[np.asarray(g.merge_from_vert).astype(int)] = np.asarray(g.merge_to_vert).astype(int)
        F = same[F]
    N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    size = np.linalg.norm(N, axis=1)
    N = N / np.maximum(size, 1e-15)[:, None]
    A, r = np.zeros((len(V), 3, 3)), np.zeros((len(V), 3))
    for k in range(3):                            # where the moved faces round a corner meet again
        e, o = V[F[:, (k + 1) % 3]] - V[F[:, k]], V[F[:, (k + 2) % 3]] - V[F[:, k]]
        w = np.arctan2(size, (e * o).sum(1)) * (size > 1e-12)
        np.add.at(A, F[:, k], w[:, None, None] * N[:, :, None] * N[:, None, :])
        np.add.at(r, F[:, k], w[:, None] * N)
    full = np.trace(A, axis1=1, axis2=2)
    ok = full > 1e-9
    x = np.zeros_like(V)
    x[ok] = np.linalg.solve(A[ok] + 2e-3 * full[ok][:, None, None] * np.eye(3), r[ok][:, :, None])[:, :, 0]
    x *= np.minimum(1.0, 2.5 / np.maximum(np.linalg.norm(x, axis=1), 1e-12))[:, None]
    return md.Manifold(md.Mesh64(vert_properties=V + by * x, tri_verts=F.astype(np.uint64)))


def prism(polys, a, lo, hi, more=0.0):
    """Straight bar along a between two heights, thicker by `more` all round."""
    import manifold3d as md
    u, v = frame(a)
    cs = polys if isinstance(polys, md.CrossSection) else md.CrossSection([p if area2(p) > 0 else p[::-1] for p in polys])
    if more:
        cs = cs.offset(more, md.JoinType.Miter, 2.0)
    return md.Manifold.extrude(cs, float(hi - lo)).transform(np.c_[u, v, a, np.asarray(a) * lo].astype(float))


def along(s, a):
    """Is this surface a straight wall along a?"""
    if s.kind == "plane":
        return abs(s.n @ a) < 1e-4
    return s.kind in ("cyl", "free") and getattr(s, "a", None) is not None and abs(s.a @ a) > PAR


def place(P, X):
    """Where the points X lie along the closed outline P, and how far from it."""
    d = np.roll(P, -1, 0) - P
    n = np.hypot(*d.T)
    w = X[:, None] - P[None]
    t = np.clip((w * d).sum(2) / np.maximum(n * n, 1e-18), 0, 1)
    g = np.hypot(*np.moveaxis(w - t[..., None] * d, 2, 0))
    k, r = g.argmin(1), np.arange(len(X))
    return np.r_[0, np.cumsum(n)][k] + t[r, k] * n[k], g[r, k]


def beside(P, X, reach):
    """Which of the points X may lie within reach of the closed outline P: all that do, and a few more. Much quicker than place()"""
    from scipy.spatial import cKDTree
    d = np.roll(P, -1, 0) - P
    n = np.hypot(*d.T)
    step = max(0.2, float(n.sum()) / 4000)
    k = np.maximum(1, np.ceil(n / step)).astype(int)
    i = np.repeat(np.arange(len(P)), k)
    t = (np.arange(len(i)) - np.repeat(np.cumsum(k) - k, k) + 0.5) / k[i]
    return np.isfinite(cKDTree(P[i] + t[:, None] * d[i]).query(X, distance_upper_bound=0.5 * step + reach + 1e-6)[0])


def on_corners(P, X):
    """An outline through the corners X of the walls it was cut from: a cut between two uneven rims
    only meets the facets, the corners lie on the true curve."""
    s, off = place(P, X)
    if off.max() > 0.1 + 0.02 * np.ptp(P, 0).max():
        return P
    Q = X[np.argsort(s)]
    Q = Q[np.hypot(*(Q - np.roll(Q, 1, 0)).T) > 2e-3]
    return Q if len(Q) > 2 and abs(abs(area2(Q)) - abs(area2(P))) < 0.02 * abs(area2(P)) else P


def windows(m, regs, tol):
    """Openings with a closed outline whose far end is ragged."""
    area = np.bincount(m.label, m.area, minlength=len(regs))
    axes = []
    for l in np.argsort(-area):
        s = regs[l].surf
        d = s.n if s.kind == "plane" and area[l] > 0.02 * area.sum() else getattr(s, "a", None) if s.kind in ("cyl", "free") else None
        if d is not None and not any(abs(d @ q) > PAR for q in axes):
            axes.append(d if d[int(np.argmax(np.abs(d)))] > 0 else -d)
    full, out, seen = solid_of(m), [], set()
    for a in axes[:10]:
        H = m.V @ a
        wall = [l for l in range(len(regs)) if area[l] > 0 and along(regs[l].surf, a)]
        if not wall:
            continue
        T = H[m.F]
        lean = np.zeros(len(regs))                # scraps of a wall between uneven rims lean a little
        np.maximum.at(lean, m.label, np.abs(m.N @ a))
        scrap = {l for l in range(len(regs)) if 0 < area[l] and lean[l] < 0.12} - set(wall)
        ext = {l: (T[m.label == l].min(), T[m.label == l].max()) for l in wall}
        lv = np.unique(np.round([z for e in ext.values() for z in e], 3))
        lv = lv[np.r_[True, np.diff(lv) > 0.02]]
        slabs = sorted(zip(lv, lv[1:]), key=lambda s: s[0] - s[1])[:40]
        u, v = frame(a)
        whole = {}
        for z0, z1 in slabs:
            for P, L in section(m, np.zeros(3), a, u, v, (z0 + z1) / 2):
                if area2(P) >= 0 or not set(L) <= set(wall) | scrap:
                    continue
                d = np.hypot(*(np.roll(P, -1, 0) - P).T)
                if d[np.isin(L, list(scrap))].sum() < 0.15 * d.sum():
                    whole.setdefault(frozenset(L) - scrap, []).append((z0, z1, P))
        for key, parts in whole.items():
            z0, z1 = min(p[0] for p in parts), max(p[1] for p in parts)
            lo, hi = min(ext[l][0] for l in key if l in ext), max(ext[l][1] for l in key if l in ext)
            if (lo > z0 - 0.05 and hi < z1 + 0.05) or abs(sum(p[1] - p[0] for p in parts) - (z1 - z0)) > 0.02:
                continue                          # flat mouths: found without help
            P = on_corners(max(parts, key=lambda p: p[1] - p[0])[2], m.V[np.unique(m.F[np.isin(m.label, list(key))])] @ np.c_[u, v])
            c = tuple(np.round(np.r_[P.mean(0)[0] * u + P.mean(0)[1] * v + a * (lo + hi) / 2, np.abs(a)], 1))
            if c in seen:
                continue
            seen.add(c)
            bar = prism([P], a, lo, hi)
            if (bar ^ full).volume() > 2e-3 * bar.surface_area() or bar.volume() > 0.2 * m.volume:
                continue                          # part of the same wall lies elsewhere, or this is the main hollow
            for far in (1.0, 0.5, 0.2):
                if (prism([P], a, lo - far, lo) ^ full).volume() < 1e-3 * far * abs(area2(P)):
                    lo -= far
                    break
            for far in (1.0, 0.5, 0.2):
                if (prism([P], a, hi, hi + far) ^ full).volume() < 1e-3 * far * abs(area2(P)):
                    hi += far
                    break
            out.append(Window(prism([P], a, lo - HAIR, hi + HAIR, HAIR), prism([P], a, z0 - HAIR, z1 + HAIR, HAIR), a, u, v, P, lo, hi))
    return out


def in_window(rec, X):
    """Which of these points lie in, or on the wall of, an opening that is cut anyway?"""
    from .recognize import inside
    from .skins import gap
    hit = np.zeros(len(X), bool)
    for w in rec.windows:
        P, Y, h = w.P, np.c_[X @ w.u, X @ w.v], X @ w.a
        near = np.nonzero((h > w.lo - HAIR) & (h < w.hi + HAIR))[0]
        if len(near):
            hit[near] |= np.array([inside(y, P) for y in Y[near]]) | (gap(Y[near], P) < 0.05)
    return hit


def apart(d, m, regs):
    """Solids that hang together only by films a few thousandths thick along the flat faces of m."""
    import manifold3d as md
    b = d.bounding_box()
    span = float(np.linalg.norm(np.subtract(b[3:], b[:3]))) + 1
    c = (np.array(b[:3]) + b[3:]) / 2
    core = d
    area = np.bincount(m.label, m.area, minlength=len(regs))
    flat = [regs[l].surf for l in np.argsort(-area) if area[l] > 1e-3 * area.sum() and regs[l].surf.kind == "plane"][:40]
    for s in flat:
        a = np.asarray(s.n, float)
        u, v = frame(a)
        o = c + a * (s.d - c @ a)
        core = core - md.Manifold.cube([2 * span, 2 * span, 0.02], True).transform(np.c_[u, v, a, o].astype(float))
    out = []
    for q in core.decompose() if not core.is_empty() else ():
        b = q.bounding_box()
        box = md.Manifold.cube([float(b[i + 3] - b[i]) + 0.04 for i in range(3)]).translate([float(b[i]) - 0.02 for i in range(3)])
        w = max((d ^ box).decompose(), key=lambda x: x.volume(), default=None)
        if w is not None:
            out.append(w)
    return out


def plain(cs, err=3e-3, short=0.01):
    """The outlines without near-double points and points on straight runs."""
    import manifold3d as md
    out = []
    for P in cs.simplify(err).to_polygons():
        P = np.asarray(P, float)
        while len(P) > 3:
            d = np.hypot(*(np.roll(P, -1, 0) - P).T)
            k = int(np.argmin(d))
            if d[k] > short:
                break
            # keep the end that is more of a corner
            a, b, c, e = P[k - 1], P[k], P[(k + 1) % len(P)], P[(k + 2) % len(P)]
            turn = lambda x, y, z: abs(area2(np.array([x, y, z]))) / max(np.hypot(*(z - x)), 1e-9)
            P = np.delete(P, k if turn(a, b, e) < turn(a, c, e) else (k + 1) % len(P), 0)
        if len(P) > 2 and abs(area2(P)) > 1e-3:
            out.append(P)
    return md.CrossSection(out) if out else None


def sharpened(cs, m, a, u, v, lo, hi):
    """The outlines led through the part's own corners wherever they run along its walls."""
    import manifold3d as md
    from scipy.spatial import cKDTree
    H = m.V @ a
    X = np.unique(np.round(m.V[(H > lo - 0.01) & (H < hi + 0.01)] @ np.c_[u, v], 5), axis=0)
    out = []
    for P in cs.to_polygons():
        P = np.asarray(P, float)
        if len(X):
            Z = X[beside(P, X, 0.015)]
            s, off = place(P, Z) if len(Z) else (np.zeros(0), np.zeros(0))
            Y, s = Z[off < 0.015], s[off < 0.015]
            a0, a1 = P - np.roll(P, 1, 0), np.roll(P, -1, 0) - P
            bend = np.abs(np.arctan2(a0[:, 0] * a1[:, 1] - a0[:, 1] * a1[:, 0], (a0 * a1).sum(1)))
            free = cKDTree(Y).query(P)[0] > 0.05 if len(Y) else np.ones(len(P), bool)
            keep = free & (bend > np.radians(25))        # corners in the open air
            x0 = np.r_[0, np.cumsum(np.hypot(*a1.T))][:-1]
            Q = np.vstack([Y, P[keep]])[np.argsort(np.r_[s, x0[keep]])]
            Q = Q[np.hypot(*(Q - np.roll(Q, 1, 0)).T) > 5e-3] if len(Q) else Q
            if len(Q) > 2 and place(Q, P)[1].max() < 0.03 and place(P, Q)[1].max() < 0.03:
                P = Q
        out.append(P)
    return md.CrossSection(out)


def spaces(rec, p):
    """The leftover cut itself, then all the empty space around it that its box holds: the layers before
    it may have taken some of that already, which leaves an odd scrap."""
    import manifold3d as md
    yield p.mesh
    try:
        own, lo, hi = solid_of(p.mesh), p.mesh.V.min(0), p.mesh.V.max(0)
        d = md.Manifold.cube((hi - lo).tolist()).translate(lo.tolist()) - solid_of(rec.full)
        for w in rec.windows:
            d = d - w.closed
        q = max(d.decompose(), key=lambda x: (x ^ own).volume(), default=None)
        if q is not None and (q ^ own).volume() > 0.9 * own.volume() and q.volume() > 1.01 * own.volume():
            m = mesh_of(q, rec.tol)
            if m is not None:
                yield Mesh(m.V, m.F, np.zeros(len(m.F), int))
    except (ValueError, RuntimeError):
        return


def shadow(rec, p, m, depth):
    """A leftover cut m of the piece p seen from the side: its full outline, all the way through, if
    that takes away nothing that belongs to the part."""
    try:
        b = solid_of(m)
        for w in rec.windows:
            b = b - w.wide
        full = solid_of(rec.full)
        parts = sorted(b.decompose(), key=lambda q: -q.volume())
    except (ValueError, RuntimeError):
        return None
    out, done = [], []
    for q in parts:
        for bar in done:                          # a scrap may lie inside a cut that is there already
            q = q - bar
        if q.volume() < 2e-3 * m.volume or 2 * q.volume() < 0.03 * q.surface_area():
            continue
        found = []
        for a in rec.axes(p):
            u, v = frame(a)
            t = q.transform(np.c_[np.array([u, v, a]), np.zeros(3)].astype(float))
            box = t.bounding_box()
            cs = plain(t.project())
            if cs is None:
                continue
            cs = sharpened(cs, rec.full, a, u, v, box[2], box[5])
            bar = prism(cs, a, box[2], box[5])
            if (bar ^ full).volume() < 2e-3 * bar.surface_area():
                found.append((cs.num_vert(), bar))
        best, keep = None, (rec.unexplained, rec.blend_surfs)
        for _, bar in sorted(found, key=lambda x: x[0])[:3]:
            r = mesh_of(bar, rec.tol)
            if r is None:
                continue
            rec.unexplained, rec.blend_surfs = list(keep[0]), list(keep[1])
            fs = rec.solid(r, "cut", depth + 1)
            if fs and len(rec.unexplained) == len(keep[0]) and (best is None or len(fs) < len(best[0])):
                best = fs, bar
        rec.unexplained, rec.blend_surfs = keep
        if best is None:
            return None
        out += best[0]
        done.append(best[1])
    return out or None


def meeting(a, b, c, d):
    """Where the lines a-b and c-d cross, or None."""
    p, q = b - a, d - c
    det = p[0] * q[1] - p[1] * q[0]
    if abs(det) < 1e-3 * np.hypot(*p) * np.hypot(*q):
        return None
    return a + p * ((c - a)[0] * q[1] - (c - a)[1] * q[0]) / det


class Cut:
    """One cross-section: a curved side from S[0] to S[-1], then straight sides through the corners Q."""

    def __init__(self, S, Q):
        self.S, self.Q = S, Q

    def loop(self, n):
        """As a sketch outline; n fit points on the curve, closer together where it bends more."""
        from . import loops as L2
        P = refit(self.S, n)
        C = np.array([P[-1], *self.Q, P[0]])
        for k in (0, 1):                          # corners that line up do so exactly
            order = np.argsort(C[:, k])
            for run in np.split(order, np.nonzero(np.diff(C[order, k]) > 3e-3)[0] + 1):
                C[run, k] = round(float(C[run, k].mean()), 4)
        P[0], P[-1] = C[-1], C[0]
        q = L2.Loop([dict(t="spline", a=P[0], b=P[-1], pts=P)] + [dict(t="line", a=a, b=b) for a, b in zip(C, C[1:])], None)
        q.raw = q.polygon(0.05)
        return q


def refit(S, n):
    from .loops import spline_curve
    from scipy.interpolate import CubicSpline
    x = np.r_[0, np.cumsum(np.hypot(*np.diff(S, axis=0).T))]
    c = CubicSpline(x, S)
    t = np.linspace(0, x[-1], 400)
    bend = np.hypot(*c(t, 2).T)
    w = np.sqrt(np.convolve(np.pad(bend, 20, mode="edge"), np.ones(41) / 41, "valid")) + 0.35 * np.sqrt(bend.mean() + 1e-9)
    g = np.r_[0, np.cumsum((w[1:] + w[:-1]) / 2)]
    return c(np.interp(np.linspace(0, g[-1], n), g, t))


def smooth_run(P, n=41):
    """n points at even steps along a slightly faceted curve."""
    from scipy.interpolate import make_splrep
    x = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    k = np.r_[True, np.diff(x) > 1e-6]
    P, x = P[k], x[k]
    if len(P) < 5:
        return None
    w = np.full(len(P), 250.0)                    # section points are a few thousandths off the true curve
    w[[0, -1]] = 5000.0
    t = np.linspace(0, x[-1], n)
    return np.c_[tuple(make_splrep(x, P[:, k], w=w, s=len(P))(t) for k in (0, 1))]


def one_curve(P, tol):
    """An outline with one curved side and some straight ones, as a Cut."""
    from . import loops as L2
    q = L2.build(P, [0] * len(P), lambda l: None, tol)
    E = [dict(e) for e in q.ents]
    if len(E) < 3:
        return None
    ends = [(np.asarray(e["a"] if "a" in e else e["pts"][0]), np.asarray(e["b"] if "b" in e else e["pts"][-1])) for e in E]
    side = [e["t"] != "line" for e in E]
    if not any(side):
        return None
    k = next((i for i in range(len(E)) if side[i] and not side[i - 1]), None)
    if k is None:
        return None
    side, ends = side[k:] + side[:k], ends[k:] + ends[:k]
    m = side.index(False) if False in side else 0
    if m == 0 or any(side[m:]):
        return None                               # more than one curved side
    a, b = ends[0][0], ends[m - 1][1]
    i, j = (int(np.argmin(np.hypot(*(P - x).T))) for x in (a, b))
    run = np.vstack([P[i:j + 1]] if i < j else [P[i:], P[:j + 1]])
    S = smooth_run(run)
    straight = [w for w in ends[m:]]
    # tiny bevels left by the cutting: let their neighbours meet
    k = 1
    while k < len(straight) - 1:
        if np.hypot(*(straight[k][1] - straight[k][0])) < 0.08:
            x = meeting(*straight[k - 1], *straight[k + 1])
            if x is None:
                x = straight[k][0]
            straight[k - 1], straight[k + 1] = (straight[k - 1][0], x), (x, straight[k + 1][1])
            del straight[k]
        else:
            k += 1
    return None if S is None else Cut(S, [w[1] for w in straight[:-1]])


def sections(rec, p, m):
    """A leftover cut with one free-form side: a loft through a few outlines. Its straight sides run on
    into the air where they can, and where an opening has bitten into it the curve is carried on."""
    import manifold3d as md
    from .skins import blend, in_step, gap
    from .verify import simulate
    best = None
    try:
        full = solid_of(rec.full)
    except (ValueError, RuntimeError):
        return None
    for a in rec.axes(p):
        H = m.V @ a
        z0, z1 = float(H.min()), float(H.max())
        T, up = H[m.F], m.N @ a
        flat = [m.area[(np.abs(T - z).max(1) < 0.01) & (np.abs(up) > 0.9999)].sum() for z in (z0, z1)]
        if min(flat) < 0.1 * m.volume / (z1 - z0) or z1 - z0 < 0.5:
            continue
        u, v = frame(a)
        h = z1 - z0
        zs = np.linspace(z0 + max(0.05, 0.01 * h), z1 - max(0.05, 0.01 * h), 25)
        got = []
        for z in zs:
            c = section(m, np.zeros(3), a, u, v, z)
            c = one_curve(c[0][0], rec.tol) if len(c) == 1 else None
            if c is not None:
                X = c.S[:, :1] * u + c.S[:, 1:] * v + z * a
                got.append((z, c, in_window(rec, X)))
        n = [len(c.Q) for _, c, w in got if not w.any()]
        if len(n) < 8:
            continue
        n = max(set(n), key=n.count)
        good = [(z, c) for z, c, w in got if not w.any() and len(c.Q) == n]
        if len(good) < 8 or good[0][0] > z0 + 0.12 * h or good[-1][0] < z1 - 0.12 * h:
            continue
        # curves over the height, for outlines at the very ends
        Z = np.array([z for z, _ in good])
        M = np.array([np.vstack([c.S, c.Q]) for _, c in good])
        k = len(good[0][1].S)

        def at(z):
            i = np.argsort(np.abs(Z - z))[:1 if np.abs(Z - z).min() < 1e-9 else 5]
            if len(i) == 1:
                W = M[i[0]]
            else:
                W = np.array([np.polyval(np.polyfit(Z[i] - z, M[i][:, r], 2), 0) for r in range(M.shape[1])])
            return Cut(W[:k], [q for q in W[k:]])
        # sides with nothing but air behind them move out, and so do the ends
        t = full.transform(np.c_[np.array([u, v, a]), np.zeros(3)].astype(float))
        far = 0.5
        look = [t.slice(float(z)) for z in np.linspace(z0 + 0.02, z1 - 0.02, 9)]
        clear = lambda polys, layers: all((md.CrossSection([q if area2(q) > 0 else q[::-1]]) ^ w).area() < 2e-3 for q, w in zip(polys, layers))
        cuts = [at(z) for z in np.linspace(z0 + 0.02, z1 - 0.02, 9)]
        moved = []
        for i in range(n + 1):
            strips = []
            for c in cuts:
                C = [c.S[-1], *c.Q, c.S[0]]
                d = C[i + 1] - C[i]
                L = np.hypot(*d)
                if L < 0.1:
                    break
                d = d / L
                o = far * np.array([d[1], -d[0]])
                strips.append(np.array([C[i] + 0.02 * d, C[i] + 0.02 * d + o, C[i + 1] - 0.02 * d + o, C[i + 1] - 0.02 * d]))
            moved.append(len(strips) == len(cuts) and clear(strips, look))
        outer = lambda c: np.vstack([c.S, *[q[None] for q in c.Q]])
        lo = z0 - 0.2 if clear([outer(at(z0)) * 0.999 + outer(at(z0)).mean(0) * 0.001], [t.slice(z0 - 0.1)]) else z0
        hi = z1 + 0.2 if clear([outer(at(z1)) * 0.999 + outer(at(z1)).mean(0) * 0.001], [t.slice(z1 + 0.1)]) else z1

        def grown(c):
            """The outline with its free sides moved out; short steps join them to the curve's ends."""
            C = [c.S[-1], *c.Q, c.S[0]]
            lines = []
            for i, (x, y) in enumerate(zip(C, C[1:])):
                d = (y - x) / np.hypot(*(y - x))
                o = far * np.array([d[1], -d[0]]) if moved[i] else 0
                lines.append((x + o, y + o))
            Q = [lines[0][0]] if moved[0] else []
            for (x, y), (z, w) in zip(lines, lines[1:]):
                Q.append(meeting(x, y, z, w))
            if any(q is None for q in Q):
                return None
            return Cut(c.S, Q + ([lines[-1][1]] if moved[-1] else []))
        def built(hs):
            """The outlines at these heights and how far the loft through them misses the surface."""
            C = [grown(at(z)) for z in hs]
            if any(c is None for c in C):
                return None
            L = [c.loop(11) for c in C]
            W = in_step(L, 60)
            if W is None:
                return None
            B = blend(hs, W, Z)                   # the curve comes first in every outline
            return L, np.array([gap(c.S[1:-1], np.vstack([b[:60], b[59::-1]])).max() for b, (_, c) in zip(B, good)])
        # as few outlines as follow the surface: spread evenly, or each where the last ones missed it most
        near = lambda z: float(Z[np.argmin(np.abs(Z - z))])
        greedy, pick = [lo, near((z0 + z1) / 2), hi], None
        while len(greedy) < 10:
            even = [lo] + [near(z) for z in np.linspace(z0, z1, len(greedy))[1:-1]] + [hi]
            tries = [(hs, built(hs)) for hs in ([greedy] if even == greedy else [greedy, even])]
            tries = [(hs, b) for hs, b in tries if b]
            if not tries:
                break
            hs, (L, miss) = min(tries, key=lambda t: t[1][1].max())
            if pick is None or miss.max() < 0.8 * pick[0]:
                pick = (miss.max(), hs, L)
            if miss.max() < 0.02 or built(greedy) is None:
                break
            miss = built(greedy)[1]
            room = np.array([min(abs(z - q) for q in greedy) for z in Z]) > 0.04 * h
            if not room.any():
                break
            greedy = sorted(greedy + [float(Z[np.argmax(np.where(room, miss, 0))])])
        if pick is None or pick[0] > 0.035 or best and best[0] <= len(pick[1]):
            continue
        size, hs, L = len(pick[1]), pick[1], pick[2]
        t3 = lambda w: [float(x) for x in w]
        plane = lambda z: dict(n=t3(a), u=t3(u), v=t3(v), o=t3(a * z), offset=round(float(z), 7))
        f = dict(type="loft", op=p.op, plane=plane(hs[0]), loops=[L[0]], plane2=plane(hs[-1]), loops2=[L[-1]], dir=1, distance=float(hs[-1] - hs[0]),
                 mids=[dict(plane=plane(z), loops=[q]) for z, q in zip(hs[1:-1], L[1:-1])])
        try:
            b = simulate([dict(f, body=0, op="new")], 1)[0]
            if (b ^ full).volume() < 2e-3 * b.surface_area() and (solid_of(m) - b).volume() < 0.05 * m.volume:
                best = (size, f)
        except (ValueError, RuntimeError, IndexError):
            continue
    return [best[1]] if best else None


def needed(feats, late):
    """Drop openings that the other features have made already."""
    from .verify import simulate
    out = []
    for w in late:
        try:
            B = simulate([dict(f, body=0, **({"op": "new"} if i == 0 else {})) for i, f in enumerate(feats)], 1)
            C = simulate([dict(f, body=0, **({"op": "new"} if i == 0 else {})) for i, f in enumerate(feats + w)], 1)
            if B and C and B[0].volume() - C[0].volume() < 1e-3 * B[0].surface_area():
                continue
        except (ValueError, RuntimeError, KeyError):
            pass
        out += w
    return out
