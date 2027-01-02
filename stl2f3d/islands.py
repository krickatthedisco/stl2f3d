"""The skin of a part without what stands on it or is cut into it.

Nobody lofts a body panel round the bosses on its inside: the sheet comes first, and the bosses and holes are put on it afterwards. In a
mesh such a detail is an island: a rim that closes inside one smooth face, with nothing else of the part behind it. So the mesh is
cut along these rims, the islands are left out, and the skin is carried on over the gaps the way it runs beside them."""
import numpy as np
from . import faces
from .mesh import Mesh, frame


def skins(m):
    """The face every triangle belongs to (see faces.label), strips of no width with the neighbour they touch most"""
    lab = faces.label(m).copy()
    tw, v = m.twin, m.F.ravel()
    long = np.linalg.norm(m.V[v] - m.V[np.roll(m.F, -1, 1).ravel()], axis=1)
    for _ in range(40):
        bare = np.flatnonzero(lab < 0)
        if not len(bare):
            break
        h = np.repeat(3 * bare, 3) + np.tile(np.arange(3), len(bare))
        to = lab[tw[h] // 3]
        ok = to >= 0
        if not ok.any():
            lab[bare] = lab.max() + 1 + np.arange(len(bare))
            break
        h, to = h[ok], to[ok]
        order = np.lexsort((long[h], h // 3))     # the longest edge of each decides
        f = h[order] // 3
        last = np.r_[f[1:] != f[:-1], True]
        lab[f[last]] = to[order][last]
    return lab


def facing(N, w):
    """(the direction from which as much as possible of a rim is seen from above, the share of it that is not)"""
    n = (N * w[:, None]).sum(0)
    size = np.linalg.norm(n)
    if size < 0.3 * w.sum():                      # the end of a tube, not a gap in a sheet
        return None, 1.0
    n = best = n / size
    low = -1.0
    for _ in range(40):                           # a sheet that bends sharply there: from half way between its two sides
        d = N @ n
        order = np.argsort(d)
        k = order[min(np.searchsorted(np.cumsum(w[order]), 0.03 * w.sum()), len(d) - 1)]
        if d[k] > low:
            best, low = n, d[k]
        n = n + 0.15 * N[k]
        n = n / np.linalg.norm(n)
    return best, float(w[N @ best < 0.25].sum() / w.sum())


def rims(m, lab):
    """Closed edges round something inside one face: [(the face, its half-edges, the direction it looks)]"""
    import manifold3d as md
    from .mesh import area2
    from .recognize import region_loops
    old, m.label = m.label, lab
    try:
        loops = region_loops(m)
    finally:
        m.label = old
    v, out = m.F.ravel(), []
    for r, ls in loops.items():
        for lp in ls:
            if len(lp) < 3 or len({*v[lp].tolist()}) < len(lp):
                continue
            P, t = m.V[v[lp]], np.asarray(lp) // 3
            L = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
            if L[(m.N[t] * m.N[m.twin[lp] // 3]).sum(1) < 0.94].sum() < 0.7 * L.sum():
                continue                          # a flat that runs out smoothly into what is round it
            n, hidden = facing(m.N[t], L)
            if hidden > 0.05:
                continue
            u, w = frame(n)
            Q = np.c_[P @ u, P @ w][::-1]         # the face lies on the left of its edges: seen from above, a gap in it runs the other way
            a = area2(Q)
            if a <= 0 or abs(md.CrossSection([Q]).area() - a) > 0.01 * a:
                continue
            out.append((r, lp, n))
    return out


def finer(P, T, edge, size, there=(), most=6000):
    """Triangles over a gap, cut until no side inside it is longer than this; those on its rim stay as they are. there: pairs of points
    with an edge between them elsewhere in the part: a second one is not allowed"""
    P, T = [*P], [tuple(t) for t in T]
    for _ in range(12):
        new = {}

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k in edge or np.hypot(*(P[a] - P[b])) <= size and k not in there:
                return None
            if k not in new:
                new[k] = len(P)
                P.append((P[a] + P[b]) / 2)
            return new[k]
        out = []
        for t in T:
            # only the longest side at a time: both triangles on it agree on that sooner or later
            K = [(min(t[i], t[(i + 1) % 3]), max(t[i], t[(i + 1) % 3])) for i in range(3)]
            L = [0 if k in edge else 9e9 if k in there else np.hypot(*(P[k[0]] - P[k[1]])) for k in K]
            out.append((t, int(np.argmax(L))))
        for t, i in out:
            mid(t[i], t[(i + 1) % 3])
        if not new or len(T) > most:
            return np.array(P), T
        T = []
        for t, _ in out:
            cut = [new.get((min(t[i], t[(i + 1) % 3]), max(t[i], t[(i + 1) % 3]))) for i in range(3)]
            k = sum(c is not None for c in cut)
            if k == 0:
                T.append(t)
            elif k == 1:
                i = next(i for i in range(3) if cut[i] is not None)
                a, b, c = t[i], t[(i + 1) % 3], t[(i + 2) % 3]
                T += [(a, cut[i], c), (cut[i], b, c)]
            elif k == 2:
                i = next(i for i in range(3) if cut[i] is None)
                a, b, c = t[i], t[(i + 1) % 3], t[(i + 2) % 3]
                x, y = cut[(i + 1) % 3], cut[(i + 2) % 3]
                T += [(a, b, x), (a, x, y), (y, x, c)]
            else:
                a, b, c = t
                x, y, z = cut
                T += [(a, x, z), (x, b, y), (z, y, c), (x, y, z)]
    return np.array(P), T


def patch(m, lab, r, lp, n, near=0.05):
    """The face carried on over the gap inside this rim -> (new points, triangles; the rim's own points come first, numbered as they are
    in lp), or None where it does not go on smoothly"""
    import manifold3d as md
    from scipy.interpolate import RBFInterpolator
    from scipy.spatial import cKDTree
    from .verify import pieces
    v = m.F.ravel()
    P = m.V[v[lp]][::-1]
    u, w = frame(n)
    c = P.mean(0)
    Q = np.c_[(P - c) @ u, (P - c) @ w]
    wide = np.sqrt(abs(float(md.CrossSection([Q]).area())))
    T = np.asarray(md.triangulate([Q])).reshape(-1, 3)
    k = len(Q)
    X = m.V[m.F[lab == r]]                        # the face round about: places on it, its corners may be far away
    C = X.mean(1)
    close = np.linalg.norm(C - c, axis=1) < np.linalg.norm(X - C[:, None], axis=2).max(1) + np.linalg.norm(P - c, axis=1).max() + max(0.7 * wide, 1.0)
    X = pieces(X[close], max(wide / 6, 0.4), 60000)[0].mean(1)
    d = cKDTree(P).query(X)[0]
    X = X[(d < max(0.7 * wide, 1.0)) & (d > 1e-6)]
    far = np.abs((X - c) @ n)
    X = X[far < 1.5 * wide + 0.1]
    if len(T) != k - 2:
        return None
    rim = {(min(i, (i + 1) % k), max(i, (i + 1) % k)) for i in range(k)}
    at = {int(x): i for i, x in enumerate(v[lp][::-1])}                 # edges of the part between two points of the rim
    E = np.c_[v, np.roll(m.F, -1, 1).ravel()]
    E = E[np.isin(E, list(at)).all(1)]
    there = {(min(at[a], at[b]), max(at[a], at[b])) for a, b in E.tolist()} - rim
    Y = np.vstack([P, X]) - c
    way = np.linalg.svd(Y - Y.mean(0), full_matrices=False)[2][2]       # all in one plane?
    if abs(way @ n) > 0.9 and np.abs((Y - Y.mean(0)) @ way).max() < 0.02:
        Z, T = finer(Q, T, rim, 9e9, there)
        Z, lift = Z[k:], lambda Z: (Y.mean(0) @ way - Z @ np.array([u @ way, w @ way])) / (n @ way)
        return c + Z[:, :1] * u + Z[:, 1:] * w + lift(Z)[:, None] * n, np.array(T)
    rng = np.random.default_rng(1)
    few = lambda A, most: A if len(A) <= most else A[np.sort(rng.permutation(len(A))[:most])]
    X = few(X, 500)
    test, X = X[::5], np.delete(X, np.s_[::5], 0)
    Y = np.vstack([few(P, 150), X])
    at, up = np.c_[(Y - c) @ u, (Y - c) @ w], (Y - c) @ n
    _, one = np.unique(np.round(at / 1e-4), axis=0, return_index=True)
    try:
        # (with a cubic underneath: a sheet bends on over the gap, and does not run straight across)
        f = RBFInterpolator(at[one], up[one], kernel="thin_plate_spline", degree=3 if len(one) > 40 else 1, smoothing=1e-6)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if len(test):
        miss = np.abs(f(np.c_[(test - c) @ u, (test - c) @ w]) - (test - c) @ n)
        if np.percentile(miss, 90) > near + 0.005 * wide or np.abs(f(np.c_[(P - c) @ u, (P - c) @ w]) - (P - c) @ n).max() > near + 0.005 * wide:
            return None                           # it does not go on here as it does over there
    Z, T = finer(Q, T, rim, max(wide / 9, 0.3), there)
    Z = Z[k:]
    top = f(Z) if len(Z) else np.zeros(0)
    if len(Z) and (top.max() > up.max() + 0.1 * wide or top.min() < up.min() - 0.1 * wide):
        return None                               # a dome nobody has seen
    return c + Z[:, :1] * u + Z[:, 1:] * w + top[:, None] * n, np.array(T)


def bare(m, most=0.3, log=lambda *a: None):
    """-> (the part without its islands, [the triangles of each island]), or None if there are none. most: a larger share of the surface
    is no detail"""
    from . import air
    if (m.twin < 0).any():
        return None
    lab = skins(m)
    R = rims(m, lab)
    total, whole = m.area.sum(), m.diag
    filled = {}
    for i, (r, lp, n) in enumerate(R):
        filled[i] = patch(m, lab, r, lp, n)
    use = [i for i in range(len(R)) if filled[i] is not None]
    for _ in range(50):
        if not use:
            return None
        cut = np.zeros(3 * len(m.F), bool)
        for i in use:
            cut[R[i][1]] = True
        cut |= cut[m.twin]
        part = m.components(cut)
        area = np.bincount(part, m.area)
        main = int(area.argmax())
        big = set()
        for k in np.flatnonzero((area > 0)):
            if k != main:
                X = m.V[m.F[part == k]].reshape(-1, 3)
                if area[k] > most * total or np.linalg.norm(np.ptp(X, axis=0)) > 0.6 * whole:
                    big.add(int(k))
        # a rim with the part itself on both sides is none, and what is large stays
        keep = []
        for i in use:
            h = np.asarray(R[i][1])
            one, two = set(part[h // 3].tolist()), set(part[m.twin[h] // 3].tolist())
            if len(one) == 1 and not one & two and not (one | two) & big and main not in two:
                keep.append(i)
        if len(keep) == len(use):
            break
        use = keep
    v = m.F.ravel()
    V, F = [m.V], [m.F[part == main]]
    n = len(m.V)
    for i in use:
        r, lp, _ = R[i]
        if part[lp[0] // 3] != main:              # a rim on an island goes with it
            continue
        new, T = filled[i]
        ids = np.r_[v[lp][::-1], n + np.arange(len(new))]
        V.append(new)
        F.append(ids[T])
        n += len(new)
    got = Mesh(np.vstack(V), np.vstack(F))
    if (got.twin < 0).any():
        log("  details left out, but not closed: %d edges" % (got.twin < 0).sum())
        return None
    b = air.solid_of(got)
    if b.is_empty() or b.volume() <= 0:
        log("  details left out, but no solid")
        return None
    gone = [np.flatnonzero(part == k) for k in np.unique(part) if k != main]
    log("  %d details left out, %.1f%% of the surface" % (len(gone), 100 * (1 - area[main] / total)))
    return got, gone


def pulled(g, own, looks):
    """The direction a detail is pulled along: its walls run that way, its steps and bottoms lie square to it. own: its faces that are not
    the skin it stands on: that is where it opens. looks: directions worth a look -> (direction, what speaks against it)"""
    w, N, wide, out = g.area[own], g.N[own], g.area[~own], g.N[~own]
    if not len(w) or w.sum() <= 0:
        return None
    around = np.linalg.eigh(np.einsum("i,ij,ik->jk", w, N, N))[1][:, 0]        # square to most of it
    best = None
    for a in [*np.eye(3), *looks, around, *N[np.argsort(-w)[:8]]]:
        c = np.abs(N @ a)
        off, side = float(w[(c > 0.02) & (c < 0.995)].sum() / w.sum()), float(w[c <= 0.02].sum() / w.sum())
        off += 0.3 * (1 - float((wide * np.abs(out @ a)).sum() / wide.sum())) if wide.sum() > 0 else 0
        if side > 0.05 and (best is None or off < best[1] - 1e-3):
            best = np.asarray(a, float), off
    return best


def levels(q, g, own, a, harm):
    """A detail as a few straight bars, every one as long as its outline fits: [(outline, from, to)]. harm: what a bar would spoil"""
    import manifold3d as md
    from . import air
    from .mesh import frame
    from .retell import shadow
    h, c = g.V @ a, np.abs(g.N @ a)
    T = h[g.F]
    z = [T.min(), T.max(), *T[own & (c > 0.995)].mean(1)]
    slope = own & (c > 0.02) & (c < 0.995)        # a bevel at the mouth of a hole begins and ends somewhere as well
    if slope.any():
        ends = np.unique(np.round(T[slope].ravel(), 2))
        z += ends.tolist() if len(ends) <= 6 else [ends[0], ends[-1]]
    z = np.sort(z)
    z = z[np.r_[True, np.diff(z) > 0.05]]
    if not 2 <= len(z) <= 16:
        z = z[[0, -1]]
    flat = q.transform(np.c_[np.array([*frame(a), a]), np.zeros(3)].astype(float))
    rows = []
    for lo, hi in zip(z, z[1:]):
        p = q.trim_by_plane(a.tolist(), float(lo + 0.01)).trim_by_plane((-a).tolist(), float(0.01 - hi))
        if not p.is_empty():
            rows.append((shadow(p, a)[0], float(lo), float(hi)))
    bars = []
    for i, (whole, lo, hi) in enumerate(rows):
        for s in [whole] + [flat.slice(lo + k * (hi - lo)) for k in (0.1, 0.5, 0.9)]:
            if s.area() < 0.05 or s is not whole and abs(s.area() - whole.area()) < 0.01 * whole.area():
                continue
            fits = lambda k: (s - rows[k][0]).area() < 0.01 * s.area()
            j = k = i
            while j > 0 and fits(j - 1) and abs(rows[j - 1][2] - rows[j][1]) < 1e-6:
                j -= 1
            while k + 1 < len(rows) and fits(k + 1) and abs(rows[k + 1][1] - rows[k][2]) < 1e-6:
                k += 1
            s_ = s.simplify(0.003)
            bar = air.prism(s_, a, rows[j][1], rows[k][2])
            bars.append((s_, rows[j][1], rows[k][2], bar, harm(bar)))
    out, left = [], q
    for _ in range(6):                            # the one that makes the most of what is still missing first
        gain = [(left ^ r[3]).volume() for r in bars]
        k = max(range(len(bars)), key=lambda k: gain[k] - 2 * bars[k][4], default=None)
        if k is None or gain[k] < 0.06 * q.volume() or bars[k][4] > 0.2 * gain[k]:
            break
        out.append(bars[k][:3])
        left = left - bars[k][3]
        bars.pop(k)
    return out


def bars(m, sheet, until=9e99, log=lambda *a: None):
    """What was left out, as straight steps: [dict(op, a: direction, lo, hi, P: outline and openings, most: what it may spoil, box)].
    What is not that simple is left to those that look for steps one by one"""
    import time
    from . import air
    from .verify import closest
    b, s = air.solid_of(m), air.solid_of(sheet)
    found, details = [], 0
    looks = [n / np.linalg.norm(n) for n in np.unique(np.round(m.N[np.argsort(-m.area)[:40]], 4), axis=0)]
    for op, D in (("join", b - s), ("cut", s - b)):
        for q in sorted(D.decompose(), key=lambda q: -q.volume())[:150]:
            if time.time() > until:
                break
            if q.volume() < max(0.02, 1e-7 * abs(m.volume)):
                continue
            details += 1
            g = q.to_mesh64()
            g = Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))
            own = closest(g.V[g.F].mean(1), sheet)[0] > 2e-3
            got = pulled(g, own, looks)
            if got is None:
                continue
            harm = (lambda bar: (bar ^ b).volume()) if op == "cut" else (lambda bar: (bar - b).volume())
            a = got[0] * np.sign(got[0][np.abs(got[0]).argmax()])
            for out, lo, hi in levels(q, g, own, a, harm):
                most = max(0.03 * out.area() * (hi - lo), 1.1 * harm(air.prism(out, a, lo, hi)))
                # a cut goes on through the air in front of it, a post down into what it stands on, as far as there is any
                more = [(x * k, y * k) for k in (0.5, 0.1) for x, y in ((1, 1), (1, 0), (0, 1))] + [(0.0, 0.0)]
                if op == "join" and not own.all():
                    z = (g.V @ a)[g.F[~own]]      # the skin below it is bent: not out of it again on the other side
                    deep = [min(k * np.ptp(z), 0.9 * (hi - lo)) for k in (0.15, 0.3, 0.45, 0.6, 0.75, 0.9)]
                    more += [(-d, 0.0) if z.mean() < (lo + hi) / 2 else (0.0, -d) for d in deep]
                for x, y in more:
                    if harm(air.prism(out, a, lo - x, hi + y)) <= most:
                        found.append(dict(op=op, a=a, lo=float(lo - x), hi=float(hi + y), P=[np.asarray(p, float) for p in out.to_polygons()], most=float(most),
                                          box=(g.V.min(0), g.V.max(0))))
                        break
    log("  %d details told as %d steps" % (details, len(found)))
    return found


def solid(f, lo=None, hi=None):
    import manifold3d as md
    from . import air
    return air.prism(md.CrossSection(f["P"]), f["a"], f["lo"] if lo is None else lo, f["hi"] if hi is None else hi)


def sides(found, n, off):
    """(those on the upper side of a plane, those that it cuts through)"""
    n = np.asarray(n, float)
    reach = lambda f: ((np.where(n > 0, f["box"][0], f["box"][1]) @ n) - off, (np.where(n > 0, f["box"][1], f["box"][0]) @ n) - off)
    return [f for f in found if reach(f)[0] > -1e-3], [f for f in found if reach(f)[0] <= -1e-3 and reach(f)[1] >= 1e-3]


def drawn(found, m, tol):
    """These steps as features, equal ones and those that end at the same heights in one sketch"""
    from . import air, curves
    from .loops import Loop
    from .mesh import area2
    b = air.solid_of(m)
    spoils = lambda f, lo, hi: (lambda bar: (bar ^ b).volume() if f["op"] == "cut" else (bar - b).volume())(solid(f, lo, hi)) > 1.01 * f["most"]
    t = lambda x: [float(y) for y in x]
    sketches, kinds = [], []
    for f in found:
        sketches.append([])
        for p in f["P"]:
            s = 1 if area2(p) > 0 else -1
            if abs(area2(p)) < 0.02:
                continue
            c = curves.drawn(p[::s], tol, 0.045)
            if c is None:
                c = Loop([dict(t="line", a=p[::s][k], b=p[::s][(k + 1) % len(p)]) for k in range(len(p))], p[::s])
            sketches[-1].append(c if s > 0 else Loop([curves.turned(e) for e in c.ents[::-1]], p))
        one = sketches[-1][0].ents if len(sketches[-1]) == 1 else ()       # round holes of one size are Holes, and not in a sketch with slots
        kinds.append(round(float(one[0]["r"]), 2) if len(one) == 1 and one[0]["t"] == "circle" else None)
    feats, used = [], set()
    for i, f in enumerate(found):
        if i in used:
            continue
        mates = [j for j in range(i, len(found)) if j not in used and found[j]["op"] == f["op"] and found[j]["a"] @ f["a"] > 0.99999 and kinds[j] == kinds[i]]
        lo, hi = min(found[j]["lo"] for j in mates), max(found[j]["hi"] for j in mates)
        mates = [j for j in mates if not spoils(found[j], lo, hi)] if len(mates) > 1 and not spoils(f, lo, hi) else [i]
        if len(mates) < 2:
            lo, hi = f["lo"], f["hi"]
        used |= set(mates)
        u, v = frame(f["a"])
        loops = [q for j in mates for q in sketches[j]]
        if loops:
            feats.append(dict(type="extrude", op=f["op"], loops=loops, dir=1, distance=hi - lo, on_face=False, body=0, piece=0,
                              plane=dict(n=t(f["a"]), u=t(u), v=t(v), o=t(f["a"] * lo), offset=lo), name="Extrude Cut" if f["op"] == "cut" else "Extrude Join"))
    return feats


def added(feats, found, m, tol):
    """The history with those of these details that it lacks: nothing that stands on a part or is drilled into it may be missing,
    however little of the surface it is"""
    from .verify import simulate
    blends = ("fillet", "chamfer", "thread")
    k = max((i for i, f in enumerate(feats) if f["type"] not in blends), default=-1) + 1
    body, tail = list(feats[:k]), list(feats[k:])
    if not found or not body:
        return feats
    try:
        H = simulate([f for f in body if f["type"] not in blends], 1, rough=True)[0]
        lacks = []
        for f in found:
            bar = solid(f)
            there = (bar ^ H).volume() / max(bar.volume(), 1e-12)
            if (there > 0.4 if f["op"] == "cut" else there < 0.6):
                lacks.append(f)
        # an opening may only look filled because something that should have been cut away stands there
        return body + drawn(sorted(lacks, key=lambda f: f["op"] == "cut"), m, tol) + tail if lacks else feats
    except (ValueError, RuntimeError, IndexError, KeyError):
        return feats
