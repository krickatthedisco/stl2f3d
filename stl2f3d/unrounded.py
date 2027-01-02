"""Every sharp edge of the rebuilt part that the mesh shows rounded or bevelled must be named by some
fillet or chamfer. This finds the ones that were overlooked, with their size."""
import numpy as np
from .mesh import Mesh


def chains(N, sharp=25.0, bend=35.0):
    """The sharp edges of a mesh as runs of points -> [(points, normals on one side, on the other, group)].
    Runs that continue smoothly into each other share a group: Fusion rounds those together."""
    tw = N.twin
    h = np.nonzero((np.arange(len(tw)) < tw) & (tw >= 0))[0]
    h = h[(N.N[h // 3] * N.N[tw[h] // 3]).sum(1) < np.cos(np.radians(sharp))]
    a, b = N.F[h // 3, h % 3], N.F[h // 3, (h % 3 + 1) % 3]
    at = {}
    for i, (p, q) in enumerate(zip(a, b)):
        at.setdefault(int(p), []).append(i)
        at.setdefault(int(q), []).append(i)
    d = N.V[b] - N.V[a]
    d /= np.maximum(np.linalg.norm(d, axis=1), 1e-300)[:, None]
    out = lambda i, v: d[i] if a[i] == v else -d[i]         # direction leaving the vertex
    turn, smooth = np.cos(np.radians(bend)), np.cos(np.radians(12))
    link, group = {}, list(range(len(h)))

    def root(i):
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i
    for v, es in at.items():
        for x in range(len(es)):
            for y in range(x):
                c = -out(es[x], v) @ out(es[y], v)
                if len(es) == 2 and c > turn:
                    link.setdefault(es[x], {})[v] = es[y]
                    link.setdefault(es[y], {})[v] = es[x]
                if c > smooth or len(es) == 2 and c > turn:
                    group[root(es[x])] = root(es[y])
    done, runs = np.zeros(len(h), bool), []
    for s in sorted(range(len(h)), key=lambda i: len(link.get(i, {}))):       # open ends first
        if done[s]:
            continue
        v = int(a[s]) if int(b[s]) in link.get(s, {}) or not link.get(s) else int(b[s])
        i, pts, n1, n2 = s, [N.V[v]], [], []
        while i is not None and not done[i]:
            done[i] = True
            f, g = N.N[h[i] // 3], N.N[tw[h[i]] // 3]
            if a[i] != v:
                f, g = g, f
            v = int(b[i]) if a[i] == v else int(a[i])
            pts.append(N.V[v])
            n1.append(f)
            n2.append(g)
            i = link.get(i, {}).get(v)
        runs.append((np.array(pts), np.array(n1), np.array(n2), root(s)))
    return runs


def stations(run, n):
    """n places along a run, clear of its ends -> points, directions, both normals."""
    P, n1, n2, _ = run
    d = np.diff(P, axis=0)
    L = np.linalg.norm(d, axis=1)
    s = np.r_[0, np.cumsum(L)]
    t = np.linspace(0.06, 0.94, n) * s[-1]
    i = np.clip(np.searchsorted(s, t, side="right") - 1, 0, len(L) - 1)
    return P[i] + d[i] * ((t - s[i]) / np.maximum(L[i], 1e-12))[:, None], d[i] / np.maximum(L[i], 1e-12)[:, None], n1[i], n2[i]


def length(run):
    return float(np.linalg.norm(np.diff(run[0], axis=0), axis=1).sum())


def spots(run):
    far = length(run)
    return stations(run, int(np.clip(far / 0.8, 5, 25 if far < 25 else 70)))


def measure(run, m, tol, d=None):
    """What the mesh has along this edge -> (misfit, spread, kind, size, points, which of them are cut back,
    look), or None if it is still sharp there. look(kind, size) gives the misfit of any other blend. d: how far its spots are
    from the mesh and from which face, if that is known"""
    from .verify import closest
    P, L = run[0], length(run)
    X, e, n1, n2 = spots(run)
    d, face = closest(X, m) if d is None else d
    on = d > max(0.02, 3 * tol)
    if on.mean() < 0.7:                           # (the far side of a thin wall may be nearer than the blend)
        return None
    if ((m.N[face] * (n1 + n2)).sum(1) > 0)[on].mean() < 0.7:
        return None
    half = np.arccos(np.clip((n1 * n2).sum(1), -1, 1)) / 2                 # of the angle the normals turn
    convex = np.sign((np.cross(n1, n2) * e).sum(1))
    sides = []
    for na, nb in ((n1, n2), (n2, n1)):                                     # along both faces, away from the edge
        w = np.cross(e, na)
        sides.append(w * np.sign(-(w * nb).sum(1) * convex)[:, None])

    def look(kind, z0):
        t = z0 * np.tan(half) if kind == "fillet" else np.full(len(X), z0)
        miss = [np.abs(d - (z0 * (1 / np.cos(half) - 1) if kind == "fillet" else z0 * np.sin(half)))[on]]
        for w in sides:
            for x in (0.35, 0.7):
                g = closest(X + w * (x * t)[:, None], m)[0]
                want = np.hypot(t - x * t, z0) - z0 if kind == "fillet" else (z0 - x * z0) * np.sin(half)
                miss.append(np.abs(g - want)[on])
        return float(np.percentile(np.concatenate(miss), 75)) / z0
    out = []
    for kind, z in (("fillet", d / np.maximum(1 / np.cos(half) - 1, 1e-6)), ("chamfer", d / np.maximum(np.sin(half), 1e-6))):
        z0 = float(np.median(z[on]))
        uneven = float(np.std(z[on]) / z0)
        if uneven >= 0.12 and kind == "fillet":   # it may run out where a wall gets too low for it: the steady part counts
            top = float(np.median(z[on][z[on] >= z0]))
            steady = on & (np.abs(z - top) < 0.07 * top)
            if steady.sum() >= max(5, 0.4 * on.sum()):
                every, on = on, steady
                z0 = float(np.median(z[on]))
                got = look(kind, z0)
                if got < 0.05:
                    return got, float(np.std(z[on]) / z0), kind, z0, X, on, look
                on = every
            # (half a millimetre of an edge between two facets of a loft says nothing about a radius of ten)
            grows = growing(X, z, on) if len(P) == 2 and L > max(2.0, 1.5 * np.median(z[on])) else None
            if grows:                             # is it round all along, or does something else come closer and closer?
                r = np.maximum(z, 1e-6)
                t = r * np.tan(half)
                miss = [np.abs(closest(X + w * (x * t)[:, None], m)[0] - (np.hypot(t - x * t, r) - r))[on] for w in sides for x in (0.35, 0.7)]
                if np.percentile(np.concatenate(miss), 85) > 0.04 * np.max(r):
                    grows = None
            if grows and L > 1.5 * max(grows[3]):
                return grows + (X, on, look)
        out.append((look(kind, z0) if uneven < 0.15 and (len(P) > 12 or z0 * np.tan(np.median(half)) < 0.6 * L) else 9.0, uneven, kind, z0))
    bad, spread, kind, z = min(out)
    if bad > 0.06:
        got = uneven_legs(X, n1, n2, sides, half, d, on, m, tol)
        if got:
            return got + (X, on, look)
    return bad, spread, kind, z, X, on, look      # a blend wider than its edge is long is only a corner


def growing(X, z, on):
    """A radius that changes evenly along the edge -> (misfit, spread, "growing", (radius at the start, at the end))"""
    s = np.linalg.norm(X - X[0], axis=1)
    s = 0.06 + 0.88 * s / max(s[-1], 1e-9)            # the places run from 6% to 94% of the edge
    if on.mean() < 0.9 or np.ptp(z[on]) < 0.3:
        return None
    k, c = np.polyfit(s[on], z[on], 1)
    off = float(np.abs(np.polyval([k, c], s[on]) - z[on]).max())
    a, b = max(c, 0.0), k + c
    return (off / max(a, b), 0.0, "growing", (float(a), float(max(b, 0.0)))) if off < 0.03 + 0.02 * max(a, b) else None


def uneven_legs(X, n1, n2, sides, half, d, on, m, tol):
    """A bevel that takes more off one face than off the other -> (misfit, spread, "chamfer", (leg on the
    first face, leg on the second)), or None."""
    from .verify import closest
    d0 = float(np.median(d[on]))
    if float(np.std(d[on]) / d0) > 0.12:
        return None
    legs, off = [], 0.0
    x = d0 * np.array([0.0, 0.35, 0.7, 1.1, 1.6, 2.3, 3.2, 4.5])
    for w in sides:
        g = np.array([d0] + [float(np.median(closest(X + q * w, m)[0][on])) for q in x[1:]])
        n = next((i for i in range(1, len(g)) if g[i] > g[i - 1] or g[i] < 0.12 * d0), len(g))
        if n < 3:                                 # too few places on the slope to call it straight
            return None
        k, c = np.polyfit(x[:n], g[:n], 1)
        if k > -0.08:
            return None
        off = max(off, float(np.abs(np.polyval([k, c], x[:n]) - g[:n]).max()) / d0)
        legs.append(-c / k)
    a, b = legs
    open_ = np.pi - 2 * float(np.median(half))    # angle between the faces, and what it says about the legs
    want = a * b * np.sin(open_) / np.sqrt(a * a + b * b - 2 * a * b * np.cos(open_))
    if off > 0.03 or abs(want - d0) > 0.05 * d0 or float(np.std(d[on]) / d0) > 0.06:
        return None
    return off, float(np.std(d[on]) / d0), "chamfer", (a, b)


def named(runs, feats):
    """Which run does every marker lie on? -> [(feature, edge, run or None)]"""
    out = []
    lo = np.array([P.min(0) - 0.2 for P, *_ in runs]).reshape(-1, 3)
    hi = np.array([P.max(0) + 0.2 for P, *_ in runs]).reshape(-1, 3)
    for f in feats:
        for e in f["edges"] if f["type"] in ("fillet", "chamfer") else ():
            q, best = np.array(e["p"], float), (0.1, None)
            for k in np.flatnonzero(((q > lo) & (q < hi)).all(1)).tolist():
                P = runs[k][0]
                A, d = P[:-1], np.diff(P, axis=0)
                t = np.clip(((q - A) * d).sum(1) / np.maximum((d * d).sum(1), 1e-18), 0, 1)
                g = float(np.linalg.norm(A + t[:, None] * d - q, axis=1).min())
                if g < best[0]:
                    best = (g, k)
            out.append((f, e, best[1]))
    return out


SHORT = 0.2                                       # mm; edges shorter than this are not looked at by themselves
PATIENCE = 45.0                                   # seconds for measuring the edges of one body


def measured(runs, m, tol, known, seconds=PATIENCE):
    """What the mesh has along each of these edges (see measure), the long ones first while there is time. Most edges are
    simply sharp, or nothing of the mesh is anywhere near: three points tell. known: what was measured before, by edge"""
    import time
    from .verify import closest
    name = lambda x: (len(x[0]), *np.round(np.r_[x[0][0], x[0][len(x[0]) // 2], x[0][-1], x[1][0], x[2][0]], 2))
    names = [name(x) for x in runs]
    new = sorted((i for i, k in enumerate(names) if k not in known), key=lambda i: -length(runs[i]))
    if new:
        most = 0.6 * float(np.ptp(m.V, axis=0).min()) + 0.1                  # no fillet or chamfer is larger
        D = closest(np.vstack([stations(runs[i], 3)[0] for i in new]), m)[0].reshape(-1, 3)
        stop = time.time() + seconds
        off = (D > max(0.02, 3 * tol)).sum(1) >= 2
        off &= np.median(D, axis=1) <= most
        known.update((names[i], None) for i, k in zip(new, off) if not k)
        new = [i for i, k in zip(new, off) if k]
        for at in range(0, len(new), 500):        # most of these are sharp as well: many at a time are quick to see
            some = new[at:at + 500]
            X = [spots(runs[i])[0] for i in some]
            d, face, *_ = closest(np.vstack(X), m)
            last = np.cumsum([len(x) for x in X])
            for i, a, b in zip(some, np.r_[0, last], last):
                if time.time() < stop:
                    known[names[i]] = measure(runs[i], m, tol, (d[a:b], face[a:b]))
    return [known.get(k) for k in names]


def fits(got, run, least=0.12):
    """Is what was measured along this edge a rounding or a bevel? A few percent off are allowed; on a long edge a little more, as
    long as it is less than a tenth of a millimetre: the roundings of other programs are not always parts of a circle"""
    if not got or got[1] >= 0.12 or np.min(got[3]) <= least:
        return False
    z = float(np.max(got[3]))
    return got[0] < 0.06 or got[2] == "fillet" and got[0] < 0.1 and got[0] * z < 0.08 and length(run) > 15 * z


def one_radius(rows):
    """Stretches of one edge were rounded in one go: those that run on into each other, and long ones round the same flat face where
    something stands in between. Where they measure nearly the same, they get the same radius. Fusion refuses one of them otherwise."""
    ends = lambda run: (run[0][0], run[0][-1])

    def lids(run):
        """The flat faces this edge goes round: (normal, height)"""
        out = []
        for n in (np.asarray(run[1], float), np.asarray(run[2], float)):
            n = n.reshape(-1, 3)
            if np.ptp(n, axis=0).max() < 1e-3:
                out.append(np.r_[n[0], n[0] @ run[0][0]])
        return out
    flat = lambda a, b: length(a) > 8 and length(b) > 8 and any(np.abs(p - q).max() < 0.01 for p in lids(a) for q in lids(b))
    ok = [i for i, (run, got) in enumerate(rows) if fits(got, run) and got[2] == "fillet" and np.ndim(got[3]) == 0]
    group = {i: i for i in ok}

    def root(i):
        while group[i] != i:
            i = group[i]
        return i
    for a in ok:
        for b in ok:
            if a < b and root(a) != root(b) and max(rows[a][1][3], rows[b][1][3]) < 1.2 * min(rows[a][1][3], rows[b][1][3]) and \
                    (min(np.linalg.norm(p - q) for p in ends(rows[a][0]) for q in ends(rows[b][0])) < 0.05 or
                     flat(rows[a][0], rows[b][0]) and abs(rows[a][1][3] - rows[b][1][3]) < 0.1):
                group[root(b)] = root(a)
    out = list(rows)
    for i in ok:
        mates = [j for j in ok if root(j) == root(i)]
        if len(mates) > 1:
            L = np.array([length(rows[j][0]) for j in mates])
            z = float((L * [rows[j][1][3] for j in mates]).sum() / L.sum())
            out[i] = rows[i][0], (*rows[i][1][:3], z, *rows[i][1][4:])
    return out


def missing(m, runs, feats, tol):
    """Edges no blend is named for -> [(kind, size, point, other points on the same edge)]"""
    have = {runs[k][3] for _, _, k in named(runs, feats) if k is not None}
    extra = [dict(type="fillet", edges=[dict(p=q) for f in feats if f["type"] in ("fillet", "chamfer") for e in f["edges"]
                                        for q in e.get("along") or []])]
    have |= {runs[k][3] for _, _, k in named(runs, extra) if k is not None}
    out, todo = [], [r for r in runs if r[3] not in have and length(r) > SHORT]
    if getattr(m, "_edges", None) is None:
        m._edges = {}
    ends = {}                                     # where a chamfer or fillet was found to end: what lies between two is part of it
    for run, got in one_radius(list(zip(todo, measured(todo, m, tol, m._edges)))):
        if fits(got, run):
            _, _, kind, z, X, on, _ = got
            k = [i for i in np.argsort(np.abs(np.arange(len(X)) - (len(X) - 1) / 2)) if on[i]]
            # in Fusion a long edge is made of many, one for each curve of the sketch: every one of them has to be pointed at
            few = 4 if length(run) < 12 else 60
            out.append((kind, z, X[k[0]], [X[i] for i in k[1:][:: max(1, len(k) // few)][:few]]) + ((run, k[0]) if np.ndim(z) else ()))
            if np.ndim(z) == 0:
                for p in run[0][[0, -1]]:
                    ends.setdefault(tuple(np.round(p, 3)), []).append((kind, z))
    for run in runs:                              # too short to measure: the narrow tip of a tooth between its two flanks
        if run[3] in have or not 0.02 < length(run) <= SHORT or not ends:
            continue
        a, b = (ends.get(tuple(np.round(p, 3)), []) for p in run[0][[0, -1]])
        q = next((x for x in a for y in b if x[0] == y[0] and abs(x[1] - y[1]) < 0.03 + 0.05 * x[1]), None)
        if q:
            out.append((*q, stations(run, 1)[0][0], []))
    return out


def corrected(m, runs, feats, tol, surfs=()):
    """Named blends the mesh clearly contradicts -> [(feature, edge, kind, size)]. surfs: the round surfaces
    that were fitted to the mesh; a fillet that comes from one of them is right."""
    def seen(f, e):
        p, z = np.asarray(e["p"], float), f["size"]
        return f["type"] == "fillet" and any(hasattr(s, "r") and abs(s.r - z) < 0.02 + 0.02 * z and
                                             ((p > lo - 1.1 * z) & (p < hi + 1.1 * z)).all() for s, lo, hi in surfs)
    out = []
    for f, e, k in named(runs, feats):
        if k is None or f["size"] != f["size2"] or seen(f, e):
            continue
        got = measure(runs[k], m, tol)
        if got and np.ndim(got[3]) == 0 and got[0] < 0.05 and got[1] < 0.1 and got[3] > 0.12:
            kind, z, now = got[2], got[3], got[6](f["type"], f["size"])
            if now * f["size"] > 0.03 + 0.06 * z and now * f["size"] > 3 * got[0] * z and (kind != f["type"] or abs(z - f["size"]) > 0.02 + 0.08 * z):
                out.append((f, e, kind, z))
    return out


class Zone:
    """The neighbourhood of an edge that was found to be rounded: differences there are explained."""
    kind = "zone"

    def __init__(self, P, r):
        self.P, self.r, self.reach = P, r, r

    def near(self, X):
        A, d = self.P[:-1], np.diff(self.P, axis=0)
        t = np.clip(np.einsum("ijk,jk->ij", X[:, None] - A[None], d) / np.maximum((d * d).sum(1), 1e-18), 0, 1)
        return np.linalg.norm(X[:, None] - A[None] - t[..., None] * d[None], axis=2).min(1)

    def dist(self, X):
        return np.where(self.near(X) < 1.6 * self.r + 0.1, 0.0, 9.0)

    def corner(self, X):
        return self.near(X) < 1.6 * self.r + 0.1


def unbroken(runs):
    """The same runs, divided where they turn a corner: a fillet does not go round those by itself. In a run that
    stands for a curve every point turns a little; a corner turns much more than the points beside it."""
    out = []
    for P, n1, n2, g in runs:
        d = np.diff(P, axis=0)
        d = d / np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]
        shut = len(d) > 2 and np.linalg.norm(P[0] - P[-1]) < 1e-6
        a = np.degrees(np.arccos(np.clip((d * np.roll(d, 1, 0)).sum(1), -1, 1)))         # the turn at the start of each step
        if not shut:
            a[0] = 0
        beside = np.maximum(np.roll(a, 1), np.roll(a, -1))
        at = [int(i) for i in np.nonzero((a > 4) & (a > 1.8 * beside) | (a > 18) & (a > 1.3 * beside))[0]]
        if not at:
            out.append((P, n1, n2, g))
            continue
        if shut:                                  # begin at a corner
            k = at[0]
            P, n1, n2, at = np.vstack([P[k:-1], P[:k + 1]]), np.roll(n1, -k, 0), np.roll(n2, -k, 0), [i - k for i in at]
        cut = sorted({0, *at, len(d)})
        out += [(P[i:j + 1], n1[i:j], n2[i:j], g) for i, j in zip(cut, cut[1:])]
    return out


def tangent(runs, k):
    """The runs that carry on where this one ends, in the same direction"""
    def ends(P):
        """[(point, direction leaving the run, how much a point of it turns there)]"""
        u = lambda w: w / max(np.linalg.norm(w), 1e-12)
        turn = lambda a, b: np.degrees(np.arccos(np.clip(u(a) @ u(b), -1, 1)))
        return [(P[0], u(P[0] - P[1]), turn(P[1] - P[0], P[2] - P[1]) if len(P) > 2 else 0),
                (P[-1], u(P[-1] - P[-2]), turn(P[-1] - P[-2], P[-2] - P[-3]) if len(P) > 2 else 0)]
    out = []
    mine = ends(runs[k][0])
    for q, r in enumerate(runs):
        if q != k and r[3] == runs[k][3]:
            for p, u, s in mine:
                for a, w, t in ends(r[0]):
                    if np.linalg.norm(p - a) < 1e-5 and np.degrees(np.arccos(np.clip(-(u @ w), -1, 1))) < 0.6 * min(max(s, t), 12) + 1.5:
                        out.append(q)
    return out


class CutBack:
    """What the fillets and chamfers of a history do to the sharp model N, without making them. Across its edge a
    blend is a circle or a slope that touches both faces, so for every point near the edge it is known how far it ends
    up from the finished surface. More or less than that is a difference like any other."""

    def __init__(self, N, feats):
        self.lines = []
        B = [(i, f) for i, f in enumerate(feats) if f["type"] in ("fillet", "chamfer")]
        if not B:
            return
        if getattr(N, "_smooth", None) is None:
            N._smooth = unbroken(chains(N))
        runs, on = N._smooth, {}
        low = lambda f: min(f["variable"][1], f["variable"][3]) if "variable" in f else min(f["size"], f["size2"])      # a radius may grow along its edge
        mark = lambda f, p: dict(type=f["type"], size=max(f["size"], f["size2"]), low=low(f), solo=f.get("solo"), edges=[dict(p=p)])
        first = [mark(f, e["p"]) for _, f in B for e in f["edges"]]
        rest = [mark(f, p) for _, f in B for e in f["edges"] for p in e.get("along") or []]
        got = named(runs, first)
        shells = [(i, f["thickness"]) for i, f in enumerate(feats) if f["type"] == "shell"]
        inner = []                                # a Shell made after a fillet follows it on the inside
        for (i, f, e), (_, _, k) in zip([(i, f, e) for i, f in B for e in f["edges"]], got):
            for w, t in shells:
                if w > i and k is not None and f["type"] == "fillet":
                    q, _, half, out = self.frame(runs[k], np.asarray(e["p"], float))
                    n1, n2 = runs[k][1], runs[k][2]
                    way = -1 if (np.cross(n1, n2) * np.diff(runs[k][0], axis=0)).sum() > 0 else 1        # in a hollow corner the inside is the wider one
                    z = f["size"] + way * t
                    if z > 0.05:
                        inner.append(dict(mark(f, (q + way * out * t / np.cos(half)).tolist()), size=z, low=z))
        for f, e, k in got + named(runs, rest) + named(runs, inner):
            if k is not None:                     # an edge that is not there cannot be blended
                on.setdefault(k, []).append((self.frame(runs[k], np.asarray(e["p"], float))[1], f))
        todo = [k for k in on if not on[k][0][1]["solo"]]
        while todo:                               # Fusion goes on along the edges that continue this one without a kink
            k = todo.pop()
            for q in tangent(runs, k):
                if q not in on:
                    on[q] = on[k][:1]
                    todo.append(q)
        for k, marks in on.items():
            P, n1, n2, _ = runs[k]
            half, d, out = self.across(runs[k])
            L = np.linalg.norm(d, axis=1)
            s = np.cumsum(L) - L / 2
            shut = np.linalg.norm(P[0] - P[-1]) < 1e-6
            far = np.abs(s[:, None] - np.array([m[0] for m in marks])[None])
            who = (np.minimum(far, L.sum() - far) if shut else far).argmin(1)       # one line of edges can carry two sizes
            for f in {id(f): f for _, f in marks}.values():
                u = np.isin(who, [i for i, m in enumerate(marks) if m[1] is f])
                if u.any():
                    z = f["size"]
                    reach = float((z / np.cos(half[u])).max() if f["type"] == "fillet" else z) * 1.1 + 0.05
                    A = P[:-1][u]
                    X = np.vstack([A, A + d[u]])
                    hollow = (np.cross(n1, n2) * d).sum(1)[u] < 0
                    self.lines.append((A, d[u], np.maximum(L[u] ** 2, 1e-18), half[u], out[u], hollow, f, None if shut else P[[0, -1]], X.min(0) - reach, X.max(0) + reach,
                                       self.bow(N, A + d[u] / 2, d[u], n1[u], n2[u], half[u], hollow, f), n1[u], n2[u]))

    @staticmethod
    def bow(N, mid, d, n1, n2, half, hollow, f):
        """How far the faces beside an edge curve away from flat within reach of its blend: that much the plain
        circle or slope can be off"""
        from .verify import closest
        k = np.unique(np.linspace(0, len(mid) - 1, 7).astype(int))
        e = d[k] / np.maximum(np.linalg.norm(d[k], axis=1), 1e-12)[:, None]
        t = 0.8 * (f["size"] * np.tan(half[k]) if f["type"] == "fillet" else np.full(len(k), f["size"]))
        off = []
        for a, b in ((n1[k], n2[k]), (n2[k], n1[k])):
            w = np.cross(e, a)
            w = w * np.sign(-(w * b).sum(1) * np.where(hollow[k], -1, 1))[:, None]
            off.append(closest(mid[k] + w * t[:, None], N)[0])
        return float(np.median(np.max(off, axis=0)))

    @staticmethod
    def across(run):
        """Along a run: half the angle its faces turn, its steps, and the direction from the middle of a blend to the edge"""
        P, n1, n2, _ = run
        half, d, out = np.minimum(np.arccos(np.clip((n1 * n2).sum(1), -1, 1)) / 2, 1.4), np.diff(P, axis=0), n1 + n2
        return half, d, out / np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None] * np.where((np.cross(n1, n2) * d).sum(1) < 0, -1, 1)[:, None]

    def frame(self, run, p):
        """The place on a run closest to p: (point, how far along, half angle, direction)"""
        half, d, out = self.across(run)
        A, L = run[0][:-1], np.linalg.norm(d, axis=1)
        t = np.clip(((p - A) * d).sum(1) / np.maximum(L * L, 1e-18), 0, 1)
        k = int(np.linalg.norm(A + t[:, None] * d - p, axis=1).argmin())
        return A[k] + t[k] * d[k], float(L[:k].sum() + t[k] * L[k]), half[k], out[k]

    def __call__(self, X, d, on_model, normals=None):
        """The part of these distances that the blends do not account for. on_model: the points lie on the sharp model,
        and not on the mesh"""
        off, near = np.full(len(X), np.inf), np.zeros(len(X), int)
        deep, cuts, size, least = np.zeros(len(X)), np.zeros(len(X), int), np.zeros(len(X)), np.zeros(len(X))
        cross, seen, first = np.zeros(len(X), bool), np.zeros(len(X), bool), np.zeros((len(X), 3))
        for A, e, L, half, out, hollow, f, ends, lo, hi, bow, n1, n2 in self.lines:
            box = np.nonzero(((X > lo) & (X < hi)).all(1))[0]
            for i in np.split(box, range(1000, len(box), 1000)):
                if not len(i):
                    continue
                w = X[i][:, None] - A[None]
                t = (w * e[None]).sum(2) / L
                miss = np.linalg.norm(w - np.clip(t, 0, 1)[..., None] * e[None], axis=2)
                k = miss.argmin(1)
                r = np.arange(len(i))
                z, h, o, u = f["size"], half[k], out[k], e[k] / np.sqrt(L[k])[:, None]
                beyond = np.where(t[r, k] > 1, t[r, k] - 1, np.where(t[r, k] < 0, -t[r, k], 0)) * np.sqrt(L[k])
                w = w[r, k] - t[r, k][:, None] * e[k]                    # across the edge
                # only what lies between the two faces is taken away (or filled): not a wall that merely stands nearby
                past = np.stack([(w * n1[k]).sum(1), (w * n2[k]).sum(1)])
                past = np.where(hollow[k], -past.min(0), past.max(0))
                if f["type"] == "fillet":
                    c = w + o * (z / np.cos(h))[:, None]                  # from the middle of its circle
                    rho = np.linalg.norm(c, axis=1)
                    over, inside = rho - z, (c * o).sum(1) >= rho * np.cos(h) - 1e-3 - 1e-3 * z
                    top = z * (1 / np.cos(h) - 1)
                else:
                    over = (w * o).sum(1) + z * np.sin(h)
                    inside, top = over > -0.15 * z, z * np.sin(h)
                # faces square to the edge: a fillet in a hollow corner adds to them and takes nothing away
                cap = np.zeros(len(i), bool) if normals is None else np.abs((normals[i] * u).sum(1)) > 0.7
                keep = cap & hollow[k]
                if not on_model:                  # is it where edges of different directions meet?
                    close = miss[r, k] < 1.3 * z / np.cos(h)
                    j = i[close]
                    cross[j] |= seen[j] & (np.abs((first[j] * u[close]).sum(1)) < 0.5)
                    first[j] = np.where(seen[j][:, None], first[j], u[close])
                    seen[j], size[j] = True, np.maximum(size[j], z)
                inside &= past < 0.05 + 0.15 * z + 1.5 * bow
                inside &= (beyond < 0.05 + 0.6 * z) & ((over < 1.02 * top + 0.02) | keep)
                i, over, keep = i[inside], over[inside], keep[inside]
                rim = np.full(len(i), np.inf) if ends is None else np.abs(((X[i][:, None] - ends[None]) * u[inside][:, None]).sum(2)).min(1)
                want = np.where(keep, 0, np.maximum(over, 0))
                if f["low"] < 0.97 * z:           # unequal legs: the slope lies between those of the two equal ones
                    if f["type"] == "chamfer":
                        less = over - (z - f["low"]) * np.sin(h[inside])
                    else:
                        c = (w + o * (f["low"] / np.cos(h))[:, None])[inside]
                        rho = np.linalg.norm(c, axis=1)
                        less = np.where((c * o[inside]).sum(1) >= rho * np.cos(h[inside]), rho - f["low"], -np.inf)
                        less = np.maximum(less, -z)
                    got = np.maximum(d[i] - want, np.maximum(less, 0) - d[i]) if on_model else np.minimum(np.maximum(less, -over), np.where(less > 0, np.inf, d[i]))
                    got = np.maximum(got, 0)
                elif on_model:                    # what is buried or cut away may lie closer to the end face
                    must = np.where(hollow[k[inside]], 0.25 * want, want)        # behind a filled corner the other side of the wall may be close
                    got = np.maximum(d[i] - want, np.minimum(must, rim) - d[i])
                else:
                    got = np.where(over > 0, want, np.minimum(d[i], np.abs(over)))
                    if normals is None:
                        got = np.where(hollow[k[inside]] & (over > 0), np.minimum(got, d[i]), got)
                t = top[inside] if np.ndim(top) else np.full(len(i), top)
                some = d[i] >= np.minimum(0.4 * want, rim) - 0.05 if on_model else True
                got = np.where((rim < 0.6 * z) & (d[i] < t + 0.05) & some, 0, got)         # how it ends is Fusion's affair
                off[i] = np.minimum(off[i], np.maximum(got - 0.02 - min(0.35, 1.3 * bow), 0))
                least[i] = np.maximum(least[i], np.minimum(0.4 * want, rim) - 0.05)
                near[i] += 1
                deep[i] += np.maximum(over, 0)
                cuts[i] += over > 0.01
        # where several meet, they take the corner off together: more than each of them alone
        off = np.where((cuts > 1) & (d <= 1.3 * deep + 0.05) & (d >= least if on_model else True), 0, off)
        if not on_model:                          # the ball in such a corner lies further in than either edge says
            off = np.where(cross & (d <= 0.45 * size + 0.05), 0, off)
        return np.where(near > 0, off, d)


def zones(found):
    """[(surface, lowest corner, highest corner)] for the edges found, as the recogniser keeps its own blends"""
    out = []
    for kind, z, p, more, *at in found:
        P = at[0][0] if at else np.array([p] + list(more), float)
        r = float(np.max(z))
        if len(P) > 1:
            P = P[np.argsort((P - P.mean(0)) @ (P[-1] - P[0]))] if not at else P
            out.append((Zone(P, r), P.min(0) - 2 * r, P.max(0) + 2 * r))
    return out


def add(feats, m, N, tol, surfs=(), upto=None, share=0.0):
    """Name the overlooked edges -> the features, with bigger or additional blends, and what was found.
    upto: the mesh was explained without its roundings of up to this radius; so those come back, and nothing else"""
    from .segment import nice
    runs = unbroken(chains(N))                    # each edge for itself: a plate may be bevelled along some of its sides only
    wrong = corrected(m, runs, feats, tol, surfs)
    found = missing(m, runs, feats, tol) + [(kind, z, np.array(e["p"]), [np.array(q) for q in e.get("along") or []]) for _, e, kind, z in wrong]
    thick = float(np.ptp(m.V, axis=0).min())      # a bevel as wide as the part is no bevel: a cut is missing there
    # (one with two distances may reach further along one of the faces)
    found = [q for q in found if (np.min(q[1]) < 0.3 * thick + 0.1 and np.max(q[1]) < 0.6 * thick + 0.1 if q[0] == "chamfer" else np.max(q[1]) < 0.55 * thick + 0.1)]
    # wider than the walls are thick: only across an edge that goes through a wall, as at the corner of a plate
    wall = 3 * abs(N.volume) / max(N.area.sum(), 1e-9)
    span = lambda q: float(np.linalg.norm(np.ptp(np.array([q[2], *q[3]]), axis=0))) * 1.15
    found = [q for q in found if np.min(q[1]) < 1.2 * wall or span(q) < 3 * wall]
    if upto:
        found, wrong = [q for q in found if q[0] == "fillet" and np.max(q[1]) < 1.05 * upto], []
    if not share and not upto and len(found) > 24 and len({round(float(np.max(q[1])), 1) for q in found}) > 3:
        share = 0.3                               # many, and of many sizes: that is a curved shape and no job for fillets
    if share:                                     # equal ones make one feature and are weighed together
        sizes = {}
        for q in found:
            big = round(float(np.max(q[1])), 1)
            sizes.setdefault((q[0], big), []).append(q)
        keep = [q for (kind, big), qs in sizes.items() if sum(100 * (np.linalg.norm(np.ptp(np.array([q[2], *q[3]]), axis=0)) * 1.2 + big) * big * 1.5 / N.area.sum() for q in qs) > share for q in qs]
        found, wrong = keep, []
        if len(found) > 24:                       # that many are no roundings but a shape that does not fit
            found = []
    if not found:
        return feats, []
    drop = {id(e) for _, e, _, _ in wrong}
    out = [dict(f, edges=[e for e in f["edges"] if id(e) not in drop]) if f["type"] in ("fillet", "chamfer") else f for f in feats]
    index = {id(a): b for a, b in zip(feats, out)}
    for f in out:
        if "of" in f:
            f["of"] = [index.get(id(q), q) for q in f["of"]]
    t = lambda q: [round(float(x), 6) for x in q]
    for kind, z, p, more, *at in found:
        if kind == "growing":
            P = at[0][0]
            a, b = (round(float(nice(max(q, 0.0), 0.05)), 3) for q in z)
            if min(a, b) < 0.02:                  # Fusion does not start at nothing
                a, b = max(a, 0.02), max(b, 0.02)
            out.append(dict(type="fillet", size=max(a, b), size2=max(a, b), vertical=False, body=feats[0].get("body", 0), name="Variable Fillet",
                            variable=[t(P[0]), a, t(P[-1]), b], edges=[dict(p=t(p), check=t(p), **({"along": [t(q) for q in more]} if more else {}))]))
            continue
        if at:                                    # unequal legs: a feature for every such edge
            (X, e, n1, n2), i = spots(at[0]), at[1]
            sz = [round(float(nice(q, 0.03 + 0.03 * q)), 3) for q in z]
            side = []
            for na, nb in ((n1[i], n2[i]), (n2[i], n1[i])):
                w = np.cross(e[i], na)
                side.append(w * np.sign(-(w @ nb) * np.sign(np.cross(n1[i], n2[i]) @ e[i])))
            chk = X[i] + side[0] * z[0] / 2 + side[1] * z[1] / 2      # on the bevel: tells which leg goes where
            edge = dict(p=t(p), check=t(chk), **({"along": [t(q) for q in more]} if more else {}))
            like = lambda f, x, y: abs(f["size"] - x) < 0.03 * x + 0.02 and abs(f["size2"] - y) < 0.03 * y + 0.02
            f = next((f for f in out if f["type"] == kind and not f["vertical"] and (like(f, *sz) or like(f, *sz[::-1]))), None)
            if f:                                 # part of a bevel that is known already
                f["edges"].append(edge)
            else:
                out.append(dict(type=kind, size=sz[0], size2=sz[1], vertical=False, body=feats[0].get("body", 0), name=kind.capitalize(),
                                edges=[edge]))
            continue
        same = [f for f in out if f["type"] == kind and "variable" not in f and not f["vertical"] and f["size"] == f["size2"] and abs(f["size"] - z) < 0.02 + 0.06 * z]
        f = min(same, key=lambda f: abs(f["size"] - z), default=None)
        if f is None:
            z = round(float(nice(z, 0.03 + 0.03 * z)), 3)
            f = dict(type=kind, size=z, size2=z, vertical=False, edges=[], body=feats[0].get("body", 0), name=kind.capitalize())
            out.append(f)
        f["edges"].append(dict(p=t(p), check=t(p), **({"along": [t(q) for q in more]} if more else {})))
    return [f for f in out if f.get("edges", True)], found
