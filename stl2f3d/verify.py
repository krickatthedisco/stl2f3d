"""Closed-loop check: rebuild the recipe and measure it against the STL."""
import hashlib
import os
import numpy as np
from .mesh import Mesh
from .segment import basis, unit


def _exact(P, A, AB, AC):
    """Point-triangle distances for matching rows."""
    d11, d12, d22 = (AB * AB).sum(-1), (AB * AC).sum(-1), (AC * AC).sum(-1)
    det = np.maximum(d11 * d22 - d12 ** 2, 1e-300)

    def edge(W, E, L):
        t = np.clip((W * E).sum(-1) / np.maximum(L, 1e-300), 0, 1)
        return ((W - t[..., None] * E) ** 2).sum(-1)
    W = P - A
    b1, b2 = (W * AB).sum(-1), (W * AC).sum(-1)
    s, t = (d22 * b1 - d12 * b2) / det, (d11 * b2 - d12 * b1) / det
    s, t = np.clip(s, -9, 9), np.clip(t, -9, 9)
    q = ((W - s[..., None] * AB - t[..., None] * AC) ** 2).sum(-1)
    e = np.minimum(np.minimum(edge(W, AB, d11), edge(W, AC, d22)), edge(W - AB, AC - AB, ((AC - AB) ** 2).sum(-1)))
    inside = (s >= 0) & (t >= 0) & (s + t <= 1)
    thin = (det < 1e-11 * d11 * d22) | (d11 == 0) | (d22 == 0)                # a needle: the digits do not suffice for that, but they do for its normal
    if np.any(thin):
        w, x, y = (np.broadcast_to(v, W.shape)[thin] for v in (W, AB, AC))
        n = np.cross(x, y)
        a2, k, l = (n * n).sum(-1), (np.cross(w, y) * n).sum(-1), (np.cross(x, w) * n).sum(-1)
        inside[thin] = (a2 > 1e-300) & (k >= 0) & (l >= 0) & (k + l <= a2)
        q[thin] = (w * n).sum(-1) ** 2 / np.maximum(a2, 1e-300)
    return np.sqrt(np.where(inside, q, e))


def pieces(T, size, most=400000):
    """Triangles cut in halves until none is longer than `size` -> pieces, the triangle each belongs to"""
    own, done, ids = np.arange(len(T)), [], []
    while True:
        e = np.linalg.norm(np.roll(T, -1, 1) - T, axis=2)
        k, big = e.argmax(1), e.max(1) > size
        if sum(map(len, done)) + len(T) + big.sum() > most:
            big[:] = False
        done.append(T[~big])
        ids.append(own[~big])
        T, k, own = T[big], k[big], own[big]
        if not len(T):
            return np.concatenate(done), np.concatenate(ids)
        r = np.arange(len(T))
        a, b, c = T[r, k], T[r, (k + 1) % 3], T[r, (k + 2) % 3]
        h = (a + b) / 2
        T, own = np.concatenate([np.stack([a, h, c], 1), np.stack([h, b, c], 1)]), np.r_[own, own]


def _net(T):
    """The triangles in trees by size, so that a few large ones do not widen the search for all"""
    from scipy.spatial import cKDTree
    C = T.mean(1)
    R = np.linalg.norm(T - C[:, None], axis=2).max(1)
    size = np.floor(np.log(np.maximum(R, 1e-9)) / np.log(2.5)).astype(int)
    size = np.maximum(size, size.max(initial=0) - 4)                   # every tree takes its time, however little is in it
    trees = []
    for k in np.unique(size):
        i = np.nonzero(size == k)[0]
        trees.append((i, R[i].max(), cKDTree(C[i])))
    # most of them are needles: the line each one lies along, how far it reaches on it and to its sides
    e = np.roll(T, -1, 1) - T
    L = np.linalg.norm(e, axis=2)
    k = L.argmax(1)
    at = np.arange(len(T))
    line = e[at, k] / np.maximum(L[at, k], 1e-300)[:, None]
    X = T - C[:, None]
    far = np.einsum("ijk,ik->ij", X, line)
    wide = np.sqrt(np.maximum((X * X).sum(2) - far ** 2, 0)).max(1)
    return C, R, T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0], cKDTree(C), trees, line, np.abs(far).max(1), wide


def closest(P, m, cap=None):
    """Exact distance from each point to the mesh, and the triangle it belongs to. Long thin triangles, which files from
    CAD are full of, make the search near the surface slow; so there they are looked up in short pieces.
    cap: distances beyond this need not be exact, only not too small; that is much quicker for points far away"""
    if getattr(m, "_near", None) is None:
        m._near, m._fine, m._asked = _net(m.V[m.F]), None, 0
    P = np.asarray(P, float)
    if not len(P):
        return np.zeros(0), np.zeros(0, int)
    m._asked += len(P)
    if m._fine is None and (m._asked > 1500 or cap) and len(m.F) > 300:
        step = float(np.linalg.norm(np.ptp(m.V, axis=0))) / 50
        T, own = pieces(m.V[m.F], step)
        m._fine = (step, own, _net(T))
    if m._fine is None:
        return _search(P, m._near, cap=cap)
    step, own, net = m._fine
    if cap:
        out, who = _search(P, net, cap=cap)
        return out, own[who]
    who = net[5].query(P)[1]
    out = _exact(P, net[2][who], net[3][who], net[4][who])
    close = out < step
    if close.any():
        out[close], who[close] = _search(P[close], net, who[close], out[close])
    who = own[who]
    if not close.all():
        out[~close], who[~close] = _search(P[~close], m._near)
    return out, who


def _search(P, net, who=None, out=None, cap=None):
    """Exact distances, given those to some triangle (who, out) as something to beat"""
    from scipy.spatial import cKDTree
    C, R, A, AB, AC, whole, trees, line, half, wide = net
    if who is None:
        who = whole.query(P)[1]
        out = _exact(P, A[who], AB[who], AC[who])     # something to beat

    def look(x, k, v):
        """These pairs of points and triangles; v: how far each point is from the middle of the triangle"""
        ok = v <= R[k] + out[x] + 1e-9
        x, k, v = x[ok], k[ok], v[ok]
        s, o = np.einsum("ij,ij->i", P[x] - C[k], line[k]), out[x] + 1e-7
        ok = (np.abs(s) <= half[k] + o) & (v * v - s * s <= (wide[k] + o) ** 2 + 1e-9 * v * v)
        x, k = x[ok], k[ok]
        if not len(x):
            return
        by = np.argsort(x, kind="stable")
        x, k = x[by], k[by]
        for a in range(0, len(x), 200000):
            X, y = x[a:a + 200000], k[a:a + 200000]
            rows = P[X], A[y], AB[y], AC[y]
            D = None
            if len(X) >= 16384 and os.getenv("STL2F3D_OPENCL") == "1":
                from .opencl_distance import distances
                D = distances(*rows)
            if D is None:
                D = _exact(*rows)
            at = np.r_[0, np.nonzero(np.diff(X))[0] + 1]
            low = np.minimum.reduceat(D, at)
            hit = np.nonzero(D == np.repeat(low, np.diff(np.r_[at, len(X)])))[0]
            first = hit[np.searchsorted(hit, at)]
            better = low < out[X[at]]
            out[X[at][better]], who[X[at][better]] = low[better], y[first[better]]
    for idx, most, tree in trees:
        reach = (out if cap is None else np.minimum(out, cap)) + most + 1e-9
        if len(P) < 400:
            near = tree.query_ball_point(P, reach)
            many = np.array([len(k) for k in near])
            if many.sum():
                x, k = np.repeat(np.arange(len(P)), many), idx[np.concatenate([q for q in near if q]).astype(int)]
                d = P[x] - C[k]
                look(x, k, np.sqrt(np.einsum("ij,ij->i", d, d)))
            continue
        kind = np.floor(np.log(reach) / np.log(1.4)).astype(int)        # those that reach about as far, together
        for c in np.unique(kind):
            x = np.flatnonzero(kind == c)
            for i in range(0, len(x), 2000):      # all candidate pairs at once, in handy portions
                y = x[i:i + 2000]
                got = cKDTree(P[y]).sparse_distance_matrix(tree, float(reach[y].max()), output_type="ndarray")
                if len(got):
                    look(y[got["i"]], idx[got["j"]], got["v"])
    return out, who


def chord_error(m):
    """How far each flat facet can sit inside the curved surface it approximates.
    For a smooth surface the gap under an edge E is E.(n2 - n1) / 8."""
    order = np.argsort(m.F.reshape(-1), kind="stable")
    v = m.F.reshape(-1)[order]
    first = np.r_[0, np.nonzero(np.diff(v))[0] + 1]
    count = np.diff(np.r_[first, len(v)])
    cn = np.zeros((len(order), 3))                       # smooth normal at every triangle corner
    cos = np.cos(np.radians(31))
    for k in np.unique(count):
        c = order[first[count == k][:, None] + np.arange(k)]
        n, w = m.N[c // 3], m.area[c // 3]
        use = (np.einsum("aik,ajk->aij", n, n) > cos) * w[:, None, :]
        q = np.einsum("aij,ajk->aik", use, n)
        cn[c] = q / np.maximum(np.linalg.norm(q, axis=2), 1e-300)[..., None]
    cn = cn.reshape(-1, 3, 3)
    T = m.V[m.F]
    gap = np.abs(np.einsum("ijk,ijk->ij", np.roll(T, -1, 1) - T, np.roll(cn, -1, 1) - cn)) / 8
    return 1.3 * gap.max(1)


def sample(m, n, rng):
    p = m.area / m.area.sum()
    f = rng.choice(len(p), n, p=p)
    r = np.sqrt(rng.random(n))
    s = rng.random(n)
    T = m.V[m.F[f]]
    return (1 - r)[:, None] * T[:, 0] + (r * (1 - s))[:, None] * T[:, 1] + (r * s)[:, None] * T[:, 2], f


def plain_errors(make):
    """What manifold3d cannot make is a ValueError like any other: its own kind is neither that nor a RuntimeError, slips past
    every guard, and one step that came to nothing ended a whole way of telling the part"""
    import functools

    @functools.wraps(make)
    def safe(*a, **k):
        import manifold3d as md
        try:
            return make(*a, **k)
        except md.ManifoldError as e:
            raise ValueError("not to be made: %s" % e) from e
    return safe


class Memory:
    """Solids made before, by what they were made of: a history is rebuilt over and over with one step more or less, and a loft takes a
    tenth of a second. The oldest are forgotten when there are too many triangles"""

    def __init__(self, most=600000):
        import collections
        self.kept, self.most, self.size = collections.OrderedDict(), most, 0

    def get(self, key, make):
        if key in self.kept:
            self.kept.move_to_end(key)
            return self.kept[key]
        t = make()
        if t is not None:
            self.size += t.num_tri()              # works it out now: once, and not in every solid it goes into
            self.kept[key] = t
            while self.size > self.most and len(self.kept) > 1:
                self.size -= self.kept.popitem(last=False)[1].num_tri()
        return t


MADE = Memory()
BODIES = Memory(1500000)                          # whole bodies: the same history is looked at again by one check after the other


def written(x, out):
    """All that a step says about its shape, as bytes: the same bytes, the same solid"""
    if isinstance(x, np.ndarray):
        out.append(x.tobytes())
    elif isinstance(x, dict):
        for k, v in x.items():
            if k not in ("name", "body", "followed", "of", "edges"):
                out.append(k.encode())
                written(v, out)
    elif isinstance(x, (list, tuple)):
        out.append(b"[%d" % len(x))
        for v in x:
            written(v, out)
    elif hasattr(x, "ents"):
        written(x.ents, out)
    else:
        out.append(repr(x).encode())


SIDE = np.uint64(1 << 29)                         # a triangle of a loft knows which curve of the outline it belongs to, see faces.walls
DRAWN = 2048                                      # and one that stands on a spline of a sketch has this much more: one face, and no doubt about it


def history(features):
    """A key for what these steps make, one after the other"""
    key = []

    def add(f):
        written(f, key)
        key.append(b"<%d" % f.get("body", 0))
        for q in f.get("of") or ():               # what a pattern or a mirror repeats
            add(q)
        key.append(b">")
    for f in features:
        add(f)
    return hashlib.blake2b(b"|".join(key), digest_size=16).digest()


def simulate(features, bodies, raw=False, start=None, rough=False):
    """Mesh rebuild of everything except edge blends and thread grooves, see built(). A long history that was just made is not made again"""
    if raw or start or bodies != 1 or len(features) < 4:
        return built(features, bodies, raw, start, rough)
    steps, got = [f for f in features if f["type"] not in ("fillet", "chamfer", "thread")], []

    def make():
        got.append(built(features, 1, rough=rough))
        return got[0][0] if len(got[0]) == 1 else None
    b = BODIES.get((rough, history(steps)), make)
    return got[0] if got else [b]


@plain_errors
def built(features, bodies, raw=False, start=None, rough=False):
    """Mesh rebuild of everything except edge blends and thread grooves.
    rough: lofts to a few hundredths only, with a tenth of the triangles. Enough to see which of many are any good.
    raw: use the original facet outlines, so unchanged walls cancel exactly in a difference.
    start: solids the bodies begin with, instead of nothing."""
    import manifold3d as md
    A3 = lambda x: np.asarray(x, float)

    def add(a, b):
        # manifold3d 4.0.0: a solid once added to an *empty* Manifold no longer merges
        # with later ones, so never start a sum from Manifold()
        return b if a is None else a + b

    def prism(loops, pl, d, taper=0.0, op="new"):
        """A hair of overlap (more at the sketch plane) so touching solids merge without a skin."""
        side, lead, tail = dict(new=(0, 0, 0), join=(2e-3, .01, 0), cut=(1e-3, .01, 1e-3))[op]
        if raw:
            side, lead, tail = side / 10, lead / 40, tail / 10
        ex, rings = None, []
        for q in loops:
            P = np.asarray(q.raw) if raw and not taper and q.raw is not None else q.polygon(0.05, lean=True)
            rings.append(P if Mesh2(P) > 0 else P[::-1])
        bent = [None if raw or taper else curved(q, 0.05) for q in loops]
        # an outline inside another one is an opening in it, one inside that is solid again: as Fusion reads a sketch
        deep = nesting(rings) if len(rings) > 1 else [0]
        for k in np.argsort(deep, kind="stable"):
            P, hole = rings[k], deep[k] % 2
            if taper:
                if hole:
                    raise ValueError("a tapered step with an opening in its sketch")
                try:
                    R = drawn_in(P, d * np.tan(np.radians(taper)))
                except ValueError:                # an edge goes away on the way: roughly
                    R = max(md.CrossSection([P]).offset(-d * np.tan(np.radians(taper)), md.JoinType.Miter, 10.0).to_polygons(), key=len)
                    R = R[np.argmin(np.linalg.norm(R[None] - P[:, None], axis=2), axis=1)]
                b = skin(P, R, d)
            else:
                b = md.Manifold.extrude(md.CrossSection([P]).offset(-side if hole else side, md.JoinType.Miter, 4.0), d + lead + tail).translate([0, 0, -lead])
                b = told(b, bent[k], lambda V: V[:, :2], True)
            ex = ex - b if hole else add(ex, b)
        return ex

    def curved(q, step):
        """The middle of every piece of an outline, and the curve it belongs to, if there are splines in it"""
        if all(e["t"] != "spline" for e in q.ents):
            return None
        P, side = q.polygon(step, lean=True, sides=True)
        return (P + np.roll(P, -1, 0)) / 2, side, np.array([e["t"] == "spline" for e in q.ents])

    def told(b, bent, flat, ends):
        """The same solid, but every triangle on a spline knows which one: that is one face, however it bends (see faces.walls)"""
        if bent is None:
            return b
        from scipy.spatial import cKDTree
        g = b.to_mesh64()
        V, F = np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int)
        T = flat(V)[F]
        off, near = cKDTree(bent[0]).query((T.min(1) + T.max(1)) / 2)        # the two ends of a piece, one of them twice
        side = bent[1][near]
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
        on = (off < 0.02) & bent[2][side] & (not ends or np.abs(n[:, 2]) < 0.5)
        # everything else is known by the plane it lies in
        plane = np.round(np.c_[n * 1e5, np.einsum("ij,ij->i", n, V[F[:, 0]]) * 1e4]).astype(np.int64)
        ids = np.where(on, int(SIDE) + DRAWN + side % DRAWN, np.unique(plane, axis=0, return_inverse=True)[1].reshape(-1))
        return md.Manifold(md.Mesh64(vert_properties=V, tri_verts=F.astype(np.uint64), face_id=ids.astype(np.uint64)))

    def skin(P, R, d):
        if Mesh2(P) < 0:
            P, R = P[::-1], R[::-1]
        n = len(P)
        V = np.vstack([np.c_[P, np.zeros(n)], np.c_[R, np.full(n, d)]])
        F = []
        for i in range(n):
            j = (i + 1) % n
            F += [(i, j, n + j), (i, n + j, n + i)]
        F += [tuple(t[::-1]) for t in np.asarray(md.triangulate([P]))] + [tuple(t + n) for t in np.asarray(md.triangulate([R]))]     # an outline may bend inwards
        return md.Manifold(md.Mesh64(vert_properties=V, tri_verts=np.array(F, np.uint64)))

    def curve3(P):
        from scipy.interpolate import CubicSpline
        s = np.r_[0, np.cumsum(np.sqrt(np.linalg.norm(np.diff(P, axis=0), axis=1)))]
        return CubicSpline(s, P)(np.linspace(0, s[-1], 10 * len(P)))

    def solid(V, F, side=None):
        m = Mesh(V, np.array(F))
        m = m if m.volume > 0 else m.flipped()
        return md.Manifold(md.Mesh64(vert_properties=m.V, tri_verts=m.F.astype(np.uint64), **({} if side is None else dict(face_id=SIDE + np.asarray(side, np.uint64)))))

    def bar(C, S, frames, lean=None):
        """Any section along a path, with flat ends."""
        n, k = len(C), len(S)
        V = np.vstack([c + mitred(S[:, :1] * u + S[:, 1:] * v, w) for c, (u, v), w in zip(C, frames, lean or [None] * n)])
        F = [t for i in range(n - 1) for j in range(k) for t in
             ((i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k), (i * k + j, (i + 1) * k + (j + 1) % k, (i + 1) * k + j))]
        T = np.asarray(md.triangulate([S]))
        F += [tuple(t[::-1]) for t in T] + [tuple(t + (n - 1) * k) for t in T]
        return solid(V, F)

    def blended(f):
        """Loft through sections of any shape, matched by direction from their centres."""
        from .skins import blend, in_step
        S = [(f["plane"], f["loops"][0])] + [(q["plane"], q["loops"][0]) for q in f.get("mids", [])] + [(f["plane2"], f["loops2"][0])]
        if "swing" in f:                          # sections in planes through an axis
            from scipy.interpolate import CubicSpline
            M, side = in_step([q for _, q in S], off=0.004, slices=8 * len(S), sides=True)
            X = np.array([A3(p["o"]) + q @ np.array([p["u"], p["v"]], float) for (p, _), q in zip(S, M)])
            k = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=2).mean(1))]
            Q = CubicSpline(k, X, axis=0)(np.linspace(0, k[-1], 8 * len(S)))
            n, k = Q.shape[:2]
            F = [w for i in range(n - 1) for j in range(k) for w in
                 ((i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k), (i * k + j, (i + 1) * k + (j + 1) % k, (i + 1) * k + j))]
            side = np.tile(np.repeat(side if side is not None else np.zeros(k, int), 2), n - 1).tolist()
            for i, flip in ((0, True), (n - 1, False)):
                T = np.asarray(md.triangulate([M[0] if i == 0 else M[-1]])) + i * k
                F += [tuple(w[::-1]) if flip else tuple(w) for w in T]
                side += [1000 + flip] * len(T)
            return solid(Q.reshape(-1, 3), F, side)
        z = np.array([p["offset"] for p, _ in S])
        M, side = in_step([q for _, q in S], off=None if rough else 0.004, slices=40 if len(S) > 2 else 2, sides=True)
        if M is None:
            raise ValueError("the sections of a loft do not go together")
        t = np.linspace(z[0], z[-1], 40 if len(S) > 2 else 2)
        Q = blend(z, M, t) if len(S) > 2 else M
        if rough:
            from .skins import coarse
            k, w = coarse(Q, side, 0.02)
            t, Q, M, side = t[k], Q[k][:, w], M[:, w], None if side is None else side[w]
        pl, k = f["plane"], M.shape[1]
        V = np.vstack([np.c_[q, np.full(k, h)] for q, h in zip(Q, t)]) @ np.array([pl["u"], pl["v"], pl["n"]], float)
        i, j = np.repeat(np.arange(len(t) - 1), k) * k, np.tile(np.arange(k), len(t) - 1)
        on = (j + 1) % k
        F = [np.stack([i + j, i + on, i + k + on, i + j, i + k + on, i + k + j], 1).reshape(-1, 3)]
        side = [np.tile(np.repeat(side, 2), len(t) - 1)] if side is not None else None
        for i, flip in ((0, True), (len(t) - 1, False)):
            T = np.asarray(md.triangulate([Q[i]])).reshape(-1, 3) + i * k
            F.append(T[:, ::-1] if flip else T)
            if side:
                side.append(np.full(len(T), 1000 + flip))
        return solid(V, np.vstack(F), np.concatenate(side) if side else None)

    def tube(C, r, frames, lean=None):
        k = segments(r, 40)
        a = np.arange(k) * 2 * np.pi / k
        V = np.vstack([c + mitred(r * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v), w) for c, (u, v), w in zip(C, frames, lean or [None] * len(C))]
                      + [C[0], C[-1]])
        F, n = [], len(C)
        for i in range(n - 1):
            for j in range(k):
                p, q = i * k + j, i * k + (j + 1) % k
                F += [(p, q, q + k), (p, q + k, p + k)]
        for j in range(k):
            F += [(n * k, (j + 1) % k, j), (n * k + 1, (n - 1) * k + j, (n - 1) * k + (j + 1) % k)]
        m = Mesh(V, F)
        return md.Manifold(md.Mesh64(vert_properties=V, tri_verts=(m if m.volume > 0 else m.flipped()).F.astype(np.uint64)))

    def path_points(path):
        C, D = [], []
        for e in path:
            a, b = (A3(e["a"]), A3(e["b"])) if "a" in e else (None, None)
            if e["t"] == "spline":
                Q = curve3(A3(e["pts"]))
                C += list(Q)
                T = np.gradient(Q, axis=0)
                D += list(T / np.linalg.norm(T, axis=1)[:, None])
                continue
            if e["t"] == "line":
                C += [a, b]
                D += [unit(b - a)] * 2
            else:
                c = A3(e["c"])
                x, mid = a - c, A3(e["mid"]) - c
                ang = 2 * np.arccos(np.clip(unit(x) @ unit(mid), -1, 1))
                nrm = unit(np.cross(x, mid))
                for t in np.linspace(0, ang, 1 + max(24, int(np.ceil(segments(np.linalg.norm(x)) * ang / (2 * np.pi))))):
                    p = np.cos(t) * x + np.sin(t) * np.cross(nrm, x)
                    C.append(c + p)
                    D.append(unit(np.cross(nrm, p)))
        keep = [0] + [i for i in range(1, len(C)) if np.linalg.norm(C[i] - C[i - 1]) > 1e-6]
        lean = [None] * len(C)
        for i in range(1, len(C)):                # a sharp corner is mitred: cut half way between the two directions
            c = float(np.clip(D[i - 1] @ D[i], -1, 1))
            if np.linalg.norm(C[i] - C[i - 1]) <= 1e-6 and -0.95 < c < 0.9999:
                lean[max(k for k in keep if k < i)] = unit(D[i] - D[i - 1]), 1 / np.sqrt((1 + c) / 2)
                D[max(k for k in keep if k < i)] = unit(D[i - 1] + D[i])
        return np.array(C)[keep], np.array(D)[keep], [lean[k] for k in keep]

    def mitred(X, w):
        """The section X (from its centre) as it lies in the cut through a corner"""
        return X if w is None else X + (w[1] - 1) * (X @ w[0])[:, None] * w[0]

    def around(f):
        """Section led round a closed outline, mitred at its corners."""
        P = f["path_loops"][0].polygon(0.15)
        P = P[np.hypot(*(P - np.roll(P, 1, 0)).T) > 1e-6]
        S = f["loops"][0].polygon(0.05)
        S = S if Mesh2(S) > 0 else S[::-1]
        pl, sp = f["path_plane"], f["plane"]
        d = np.roll(P, -1, 0) - P
        d /= np.hypot(*d.T)[:, None]
        q = np.c_[d[:, 1], -d[:, 0]]
        m = q + np.roll(q, 1, 0)
        m = m / np.maximum((m * m).sum(1) / 2, 0.3)[:, None]
        U, V_, N = A3(pl["u"]), A3(pl["v"]), A3(pl["n"])
        C = A3(pl["o"]) + P[:, :1] * U + P[:, 1:] * V_
        W = m[:, :1] * U + m[:, 1:] * V_
        k0 = int(np.argmin(np.linalg.norm(C - A3(sp["o"]) - ((A3(pl["o"]) - A3(sp["o"])) @ N) * N, axis=1)))
        sg = np.sign(W[k0] @ A3(sp["u"])) or 1
        base = C - ((C[0] - A3(sp["o"])) @ N) * N
        up = A3(sp["v"])
        X = base[:, None] + sg * S[None, :, :1] * W[:, None] + S[None, :, 1:] * up
        n, k = len(P), len(S)
        idx = lambda i, j: (i % n) * k + j % k
        F = [t for i in range(n) for j in range(k) for t in ((idx(i, j), idx(i, j + 1), idx(i + 1, j + 1)), (idx(i, j), idx(i + 1, j + 1), idx(i + 1, j)))]
        g = Mesh(X.reshape(-1, 3), np.array(F))
        g = g if g.volume > 0 else g.flipped()
        return md.Manifold(md.Mesh64(vert_properties=g.V, tri_verts=g.F.astype(np.uint64)))

    def tool(f):
        if f["type"] == "extrude" and not any(e["t"] == "spline" for q in f["loops"] for e in q.ents) or raw:
            return worked(f)                      # quicker to make than to look up
        key = [b"rough" if rough else b""]
        written(f, key)
        return MADE.get(hashlib.blake2b(b"|".join(key), digest_size=16).digest(), lambda: worked(f))

    def worked(f):
        k = f["type"]
        if k == "sweep" and "path_loops" in f:
            return around(f)
        if k == "sweep" and "loops" in f:
            C, D, lean = path_points(f["path"])
            pl, S = f["plane"], f["loops"][0].polygon(0.05)
            S = S if Mesh2(S) > 0 else S[::-1]
            c0 = A3(C[0])
            S = S - [c0 @ A3(pl["u"]), c0 @ A3(pl["v"])]
            u, v, fr = A3(pl["u"]), A3(pl["v"]), []
            for d in D:                           # carried along without twisting
                v = unit(v - d * (v @ d))
                fr.append((np.cross(v, d), v))
            return bar(C, S, fr, lean)
        if k == "twist":
            pl = f["plane"]
            c = np.array([A3(f["center"]) @ A3(pl["u"]), A3(f["center"]) @ A3(pl["v"])])
            P = f["loops"][0].polygon(0.1) - c
            P = P if Mesh2(P) > 0 else P[::-1]
            n = max(8, int(abs(f["angle"]) / 2))
            ex = md.Manifold.extrude(md.CrossSection([P]), f["distance"], n, f["angle"])
            return ex.transform(np.c_[A3(pl["u"]), A3(pl["v"]), A3(pl["n"]), A3(pl["o"]) + c[0] * A3(pl["u"]) + c[1] * A3(pl["v"])])
        if k == "sweep":
            C, D, lean = path_points(f["path"])
            u = basis(D[0])[0]
            fr = []
            for d in D:
                u = unit(u - d * (u @ d))
                fr.append((u, np.cross(d, u)))
            return tube(C, f["diameter"] / 2, fr, lean)
        if k == "coil":
            from .mesh import frame
            a, c = A3(f["axis"]), A3(f["point"])
            u, v = frame(a)
            sg = -1 if f["left_hand"] else 1
            t = np.linspace(0, 2 * np.pi * f["turns"], int(60 * f["turns"]) + 2)
            th = np.radians(f["start_angle"]) + sg * t
            R = f["diameter"] / 2
            er = np.cos(th)[:, None] * u + np.sin(th)[:, None] * v
            C = c - a * (c @ a) + R * er + (f["start_height"] + f["pitch"] * t / (2 * np.pi))[:, None] * a
            tg = R * sg * (-np.sin(th)[:, None] * u + np.cos(th)[:, None] * v) + f["pitch"] / (2 * np.pi) * a
            fr = [(e, np.cross(unit(g), e)) for e, g in zip(er, tg)]
            s = f["section"]
            if s["shape"] == "rect":
                w, h = s["width"] / 2, s["height"] / 2
                return bar(C, np.array([[-w, -h], [w, -h], [w, h], [-w, h]]), [(e, np.cross(unit(g), e)) for e, g in zip(er, tg)])
            return tube(C, s.get("diameter", s.get("width", 0)) / 2, fr)
        pl = f["plane"]
        M = np.c_[pl["u"], pl["v"], pl["n"], pl["o"]].astype(float)
        if k == "extrude":
            long = f["distance"]
            if "until" in f:                      # Fusion goes on until all of it is there
                n, a = A3(f["until"]["n"]), A3(pl["n"]) * f["dir"]
                if abs(n @ a) > 1e-6:
                    X = np.vstack([q.polygon(0.3) for q in f["loops"]]) @ np.array([pl["u"], pl["v"]], float) + A3(pl["o"])
                    long = max(long, float(((f["until"]["offset"] - X @ n) / (n @ a)).max()) + 0.1)
            ex = prism(f["loops"], pl, long, f.get("taper", 0), f["op"])
            if f["dir"] < 0:
                ex = ex.mirror([0, 0, 1])
            ex = ex.transform(M)
            if "until" in f:                      # stops at a sloping face
                n, d = A3(f["until"]["n"]), f["until"]["offset"]
                side = np.sign(n @ A3(pl["n"])) * f["dir"]
                ex = ex.trim_by_plane((-side * n).tolist(), -side * d)
            return ex
        if k == "loft":
            ex = None
            # (a side drawn as a spline is one face, and only there every triangle knows its side)
            if len(f["loops"]) == 1 and ("mids" in f or len(f["loops"][0].ents) != len(f["loops2"][0].ents) or any(e["t"] == "spline" for e in f["loops"][0].ents)):
                return blended(f)
            for p, q in zip(f["loops"], f["loops2"]):
                P, Q = p.polygon(0.05), q.polygon(0.05)
                if len(P) != len(Q):              # arcs of different size get different numbers of points
                    from .skins import in_step
                    PQ = in_step([p, q])
                    if PQ is None:
                        raise ValueError("the two ends of %s do not match" % f.get("name", "a tapered block"))
                    P, Q = PQ
                ex = add(ex, skin(P, Q, f["distance"]))
            return ex.transform(M)
        if k == "revolve":
            x0 = f["axis2d"][0][0]
            P = [q.polygon(0.1, lean=True) - [x0, 0] for q in f["loops"]]      # every point is a whole ring of triangles
            P = [np.c_[np.maximum(p[:, 0], 0), p[:, 1]] for p in P]
            P, ex = [p if Mesh2(p) > 0 else p[::-1] for p in P], None
            deep = nesting(P) if len(P) > 1 else [0]
            round_ = segments(max(p[:, 0].max() for p in P), 96)
            for i in np.argsort(deep, kind="stable"):
                bent = curved(f["loops"][i], 0.1)
                ring = told(md.Manifold.revolve(md.CrossSection([P[i]]), round_), bent and (np.maximum(bent[0] - [x0, 0], [0, -np.inf]), *bent[1:]),
                            lambda V: np.c_[np.hypot(V[:, 0], V[:, 1]), V[:, 2]], False)
                ex = ex - ring if deep[i] % 2 else add(ex, ring)
            # manifold revolves (x, y) -> (x, z); map z onto the axis
            a = A3(pl["v"])
            e = A3(pl["u"])
            pt = A3(f["point"])
            o = pt - a * (pt @ a)
            return ex.transform(np.c_[e, np.cross(a, e), a, o])

    def hole(f, p, body=None):
        d = A3(f["dir"])
        u, v = basis(d)
        r = f["diameter"] / 2
        # an opening on a curved face needs some extra length, but not where a wall stands behind it
        L = f["depth"]
        if f["through"] and f.get("through_all") is not False:        # Fusion goes through all there is
            L += 2 * r
            if body is not None and not body.is_empty():
                lo, hi = np.array(body.bounding_box()).reshape(2, 3)
                L = max(L, float((np.where(d > 0, hi, lo) - A3(p)) @ d) + 0.1)
        c = lambda r0, r1, h, z=0.0: md.Manifold.cylinder(h, r0, r1, segments(max(r0, r1), 72)).translate([0, 0, z])
        t = c(r, r, L + .01, -.01)               # start a hair above the face
        if f["kind"] == "counterbore":
            t += c(f["cb_diameter"] / 2, f["cb_diameter"] / 2, f["cb_depth"] + .01, -.01)
        if f["kind"] == "countersink":
            R = f["cs_diameter"] / 2
            t += c(R, R, .01, -.01)
            t += c(R, r, (R - r) / np.tan(np.radians(f["cs_angle"] / 2)))
        if f["tip_angle"] < 179.9:
            t += c(r, 0, r / np.tan(np.radians(f["tip_angle"] / 2)), L)
        return t.transform(np.c_[u, v, d, A3(p)])

    def copies(f):
        """Where a pattern puts its copies: one move for each"""
        if f["type"] == "pattern_rect":
            D = [(A3(d["dir"]) * d["spacing"], d["count"]) for d in f["directions"]] + [(np.zeros(3), 1)]
            return [np.c_[np.eye(3), i * D[0][0] + j * D[1][0]] for i in range(D[0][1]) for j in range(D[1][1]) if i or j]
        a, c, mv = A3(f["axis"]), A3(f["point"]), []
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        step = np.radians(f["angle"]) / (f["count"] - 1) if "angle" in f else 2 * np.pi / f["count"]
        for i in range(1, f["count"]):
            g = step * i
            R = np.eye(3) + np.sin(g) * K + (1 - np.cos(g)) * K @ K
            mv.append(np.c_[R, c - R @ c])
        return mv

    def what(s):
        """Does this step take away or add? A pattern does what the step does that it repeats"""
        while s["type"] in ("pattern_rect", "pattern_circ", "mirror") and s.get("of"):
            s = s["of"][0]
        return s.get("op", "cut")

    def piece(s, body):
        """What a pattern or a mirror repeats of this step: of a hole, every one of its places; of a pattern, all its copies"""
        if s["type"] in ("fillet", "chamfer", "thread"):       # goes along with what it is on; edges are not simulated
            return None
        if s["type"] in ("pattern_rect", "pattern_circ", "mirror"):
            T = [t for t in (piece(q, body) for q in s["of"]) if t is not None and not t.is_empty()]
            if s["type"] == "mirror":
                n, off = A3(s["plane"]["n"]), s["plane"]["offset"]
                T = [t.mirror(list(map(float, n))).translate(list(map(float, 2 * off * n))) for t in T]
            else:
                T = [t.transform(M) for t in T for M in copies(s)]
            return md.Manifold.batch_boolean(T, md.OpType.Add) if T else None
        if s["type"] != "hole":
            return tool(s)
        out = None
        for p in s["points"]:
            out = add(out, hole(s, p, body))
        return out

    B = list(start) if start else [None] * bodies
    for f in features:
        b, k = f["body"], f["type"]
        if k in ("fillet", "chamfer", "thread") or (B[b] is None and k not in ("extrude", "loft", "revolve", "sweep", "coil", "twist")):
            continue
        if k == "hole":
            for p in f["points"]:
                B[b] -= hole(f, p, B[b])
        elif k == "shell" and "normals" in f:     # faces of any shape are open
            from .hollow import scooped
            B[b] -= scooped(B[b], f["thickness"], list(zip(f["open_faces"], f["normals"])))
        elif k == "shell" and "general" in f:
            from .hollow import within
            B[b] -= within(B[b], f["thickness"], [(q, A3(f["normal"]) * s) for q, s in zip(f["open_faces"], f["general"])])
        elif k == "shell":
            base = next(q for q in features if q["body"] == b and q["type"] == "extrude")
            pl, t = base["plane"], f["thickness"]
            P = base["loops"][0].polygon(0.05)
            P = md.CrossSection([P if Mesh2(P) > 0 else P[::-1]]).offset(-t, md.JoinType.Miter, 10.0)
            if f.get("corner"):                   # the corners outside are rounded, so those inside are as well
                P = P.offset(-f["corner"], md.JoinType.Miter, 10.0).offset(f["corner"], md.JoinType.Round, 2.0, 128)
            s = [A3(q) @ A3(pl["n"]) - pl["offset"] for q in f["open_faces"]]
            z = sorted([0.0, base["dir"] * base["distance"]])
            lo = z[0] - 1 if any(abs(q - z[0]) < .01 for q in s) else z[0] + t
            hi = z[1] + 1 if any(abs(q - z[1]) < .01 for q in s) else z[1] - t
            c = md.Manifold.extrude(P, hi - lo).translate([0, 0, lo])
            B[b] -= c.transform(np.c_[pl["u"], pl["v"], pl["n"], pl["o"]].astype(float))
        elif k == "mirror" and f.get("whole"):    # the body as it is, and a hair of overlap as with every join
            n, off = A3(f["plane"]["n"]), f["plane"]["offset"]
            B[b] = B[b] + B[b].mirror(n.tolist()).translate(((2 * off + 2e-3) * n).tolist())
        elif k == "mirror":
            n, off = A3(f["plane"]["n"]), f["plane"]["offset"]
            for s in f["of"]:
                t = piece(s, B[b])
                if t is None or t.is_empty():
                    continue
                t = t.mirror(list(map(float, n))).translate(list(map(float, 2 * off * n)))
                B[b] = B[b] - t if what(s) == "cut" else B[b] + t
        elif k in ("pattern_rect", "pattern_circ"):
            mv = copies(f)
            for s in f["of"]:
                t = piece(s, B[b])
                if not mv or t is None or t.is_empty():
                    continue
                t = md.Manifold.batch_boolean([t.transform(M) for M in mv], md.OpType.Add)      # all copies at once: much quicker
                B[b] = B[b] - t if what(s) == "cut" else B[b] + t
        else:
            t = tool(f)
            if t is None or t.is_empty():         # manifold3d 4.0.0 can crash later on after joining nothing
                continue
            B[b] = add(B[b], t) if f["op"] != "cut" or B[b] is None else B[b] - t
    B = [b for b in B if b is not None]
    for b in B:                                   # work it out now: done later, the library can crash
        b.num_tri()
    return B


def drawn_in(P, by):
    """The far end of a tapered step: every side moved in by this much, corner for corner (as written by Codex)"""
    import manifold3d as md
    e = np.roll(P, -1, 0) - P
    n = np.linalg.norm(e, axis=1)
    if len(P) < 3 or n.min() < 1e-9:
        raise ValueError("no outline to taper")
    t = e / n[:, None]
    q = np.c_[-t[:, 1], t[:, 0]]
    w = np.roll(q, 1, 0)
    turn = 1 + (w * q).sum(1)
    if turn.min() < 1e-8:
        raise ValueError("a corner that turns back on itself")
    Q = P + by * (w + q) / turn[:, None]
    want = md.CrossSection([P]).offset(-by, md.JoinType.Miter, 100.0)
    if ((np.roll(Q, -1, 0) - Q) * t).sum(1).min() < 1e-8 or want.is_empty():
        raise ValueError("a side of the outline goes away")
    got = md.CrossSection([Q])
    if (got - want).area() + (want - got).area() > max(1e-5, 1e-4 * want.area()):
        raise ValueError("the outline runs into itself")
    return Q


def segments(r, least=16, error=0.01):
    """How many sides a circle of this radius needs to be right to a hundredth"""
    return least if r <= error else max(least, int(np.ceil(np.pi / np.arccos(1 - error / r))))


def nesting(rings):
    """How many of the other outlines each of these lies in"""
    import manifold3d as md
    size, box = [abs(Mesh2(P)) for P in rings], [np.r_[P.min(0), -P.max(0)] for P in rings]
    out = [0] * len(rings)
    for i, P in enumerate(rings):
        for j, Q in enumerate(rings):
            if size[j] > size[i] and (box[j] <= box[i] + 1e-9).all():
                out[i] += int(np.mean(np.asarray(md.CrossSection([Q]).winding_number(np.ascontiguousarray(P, float))) != 0) > 0.5)
    return out


def Mesh2(P):
    from .mesh import area2
    return area2(P)


def film(Q, n, m, thick=0.02, own=None):
    """Points on a skin or gap thinner than `thick`: an artefact of simulated overlaps. With `own`,
    the face each point lies on, a skin of no thickness at all (two faces back to back) counts too."""
    out = np.zeros(len(Q), bool)
    if not len(Q):
        return out
    closest(Q[:1], m)                             # makes the trees
    _, _, A, AB, AC, _, trees = m._near[:7]
    for i in range(0, len(Q), 500):               # only triangles within reach of a point can be behind it
        P = Q[i:i + 500]
        pairs = [np.zeros((0, 2), int)]
        for idx, most, tree in trees:
            near = tree.query_ball_point(P, most + thick)
            many = [len(k) for k in near]
            if sum(many):
                pairs.append(np.c_[np.repeat(np.arange(len(P)), many), idx[np.concatenate([k for k in near if k]).astype(int)]])
        for j in range(0, len(X := np.vstack(pairs)), 400000):
            p, f = X[j:j + 400000].T
            d, w = n[i + p], P[p] - A[f]
            h = np.cross(d, AC[f])
            det = (AB[f] * h).sum(1)
            ok = np.abs(det) > 1e-12
            inv = 1 / np.where(ok, det, 1)
            u = (w * h).sum(1) * inv
            g = np.cross(w, AB[f])
            v, t = (g * d).sum(1) * inv, (AC[f] * g).sum(1) * inv
            apart = np.abs(t) > 1e-6 if own is None else (f != own[i + p]) & ((m.N[f] * d).sum(1) < -0.99)
            hit = ok & (u > -1e-9) & (v > -1e-9) & (u + v < 1 + 1e-9) & apart & (np.abs(t) < thick)
            out[i + p[hit]] = True
    return out


def thread_zone(rec):
    """Where a thread starts on its turn is Fusion's choice: leave threaded walls out of the comparison."""
    T = [f for f in rec["features"] if f["type"] == "thread"]
    if not T:
        return None

    def skip(P):
        ok = np.zeros(len(P), bool)
        for f in T:
            a, c = np.array(f["axis"]), np.array(f["point"])
            z, rho = P @ a, np.linalg.norm(np.cross(P - c, a), axis=1)
            s = 0.1 + 0.15 * f["pitch"]
            ok |= (z > f["z0"] - 1.1 * f["pitch"]) & (z < f["z1"] + 1.1 * f["pitch"]) & \
                (rho > f["minor"] / 2 - s) & (rho < f["major"] / 2 + s)
        return ok
    return skip


def compare(orig, new, skip=None, rounded=None, n=700, limit=0.1, dense=False):
    """Two-way surface deviation. skip(points)->mask drops points explained elsewhere. dense: the final
    measurement; so many points on both parts that a strip a few tenths wide cannot slip through."""
    n = 20000 if dense else n
    rng = np.random.default_rng(1)
    (P, fp), (Q, fnew) = sample(orig, n, rng), sample(new, n, rng)
    # and once on every face of the original (or the largest of a great many): small details
    # such as a side hole must not slip through a random sample
    every = np.argsort(-orig.area)[:40000 if dense else 5000]
    T = orig.V[orig.F[every]]                            # a needle says nothing its neighbours do not
    tall = 2 * orig.area[every] / np.linalg.norm(np.roll(T, -1, 1) - T, axis=2).max(1)
    every = every[tall > 0.005]
    P, fp = np.vstack([P, orig.V[orig.F[every]].mean(1)]), np.r_[fp, every]
    if dense:                                            # places where edges meet, just inside every corner
        k = np.argsort(-new.area)[:40000]                 # and every face of what was built
        T = new.V[new.F[k]]
        k = k[2 * new.area[k] / np.maximum(np.linalg.norm(np.roll(T, -1, 1) - T, axis=2).max(1), 1e-12) > 0.02]
        Q, fnew = np.vstack([Q, new.V[new.F[k]].mean(1)]), np.r_[fnew, k]
        for m, big in ((orig, 20000), (new, 20000)):
            T = m.V[m.F]
            tall = 2 * m.area / np.maximum(np.linalg.norm(np.roll(T, -1, 1) - T, axis=2).max(1), 1e-12)
            i = np.nonzero(tall > 0.02)[0]
            i = i if len(i) * 3 <= big else rng.choice(i, big // 3, replace=False)
            C = (0.94 * T[i] + 0.06 * T[i].mean(1, keepdims=True)).reshape(-1, 3)
            if m is orig:
                P, fp = np.vstack([P, C]), np.r_[fp, np.repeat(i, 3)]
            else:
                Q, fnew = np.vstack([Q, C]), np.r_[fnew, np.repeat(i, 3)]
    d1, (d2, fq) = closest(P, new)[0], closest(Q, orig)
    slack = chord_error(orig)
    raw, raw1 = d2, d1
    d1, d2 = np.maximum(d1 - slack[fp], 0), np.maximum(d2 - slack[fq], 0)
    if rounded is not None:                              # floor that a rounded corner will uncover
        e1, e2 = rounded(P, raw1, False, orig.N[fp]), rounded(Q, raw, True, new.N[fnew])
        d1, d2 = np.where(e1 != raw1, np.maximum(e1 - slack[fp], 0), d1), np.where(e2 != raw, np.maximum(e2 - slack[fq], 0), d2)
    if skip is not None:                          # last: nothing said about a rounding brings them back
        d1 = np.where(skip(P), 0, d1)
        d2 = np.where(skip(Q), 0, d2)
    floor = 0.2 * limit if dense else limit
    far = np.nonzero(d2 > floor)[0]
    if len(far) and len(far) < (3000 if dense else 400):
        d2[far[film(Q[far], new.N[fnew[far]], new)]] = 0
    far = np.nonzero(d1 > floor)[0]
    if len(far) and len(far) < 3000:                     # a skin without thickness that the mesh itself carries
        d1[far[film(P[far], orig.N[fp[far]], orig, own=fp[far])]] = 0
    bad = np.vstack([P[d1 > limit], Q[d2 > limit]])
    worst = np.argsort(-np.r_[d1[d1 > limit], d2[d2 > limit]], kind="stable") if dense else slice(None)
    bad = bad[worst]
    return dict(max=round(float(max(d1.max(), d2.max())), 4), mean=round(float((d1[:n].mean() + d2[:n].mean()) / 2), 5),
                within=round(float((np.r_[d1[:n], d2[:n]] <= limit).mean()), 4), limit=limit,
                near=round(float((np.r_[d1[:n], d2[:n]] <= 5 * limit).mean()), 4),       # the rest is not inaccurate but missing
                spots=[[round(float(v), 2) for v in q] for q in bad[:8]])
