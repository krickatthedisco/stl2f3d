"""How many faces a part has, counted the same way for the original and for what was rebuilt, and how a history begins.

A flat face is what lies in one plane and hangs together. Everything that bends without a crease is one round face: its
facets are strips of about equal width, or small, while a flat face that runs smoothly into them is much wider."""
import numpy as np

FLAT, SMOOTH, ALIKE = np.cos(np.radians(0.4)), np.cos(np.radians(24)), 2.6
GENTLE = np.cos(np.radians(0.8))                  # where a curve changes from left to right it is all but straight: no edge there
HAIR = 0.03                                       # mm: steps between walls that are meant to be one
FILM = 0.08                                       # mm: thinner than this is nothing anybody drew
GHOST = 0.005                                     # mm: and thinner than this is only there because the simulation lets joined bodies overlap
SPECK = 5e-5                                      # of the whole surface


def across(m, tris, patch, N, of, along, turns=24):
    """Extent of the flat pieces `of`, in their own planes and square to the directions `along`. patch: the piece of each of these triangles"""
    k = len(N)
    u = np.cross(N, np.eye(3)[np.abs(N).argmin(1)])
    u /= np.maximum(np.linalg.norm(u, axis=1), 1e-12)[:, None]
    v = np.cross(N, u)
    X, own = m.V[m.F[tris].ravel()], np.repeat(patch, 3)
    x, y = np.einsum("ij,ij->i", X, u[own]), np.einsum("ij,ij->i", X, v[own])
    order = np.argsort(own, kind="stable")
    start = np.searchsorted(own[order], np.arange(k))
    w = np.arange(turns) * np.pi / turns
    x, y = x[order], y[order]
    span = np.stack([np.maximum.reduceat(x * np.cos(t) + y * np.sin(t), start) - np.minimum.reduceat(x * np.cos(t) + y * np.sin(t), start) for t in w], 1)
    side = np.cross(N[of], along)
    t = np.arctan2(np.einsum("ij,ij->i", side, v[of]), np.einsum("ij,ij->i", side, u[of])) % np.pi
    return span[of, np.round(t / np.pi * turns).astype(int) % turns]


def label(m, hair=HAIR, gentle=GENTLE):
    """Number of the face each triangle belongs to; -1 for strips so thin that they only come from walls that overlap by a hair"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n, twin = len(m.F), m.twin
    h = np.flatnonzero((twin >= 0) & (np.arange(3 * n) < twin))
    a, b = h // 3, twin[h] // 3
    dot = np.einsum("ij,ij->i", m.N[a], m.N[b])
    thin = np.minimum(m.area[a], m.area[b]) < 1e-9 * m.area.sum()         # a needle has no direction worth the name
    group = lambda i, j, k: connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(k, k)), directed=False)[1]
    flat = (dot > FLAT) & ~thin
    patch = group(a[flat], b[flat], n)
    k = patch.max() + 1
    size = np.bincount(patch, weights=m.area)
    v = m.F.ravel()
    long = np.linalg.norm(m.V[v[h]] - m.V[v[(h // 3) * 3 + (h % 3 + 1) % 3]], axis=1)
    p, q = patch[a], patch[b]
    edge = p != q
    p, q, long, dot = p[edge], q[edge], long[edge], dot[edge]
    rim = np.bincount(p, weights=long, minlength=k) + np.bincount(q, weights=long, minlength=k)
    slim = 2 * size < hair * rim                  # width of a strip: twice its area by its rim
    big = np.zeros(k, int)
    order = np.argsort(m.area)
    big[patch[order]] = order                     # the largest triangle of each patch speaks for it
    N, C = m.N[big], m.V[m.F[big]].mean(1)
    links = [(p, q, long, dot)]
    if slim.any():                                # what lies on both sides of a hair is one face if it lines up
        ends = {}
        web = group(p[slim[p] & slim[q]], q[slim[p] & slim[q]], k)
        for i, j in ((p, q), (q, p)):
            one = slim[i] & ~slim[j]
            for w, x in set(zip(web[i[one]].tolist(), j[one].tolist())):
                ends.setdefault(w, set()).add(x)
        more = [(x, y) for e in ends.values() if len(e) < 200 for x in e for y in e if x < y]
        if more:
            x, y = np.unique(np.array(more), axis=0).T
            near = np.maximum(abs(np.einsum("ij,ij->i", C[x] - C[y], N[x])), abs(np.einsum("ij,ij->i", C[x] - C[y], N[y])))
            d = np.einsum("ij,ij->i", N[x], N[y])
            ok = (d > FLAT) & (near < 2 * hair) | (d > SMOOTH) & (d <= FLAT)
            links.append((x[ok], y[ok], np.minimum(rim[x], rim[y])[ok] / 3, d[ok]))
    p, q, long, dot = (np.concatenate(c) for c in zip(*links))
    keep = ~slim[p] & ~slim[q] & (dot > SMOOTH)
    p, q, long, dot = p[keep], q[keep], long[keep], dot[keep]
    p, q = np.minimum(p, q), np.maximum(p, q)
    pair, at = np.unique(p.astype(np.int64) * k + q, return_inverse=True)
    level = np.zeros(len(pair))
    np.maximum.at(level, at, dot)
    p, q = pair // k, pair % k
    # how wide each of the two is, square to the edge between them: a hole may cut a strip short, not make it narrower
    same = level > gentle
    e = np.flatnonzero(~same)
    if len(e):
        along, turned = np.cross(N[p[e]], N[q[e]]), np.zeros(k, bool)
        turned[p[e]], turned[q[e]] = True, True   # the others need not be measured
        at = np.cumsum(turned) - 1
        use = np.flatnonzero(turned[patch])
        a, b = (across(m, use, at[patch[use]], N[turned], at[w[e]], along) for w in (p, q))
        same[e] = np.maximum(a, b) < ALIKE * np.maximum(np.minimum(a, b), 1e-12)
    first = group(p[same], q[same], k)
    # what bends hangs together, whatever the shape of its facets
    area = np.bincount(first, weights=size)
    spread = np.zeros(len(area), bool)            # more than one direction in it
    spread[first[p[same & (level <= FLAT)]]] = True
    lone = np.bincount(patch, minlength=k) == 1   # a triangle on its own that runs smoothly into others is no flat face
    bent = np.zeros(k, bool)
    bent[p], bent[q] = True, True
    alone = np.zeros(len(area), bool)
    alone[first[lone & bent]] = True
    round_ = spread | alone | (area < 1.2e-3 * area.sum())      # chosen on 64 parts whose CAD model tells the true number: 8% off on average
    i, j = first[p], first[q]
    more = round_[i] & round_[j]
    face = group(i[more], j[more], len(area))[first]
    face[slim] = -1
    return face[patch]


def walls(solid, n):
    """Which side of which loft every triangle of a simulated solid comes from, -1 for all others; None if there is no loft"""
    from .verify import SIDE
    g = solid.to_mesh64()
    f = np.asarray(g.face_id)
    if len(f) != n or not (f >= SIDE).any():
        return None
    run = np.searchsorted(np.asarray(g.run_index).astype(np.int64), 3 * np.arange(n), "right")
    return np.where(f >= SIDE, run * 4096 + (f - np.minimum(f, SIDE)).astype(np.int64), -1)


def whole(m, face, own, small=2e-3):
    """The same numbering, but small pieces of what one curve of a loft makes belong to its largest one: in Fusion that is one face,
    however it is twisted, and only the net of flat triangles on it looks like many. Large pieces stay what they are, flat here
    and bent there, because in the original they are counted like that as well"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from .verify import DRAWN
    n, twin = len(face), m.twin
    h = np.flatnonzero((twin >= 0) & (np.arange(3 * n) < twin))
    a, b = h // 3, twin[h] // 3
    k = (own[a] == own[b]) & (own[a] >= 0)
    piece = connected_components(coo_matrix((np.ones(k.sum()), (a[k], b[k])), shape=(n, n)), directed=False)[1]
    use = (own >= 0) & (face >= 0)
    if not use.any():
        return face
    top = int(face.max()) + 1
    size = np.bincount(face[face >= 0], m.area[face >= 0], minlength=top)
    pair, at = np.unique(piece[use].astype(np.int64) * top + face[use], return_inverse=True)
    here, p, f = np.bincount(at, m.area[use]), pair // top, pair % top
    order = np.lexsort((size[f], p))              # the last one of each piece is its largest face
    last = np.r_[np.diff(p[order]) > 0, True]
    main = np.full(n, -1)
    main[p[order][last]] = f[order][last]
    to = np.arange(top)
    tiny = size < small * m.area.sum()
    drawn = np.zeros(int(piece.max()) + 1, bool)  # what stands on a spline of a sketch is one face in Fusion, no matter how large its pieces
    drawn[piece[use & (own % 4096 >= DRAWN)]] = True
    for i in np.argsort(here):                    # where most of it lies counts
        if (tiny[f[i]] or drawn[p[i]]) and size[main[p[i]]] > size[f[i]]:
            to[f[i]] = main[p[i]]
    for _ in range(4):
        to = to[to]
    out = np.where(face >= 0, to[np.maximum(face, 0)], -1)
    strip = (face < 0) & (own >= 0) & (main[piece] >= 0)
    out[strip] = to[main[piece[strip]]]
    _, out[out >= 0] = np.unique(out[out >= 0], return_inverse=True)
    return out


def sized(m, solid=None, gentle=GENTLE):
    """(the size of every face, whether it has anything behind it). solid: the same as a body made in the simulation. There a circle
    has corners, and where a cut ends just at a round wall a film of a few hundredths is left that Fusion does not know"""
    if not len(m.F):
        return np.zeros(0), np.zeros(0, bool)
    face = label(m, gentle=gentle)
    own = walls(solid, len(m.F)) if solid is not None else None
    if own is not None:
        face = whole(m, face, own)
    n = int(face.max()) + 1
    if n < 1:
        return np.zeros(0), np.zeros(0, bool)
    area = np.bincount(face + 1, weights=m.area, minlength=n + 1)[1:]
    real = area > 0
    if solid is not None:
        def solid_at(depth):
            there = np.asarray(solid.winding_number(np.ascontiguousarray(m.V[m.F].mean(1) - depth * m.N))) != 0
            return np.bincount(face + 1, weights=m.area * there, minlength=n + 1)[1:] > 0.5 * area
        real &= solid_at(FILM)
        if not real.all():                        # a cut along the wall of a join: the same wall, but here one is a hair wider
            area = np.where(real | solid_at(GHOST), area, 0)
    return area[area > 0], real[area > 0]


def areas(m, solid=None, gentle=GENTLE):
    """The size of every face that has something behind it"""
    A, real = sized(m, solid, gentle)
    return A[real]


def count(m, solid=None, gentle=GENTLE):
    return len(areas(m, solid, gentle))


def told(A, small):
    """(faces, films) of a simulated solid from the sizes of its faces. Where two curved walls graze each other the facets of one come
    through those of the other in dozens of specks. Those are no faces, but not clean either. small: so many faces of that
    size does the part itself have"""
    big = int((A >= SPECK * A.sum()).sum())
    return big + min(len(A) - big, small), max(0, len(A) - big - small)


def of_part(m):
    """Faces of the original. Where a curve is all but straight for a while it can be told either way, and then the higher number
    is what a history may have: it is drawn with lines and arcs too"""
    return max(count(m), count(m, gentle=FLAT))


def of_solid(b):
    """Faces of a simulated solid"""
    from .mesh import Mesh
    g = b.to_mesh64()
    return count(Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int)), b)


def sides(P, within=None):
    """Faces that stand on an outline, by the same rule: a curve is one of them, however many points it has. within: an area;
    a side that runs outside it cuts through the air and makes no face"""
    P = np.asarray(P, float)
    d = np.roll(P, -1, 0) - P
    long = np.hypot(*d.T)
    P = P[long > 1e-6]
    if len(P) < 3:
        return len(P)
    for tol in (0.004, FLAT):                     # first what is only a point on a line, then the hairs
        d = np.roll(P, -1, 0) - P
        long = np.maximum(np.hypot(*d.T), 1e-12)
        d = d / long[:, None]
        before = np.roll(d, 1, 0)
        turn = np.abs(before[:, 0] * d[:, 1] - before[:, 1] * d[:, 0])
        ahead = (before * d).sum(1) > 0
        off = turn * np.minimum(long, np.roll(long, 1))
        keep = ~(ahead & (off < 0.004))
        if keep.all() or keep.sum() < 3:
            break
        P = P[keep]
    d = np.roll(P, -1, 0) - P
    long = np.maximum(np.hypot(*d.T), 1e-12)
    d, a = d / long[:, None], np.roll(long, 1)
    crease = (np.roll(d, 1, 0) * d).sum(1) < SMOOTH
    step = (np.maximum(long, a) > ALIKE * np.minimum(long, a)) & (np.maximum(long, a) > 0.02 * long.sum())
    new = crease | step
    if within is None or within.is_empty():
        return max(1, int(new.sum()))
    k = np.cumsum(new) % max(1, int(new.sum()))   # which side each piece belongs to, all the way round
    mid = np.ascontiguousarray(np.vstack([P + d * (long * t)[:, None] for t in (0.2, 0.5, 0.8)]))
    there = np.asarray(within.winding_number(mid)) != 0
    return len(np.unique(np.tile(k, 3)[there]))


def untidy(films):
    """Points for films and specks. Ten of them are a flaw; whether two walls graze each other in fifty or in a hundred hardly matters"""
    return 5 * float(np.log2(max(1.0, films / 8)))


def allowed(part):
    """As many faces may be made for a part that has so many: the counts differ a little where edges are rounded"""
    return 1.1 * part + 3


def amiss(part, made, films=0, edges=0, whole=False):
    """Points for a number of faces that is not that of the part. Twice as many cost as much as thirty percent of the surface. Too few
    are a sign as well: then something small is missing, which covers next to nothing of the surface. whole: right everywhere,
    so nothing can be missing (a thread, say, has no faces here), and what is left as thin as a hair is so in the simulation only.
    edges: roundings and bevels that are not in the count"""
    more = 30 * float(np.log2(max(1.0, made / allowed(part))))
    return more if whole else more + 15 * float(np.log2(max(1.0, (0.85 * part - 3) / max(1, made + edges)))) + untidy(films)


_part, _small = {}, {}                            # the original is counted once


def small(m):
    A = areas(m)
    return int((A < SPECK * A.sum()).sum())


def shape(m, made, solid, feats):
    """What a person sees at once: faces of the part and of what was made, joined pieces, and how much of it the first step is"""
    from .verify import simulate
    key = (len(m.F), round(float(m.area.sum()), 6), round(float(m.volume), 6))
    if key not in _part:
        _part[key] = m.faces if hasattr(m, "faces") else of_part(m)
        _small[key] = small(m)
    adds = [f for f in feats if f.get("op") in ("new", "join") and "of" not in f and f["type"] not in ("fillet", "chamfer")]
    shares = [0.0]
    for f in adds[:12]:
        try:
            one = simulate([dict(f, body=0, op="new")], 1)[0]
            shares.append(float((one ^ solid).volume() / max(solid.volume(), 1e-9)))
        except (ValueError, RuntimeError, IndexError, KeyError):
            shares.append(0.0)
    twice = 2 if any(f["type"] == "mirror" and f.get("whole") for f in feats) else 1          # every step of a half counts for both
    shares = [min(1.0, twice * s) for s in shares]
    share = shares[1] if len(shares) > 1 else 0.0
    A, thick = sized(made, solid)
    bare, A = int((~thick).sum()), A[thick]
    real, specks = told(A, _small[key])
    films, k = bare + specks, next((i for i, f in enumerate(feats) if f["type"] == "shell" and "normals" in f), None)
    if k:
        # a Shell gives every face that stays one on the inside. In the simulation that inside runs through itself along tight
        # roundings and is in pieces; what those pieces are is known, and comes off again
        try:
            before, after = (of_solid(simulate(feats[:i], 1)[0]) for i in (k, k + 1))
            real, films = max(1, len(A) - after + 2 * before - len(feats[k]["open_faces"])), 0
        except (ValueError, RuntimeError, IndexError):
            pass
    from .shells import lumps
    return dict(part=_part[key], made=real, films=films, lumps=lumps(solid), edges=twice * sum(len(f.get("edges", [])) for f in feats if f["type"] in ("fillet", "chamfer")), pieces=sum(f.get("op") in ("new", "join") and "of" not in f and not f.get("mark") for f in feats), first=round(share, 3), biggest=round(max(shares), 3))
