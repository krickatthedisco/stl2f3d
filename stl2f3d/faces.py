"""How many faces a part has, counted the same way for the original and for what was rebuilt, and how a history begins.

A flat face is what lies in one plane and hangs together. Everything that bends without a crease is one round face: its
facets are strips of about equal width, or small, while a flat face that runs smoothly into them is much wider."""
import numpy as np

FLAT, SMOOTH, ALIKE = np.cos(np.radians(0.4)), np.cos(np.radians(24)), 2.6
GENTLE = np.cos(np.radians(0.8))                  # where a curve changes from left to right it is all but straight: no edge there
HAIR = 0.03                                       # mm: steps between walls that are meant to be one
FILM = 0.08                                       # mm: thinner than this is nothing anybody drew


def across(m, patch, N, of, along, turns=24):
    """Extent of the flat pieces `of`, in their own planes and square to the directions `along`"""
    k = len(N)
    u = np.cross(N, np.eye(3)[np.abs(N).argmin(1)])
    u /= np.maximum(np.linalg.norm(u, axis=1), 1e-12)[:, None]
    v = np.cross(N, u)
    X, own = m.V[m.F.ravel()], np.repeat(patch, 3)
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
    along = np.cross(N[p], N[q])
    a, b = across(m, patch, N, p, along), across(m, patch, N, q, along)
    same = (level > gentle) | (np.maximum(a, b) < ALIKE * np.maximum(np.minimum(a, b), 1e-12))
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


def count(m, solid=None, gentle=GENTLE):
    """solid: the same as a body made in the simulation. There a circle has corners, and where a cut ends just at a round wall a film
    of a few hundredths is left that Fusion does not know: faces with next to nothing behind them do not count"""
    if not len(m.F):
        return 0
    face = label(m, gentle=gentle)
    n = int(face.max()) + 1
    if n < 1:
        return 0
    area = np.bincount(face + 1, weights=m.area, minlength=n + 1)[1:]
    real = area > 0
    if solid is not None:
        behind = np.asarray(solid.winding_number(np.ascontiguousarray(m.V[m.F].mean(1) - FILM * m.N))) != 0
        real &= np.bincount(face + 1, weights=m.area * behind, minlength=n + 1)[1:] > 0.5 * area
    return int(real.sum())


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


def allowed(part):
    """As many faces may be made for a part that has so many: the counts differ a little where edges are rounded"""
    return 1.1 * part + 3


_part = {}                                        # the original is counted once


def shape(m, made, solid, feats):
    """What a person sees at once: faces of the part and of what was made, joined pieces, and how much of it the first step is"""
    from .verify import simulate
    key = (len(m.F), round(float(m.area.sum()), 6), round(float(m.volume), 6))
    if key not in _part:
        _part[key] = m.faces if hasattr(m, "faces") else of_part(m)
    adds = [f for f in feats if f.get("op") in ("new", "join") and "of" not in f and f["type"] not in ("fillet", "chamfer")]
    shares = [0.0]
    for f in adds[:12]:
        try:
            one = simulate([dict(f, body=0, op="new")], 1)[0]
            shares.append(float((one ^ solid).volume() / max(solid.volume(), 1e-9)))
        except (ValueError, RuntimeError, IndexError, KeyError):
            shares.append(0.0)
    share = shares[1] if len(shares) > 1 else 0.0
    real = count(made, solid)
    return dict(part=_part[key], made=real, films=max(0, count(made) - real), edges=sum(len(f.get("edges", [])) for f in feats if f["type"] in ("fillet", "chamfer")), pieces=sum(f.get("op") in ("new", "join") and "of" not in f and not f.get("mark") for f in feats), first=round(share, 3), biggest=round(max(shares), 3))
