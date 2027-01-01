"""What Fusion's Shell does to any body: every face moved inwards by the same thickness, sharp corners kept."""
import numpy as np
from . import air
from .mesh import Mesh

FAR = 1.0                                         # mm by which the hollow sticks out of an open face


def facets(b, fine=0.02):
    """The solid with few flat faces"""
    g = (b.simplify(fine) if fine else b).to_mesh64()
    return Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))


def openings(b, t, opens):
    """Which of these flat faces are really there on the solid b, and big enough to look into the hollow? Something may
    have been cut off since they were chosen. -> [(index, a point well on the face)]"""
    out = []
    for i, (p, n) in enumerate(opens):
        n, p = np.asarray(n, float), np.asarray(p, float)
        o = float(p @ n)
        u, v = air.frame(n)
        c = b.transform(np.c_[np.array([u, v, n]), np.zeros(3)].astype(float)).slice(o - 1e-3)
        best = None
        for q in c.decompose():
            if q.offset(-t).is_empty():
                continue
            P = max((np.asarray(r, float) for r in q.to_polygons()), key=lambda r: len(r) and abs(np.dot(r[:, 0], np.roll(r[:, 1], -1)) - np.dot(r[:, 1], np.roll(r[:, 0], -1))))
            k = int(np.argmax(np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)))      # beside the middle of its longest edge
            a, e = P[k], P[(k + 1) % len(P)] - P[k]
            w = a + e / 2 + 0.3 * t * np.array([-e[1], e[0]]) / np.hypot(*e)
            x = w[0] * u + w[1] * v + o * n
            d = float(np.linalg.norm(x - p))
            if best is None or d < best[0]:
                best = d, x
        if best:
            out.append((i, best[1]))
    return out


def within(b, t, opens=()):
    """The hollow a shell of thickness t leaves in the solid b. opens: [(point, outward normal)] of flat faces that go.
    -> solid that reaches a little way out of the open faces"""
    import manifold3d as md
    b0 = b
    for p, n in opens:                            # lengthen the body beyond an open face, so that the hollow runs out there
        n = np.asarray(n, float)
        o = float(np.asarray(p, float) @ n)
        u, v = air.frame(n)
        c = b0.transform(np.c_[np.array([u, v, n]), np.zeros(3)]).slice(o - 1e-3)
        b = b + air.prism(c, n, o - 2e-3, o + t + FAR)
    m = facets(b)
    for rough in (0.03, 0.05, 0.08):              # a slab for every facet: many thousands of them take all the memory there is
        if len(m.F) <= 5000:
            break
        c = b.simplify(rough)
        if not c.is_empty() and abs(c.volume() - b.volume()) < 2e-3 * abs(b.volume()):
            m = facets(c)
    if len(m.F) > 12000:
        raise RuntimeError("too many facets to hollow it out")
    tops = [(np.asarray(n, float), float(np.asarray(p, float) @ np.asarray(n, float)) + t + FAR) for p, n in opens]
    skip = np.zeros(len(m.F), bool)
    for n, o in tops:
        skip |= (m.N @ n > 1 - 1e-6) & (np.abs(m.V[m.F[:, 0]] @ n - o) < 1e-2)
    T, N = m.V[m.F], m.N
    slabs = []

    def add(points):
        q = md.Manifold.hull_points(points)
        if q.status() == md.Error.NoError and not q.is_empty() and q.volume() > 1e-9:
            slabs.append(q)
    for tri, n, s, a in zip(T, N, skip, m.area):
        if not s and a > 1e-9:
            add(np.vstack([tri + 0.02 * n, tri - t * n]))
    # where two faces meet in a hollow corner their slabs leave a wedge open; a shell fills it up to the mitre
    tw = m.twin
    for h in np.nonzero((tw > np.arange(len(tw))) & (tw >= 0))[0]:
        f, g = h // 3, tw[h] // 3
        c = float(N[f] @ N[g])
        if skip[f] or skip[g] or c > 1 - 1e-5 or c < -0.99:
            continue
        a, e = m.V[m.F[f][h % 3]], m.V[m.F[f][(h % 3 + 1) % 3]]
        if (np.cross(N[f], N[g]) @ (e - a)) > 0:  # bulges out: the slabs overlap by themselves
            continue
        w = -(N[f] + N[g]) / (1 + c) * t
        add(np.vstack([[a, e], [a, e] + w, [a, e] - t * N[f], [a, e] - t * N[g]]))
    wall = md.Manifold.batch_boolean(slabs, md.OpType.Add)
    c = [q for q in (b - wall).decompose() if q.volume() > 1e-6 * abs(b0.volume())]
    return md.Manifold.batch_boolean(c, md.OpType.Add) if c else md.Manifold()


def wall(m, n=1200):
    """(thickness, share of the surface): the distance at which most of the surface has its other side"""
    from .verify import closest, sample
    P, f = sample(m, n, np.random.default_rng(0))
    N, hit = m.N[f], np.full(n, np.nan)
    steps = np.arange(0.4, max(0.8, min(8.0, 0.12 * m.diag)), 0.1)
    for t in steps:
        k = np.flatnonzero(np.isnan(hit))
        if not len(k):
            break
        d, g = closest(P[k] - t * N[k], m)[:2]
        hit[k[(d < 0.07) & ((m.N[g] * N[k]).sum(1) < -0.8)]] = t
    hit = hit[~np.isnan(hit)]
    if len(hit) < 20:
        return 0.0, 0.0
    c = [np.abs(hit - t) < 0.11 for t in steps]
    k = max(range(len(c)), key=lambda i: c[i].sum())
    # exactly: where the line straight in from each of these points comes out again
    d = closest(P - (steps[k] + 0.3) * N, m)[0]
    d = (steps[k] + 0.3 - d)[np.abs(d - 0.3) < 0.12]
    t = float(np.median(d)) if len(d) > 20 else float(steps[k])
    t = next((round(t, q) for q, w in ((1, 0.03), (2, 0.006)) if abs(round(t, q) - t) < w), t)
    return t, float(c[k].sum() / n)


def few_facets(b, most=5000):
    m = facets(b)
    for rough in (0.03, 0.05, 0.08):
        if len(m.F) <= most:
            break
        c = b.simplify(rough)
        if not c.is_empty() and abs(c.volume() - b.volume()) < 2e-3 * abs(b.volume()):
            m = facets(c)
    return m


def gaps(b, part, t):
    """Faces of the solid b where the part has no surface at all: there one looks into its hollow -> [(a point on it, the normal there)]"""
    from . import faces
    from .verify import closest
    m = few_facets(b)
    face, C = faces.label(m), m.V[m.F].mean(1)
    far = closest(C, part)[0] > max(0.3, 0.2 * t)
    out = []
    for k in range(face.max() + 1):
        on = face == k
        area = m.area[on].sum()
        if area > 4 * t * t and m.area[on & far].sum() > 0.6 * area:
            i = np.flatnonzero(on & far)
            i = i[np.argmax(m.area[i])]
            out.append((C[i].tolist(), m.N[i].tolist()))
    return out


def moved(m, by, idle):
    """Every facet of the mesh moved along its normal by so much (one number for each), its corners to where the facets beside them
    meet then -> Mesh, or None where that turns too much of it inside out. idle: facets that have no say in it, as those of a step
    of a few hundredths between two lofts: it would push what lies beside it along by the whole thickness"""
    n, v = len(m.V), m.F.ravel()
    T = m.V[m.F]
    e1, e2 = np.roll(T, -1, 1) - T, np.roll(T, 1, 1) - T
    c = (e1 * e2).sum(2) / np.maximum(np.linalg.norm(e1, axis=2) * np.linalg.norm(e2, axis=2), 1e-300)
    w = np.arccos(np.clip(c, -1, 1))              # by the angle it takes up at the corner
    w = np.where(idle[:, None], 1e-6 * w, w).ravel()
    N, c = np.repeat(m.N, 3, 0), np.repeat(by, 3)
    A, r = np.zeros((n, 3, 3)), np.zeros((n, 3))
    np.add.at(A, v, w[:, None, None] * N[:, :, None] * N[:, None])
    np.add.at(r, v, (w * c)[:, None] * N)
    L, U = np.linalg.eigh(A)
    keep = L > 0.01 * np.maximum(L[:, -1:], 1e-12)                    # a crease of less than ten degrees is a curve
    d = np.einsum("nij,nj->ni", U, np.where(keep, 1 / np.where(keep, L, 1.0), 0.0) * np.einsum("nji,nj->ni", U, r))
    far = np.linalg.norm(d, axis=1) / (4 * np.abs(by).max())          # a very sharp corner would fly off
    d /= np.maximum(far, 1.0)[:, None]
    out = Mesh(m.V + d, m.F)
    turned = ((out.N * m.N).sum(1) < 0) & ~idle
    return None if out.area[turned].sum() > 0.04 * out.area.sum() else out


_hollows = {}
FINE = 0, 3e-3, 1e-2                                 # mm; how much of the outside may go for even facets


def scooped(b, t, opens):
    """The same as within() for open faces of any shape, also curved ones. opens: [(a point on the face, the normal there)]"""
    import manifold3d as md
    from . import faces
    from .verify import closest
    key = b.num_tri(), round(b.volume(), 4), round(t, 4), tuple(np.round(np.array(opens, float), 2).ravel())
    if key in _hollows:                           # the same body is simulated many times over
        return _hollows[key]
    if len(_hollows) > 20:
        _hollows.clear()
    def away(m):
        """The facets of the open faces"""
        face, gone = faces.label(m), np.zeros(len(m.F), bool)
        for p, n in opens:
            on = np.flatnonzero(m.N @ np.asarray(n, float) > 0.8)
            if len(on):
                k = face[on[closest(np.array([p], float), Mesh(m.V, m.F[on]))[1][0]]]
                gone |= face == k if k >= 0 else False
        return gone
    for fine, strict in [(q, s) for s in (True, False) for q in FINE]:       # with the facets as they are the inside is as even as the outside
        m = facets(b, fine)
        inner = moved(m, np.where(away(m), FAR, -t), np.zeros(len(m.F), bool) if strict else faces.label(m, hair=0.3) < 0)
        if inner is not None:
            q = md.Manifold(md.Mesh64(vert_properties=inner.V, tri_verts=inner.F.astype(np.uint64)))
            if q.status() == md.Error.NoError and q.volume() > 0:
                _hollows[key] = q
                return q
    m = few_facets(b)
    if len(m.F) > 12000:
        raise RuntimeError("too many facets to hollow it out")
    gone = away(m)
    T, slabs, outside = m.V[m.F], [], []

    def add(to, points):
        q = md.Manifold.hull_points(points)
        if q.status() == md.Error.NoError and not q.is_empty() and q.volume() > 1e-9:
            to.append(q)
    for tri, n, g, a in zip(T, m.N, gone, m.area):
        if a > 1e-9:
            add(outside if g else slabs, np.vstack([tri - 0.02 * n, tri + FAR * n]) if g else np.vstack([tri + 0.02 * n, tri - t * n]))
    tw = m.twin
    for h in np.nonzero((tw > np.arange(len(tw))) & (tw >= 0))[0]:
        f, g = h // 3, tw[h] // 3
        a, e = m.V[m.F[f][h % 3]], m.V[m.F[f][(h % 3 + 1) % 3]]
        if gone[f] != gone[g]:                    # the wall goes straight on past its rim, however it leans
            w, way = (g, a - e) if gone[f] else (f, e - a)
            d = np.cross(way, m.N[w])
            d *= (1.5 * t + FAR) / max(np.linalg.norm(d), 1e-12)
            add(slabs, np.vstack([[a, e, a + d, e + d], np.array([a, e, a + d, e + d]) - t * m.N[w]]))
            continue
        c = float(m.N[f] @ m.N[g])
        if gone[f] or c > 1 - 1e-5 or c < -0.99 or np.cross(m.N[f], m.N[g]) @ (e - a) > 0:
            continue
        w = -(m.N[f] + m.N[g]) / (1 + c) * t      # the mitre in a hollow corner
        add(slabs, np.vstack([[a, e], [a, e] + w, [a, e] - t * m.N[f], [a, e] - t * m.N[g]]))
    room = md.Manifold.batch_boolean([b] + outside, md.OpType.Add) - md.Manifold.batch_boolean(slabs, md.OpType.Add)
    c = [q for q in room.decompose() if (q ^ b).volume() > 1e-4 * abs(b.volume())]
    _hollows[key] = md.Manifold.batch_boolean(c, md.OpType.Add) if c else md.Manifold()
    return _hollows[key]
