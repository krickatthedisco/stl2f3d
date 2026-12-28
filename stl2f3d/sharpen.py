"""Take the roundings off a mesh: every point on a fillet goes to where the faces beside it would meet.

A fillet is the track of a ball that touches the two faces it joins, and a rounded corner is where the ball touches
three. So the ball at a narrow, steadily turning strip of the mesh tells which faces the strip belongs to, and its
points can be put on the edge those faces share. Small radii go first; what is left of the bigger ones is a plain
strip between two faces by then. The sharp mesh has far fewer faces and is much easier to explain; the fillets are
found again afterwards by comparing the two (see unrounded.py).
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .mesh import Mesh, _drop_degenerate, _weld


TELL = None                                       # a dict here collects what level() saw, for looking into it
SMOOTH = np.radians(42)                           # between two facets of one rounding


def groups(n, a, b):
    return connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)[1]


def nearest(X, T):
    """Closest point on any of the triangles T for each of X -> distance, point, which triangle"""
    A, E, G = T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    n = np.cross(E, G)
    nn = np.maximum((n * n).sum(1), 1e-300)
    best, at, tri = np.full(len(X), np.inf), np.zeros((len(X), 3)), np.zeros(len(X), int)
    step = max(1, 400000 // max(1, len(T)))
    for i in range(0, len(X), step):
        x = X[i:i + step, None]
        d = x - A
        v, w = (np.cross(d, G) * n).sum(2) / nn, (np.cross(E, d) * n).sum(2) / nn
        inside = (v >= 0) & (w >= 0) & (v + w <= 1)
        q = np.where(inside[..., None], A + v[..., None] * E + w[..., None] * G, 0)
        D = np.where(inside, ((x - q) ** 2).sum(2), np.inf)
        for p, r in ((T[:, 0], T[:, 1]), (T[:, 1], T[:, 2]), (T[:, 2], T[:, 0])):
            e = r - p
            s = np.clip(((x - p) * e).sum(2) / np.maximum((e * e).sum(1), 1e-300), 0, 1)
            c = p + s[..., None] * e
            k = ((x - c) ** 2).sum(2)
            closer = k < D
            D, q = np.where(closer, k, D), np.where(closer[..., None], c, q)
        j = D.argmin(1)
        r = np.arange(len(j))
        best[i:i + step], at[i:i + step], tri[i:i + step] = np.sqrt(D[r, j]), q[r, j], j
    return best, at, tri


class Patch:
    """The triangles of one face, for asking where the nearest point on it is."""

    def __init__(self, T):
        self.T = T
        self.m = Mesh(T.reshape(-1, 3), np.arange(3 * len(T)).reshape(-1, 3)) if len(T) > 60 else None

    def nearest(self, X):
        if self.m is None or len(X) < 20:
            return nearest(X, self.T)
        from .verify import closest
        tri = np.asarray(closest(X, self.m)[1])
        A, B, C = self.T[tri, 0], self.T[tri, 1], self.T[tri, 2]
        E, G, d = B - A, C - A, X - A
        n = np.cross(E, G)
        nn = np.maximum((n * n).sum(1), 1e-300)
        v, w = (np.cross(d, G) * n).sum(1) / nn, (np.cross(E, d) * n).sum(1) / nn
        inside = (v >= 0) & (w >= 0) & (v + w <= 1)
        q = np.where(inside[:, None], A + v[:, None] * E + w[:, None] * G, 0)
        D = np.where(inside, ((X - q) ** 2).sum(1), np.inf)
        for a, b in ((A, B), (B, C), (C, A)):
            e = b - a
            t = np.clip(((X - a) * e).sum(1) / np.maximum((e * e).sum(1), 1e-300), 0, 1)
            c = a + t[:, None] * e
            k = ((X - c) ** 2).sum(1)
            D, q = np.where(k < D, k, D), np.where((k < D)[:, None], c, q)
        return np.sqrt(D), q, tri


class Facets:
    """The mesh as flat facets, with the edges between them."""

    def __init__(self, m, tol):
        tw = m.twin
        h = np.nonzero(tw > np.arange(len(tw)))[0]
        a, b = h // 3, tw[h] // 3
        P, Q = m.V[m.F.reshape(-1)[h]], m.V[m.F[:, [1, 2, 0]].reshape(-1)[h]]
        ang = np.arctan2(np.linalg.norm(np.cross(m.N[a], m.N[b]), axis=1), (m.N[a] * m.N[b]).sum(1))
        off = np.abs(((m.V[m.F[b]] - P[:, None]) * m.N[a][:, None]).sum(2)).max(1)
        off = np.maximum(off, np.abs(((m.V[m.F[a]] - P[:, None]) * m.N[b][:, None]).sum(2)).max(1))
        thin = np.minimum(m.area[a], m.area[b]) < 1e-9
        flat = (off < tol) & (ang < 0.02) | thin
        self.of = groups(len(m.F), a[flat], b[flat])
        n = self.n = self.of.max() + 1
        self.area = np.bincount(self.of, m.area, n)
        N = np.stack([np.bincount(self.of, m.area * m.N[:, k], n) for k in range(3)], 1)
        self.N = N / np.maximum(np.linalg.norm(N, axis=1), 1e-300)[:, None]
        G = m.V[m.F].mean(1)
        self.G = np.stack([np.bincount(self.of, m.area * G[:, k], n) for k in range(3)], 1) / np.maximum(self.area, 1e-300)[:, None]
        a, b = self.of[a], self.of[b]
        k = a != b
        a, b, L = a[k], b[k], np.linalg.norm(Q - P, axis=1)[k]
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        key, inv = np.unique(lo * n + hi, return_inverse=True)
        self.a, self.b = key // n, key % n        # neighbours, once each
        self.L = np.maximum(np.bincount(inv, L, len(key)), 1e-9)
        na, nb = self.N[self.a], self.N[self.b]
        self.ang = np.arctan2(np.linalg.norm(np.cross(na, nb), axis=1), (na * nb).sum(1))
        self.out = ((self.G[self.b] - self.G[self.a]) * (na - nb)).sum(1) < 0     # an outside edge?


def radii(f):
    """Facets that are one step of a rounding -> its radius and side for each (nan: not one)"""
    ha, hb = f.area[f.a] / f.L, f.area[f.b] / f.L
    e = (f.ang > 0.004) & (f.ang < SMOOTH)
    rho = np.minimum(ha, hb) / np.maximum(f.ang, 1e-9)
    r, s = np.full(f.n, np.nan), np.zeros(f.n)
    best = np.full(f.n, -1.0)
    for i, h, o in ((f.a, ha, hb), (f.b, hb, ha)):
        k = np.nonzero(e & (h <= 1.8 * o))[0]
        k = k[np.argsort(f.L[k] / np.sqrt(np.maximum(f.area[i[k]], 1e-300)), kind="stable")]
        w = f.L[k] / np.sqrt(np.maximum(f.area[i[k]], 1e-300))
        better = w > best[i[k]]                   # the longest edge tells best; sorted, so the last one stays
        best[i[k][better]] = w[better]
        r[i[k][better]], s[i[k][better]] = rho[k][better], np.where(f.out[k][better], 1.0, -1.0)
    return r, s


def common(f, r, least, most):
    """The radii that cover the most surface, small ones first, and the one that most edges have."""
    k = np.isfinite(r) & (r > least) & (r < most)
    if k.sum() < 8:
        return [], 0.0
    x, w = np.log(r[k]), f.area[k] / f.area[k].sum()
    grid = np.arange(x.min(), x.max() + 0.05, 0.05)
    W = (w * np.exp(-((grid[:, None] - x) / 0.08) ** 2)).sum(1)
    out = []
    for i in np.argsort(-W):
        if W[i] < 0.04 or len(out) == 6:
            break
        if all(abs(grid[i] - q) > 0.4 for q in out):
            out.append(grid[i])
    out = sorted(float(np.exp(q)) for q in out)
    along = [(w * np.exp(-((np.log(q) - x) / 0.12) ** 2)).sum() / q for q in out]      # area over radius goes with the length
    return out, out[int(np.argmax(along))] if out else 0.0


def settle(A, b, firm):
    """Shortest step onto all of these planes; the firm ones count first."""
    if not firm.any() or firm.all():
        return np.linalg.lstsq(A, b, rcond=0.03 if firm.all() else 0.12)[0]
    dx = np.linalg.lstsq(A[firm], b[firm], rcond=0.03)[0]
    _, s, W = np.linalg.svd(A[firm])
    free = W[(s > 0.03 * s[0]).sum():]            # directions that leave the firm ones alone
    if not len(free):
        return dx
    B = A[~firm] @ free.T
    keep = np.linalg.norm(B, axis=1) > 0.12
    if not keep.any():
        return dx
    return dx + free.T @ np.linalg.lstsq(B[keep], (b[~firm] - A[~firm] @ dx)[keep], rcond=0.12)[0]


def level(m, tol, upto, log=lambda s: None, least=0.0):
    """Remove the roundings of up to this radius -> new points, how much area went.
    least: narrower facets than this are leftovers, not roundings of their own"""
    from .verify import closest
    f = Facets(m, tol)
    r, s = radii(f)
    tight = np.nan_to_num(r, nan=9e99) <= upto
    if not tight.any():
        return None
    ha, hb = f.area[f.a] / f.L, f.area[f.b] / f.L
    alike = np.maximum(ha, hb) < 1.8 * np.minimum(ha, hb)
    rho = np.minimum(ha, hb) / np.maximum(f.ang, 1e-9)
    # bigger roundings stay whole, but apart from the flat faces they run into
    level_ = (f.ang < 0.01) | alike & (f.ang < SMOOTH) & (rho > upto)
    unsure = tight & (np.nan_to_num(r) < least)
    for _ in range(8):
        k = level_ & ~tight[f.a] & ~tight[f.b]
        face = groups(f.n, f.a[k], f.b[k])
        # a face is wide compared with the rounding; narrow leftovers between its facets are part of it
        n = face.max() + 1
        area, rim, soft = np.bincount(face, f.area, n), np.zeros(n), np.zeros(n)
        for i, o in ((f.a, f.b), (f.b, f.a)):
            k = face[i] != face[o]
            rim += np.bincount(face[i[k]], f.L[k], n)
            k &= tight[o] & (f.ang < SMOOTH)
            soft += np.bincount(face[i[k]], f.L[k], n)
        weak = (2 * area < 0.45 * upto * rim) & (soft > 0.3 * rim)
        k = weak[face] & ~tight
        if not k.any():
            break
        tight |= k
        unsure |= k
    face[tight] = -1
    T = m.V[m.F]
    tris = {}
    for i, q in enumerate(face[f.of]):
        if q >= 0:
            tris.setdefault(q, []).append(i)
    tris = {q: np.array(v) for q, v in tris.items()}
    box = {q: (T[v].reshape(-1, 3).min(0), T[v].reshape(-1, 3).max(0)) for q, v in tris.items()}
    flat, patches = {}, {}

    def patch_of(q):
        if q not in patches:
            patches[q] = Patch(T[tris[q]])
        return patches[q]

    def plane(q):
        """Normal and height of a face that is flat, else None"""
        if q not in flat:
            v = tris[q]
            n = (m.area[v][:, None] * m.N[v]).sum(0)
            n = n / max(np.linalg.norm(n), 1e-300)
            h = T[v].reshape(-1, 3) @ n
            flat[q] = (n, (h.reshape(-1, 3).mean(1) * m.area[v]).sum() / max(m.area[v].sum(), 1e-300)) if np.ptp(h) < max(3 * tol, 0.01) else None
        return flat[q]
    I = np.nonzero(tight & ~unsure)[0]
    C = f.G[I] - (s[I] * r[I])[:, None] * f.N[I]
    touch = [set() for _ in range(f.n)]
    for q, v in tris.items():                     # which faces does the ball touch?
        lo, hi = box[q]
        e = 1.3 * r[I] + tol
        k = np.nonzero(((C > lo - e[:, None]) & (C < hi + e[:, None])).all(1))[0]
        if len(k) and plane(q):                   # most are flat, and most balls are nowhere near
            n, h = flat[q]
            w = (C[k] @ n - h) * -s[I[k]]
            k = k[np.abs(w - r[I[k]]) < 0.25 * r[I[k]] + tol]
        if not len(k):
            continue
        d, at, t = patch_of(q).nearest(C[k])
        n = f.N[f.of[v[t]]]
        w = (at - C[k]) / np.maximum(d, 1e-12)[:, None] * s[I[k]][:, None]
        ok = (np.abs(d - r[I[k]]) < 0.22 * r[I[k]] + tol) & ((w * n).sum(1) > 0.9)
        for i in I[k[ok]]:
            touch[i].add(q)
    around = np.bincount(f.a, f.L, f.n) + np.bincount(f.b, f.L, f.n)
    longest = np.zeros(f.n)
    for i in (f.a, f.b):
        np.maximum.at(longest, i, f.L)
    slim = longest ** 2 / np.maximum(f.area, 1e-300)
    for i in np.nonzero(tight & (slim > 5))[0]:   # one step along an edge has two faces beside it, not three
        if len(touch[i]) > 2:
            touch[i] = set()
    gone = np.array([len(q) >= 2 for q in touch])
    beside = [[] for _ in range(f.n)]
    for a, b, l in zip(f.a, f.b, f.L):
        if tight[a] and tight[b]:
            beside[a].append((b, l))
            beside[b].append((a, l))

    def follow(share, least):
        """Facets the ball does not settle go the way of the neighbours they share the longest edge with."""
        for _ in range(12):
            take = {}
            for a in np.nonzero(tight & ~gone & (slim > least))[0]:
                sets = {}
                for b, l in beside[a]:
                    if gone[b]:
                        k = frozenset(touch[b])
                        sets[k] = sets.get(k, 0) + l
                if sets:
                    k = max(sets, key=sets.get)
                    if sets[k] > share * around[a]:
                        take[a] = set(k)
            if not take:
                break
            for a, q in take.items():
                touch[a], gone[a] = q, True
    follow(0.4, 8)
    # what is left at corners belongs to all the faces of the strips around it
    k = tight[f.a] & tight[f.b] & ~gone[f.a] & ~gone[f.b]
    patch = groups(f.n, f.a[k], f.b[k])
    size, round_ = {}, {}
    for i in np.nonzero(tight & ~gone)[0]:
        size.setdefault(patch[i], []).append(i)
    for a, b in zip(np.r_[f.a, f.b], np.r_[f.b, f.a]):
        if tight[a] and not gone[a] and gone[b]:
            round_.setdefault(patch[a], set()).update(touch[b])
    for p, q in size.items():
        got = round_.get(p, set()).union(*[touch[i] for i in q])
        if len(got) >= 3 and np.ptp(f.G[q], axis=0).max() < 4 * upto:
            for i in q:
                touch[i], gone[i] = got, True
    follow(0.3, 0)
    if not gone.any():
        return None
    if TELL is not None:
        TELL.update(f=f, tight=tight, gone=gone, touch=touch, r=r, face=face)
    # what is not taken off is a face by itself, and its points stay on it
    k = tight[f.a] & tight[f.b] & ~gone[f.a] & ~gone[f.b]
    own = groups(f.n, f.a[k], f.b[k]) + f.n
    for i in np.nonzero(tight & ~gone)[0]:
        face[i] = own[i]
    for i, q in enumerate(face[f.of]):
        if q >= f.n:
            tris.setdefault(q, []).append(i)
    tris = {q: np.asarray(v) for q, v in tris.items()}
    belongs, on = [set() for _ in range(len(m.V))], [set() for _ in range(len(m.V))]
    moves = np.zeros(len(m.V), bool)
    for t, F in zip(f.of, m.F):
        for v in F:
            if gone[t]:
                belongs[v] |= touch[t]
                moves[v] = True
            else:
                belongs[v].add(face[t])
                on[v].add(face[t])
    X = m.V.copy()
    todo = np.nonzero(moves)[0]
    lists = [sorted(belongs[v]) for v in todo]
    busy, age = np.ones(len(todo), bool), np.zeros(len(todo), int)
    alike = {}                                    # points on the same flat faces are solved together, in one step
    for i, l in enumerate(lists):
        if all(plane(q) for q in l):
            alike.setdefault((tuple(l), frozenset(on[todo[i]])), []).append(i)
    for (l, o), i in alike.items():
        i = np.array(i)
        A, h = np.array([flat[q][0] for q in l]), np.array([flat[q][1] for q in l])
        firm = np.array([q in o for q in l])
        M = np.array([settle(A, e, firm) for e in np.eye(len(l))])
        x = X[todo[i]]
        x = x - (x @ A.T - h) @ M
        fits = (np.abs(x @ A.T - h).max(1) <= 5 * tol) | (len(l) < 3)
        X[todo[i[fits]]] = x[fits]
        busy[i[fits]] = False
    for turn in range(30 if busy.any() else 0):
        J, D, rows, want = [[] for _ in todo], [[] for _ in todo], [[] for _ in todo], {}
        for i in np.nonzero(busy)[0]:
            for q in lists[i]:
                want.setdefault(q, []).append(i)
        for q, i in want.items():
            if plane(q):
                n, h = flat[q]
                n, z = np.broadcast_to(n, (len(i), 3)), X[todo[i]] @ n - h
            else:
                _, at, t = patch_of(q).nearest(X[todo[i]])
                n = f.N[f.of[tris[q][t]]]
                z = ((X[todo[i]] - at) * n).sum(1)
            for j, a, b in zip(i, n, z):
                J[j].append(a)
                D[j].append(b)
                rows[j].append(q)
        for j in np.nonzero(busy)[0]:
            v = todo[j]
            A, b = np.array(J[j]), np.array(D[j])
            lists[j] = rows[j]
            firm = np.array([q in on[v] for q in lists[j]])
            dx = settle(A, b, firm)
            age[j] += 1
            if age[j] > 3 and len(b) > 2 and np.abs(b).max() > 5 * tol and not (firm.all() and age[j] < 25):
                # they do not all meet: the one furthest from where the point was does not belong here
                far = [np.linalg.norm(m.V[v] @ flat[q][0] - flat[q][1]) if plane(q) else abs(z) for q, z in zip(lists[j], b)]
                far = np.where(firm, -1.0, far) if not firm.all() else np.array(far)
                lists[j] = [q for i, q in enumerate(lists[j]) if i != int(np.argmax(far))]
                X[v], age[j] = m.V[v], 0
                continue
            X[v] -= dx
            busy[j] = np.abs(dx).max() > 1e-6 or age[j] < 4 and np.abs(b).max() > 5 * tol
        if not busy.any():
            break
    # an edge stands off its rounding by less than the radius, unless it is very sharp
    away = np.zeros(len(X), bool)
    away[todo] = (closest(X[todo], m)[0] > 0.9 * upto + tol) | (np.linalg.norm(X[todo] - m.V[todo], axis=1) > 2.5 * upto)
    X[away] = m.V[away]
    if TELL is not None:
        TELL.update(X=X, on=on, belongs=belongs, moves=moves, away=away, tris=tris, plane=plane)
    new = solid(X, m.F, tol)
    if new is not None:                           # every face has to be where it was
        i = np.nonzero(~gone[f.of] & (m.area > 1e-6))[0]
        lost = closest(T[i].mean(1), new)[0] > max(5 * tol, 0.02)
        if m.area[i[lost]].sum() > 0.03 * m.area.sum():
            log("  %.1f%% of the faces moved" % (100 * m.area[i[lost]].sum() / m.area.sum()))
            new = None
    k = gone & ~unsure
    return new, f.area[gone].sum(), float(np.median(r[k])) if k.any() else 0.0


def solid(V, F, tol):
    """A clean closed mesh from one whose strips have been squeezed flat, or None"""
    import manifold3d as md
    b = md.Manifold(md.Mesh64(vert_properties=V, tri_verts=F.astype(np.uint64)))
    if b.status() != md.Error.NoError or b.is_empty():
        return None
    spare = None
    for rough in (0.005, 0.01, 0.02, 0.05):
        q = b.simplify(rough)
        parts = q.decompose()                     # crumbs from folded corners
        if len(parts) > 1:
            q = max(parts, key=lambda p: p.volume())
            if q.volume() < 0.98 * b.volume():
                return None
        g = q.to_mesh64()
        W, G = np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int)
        for eps in (tol / 10, tol / 100):
            m = Mesh(*unfolded(*_weld(W[G], eps)))
            if len(m.F) and (m.twin >= 0).all():
                return m
        spare = spare or Mesh(W, G)               # closed as well, but some edges lie on each other
    return spare if spare is not None and (spare.twin >= 0).all() else None


def unfolded(V, F):
    """Without triangles that lie back to back"""
    F = _drop_degenerate(F)
    by = np.argsort(F, 1)
    side = np.where((by[:, 1] - by[:, 0]) % 3 == 1, 1, -1)
    _, k = np.unique(np.sort(F, 1), axis=0, return_inverse=True)
    k = k.reshape(-1)
    total = np.bincount(k, side)
    keep = total[k] * side > 0
    return V, F[keep]


def sharpen(m, tol, every=False, log=lambda s: None):
    """-> the mesh without its roundings, the largest radius taken off; or None if there are none to speak of.
    every: the radii above the most common one as well"""
    f = Facets(m, tol)
    steps, main = common(f, radii(f)[0], 8 * tol, 0.12 * m.diag)
    steps = [1.45 * x for x in steps if every or x <= main]
    log("  radii " + " ".join("%.3g" % (x / 1.45) for x in steps))
    now, gone, done = m, 0.0, 0.0
    for upto in steps:
        got = level(now, tol, upto, log, 0.6 * done)
        if got is None:
            continue
        new, area, med = got
        if med < 0.4 * upto:                      # only leftovers
            continue
        if new is None or abs(new.volume - now.volume) > 0.12 * m.volume:
            log("  radius up to %.3g: not possible" % upto)
            continue
        log("  radius up to %.3g (%.3g): %d -> %d triangles, volume %.5g -> %.5g" % (upto, med, len(now.F), len(new.F), now.volume, new.volume))
        now, gone, done = new, gone + area, upto
    return (now, done, gone / m.area.sum()) if now is not m else None
