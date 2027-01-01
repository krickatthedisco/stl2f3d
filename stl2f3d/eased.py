"""An outline only has to be exact where it makes a face of the part.

A plate that meets a tube is drawn on into the tube, and a cut that leaves the part goes on into the open: nobody traces the
line in which two bodies meet. Traced it would be off by a few hundredths as well, and leave a sliver of a face all along it."""
import numpy as np

from . import air
from .mesh import area2, frame
from .retell import shadow

CLOSE = 0.08                                      # mm beside an edge where it is looked what lies there
WIDE = 0.05                                       # as far off an outline may be


def inside(X, polys):
    """Which of these points lie in a cross-section (even-odd)"""
    X = np.asarray(X, float)
    odd = np.zeros(len(X), bool)
    for p in polys:
        a = np.asarray(p, float)
        b = np.roll(a, -1, axis=0)
        for k in range(0, len(a), 400):
            A, B = a[k:k + 400], b[k:k + 400]
            over = (A[:, 1] > X[:, 1:2]) != (B[:, 1] > X[:, 1:2])
            dy = B[:, 1] - A[:, 1]
            x = A[:, 0] + (X[:, 1:2] - A[:, 1]) / np.where(dy == 0, 1, dy) * (B[:, 0] - A[:, 0])
            odd ^= ((over & (X[:, :1] < x)).sum(1) % 2).astype(bool)
    return odd


def matters(op, c, d, l0, l1, H, b, more):
    """Where an outline drawn along d must not go, and where it is needed. Everywhere else it changes nothing: there the body is
    solid already from one end of a bar to the other, or for a cut, there is nothing but air"""
    import manifold3d as md
    x0, y0, x1, y1 = c.bounds()
    e = min(0.05, 0.1 * (l1 - l0))
    R = md.CrossSection.square((x1 - x0 + 2 * more, y1 - y0 + 2 * more)).translate((x0 - more, y0 - more))
    slab = air.prism(R, d, l0 + e, l1 - e)

    def seen(M):
        if M.is_empty():
            return md.CrossSection()
        return shadow(M, d)[0].simplify(2e-3).offset(-0.03, md.JoinType.Miter, 2.0).offset(0.03, md.JoinType.Miter, 2.0)
    return (seen(slab - b), seen(slab - H)) if op == "join" else (seen(slab ^ b), seen(slab ^ H))


def ray(p, s, q, t):
    """How far along s from p, and along t from q, the two lines meet"""
    k = s[0] * t[1] - s[1] * t[0]
    if abs(k) < 1e-3:
        return None
    w = q - p
    return (w[0] * t[1] - w[1] * t[0]) / k, (w[0] * s[1] - w[1] * s[0]) / k


def heading(P, i, way, long=0.6):
    """Which way an outline runs where it arrives at corner i (way 1), or where it leaves it (way -1): over its last piece"""
    n, k, far = len(P), i, 0.0
    while far < long and abs(k - i) < n - 1:
        k -= way
        far = np.linalg.norm(P[i] - P[k % n])
        if abs(k - i) == 1 and far >= 0.3:        # one long edge says enough
            break
    s = P[i] - P[k % n]
    return s / max(1e-9, np.linalg.norm(s))


def runs(free):
    """The stretches of a closed line that are free: [(first edge, one past the last)]"""
    n = len(free)
    if free.all() or not free.any():
        return []
    start = int(np.nonzero(~free)[0][0])
    out, k = [], 0
    while k < n:
        if free[(start + k) % n]:
            j = k
            while free[(start + j) % n]:
                j += 1
            out.append((start + k, start + j))
            k = j
        k += 1
    return out


def outline(c, no, need, most):
    """The same cross-section with one stretch of it drawn plainer where nothing depends on it, or None"""
    import manifold3d as md
    slim = lambda q: q.offset(-WIDE, md.JoinType.Miter, 2.0)
    polys = [np.asarray(p, float) for p in c.simplify(4e-3).to_polygons()]
    polys = [p for p in polys if len(p) > 2]
    no_, need_ = ([np.asarray(p, float) for p in q.to_polygons()] for q in (no, need))
    shut, must = slim(no), slim(need) ^ c
    wrong = lambda q: ((q - c) ^ shut).area() + (must - q).area()
    beside = None
    for n_th, P in enumerate(polys):
        E = np.roll(P, -1, axis=0) - P
        L = np.hypot(*E.T)
        right = CLOSE * np.c_[E[:, 1], -E[:, 0]] / np.maximum(L, 1e-9)[:, None]       # the open side: outlines turn left, holes turn right
        n, X, at = len(P), [], []
        for i in range(n):
            t = (np.arange(max(3, int(min(L[i] / 0.4, 60)))) + 0.5)
            X.append(P[i] + (t / len(t))[:, None] * E[i])
            at += [i] * len(t)
        X, at = np.vstack(X), np.array(at)
        free = ~(inside(X + right[at], no_) & inside(X - right[at], need_))
        free = np.bincount(at, free) > 0.9 * np.bincount(at)
        rest = [q for k, q in enumerate(polys) if k != n_th]
        if free.all():
            if area2(P) < 0 and rest and wrong(md.CrossSection(rest)) < 0.01:      # a hole round something that is there anyway
                return md.CrossSection(rest)
            continue
        for i, j in runs(free):
            i, m = i % n, j - i
            p, q = P[i], P[(i + m) % n]
            s, t = heading(P, i, 1), heading(P, (i + m) % n, -1)
            ways = []
            x = ray(p, s, q, t)
            if x and 0 <= x[0] < most and 0 <= x[1] < most:
                ways.append([p + x[0] * s])
            ways.append([])
            for a in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0):
                if a > most:
                    break
                ways.append([p + a * s, q + a * t])
                if s @ t > 0.5:                   # both run the same way: the end goes straight across
                    w = (s + t) / np.linalg.norm(s + t)
                    z = max(p @ w, q @ w) + a
                    ways.append([p + (z - p @ w) / (s @ w) * s, q + (z - q @ w) / (t @ w) * t])
            if beside is None:
                beside = [[np.asarray(w, float) for w in k.offset(0.1, md.JoinType.Miter, 2.0).to_polygons()] for k in (no, need)]

            def tight(new):
                """Does this stretch run along the skin of something? That leaves slivers"""
                line = np.array([p, *new, q])
                X = np.vstack([a + (b - a) * np.linspace(0, 1, 9)[:, None] for a, b in zip(line, line[1:])])
                X = X[(np.linalg.norm(X - p, axis=1) > 0.3) & (np.linalg.norm(X - q, axis=1) > 0.3)]
                return len(X) and (inside(X, beside[0]) | inside(X, beside[1])).mean() > 0.2
            old = [P[(i + k) % n] for k in range(1, m)]
            best = len(old) + 3 * bool(tight(old)), None
            ahead = [P[(i + m + k) % n] for k in range(n - m + 1)]
            plain = sum(area2(w) for w in rest)
            for new in ways:
                v = len(new) + 3 * bool(tight(new))
                Q = np.array([*ahead, *new])
                if v >= best[0] or area2(Q) * area2(P) <= 0:
                    continue
                got = md.CrossSection([*rest, Q])
                if abs(got.area() - plain - area2(Q)) < 1e-3 and wrong(got) < 0.01:
                    best = v, got
            if best[1] is not None:
                return best[1]
    return None


def ends(op, c, d, l0, l1, H, b):
    """A bar that ends on something round goes on into it, and a cut that leaves the part goes on a little"""
    import manifold3d as md
    core = c.offset(-WIDE, md.JoinType.Miter, 2.0)
    if core.is_empty():
        return l0, l1
    most = 0.01 * core.area()
    out = [l0, l1]
    for k, way in ((0, -1.0), (1, 1.0)):
        z = out[k]
        slab = lambda a, e: air.prism(core, d, min(z + way * a, z + way * e), max(z + way * a, z + way * e))
        there = lambda a, e, B: (slab(a, e) - B).volume() < most * (e - a) if op == "join" else (slab(a, e) ^ B).volume() < most * (e - a)
        if there(-0.06, -0.01, H):                # it ends well inside already
            continue
        for a in (0.3, 0.6, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0):
            if not there(0.02, a, b):
                break
            if there(a - 0.15, a, H):
                out[k] = z + way * a
                break
    return tuple(out)


def eased(op, c, d, l0, l1, H, b):
    """A bar (outline, direction, from, to) as somebody would draw it, or None if it is that plain already"""
    x0, y0, x1, y1 = c.bounds()
    more = float(np.clip(0.3 * max(x1 - x0, y1 - y0), 2.0, 9.0))
    try:
        z0, z1 = ends(op, c, d, l0, l1, H, b)
        no, need = matters(op, c, d, l0, l1, H, b, more)
        was = c
        for _ in range(24):
            got = outline(c, no, need, more)
            if got is None:
                break
            c = got
    except (ValueError, RuntimeError, ZeroDivisionError):
        return None
    if c is was and (z0, z1) == (l0, l1):
        return None
    return c, d, z0, z1
