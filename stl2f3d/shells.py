"""Hulls, housings and ducts: a skin lofted through outlines that change on the way, hollow inside.

The surfaces of such a part fit no plane, cylinder or cone, so nothing can be read off them. Its
outlines can: cut into slices, the same corners turn up in every slice and run along smooth rails. Those
corners give the sections of a loft; the hollow is a second loft; what sticks out or is cut in comes after."""
import time
import numpy as np
from . import air, hollow, islands, skins
from .loops import Loop, cubic, spline_curve
from .mesh import area2, frame
from .retell import Teller, parts, shadow

trace = lambda *a: None
TAUT = "taut"
LAP = 0.002                                       # mm by which neighbouring lofts overlap, else a film is left between them


def straight(P, err):
    """The points of an outline that matter: all others lie within err of a straight line -> indices"""
    n = len(P)
    i = int(np.argmax(np.hypot(*(P - P.mean(0)).T)))
    Q = np.roll(P, -i, 0)
    j = int(np.argmax(np.hypot(*(Q - Q[0]).T)))
    keep, stack = {0, j}, [(0, j), (j, n)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        d = Q[b % n] - Q[a]
        X = Q[a + 1:b] - Q[a]
        L = np.hypot(*d)
        h = np.abs(X[:, 0] * d[1] - X[:, 1] * d[0]) / L if L > 1e-9 else np.hypot(*X.T)
        k = a + 1 + int(np.argmax(h))
        if h.max() > err:
            keep.add(k)
            stack += [(a, k), (k, b)]
    return [(k + i) % n for k in sorted(keep)]


def bends(P, size):
    """Real corners of an outline: [(where along it, how sharp in degrees)]. A gentle curve has none."""
    d = np.hypot(*(np.roll(P, -1, 0) - P).T)
    s = np.r_[0, np.cumsum(d)]
    n = max(90, int(s[-1] / (0.004 * size)))
    t = np.arange(n) * s[-1] / n
    Q = np.vstack([P, P[:1]])
    at = lambda x: np.c_[np.interp(x % s[-1], s, Q[:, 0]), np.interp(x % s[-1], s, Q[:, 1])]
    w = 0.02 * size
    a, b = at(t) - at(t - w), at(t + w) - at(t)
    g = np.degrees(np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))))
    out, left = [], g.copy()
    k = int(np.ceil(w / (s[-1] / n)))
    while left.max() > 7:
        i = int(np.argmax(left))
        near = s[:-1][np.abs((s[:-1] - t[i] + s[-1] / 2) % s[-1] - s[-1] / 2) < 0.4 * w]
        x = t[i]
        if len(near):                             # exactly on the vertex that bends most
            u, v = at(near) - at(near - w), at(near + w) - at(near)
            x = float(near[np.argmax(np.abs(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], (u * v).sum(1))))])
        out.append((x, float(g[i])))
        left[(np.arange(i - k, i + k + 1)) % n] = 0
    return sorted(out), at, s[-1]


def as_one(q, size, reach=0.1, most=70):
    """The same corners (see bends), with every rounding as one of them, in the middle of its turn. Seen as the two or three bends
    it is made of, it comes and goes from slice to slice, and no rail goes through"""
    got, at, L = q
    n, w = len(got), 0.02 * size
    if n < 2:
        return q

    def side(x):
        a, p, b = at(np.array([x - w, x, x + w]))
        return np.sign((p - a)[0] * (b - p)[1] - (p - a)[1] * (b - p)[0])
    way = [side(x) for x, _ in got]
    link = [way[i] == way[(i + 1) % n] and (got[(i + 1) % n][0] - got[i][0]) % L < reach * size and max(got[i][1], got[(i + 1) % n][1]) < most for i in range(n)]
    if all(link):
        return q
    k, out, i = next(i for i in range(n) if not link[i - 1]), [], 0
    while i < n:
        run = [got[(k + i) % n]]
        while link[(k + i) % n] and i + 1 < n:
            i += 1
            run.append(got[(k + i) % n])
        g = np.array([v for _, v in run])
        out.append((float((run[0][0] + np.array([(x - run[0][0]) % L for x, _ in run]) @ g / g.sum()) % L), float(min(170.0, g.sum()))))
        i += 1
    return sorted(out), at, L


def railed(zs, rings):
    """The rails of these outlines, with roundings as one corner each or corner by corner: whichever goes further without a kink"""
    best = None
    for rounded in (True, False):
        R = Rails(zs, rings, rounded)
        S = R.sections() if len(R.run) > 4 else None
        i, j = smooth_part(np.array([z for z, _ in S]), np.array([q.step for _, q in S])) if S else (0, 0)
        if best is None or j - i > best[3] - best[2]:
            best = R, S, i, j
        if j - i > 0.95 * len(zs):
            break
    return best


class Rails:
    """The outlines of a stack of slices that belong to one loft."""

    def __init__(self, zs, rings, rounded=False):
        self.zs, self.run, self.X = zs, [], None
        self.size = size = max(np.ptp(p, axis=0).max() for p in rings if p is not None)
        B = [bends(p, size) if p is not None else None for p in rings]
        self.corners = [sum(g > 9 for _, g in q[0]) for q in B if q is not None]
        if rounded:
            B = [as_one(q, size) if q is not None else None for q in B]
        self.B = B
        tracks = []                               # [{slice: point}, sharpness]
        for i, q in enumerate(B):
            if q is None:
                continue
            got, at, _ = q
            pts = [(at(np.array([x]))[0], g) for x, g in got]
            live = [t for t in tracks if i - max(t[0]) <= 4]
            pairs = []
            for a, t in enumerate(live):
                k = sorted(t[0])[-3:]
                X = np.array([t[0][w] for w in k])
                z = zs[k]
                guess = X[-1] if len(k) < 2 else X[-1] + (X[-1] - X[0]) / (z[-1] - z[0]) * (zs[i] - z[-1])
                pairs += [(float(np.hypot(*(p - guess))), a, b) for b, (p, _) in enumerate(pts)]
            used, taken = set(), set()
            for d, a, b in sorted(pairs):
                if d > 0.03 * size + 0.5 * (zs[i] - zs[max(live[a][0])]) or a in used or b in taken:
                    continue
                used.add(a)
                taken.add(b)
                live[a][0][i] = pts[b][0]
                live[a][1].append(pts[b][1])
            tracks += [[{i: p}, [g]] for b, (p, g) in enumerate(pts) if b not in taken]
        there = [i for i, q in enumerate(B) if q is not None]
        tracks = [t for t in tracks if len(t[0]) >= max(2, 0.4 * len(there)) and np.median(t[1]) > 9]
        if len(tracks) < 3:
            return
        # slices that all (or nearly all) of the rails run through
        lo, hi = np.median([min(t[0]) for t in tracks]), np.median([max(t[0]) for t in tracks])
        run = [i for i in there if lo <= i <= hi]
        fine = {i: B[i][1](np.linspace(0, B[i][2], 1500, endpoint=False)) for i in run}
        S = []                                    # where each rail crosses each slice, as a length along the outline
        for t in tracks:
            k = sorted(t[0])
            X = np.array([t[0][w] for w in k])
            row, w = [], min(3, len(k) - 1)
            for i in run:
                _, at, L = B[i]
                g = np.array([np.interp(zs[i], zs[k], X[:, c]) for c in (0, 1)]) if k[0] <= i <= k[-1] else \
                    X[0 if i < k[0] else -1] + (zs[i] - zs[k[0 if i < k[0] else -1]]) * (
                        (X[w] - X[0]) / (zs[k[w]] - zs[k[0]]) if i < k[0] else (X[-1] - X[-1 - w]) / (zs[k[-1]] - zs[k[-1 - w]]))
                if i in t[0] and np.hypot(*(t[0][i] - g)) < 1e-9:
                    g = t[0][i]
                x = np.linspace(0, L, 1500, endpoint=False)
                a = int(np.argmin(((fine[i] - g) ** 2).sum(1)))
                y = x[a] + np.linspace(-1, 1, 41) * L / 1500
                row.append(float(y[np.argmin(np.hypot(*(at(y) - g).T))] % L))
            S.append(row)
        S = np.array(S)                           # rail x slice
        z, L = zs[run], np.array([B[i][2] for i in run])
        # where an outline begins is chance, and jumps from slice to slice: count from the corner that is the sharpest of them
        zero = S[max(range(len(tracks)), key=lambda k: (len(tracks[k][0]) > 0.9 * len(run), np.median(tracks[k][1])))].copy()
        for t, row in zip(tracks, S):             # a weak corner wanders: keep to the smooth line through it
            f = np.unwrap((row - zero) / L * 2 * np.pi)
            for _ in range(2):
                g = f.copy()
                for c in range(2, len(f) - 2):
                    n = [q for q in range(c - 2, c + 3) if q != c]
                    y = np.polyval(np.polyfit(z[n] - z[c], f[n], 2), 0.0)
                    if abs(y - f[c]) * L[c] / 2 / np.pi > 0.002 * size and np.median(t[1]) < 25:
                        g[c] = np.median(f[c - 2:c + 3])
                f = g
            row[:] = (f / 2 / np.pi * L + zero) % L
        order = np.argsort(S[:, len(run) // 2] / B[run[len(run) // 2]][2])
        S = S[order]
        good = []
        for c, i in enumerate(run):               # the rails must keep their order round the outline
            x = S[:, c] / B[i][2]
            r = int(np.argmin(x))
            y = np.roll(x, -r)
            if (np.diff(y) > 0.002).all():
                good.append(c)
        # the longest stretch without a jump in size
        L = np.array([B[run[c]][2] for c in good])
        best, cur = [], []
        Q = [B[run[c]][1](np.linspace(0, B[run[c]][2], 240, endpoint=False)) for c in good]
        step = np.array([0.0] + [skins.gap(Q[n][::4], Q[n - 1]).max() / max(zs[run[good[n]]] - zs[run[good[n - 1]]], 1e-9) for n in range(1, len(good))])
        calm = 4 * np.median(step[1:]) if len(step) > 3 else 9e9
        for n, c in enumerate(good):
            wide = step[n] * (zs[run[c]] - zs[run[good[n - 1]]]) if n else 0
            if cur and (c - cur[-1] > 4 or abs(L[n] - L[n - 1]) > 0.12 * L[n - 1] or step[n] > calm and wide > 0.004 * size):
                best, cur = max(best, cur, key=len), []
            cur.append(c)
        best = max(best, cur, key=len)
        self.run, self.S = [run[c] for c in best], S[:, best]

    def sections(self):
        """[(height, outline from corner to corner)] all built alike: straight sides stay lines, others are splines."""
        K, sides = len(self.S), []
        for c, i in enumerate(self.run):
            _, at, L = self.B[i]
            x = self.S[:, c]
            sides.append([at(np.linspace(a, a + (b - a) % L, 129)) for a, b in zip(x, np.roll(x, -1))])

        def bow(q):
            d = q[-1] - q[0]
            return np.abs((q - q[0]) @ np.array([d[1], -d[0]])).max() / max(np.hypot(*d), 1e-9)
        curved = [np.percentile([bow(s[j]) for s in sides], 80) > max(0.05, 4e-4 * self.size) for j in range(K)]
        some = [sides[k] for k in sorted({0, len(sides) // 2, len(sides) - 1})]
        marks = [points([s[j] for s in some]) if curved[j] else None for j in range(K)]
        out = []
        for i, s in zip(self.run, sides):
            ents = []
            for j, q in enumerate(s):
                if curved[j]:
                    ents.append(dict(t="spline", a=q[0].copy(), b=q[-1].copy(), pts=q[marks[j]].copy(), full=q, marks=marks[j]))
                else:
                    ents.append(dict(t="line", a=q[0].copy(), b=q[-1].copy()))
            w = Loop(ents, None)
            w.raw = w.step = np.vstack([q[:-1:4] for q in s])      # as many points on every section, corner to corner
            out.append((float(self.zs[i]), w))
        return out


class Told(list):
    """Sections, and where the corners lie along each of them"""


def along_rails(X, S, size):
    """X: [(height, (_, at, length))], S: corner x slice, as lengths along the outline -> the sections"""
    R = Rails.__new__(Rails)
    R.zs, R.B, R.size, R.run, R.S = np.array([z for z, _ in X]), [q for _, q in X], size, list(range(len(X))), S
    out = Told(R.sections())
    out.rows = S
    return out


def carried(A, Sa, B, Sb, size):
    """The sections of two stretches of one ring with the same corners in all of them, or None. A, B: [(height, (_, at, length))],
    Sa, Sb: corner x slice, as lengths along the outline. A corner that only one of them has goes on in the other at
    the same share of the way between its neighbours."""
    (_, at, La), (_, bt, Lb) = A[-1][1], B[0][1]
    P, Q = at(Sa[:, -1]), bt(Sb[:, 0])
    reach = 0.03 * size + 0.5 * abs(B[0][0] - A[-1][0])
    D = np.hypot(*(P[:, None] - Q[None]).transpose(2, 0, 1))
    pair = {}
    for k in np.argsort(D, axis=None):
        i, j = divmod(int(k), len(Q))
        if D[i, j] > reach:
            break
        if i not in pair and j not in pair.values():
            pair[i] = j
    if len(pair) < 3 or len(pair) < 0.5 * max(len(P), len(Q)):
        return None
    order = sorted(pair, key=lambda i: Sa[i, -1])
    w = [((Sb[pair[i], 0] - Sb[pair[order[0]], 0]) % Lb) / Lb for i in order]
    if any(y - x < 1e-3 for x, y in zip(w, w[1:])):
        return None
    La, Lb = (np.array([q[2] for _, q in X]) for X in (A, B))
    rows = []                                     # (before which of the pairs, how far on, in A, in B)
    for n, i in enumerate(order):
        rows.append((n, 0.0, Sa[i], Sb[pair[i]]))
        i1 = order[(n + 1) % len(order)]
        a0, a1, b0, b1 = Sa[i], Sa[i1], Sb[pair[i]], Sb[pair[i1]]
        wa, wb = (a1 - a0) % La, (b1 - b0) % Lb
        for k in range(len(P)):
            t = ((Sa[k] - a0) % La) / wa
            if k not in pair and t[-1] < 1:
                rows.append((n, float(t[-1]), Sa[k], (b0 + t[-1] * wb) % Lb))
        for k in range(len(Q)):
            t = ((Sb[k] - b0) % Lb) / wb
            if k not in pair.values() and t[0] < 1:
                rows.append((n, float(t[0]), (a0 + t[0] * wa) % La, Sb[k]))
    rows.sort(key=lambda r: r[:2])
    S = np.array([np.r_[a, b] for *_, a, b in rows])
    L = np.r_[La, Lb]
    if len(rows) > len(P) + len(Q) - 3 or (np.diff(np.vstack([(S - S[0]) % L, L]) / L, axis=0) < 0.002).any():
        return None
    return along_rails(A + B, S, size)


def round_sections(zs, rings):
    """[(height, outline)] for outlines without corners, in one closed curve each, matched by direction from their centres; or None"""
    out = []
    for z, p in zip(zs, rings):
        q = skins.matched(np.asarray(p, float))
        if q is None or not np.isfinite(q).all():
            return None
        k = np.r_[np.arange(0, len(q), max(1, len(q) // 96)), 0]
        w = Loop([dict(t="spline", a=q[0].copy(), b=q[0].copy(), pts=q[k].copy(), closed=True)], None)
        w.raw = w.step = q
        out.append((float(z), w))
    return out


def turned(S):
    """Circles about one and the same centre, all of them: that is a Revolve (or a hole), and no loft"""
    C = [drawn_round(S[k][1], 0.03).ents[0] for k in sorted({round(t * (len(S) - 1)) for t in (0.02, 0.2, 0.4, 0.6, 0.8, 0.98)})]
    return all(e["t"] == "circle" for e in C) and np.ptp([e["c"] for e in C], axis=0).max() < 0.03


def drawn_round(q, close):
    """Such an outline as somebody draws it: a circle, an ellipse or a closed spline through few points"""
    from .loops import thin
    P = np.asarray(q.ents[0]["pts"], float)
    g = 2 * np.pi * np.arange(180) / 180
    D = np.c_[np.cos(g), np.sin(g)]
    dense = Loop([dict(q.ents[0])], None).polygon(0.01)
    got = whole_round((dense @ D.T).max(0), D, g, close)
    if got is not None and skins.gap(dense, got.polygon(0.01)).max() < 1.5 * close:
        got.raw = got.polygon(0.05)
        return got
    got = Loop([dict(q.ents[0], pts=thin(P, 0.5 * close, True))], None)
    got.raw = got.polygon(0.05)
    return got


def points(curves, close=0.03, most=27):
    """Which of its points a side needs so that a curve as Fusion draws it follows it in every section: closer together where it bends. The
    same ones in all of them, or the loft twists. Five evenly spaced ones cut off whatever bends quickly"""
    n = len(curves[0]) - 1
    dense = np.zeros(n)
    for q in curves:
        d = np.diff(q, axis=0)
        L = np.hypot(*d.T)
        if L.sum() < 1e-9:                        # a side that shrinks to a point
            continue
        w = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        w = np.convolve(np.pad(w, 4, mode="edge"), np.ones(9) / 9, "valid")          # a step of a few hundredths is no bend
        dense += L / L.sum() + 0.5 * np.sqrt(np.abs(np.gradient(w)) * L / L.sum())
    c = np.r_[0, np.cumsum(dense)] / dense.sum() if dense.sum() > 0 else np.linspace(0, 1, n + 1)
    at = [0, n // 4, n // 2, 3 * n // 4, n]
    for k in (5, 7, 9, 11, 14, 17, 21, most):
        at = np.unique(np.r_[0, np.round(np.interp(np.linspace(0, 1, k), c, np.arange(n + 1))).astype(int), n]).tolist()
        if all(fitted(q, at, 2)[1] < close for q in curves):
            break
    return at


def settled(q):
    """The outline of a section with its curves laid as close as they go. That takes a moment, so only those get it that are drawn"""
    for e in q.ents:
        if e.get("marks") is not None:
            e["pts"] = fitted(e.pop("full"), e.pop("marks"))[0]
    return q


def beside(q, u, e):
    """Where on the pieces e, which begin at u, the points q are nearest: (how far along them, distance squared)"""
    w = q - u
    f = np.clip((w[..., 0] * e[..., 0] + w[..., 1] * e[..., 1]) / np.maximum(e[..., 0] ** 2 + e[..., 1] ** 2, 1e-18), 0, 1)
    return f, (w[..., 0] - f * e[..., 0]) ** 2 + (w[..., 1] - f * e[..., 1]) ** 2


NEAR = np.arange(-12, 13)


def fitted(q, at, turns=3):
    """The points of a spline that runs as close to all of q as it can, instead of exactly through a few of them and past the others
    -> (points, largest distance)"""
    q, at = np.asarray(q, float), np.asarray(at)
    P, n = q[at].copy(), len(q)
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    off = 9e9
    for turn in range(turns + 1):
        s = np.r_[0, np.cumsum(np.sqrt(np.maximum(np.hypot(*np.diff(P, axis=0).T), 1e-12)))]          # as in loops.spline_curve
        C = cubic(s, np.eye(len(at)))             # how much each of the points counts
        if turn == 0:
            x = np.interp(along, along[at], s)
        else:                                     # where on the curve each of them is nearest
            t = np.linspace(0, s[-1], 16 * len(at))
            u = C(t) @ P
            e = np.diff(u, axis=0)
            # not far from where it was: a dozen pieces to either side do, unless the nearest is the last of those
            k0 = np.clip(np.searchsorted(t, x * (s[-1] / last)) - 1, 0, len(e) - 1)
            K = np.clip(k0[:, None] + NEAR, 0, len(e) - 1)
            f, D = beside(q[:, None], u[K], e[K])
            w = D.argmin(1)
            far = np.nonzero(((w == 0) | (w == len(NEAR) - 1)) & (K[:, 0] > 0) & (K[:, -1] < len(e) - 1))[0]
            i = np.arange(n)
            k, f, D = K[i, w], f[i, w], D[i, w]
            if len(far):
                g, d = beside(q[far][:, None], u[:-1], e)
                k[far], i = d.argmin(1), np.arange(len(far))
                f[far], D[far] = g[i, k[far]], d[i, k[far]]
            off = float(np.sqrt(D.max()))
            if turn == turns or off < 1e-3:
                break
            x = np.maximum.accumulate(t[k] + f * (t[k + 1] - t[k]))
        last, B = s[-1], C(x)
        rest = q - B[:, [0, -1]] @ P[[0, -1]]     # the ends stay: there the next side begins
        P[1:-1] = np.linalg.lstsq(B[:, 1:-1], rest, rcond=None)[0]
    return P, off


def smooth_part(z, M):
    """The longest run of sections without a kink between them: (first, last + 1). Each is compared with the curve
    through its four neighbours."""
    n = len(z)
    if n < 12:
        return 0, n
    e = np.zeros(n)
    for i in range(2, n - 2):
        k = [i - 2, i - 1, i + 1, i + 2]
        w = [np.prod([(z[i] - z[b]) / (z[a] - z[b]) for b in k if b != a]) for a in k]
        e[i] = skins.drift(np.tensordot(w, M[k], 1)[None], M[i][None])[0]     # a corner that slides along the outline does no harm
    bad = np.nonzero(e > max(0.04, 8 * np.median(e[2:-2])))[0]
    best, a = (0, 0), 0
    for b in [*bad, n]:
        if b - a > best[1] - best[0]:
            best = a, b
        a = b + 1
    return best if best[1] - best[0] >= 6 else (0, n)


def lean(q, z0, w, z1, z):
    """The outline q at the height z0, carried on to the height z the way it changed from its neighbour w at z1"""
    if abs(z - z0) < 1e-6 or abs(z0 - z1) < 1e-6 or len(q.ents) != len(w.ents) or [e["t"] for e in q.ents] != [e["t"] for e in w.ents]:
        return q
    t = (z - z0) / (z0 - z1)
    on = lambda a, b: np.asarray(a, float) + t * (np.asarray(a, float) - np.asarray(b, float))
    ents = []
    for e, g in zip(q.ents, w.ents):
        if e["t"] not in ("line", "spline") or e["t"] == "spline" and len(e["pts"]) != len(g["pts"]):
            return q
        ents.append(dict(e, **{k: on(e[k], g[k]) for k in ("a", "b", "pts") if k in e}))
    out = Loop(ents, None)
    if hasattr(q, "step") and hasattr(w, "step"):
        out.raw = out.step = on(q.step, w.step)
    else:
        out.raw = out.polygon(0.05)
    return out


def loft(*a, **k):
    got = fit(*a, **k)
    return got and got[:2]


def ray(s):
    return np.array([np.cos(s), np.sin(s)])


def hundredth(x):
    return round(float(x), 2) if abs(round(float(x), 2) - x) < 0.01 else float(x)


def whole_round(h, D, g, close):
    """The circle or ellipse that reaches as far as h in every direction, or None"""
    n = len(h)
    c = np.linalg.lstsq(D, (h - np.roll(h, n // 2)) / 2, rcond=None)[0]
    M = np.c_[np.ones(n), np.cos(2 * g), np.sin(2 * g)]
    x = np.linalg.lstsq(M, (h - D @ c) ** 2, rcond=None)[0]
    e = float(np.hypot(*x[1:]))
    if x[0] - e < 0.0025 or np.abs(np.sqrt(np.maximum(M @ x, 0)) - (h - D @ c)).max() > close:
        return None
    a, b = hundredth(np.sqrt(x[0] + e)), hundredth(np.sqrt(x[0] - e))
    return Loop([dict(t="circle", c=c, r=(a + b) / 2, ccw=True) if a - b < 0.02 else
                 dict(t="ellipse", c=c, ra=a, rb=b, d=ray(np.arctan2(x[2], x[1]) / 2), ccw=True)], None)


def sided(ends, turn, D, g, close):
    """Outlines of straight sides (that face the directions `turn`) with arcs between them: the same number at both ends"""
    told = []
    for h in ends:
        arcs = []
        for a, b in zip(turn, turn[1:] + [turn[0] + 2 * np.pi]):
            w = (g - a) % (2 * np.pi)
            on = (w > 0.02) & (w < b - a - 0.02)
            if on.sum() < 4:
                return None
            M = np.c_[D[on], np.ones(on.sum())]
            x = np.linalg.lstsq(M, h[on], rcond=None)[0]
            if np.abs(M @ x - h[on]).max() > close or x[2] < -close:
                return None
            arcs.append((x[:2], max(hundredth(x[2]), 0.0), a, b))
        told.append(arcs)
    sharp = [max(arcs[j][1] for arcs in told) < 0.03 for j in range(len(turn))]      # a corner from end to end
    loops = []
    for arcs in told:
        ents = [[c.copy(), c.copy(), c, 0.0] if s else [c + max(r, 0.01) * ray(a), c + max(r, 0.01) * ray(b), c, max(r, 0.01)]
                for (c, r, a, b), s in zip(arcs, sharp)]
        for j, (_, q, _, _) in enumerate(ents):
            t, out = ents[(j + 1) % len(ents)][0], ray(arcs[j][3])
            along = np.array([-out[1], out[0]])
            if (t - q) @ along < -close or abs((t - q) @ out) > 2 * close:
                return None
            if (t - q) @ along < 0.01:            # a hair, so that it is there at both ends
                m = (t + q) / 2
                q[:], t[:] = m - 0.005 * along, m + 0.005 * along
        E = []
        for j, (p, q, c, r) in enumerate(ents):
            if not sharp[j]:                      # its centre once more, now that its ends have moved
                r, m, d = max(r, np.hypot(*(q - p)) / 2), (p + q) / 2, q - p
                up = np.array([-d[1], d[0]]) / max(np.hypot(*d), 1e-12) * np.sqrt(max(r * r - (d @ d) / 4, 0.0))
                E.append(dict(t="arc", a=p.copy(), b=q.copy(), c=min((m + up, m - up), key=lambda x: np.hypot(*(x - c))), r=float(r), ccw=True))
            E.append(dict(t="line", a=(p if sharp[j] else q).copy(), b=ents[(j + 1) % len(ents)][0].copy()))
        loops.append(Loop(E, None))
    return loops


def even(S, t, z0, z1, close=0.04):
    """An outline that bulges everywhere, followed through the slices: the stretches in which it changes evenly, or not at
    all. Where the edge between two of them is rounded they are carried on until they meet; the rounding is made at the
    end. S: the Stack, t: its track. -> [(rings, where it begins, where it ends)] from the bottom up"""
    import manifold3d as md
    g = 2 * np.pi * np.arange(180) / 180
    D = np.c_[np.cos(g), np.sin(g)]
    bulges = lambda p: area2(p) > 0.985 * md.CrossSection([p]).hull().area()
    P = [np.asarray(p, float) for _, p in t]
    zs, H, ok = np.array([S.zs[i] for i, _ in t]), np.array([(p @ D.T).max(0) for p in P]), [bulges(p) for p in P]
    at = lambda i, j, z: H[i] + (H[j] - H[i]) * (z - zs[i]) / (zs[j] - zs[i])

    def longest(lo, hi):
        best = None
        for i in range(lo, hi - 3):
            for j in range(hi, max(i + 3, best[1] - best[0] + i if best else 0), -1):
                if all(ok[i:j + 1]) and np.abs(at(i, j, zs[i:j + 1, None]) - H[i:j + 1]).max() < close:
                    best = i, j
                    break
        return (longest(lo, best[0]) + [best] + longest(best[1], hi)) if best else []

    def end(i, j, k, step, z):                    # between the last slice that fits and the first that does not
        if not 0 <= k + step < len(P):
            return z
        a, b = zs[k], zs[k + step]
        for _ in range(9):
            c = (a + b) / 2
            R = [np.asarray(p, float) for p in S.cut(c)]
            a, b = (c, b) if any(np.abs((p @ D.T).max(0) - at(i, j, c)).max() < close for p in R if area2(p) > 0) else (a, c)
        return float(a)
    runs = longest(0, len(P) - 1)
    ends = [[end(i, j, i, -1, z0), end(i, j, j, 1, z1)] for i, j in runs]
    for k in range(len(runs) - 1):
        a, b = ends[k][1], ends[k + 1][0]
        if b - a > max(0.25 * min(q[1] - q[0] for q in ends[k:k + 2]), 0.1) + 1.0:
            continue
        z = np.linspace(min(a, b) - 0.02, max(a, b) + 0.02, 61)
        miss = [np.abs(at(*runs[k], c) - at(*runs[k + 1], c)).mean() for c in z]
        c = float(z[int(np.argmin(miss))]) if min(miss) < 0.1 else (a + b) / 2 if b - a < 0.1 else None
        if c is not None:
            ends[k][1] = ends[k + 1][0] = c
    return [([(float(zs[k]), P[k]) for k in range(i, j + 1)], a, b) for (i, j), (a, b) in zip(runs, ends) if b - a > 0.05]


def ruled(rings, z0, z1, plane, op, close=0.05):
    """A loft between two rounded outlines, straight all the way: a slot that becomes a circle, a square that becomes
    round. rings: [(height, outline)]. No corner can be followed there. But an outline that bulges everywhere is told by
    how far it reaches in every direction, and on such a loft that changes evenly with the height. Both ends are drawn
    with the same number of lines and arcs, so that Fusion joins like to like: a side that vanishes is left 0.01 mm long.
    -> feature or None"""
    if len(rings) < 5:
        return None
    n = 720
    g = 2 * np.pi * np.arange(n) / n
    D = np.c_[np.cos(g), np.sin(g)]
    import manifold3d as md
    H, zs = [], np.array([z for z, _ in rings])
    for _, p in rings:
        p = np.asarray(p, float)
        if area2(p) < 0.985 * md.CrossSection([p]).hull().area():
            return None
        H.append((p @ D.T).max(0))
    H = np.array(H)
    A = np.c_[np.ones(len(zs)), (zs - z0) / (z1 - z0)]
    k = np.linalg.lstsq(A, H, rcond=None)[0]
    if np.abs(A @ k - H).max() > close or np.abs(A @ k - H).mean() > 0.4 * close:
        return None
    still = np.abs(k[1]).max() < 0.03             # it does not change at all
    ends = (np.median(H, axis=0),) * 2 if still else (k[0], k[0] + k[1])
    # the straight sides of either end: where the outline jumps on by a stretch while it hardly turns
    sides = []
    for h in ends:
        x = h[:, None] * D + (np.roll(h, -1) - np.roll(h, 1))[:, None] / (2 * (g[1] - g[0])) * np.c_[-D[:, 1], D[:, 0]]
        d = np.hypot(*(np.roll(x, -1, 0) - x).T)
        size = np.ptp(x, axis=0).max()
        if size < 0.2:
            return None
        i = np.nonzero(d > 0.02 * size + 4 * np.median(d))[0]
        for q in np.split(i, np.nonzero(np.diff(i) > 3)[0] + 1) if len(i) else []:
            sides.append(float(g[q] @ d[q] / d[q].sum() + (g[1] - g[0]) / 2))
        if len(i) and i[0] < 3 and i[-1] > n - 4 and len(sides) > 1:       # one side found at both ends of the list
            a = sides.pop()
            sides = [(s if abs(s) > 0.05 else (s + a - 2 * np.pi) / 2) for s in sides]
    sides.sort()
    turn = []
    for s in sides:                               # the same side of both ends
        if turn and s - turn[-1] < 0.05:
            turn[-1] = (turn[-1] + s) / 2
        else:
            turn.append(s)
    if len(turn) > 1 and turn[0] + 2 * np.pi - turn[-1] < 0.05:
        turn.pop()
    if len(turn) == 1 or len(turn) > 12:
        return None
    loops = sided(ends, turn, D, g, close) if turn else [whole_round(h, D, g, close) for h in ends]
    if not loops or None in loops:
        return None
    for q in loops:
        q.raw = q.polygon(0.05)
        if area2(q.raw) <= 0:
            return None
    if still:
        return dict(type="extrude", op=op, plane=plane(z0), loops=[loops[0]], dir=1, distance=float(z1 - z0), on_face=False)
    return dict(type="loft", op=op, plane=plane(z0), loops=[loops[0]], plane2=plane(z1), loops2=[loops[1]], dir=1, distance=float(z1 - z0))


def fit(sections, plane, op, z0, z1, close, step=None, parts=None):
    """As few of the sections as describe all of them -> (feature, largest difference, where that is) or None.
    parts: how many of the sections are from one stretch and how many from the next. Then it is enough that most of each are met:
    where something small sticks out of the skin for a few slices they say nothing about the skin."""
    zs = np.array([z for z, _ in sections])
    M = np.array([q.step for _, q in sections]) if all(hasattr(q, "step") for _, q in sections) else skins.in_step([q for _, q in sections])
    if M is None:
        return None
    pick = [0, len(zs) - 1]
    if step:                                      # no two sections further apart than this
        k = np.linspace(zs[0], zs[-1], int(np.ceil((zs[-1] - zs[0]) / step)) + 1)
        pick = sorted({int(np.argmin(np.abs(zs - z))) for z in k})
    tried = []
    while True:
        B = skins.blend(zs[pick], M[pick], zs)
        err = skins.drift(B, M, share=90 if parts else 100)
        if parts:
            most = lambda e: float(max(np.percentile(e, 85), np.percentile(e[:parts[0]], 70), np.percentile(e[parts[0]:], 70)))
            free = np.abs(zs[:, None] - zs[pick]).min(1) >= max(0.4, 0.04 * (zs[-1] - zs[0]))
            tried.append((most(err), pick, int(np.argmax(err))))
            if tried[-1][0] < close or not free.any() or len(pick) >= 14 or len(tried) > 4 and tried[-1][0] > 0.85 * min(e for e, *_ in tried[-4:-1]):
                break
            w = [k for k in np.argsort(-np.where(free, err, -1)) if free[k]]
            more = []
            for k in w:                           # the worst, and the worst well away from it ...
                if all(abs(zs[k] - zs[q]) > 0.08 * (zs[-1] - zs[0]) for q in more):
                    more.append(k)
                if len(more) == 4:
                    break
            pick = min((sorted(pick + [k]) for k in more), key=lambda p: most(skins.drift(skins.blend(zs[p], M[p], zs), M, share=90)))
            continue
        # sections close together make a loft wiggle, and Fusion slow
        free = np.abs(zs[:, None] - zs[pick]).min(1) >= max(0.4, 0.04 * (zs[-1] - zs[0]))
        k = int(np.argmax(np.where(free, err, -1))) if free.any() else pick[0]
        tried.append((float(err.max()), pick, int(np.argmax(err))))
        worse = len(tried) > 7 and min(e for e, *_ in tried[-4:]) > 0.85 * min(e for e, *_ in tried[:-4])
        if err.max() < close or k in pick or len(pick) >= 14 or worse:      # what is left is scatter, no section mends it
            break
        pick = sorted(pick + [k])
    least = min(e for e, *_ in tried)
    off, pick, k = next(t for t in tried if t[0] <= max(close, 1.15 * least))
    S = [sections[k] for k in pick]
    for _, q in S + [sections[1], sections[-2]]:
        settled(q)
    at = [z0 if i == 0 else z1 if i == len(S) - 1 else S[i][0] for i in range(len(S))]
    ends = []
    for e, z in ((0, z0), (-1, z1)):              # the end sections were measured a little further in
        near = sections[1 if e == 0 else -2]
        ends.append(lean(sections[e][1], sections[e][0], near[1], near[0], z) if hasattr(near[1], "step") else sections[e][1])
    S[0], S[-1] = (S[0][0], ends[0]), (S[-1][0], ends[1])
    f = dict(type="loft", op=op, plane=plane(at[0]), loops=[S[0][1]], plane2=plane(at[-1]), loops2=[S[-1][1]], dir=1, distance=float(z1 - z0))
    if len(S) > 2:
        f["mids"] = [dict(plane=plane(z), loops=[q]) for z, (_, q) in zip(at[1:-1], S[1:-1])]
    return f, off, k


def opened(p, skin, by):
    """The outline of a hollow that is open to one side, with its mouth led further out of the skin. The two are lofts of their own,
    each right to a tenth or so: a mouth that only just comes out leaves slivers all over the opening"""
    n = len(p)
    near = skins.gap(p, skin)
    d = np.roll(skin, -1, 0) - skin
    w = p[:, None] - skin[None]
    side = d[None, :, 0] * w[:, :, 1] - d[None, :, 1] * w[:, :, 0]
    below = skin[None, :, 1] <= p[:, None, 1]
    above = np.roll(skin, -1, 0)[None, :, 1] <= p[:, None, 1]
    inside = ((below & ~above & (side > 0)).sum(1) - (~below & above & (side < 0)).sum(1)) != 0
    out = ~inside & (near > 0.02)
    if area2(p) < 0 or out.all() or out.sum() < 2:
        return p
    q = p.copy()
    unit = lambda v: v / max(np.hypot(*v), 1e-12)
    normal = lambda a, b: unit(np.array([b[1] - a[1], a[0] - b[0]]))
    for i in range(n):
        if not out[i]:
            continue
        a, c = (i - 1) % n, (i + 1) % n
        if out[a] and out[c]:
            m = normal(p[a], p[i]) + normal(p[i], p[c])
            if np.hypot(*m) > 0.5:
                q[i] = p[i] + 2 * by * m / (m @ m)
        elif out[a] or out[c]:                    # the edge of the mouth: on along the wall
            m = normal(p[a], p[i]) if out[a] else normal(p[i], p[c])
            u = unit(p[i] - p[c if out[a] else a])
            q[i] = p[i] + by * (u / (u @ m) if u @ m > 0.35 else m)
    return q


def met(P, Q, reach=0.06):
    """The outline Q, led along P wherever it runs next to it anyway. Each of two lofts that follow one another is right to a few
    hundredths; told apart by that little, they leave slivers all round where they meet"""
    dense = []
    for e in P.ents:
        if e["t"] == "line":
            dense.append(np.array([e["a"]]))
        elif e["t"] == "spline" and not e.get("closed"):
            p = np.asarray(e["pts"], float)
            dense.append(spline_curve(p, 40)[:-1])
        else:
            return Q
    dense, rims = np.vstack(dense), np.array([e["a"] for e in P.ents])
    d = np.roll(dense, -1, 0) - dense

    def onto(X):
        """Where on P these points would lie, and how far off that is"""
        X = np.atleast_2d(np.asarray(X, float))
        f, far = beside(X[:, None], dense[None], d[None])
        k, i = far.argmin(1), np.arange(len(X))
        return dense[k] + f[i, k][:, None] * d[k], np.sqrt(far[i, k])

    def corner(x):
        near = np.hypot(*(rims - x).T)
        if near.min() < 1.5 * reach:
            return rims[near.argmin()].copy()
        y, off = onto(x)
        return y[0] if off[0] < reach else None
    if any(e["t"] not in ("line", "spline") or e.get("closed") for e in Q.ents):
        return Q
    ends = [corner(e["a"]) for e in Q.ents]
    ents, n = [], len(Q.ents)
    for i, e in enumerate(Q.ents):
        a, b = ends[i], ends[(i + 1) % n]
        e = dict(e, a=e["a"] if a is None else a, b=e["b"] if b is None else b)
        if np.hypot(*(e["b"] - e["a"])) < 1e-3:   # two corners became one
            return Q
        if e["t"] == "spline":
            p = np.array(e["pts"], float)
            y, off = onto(p[1:-1]) if len(p) > 2 else (p[1:-1], np.zeros(0))
            on = off < reach
            p[1:-1][on] = y[on]
            e["pts"] = np.vstack([e["a"], p[1:-1], e["b"]])
        ents.append(e)
    out = Loop(ents, None)
    if hasattr(Q, "step"):
        y, off = onto(Q.step)
        out.step = np.where((off < reach)[:, None], y, Q.step)
    out.raw = out.step if hasattr(Q, "step") else out.polygon(0.05)
    return out


class Stack:
    """A solid cut into slices along a. Every ring of every slice (outer skin, groove, hollow...) is followed
    through the heights where it exists; each becomes one loft."""

    def __init__(self, b, a, n=81, wrap=0.0):
        self.a, (self.u, self.v), self.b = a, frame(a), b
        self.t = b.transform(np.c_[np.array([self.u, self.v, a]), np.zeros(3)].astype(float))
        box = self.t.bounding_box()
        self.lo, self.hi = box[2], box[5]
        self.size = max(box[3] - box[0], box[4] - box[1])
        e = 1.5e-3 * (self.hi - self.lo)
        self.zs = np.r_[self.lo + e / 4, np.linspace(self.lo + e, self.hi - e, n), self.hi - e / 4]
        self.taut, self.seen = wrap == TAUT, {}
        self.wrap = 0.0 if self.taut else wrap * self.size
        self.levels = [self.cut(z) for z in self.zs]
        self.tracks = []
        live = []                                 # [[(level, ring)]]
        about = lambda p: (np.sign(area2(p)), p.min(0), p.max(0))
        known = []                                # the same of the last ring of each
        for i, R in enumerate(self.levels):
            pairs, new = [], [about(q) for q in R]
            for x, t in enumerate(live):
                P, (s, lo, hi), most = t[-1][1], known[x], 0.75 + 2.5 * (self.zs[i] - self.zs[t[-1][0]])
                for y, Q in enumerate(R):
                    if s == new[y][0] and max((new[y][1] - hi).max(), (lo - new[y][2]).max()) < most:
                        g = self.far(P, Q)
                        if g < most:
                            pairs.append((g, x, y))
            used, taken = set(), set()
            for g, x, y in sorted(pairs):
                if x not in used and y not in taken:
                    used.add(x)
                    taken.add(y)
                    live[x].append((i, R[y]))
                    known[x] = new[y]
            self.tracks += [t for x, t in enumerate(live) if x not in used]
            fresh = [y for y in range(len(R)) if y not in taken]
            live = [t for x, t in enumerate(live) if x in used] + [[(i, R[y])] for y in fresh]
            known = [k for x, k in enumerate(known) if x in used] + [new[y] for y in fresh]
        self.tracks += live

    def cut(self, z):
        """The rings at this height. Rings beside each other are followed through the same heights: each is cut once"""
        key = round(float(z), 7)
        if key not in self.seen:
            self.seen[key] = self.rings(z)
        return self.seen[key]

    def rings(self, z):
        s = self.t.slice(float(z)).simplify(1e-3)
        if self.taut:                             # a skin stretched round it; all that lacks inside is a hollow, a recess or a groove
            import manifold3d as md
            J, w, e = md.JoinType.Miter, 0.04 * self.size, 1.5e-3 * self.size
            if s.is_empty():
                return []
            skin = s.hull().simplify(5e-3)
            if skin.is_empty():
                return []
            deep, core = skin.offset(-0.02 * self.size, J, 2.0), skin.offset(-1e-3, J, 2.0)
            # a shallow step in the outline belongs to the skin; only real openings are bridged
            steps = [c for c in (skin - s).decompose() if c.area() > 1e-6 * self.size ** 2 and (c ^ deep).is_empty() and not (c - core).is_empty()]
            if steps:
                skin = skin - md.CrossSection.batch_boolean(steps, md.OpType.Add)
            if skin.is_empty():
                return []
            skin = max(skin.decompose(), key=lambda q: q.area()).simplify(5e-3)
            if skin.is_empty():
                return []
            out = [max((np.asarray(p, float) for p in skin.to_polygons()), key=area2)]
            # openings reach a little way out of the skin, else a film is left on them
            for c in (skin.offset(0.05, J, 2.0) - s).offset(-e, J, 2.0).offset(e, J, 2.0).decompose():
                if c.area() > 5e-4 * self.size ** 2:      # tubes and ribs that stand in it are added again later
                    out += [opened(np.asarray(p, float), out[0], 0.5 + 0.005 * self.size)[::-1] for p in c.offset(w, J, 2.0).offset(-w, J, 2.0).simplify(5e-3).to_polygons()]
            return [p for p in out if abs(area2(p)) > 5e-4 * self.size ** 2]
        if self.wrap:                             # openings bridged: one skin and one hollow, whatever is cut into them
            import manifold3d as md
            J, w = md.JoinType.Miter, self.wrap
            P = [np.asarray(p, float) for p in s.offset(w, J, 2.0).to_polygons()]
            P = [p for p in P if area2(p) > 0]
            if not P:
                return []
            skin = md.CrossSection([max(P, key=area2)]).offset(-w, J, 2.0)
            left = (skin - s).offset(-0.02 * self.size, J, 2.0).offset(0.02 * self.size, J, 2.0)
            out = [max((np.asarray(p, float) for p in skin.simplify(5e-3).to_polygons()), key=area2)] if not skin.is_empty() else []
            P = [np.asarray(p, float) for p in left.offset(w / 2, J, 2.0).offset(-w / 2, J, 2.0).simplify(5e-3).to_polygons()] if not left.is_empty() else []
            P = [p for p in P if area2(p) > 0.05 * (area2(out[0]) if out else 1)]
            return out + ([max(P, key=area2)[::-1]] if P else [])
        out = [np.asarray(p, float) for p in s.to_polygons()]
        return [p for p in out if abs(area2(p)) > 2e-4 * self.size ** 2]

    @staticmethod
    def far(P, Q):
        k = max(1, len(P) // 60)
        q = max(1, len(Q) // 60)
        return float(max(np.percentile(skins.gap(P[::k], Q), 90), np.percentile(skins.gap(Q[::q], P), 90)))

    def like(self, z, P, reach):
        """The ring at height z that carries on the ring P."""
        R = [(self.far(P, Q), Q) for Q in self.cut(z) if np.sign(area2(P)) == np.sign(area2(Q))]
        g, Q = min(R, key=lambda x: x[0], default=(9e9, None))
        return Q if g < reach else None

    def end(self, good, bad, P):
        """Where between two heights a ring stops."""
        reach = 0.6 + 2.0 * abs(good - bad)
        for _ in range(12):
            z = (good + bad) / 2
            Q = self.like(z, P, reach)
            if Q is None:
                bad = z
            else:
                good, P = z, Q
        z = (good + bad) / 2
        return round(z, 1) if abs(z - round(z, 1)) < 0.02 else round(z, 2) if abs(z - round(z, 2)) < 6e-3 else z

    def stretches(self, z0, z1, near, close, until, few, left=4):
        """The lofts of one ring between two heights. Where it changes all of a sudden, one ends and the next begins."""
        zs, rings, h = [], [], z1 - z0
        for z in z0 + h * np.r_[0.004, np.linspace(0.03, 0.97, 9 if few else 47), 0.996]:
            k = min(near, key=lambda i: abs(self.zs[i] - z))
            Q = self.like(z, near[k], 0.75 + 2.5 * abs(self.zs[k] - z) + 0.02 * self.size)
            if Q is not None:
                zs.append(z)
                rings.append(Q if area2(Q) > 0 else Q[::-1])
        if len(zs) < 5 or time.time() > until:
            return []
        apart = lambda P, Q: float(max(skins.gap(P[::max(1, len(P) // 80)], Q).max(), skins.gap(Q[::max(1, len(Q) // 80)], P).max()))
        step = [apart(p, q) for p, q in zip(rings, rings[1:])]
        lone = [i for i in range(1, len(zs) - 1) if min(step[i - 1], step[i]) > 0.3 and min(step[i - 1], step[i]) > 3 * apart(rings[i - 1], rings[i + 1]) + 0.1]
        if len(lone) < 0.25 * len(zs):            # a slice through a small slot says nothing about the skin
            zs, rings = [z for i, z in enumerate(zs) if i not in lone], [q for i, q in enumerate(rings) if i not in lone]
        R, S, i, j = railed(np.array(zs), rings)
        smooth = False
        if len(R.run) < 5 and np.median(R.corners) < 1:
            S = round_sections(zs, rings)         # no corner anywhere: a round or an oval duct
            smooth = bool(S) and not turned(S)
        if smooth:
            R.run = list(range(len(zs)))
            i, j = smooth_part(np.array([z for z, _ in S]), np.array([q.step for _, q in S]))
        elif len(R.run) < 5:                      # nothing to follow all the way: perhaps in one half
            c = (z0 + z1) / 2
            return [f for a, b in ((z0, c), (c, z1)) for f in self.stretches(a, b, near, close, until, few, left - 1)] if left and h > 0.06 * (self.hi - self.lo) else []
        told = list(R.run)
        S, R.run = S[i:j], R.run[i:j]
        plane = lambda z: dict(n=self.a.tolist(), u=self.u.tolist(), v=self.v.tolist(), o=(self.a * z).tolist(), offset=float(z))
        if left and len(S) > 11:                  # where one loft cannot follow, two may
            got = fit(S, plane, "join", S[0][0], S[-1][0], close)
            if got and got[1] > max(0.15, 3 * close):
                k = min(max(got[2], 1), len(S) - 2)
                i, j = (0, k + 1) if k >= len(S) - 1 - k else (k, len(S))
                S, R.run = S[i:j], R.run[i:j]
        lo, hi = R.run[0], R.run[-1]
        sign = 1 if area2(next(iter(near.values()))) > 0 else -1
        c0 = z0 if zs[lo] < z0 + 0.06 * h and lo < 2 else self.jump(zs[lo], zs[lo - 1] if lo else z0, rings[lo][::sign])
        c1 = z1 if zs[hi] > z1 - 0.06 * h and hi > len(zs) - 3 else self.jump(zs[hi], zs[hi + 1] if hi + 1 < len(zs) else z1, rings[hi][::sign])
        got = loft(S, plane, "join" if sign > 0 else "cut", c0, c1, close)
        out = [got] if got else []
        if got:                                   # for seams(), which takes it off again
            got[0]["followed"] = (S, None) if smooth else ([(zs[r], R.B[r]) for r in R.run], R.S[:, [told.index(r) for r in R.run]])
        if got and smooth:
            f = got[0]
            f["loops"], f["loops2"] = [drawn_round(f["loops"][0], 0.03)], [drawn_round(f["loops2"][0], 0.03)]
            for q in f.get("mids", []):
                q["loops"] = [drawn_round(q["loops"][0], 0.03)]
        for a, b in ((z0, c0), (c1, z1)):
            if left and b - a > max(1.0, 0.015 * (self.hi - self.lo)):
                out += self.stretches(a, b, near, close, until, few, left - 1)
        return out

    def move(self, f, key, z):
        """Let a loft begin or end at another height"""
        loops, other = ("loops", "loops2") if key == "plane" else ("loops2", "loops")
        mids = f.get("mids", [])
        n = mids[0 if key == "plane" else -1] if mids else dict(plane=f["plane2" if key == "plane" else "plane"], loops=f[other])
        f[loops] = [lean(f[loops][0], f[key]["offset"], n["loops"][0], n["plane"]["offset"], z)]
        f[key] = dict(f[key], o=(self.a * z).tolist(), offset=float(z))
        f["distance"] = f["plane2"]["offset"] - f["plane"]["offset"]

    def bridge(self, out):
        """The same for lofts of different rings: where one hollow (or block) turns into the next, no skin stays between"""
        import manifold3d as md
        near = max(2.0, 0.025 * (self.hi - self.lo))
        area = lambda q: md.CrossSection([q.raw if area2(q.raw) > 0 else q.raw[::-1]])
        fs = [f for _, f in out]
        for f in fs:                              # what follows on the end of f, if nothing meets it there
            a = f["plane2"]["offset"]
            after = [g for g in fs if g is not f and g["op"] == f["op"] and -LAP / 2 < g["plane"]["offset"] - a < near]
            if a > self.hi - 1e-3 or any(-2 * LAP < g["plane"]["offset"] - a < -LAP / 2 and (area(g["loops"][0]) ^ area(f["loops2"][0])).area() > 0 for g in fs if g is not f and g["op"] == f["op"]):
                continue
            for g in sorted(after, key=lambda g: g["plane"]["offset"]):
                p, q = area(f["loops2"][0]), area(g["loops"][0])
                if (p ^ q).area() > 0.6 * min(p.area(), q.area()):
                    b = g["plane"]["offset"]
                    self.move(*((g, "plane", a - LAP) if q.area() < p.area() else (f, "plane2", b + LAP)))
                    break
        return out

    @staticmethod
    def handed(out):
        """Where one loft goes on from another, both have the same outline there, as far as it is the same: that of the plainer one"""
        fs = [f for _, f in out if f["type"] == "loft"]
        for f in fs:
            for g in fs:
                if g is not f and g["op"] == f["op"] and abs(g["plane"]["offset"] - f["plane2"]["offset"]) < 2 * LAP:
                    P, Q = f["loops2"][0], g["loops"][0]
                    if len(P.ents) <= len(Q.ents):
                        g["loops"] = [met(P, Q)]
                    else:
                        f["loops2"] = [met(Q, P)]
        return out

    def joined(self, f, g, close):
        """Two lofts of one ring, one after the other, as one that goes through both, where their corners carry on -> (feature, off)
        or None. They were told apart where two corners come too close to be seen as two, or where a faint one ends."""
        (A, Sa), (B, Sb) = f[0]["followed"], g[0]["followed"]
        z0, z1, size = f[0]["plane"]["offset"], g[0]["plane2"]["offset"], self.size
        plane = lambda z: dict(n=self.a.tolist(), u=self.u.tolist(), v=self.v.tolist(), o=(self.a * z).tolist(), offset=float(z))
        if (Sa is None) != (Sb is None) or z1 - z0 < 1e-3:
            return None
        if Sa is None:
            S = A + B
        else:
            S = carried(A, Sa, B, Sb, size)
            if S is None:
                return None
        got = fit(S, plane, f[0]["op"], z0, z1, min(close, 0.05), parts=(len(A), len(B)))       # more sections make no more faces
        if got is None or got[1] > max(0.15, close, 1.2 * f[1], 1.2 * g[1]):
            return None
        # one that was good must not be spoilt by a short one that was not
        W = [(got[0]["plane"], got[0]["loops"])] + [(w["plane"], w["loops"]) for w in got[0].get("mids", [])] + [(got[0]["plane2"], got[0]["loops2"])]
        told = skins.blend([w["offset"] for w, _ in W], [w[0].step for _, w in W], np.array([z for z, _ in S], float))
        e = skins.drift(told, np.array([q.step for _, q in S]), share=90)
        if any(np.percentile(e[k], 85) > max(0.15, close, 1.2 * off) for k, off in ((slice(len(A)), f[1]), (slice(len(A), None), g[1]))):
            return None
        # those it replaces may be far off themselves, and how far says little then: how much lies between it and the slices does
        old, new = [self.beside(q[0], X) for q, X in ((f, A), (g, B))], self.beside(got[0], A + B)
        if new is not None and None not in old and new > max(0.06, 1.5 * max(old)):
            return None
        if Sa is None:
            for q in [got[0]["loops"], got[0]["loops2"]] + [q["loops"] for q in got[0].get("mids", [])]:
                q[0] = drawn_round(q[0], 0.03)
            got[0]["followed"] = S, None
        else:
            got[0]["followed"] = A + B, S.rows
        got[0]["body"] = 0
        return got[:2]

    @staticmethod
    def beside(f, X):
        """How far a loft runs beside the slices X it was made from, on average (mm), or None if its sections do not go together"""
        import manifold3d as md
        S = [(f["plane"], f["loops"])] + [(w["plane"], w["loops"]) for w in f.get("mids", [])] + [(f["plane2"], f["loops2"])]
        M = [getattr(w[0], "step", None) for _, w in S]
        if not X or any(w is None or len(w) != len(M[0]) for w in M):
            return None
        solid = lambda P: md.CrossSection([P if area2(P) > 0 else P[::-1]])
        real = [P[1](np.linspace(0, P[2], 300, endpoint=False)) if isinstance(P, tuple) else np.asarray(P.step, float) for _, P in X]
        told = skins.blend([w["offset"] for w, _ in S], M, np.array([z for z, _ in X], float))
        rim = [np.hypot(*(np.roll(P, -1, 0) - P).T).sum() for P in real]
        return float(np.mean([(a.area() + b.area() - 2 * (a ^ b).area()) / r for a, b, r in zip(map(solid, told), map(solid, real), rim)]))

    def closer(self, f, off, close=0.05):
        """The same loft with as many sections as it takes to run close: they make no more faces"""
        X, S = f.get("followed") or (None, None)
        if S is None or off < 1.5 * close or len(X) < 4:
            return f, off
        plane = lambda z: dict(n=self.a.tolist(), u=self.u.tolist(), v=self.v.tolist(), o=(self.a * z).tolist(), offset=float(z))
        got = fit(along_rails(X, S, self.size), plane, f["op"], f["plane"]["offset"], f["plane2"]["offset"], close)
        return (dict(got[0], body=0), got[1]) if got and got[1] < off else (f, off)

    @staticmethod
    def alike(f, g, much=0.1):
        """Does the loft f say nearly the same as the shorter loft g of the same ring, halfway up it? An outside may reach further:
        there something has been cut off, and that is one more step; what is missing would have to be built on"""
        import manifold3d as md
        z, P = (g["plane"]["offset"] + g["plane2"]["offset"]) / 2, []
        for q in (f, g):
            S = [(q["plane"], q["loops"])] + [(w["plane"], w["loops"]) for w in q.get("mids", [])] + [(q["plane2"], q["loops2"])]
            M = [getattr(w[0], "step", None) for _, w in S]
            if any(w is None or len(w) != len(M[0]) for w in M):
                return False
            P.append(md.CrossSection([skins.blend([w["offset"] for w, _ in S], M, np.array([z]))[0]]))
        over, short = (P[0] - P[1]).area(), (P[1] - P[0]).area()
        return max(over * (0.06 if f["op"] != "cut" else 1), short) < much * P[1].area()

    def united(self, out, close, until):
        """Where one loft can take the place of several that follow one another, it does; also of two with something short between
        them that hardly differs: what is cut in there comes later. out: [(slices, feature, off)]"""
        low, high, not_ = (lambda f: f["plane"]["offset"]), (lambda f: f["plane2"]["offset"]), set()
        gone_ = []
        for over in (False, True):
            again = True
            while again and time.time() < until:
                again = False
                out.sort(key=lambda x: low(x[1]))
                pairs = [(low(g[1]) - high(f[1]), x, y) for x, f in enumerate(out) for y, g in enumerate(out) if x != y and f[1]["op"] == g[1]["op"]]
                for gap, x, y in sorted(pairs):
                    (_, f, a), (_, g, b) = out[x], out[y]
                    if gap < -3 * LAP or gap > (0.3 * (high(g) - low(f)) if over else max(2.0, 0.025 * (self.hi - self.lo))) or time.time() > until:
                        continue
                    mid = [h for h in out if h[1]["op"] == f["op"] and low(h[1]) > high(f) - 3 * LAP and high(h[1]) < low(g) + 3 * LAP] if over else []
                    if over and sum(h[1]["distance"] for h in mid) < 0.9 * gap or (id(f), id(g)) in not_:
                        continue
                    one = self.joined((f, a), (g, b), close)
                    if not one:
                        not_.add((id(f), id(g)))
                        gone_.extend((f, g))      # kept, so that no other one gets the same number
                        continue
                    mid = [h for h in mid if self.alike(one[0], h[1])]
                    if over and sum(h[1]["distance"] for h in mid) < 0.9 * gap:
                        continue
                    gone = [out[x], out[y]] + mid
                    trace("    one loft instead of %d: z" % len(gone), *("%.1f" % low(h[1]) for h in gone), "..%.1f" % high(g), "off", round(one[1], 3))
                    out = [h for h in out if not any(h is q for q in gone)] + [({k: P for h in gone for k, P in h[0].items()}, *one)]
                    again = True
                    break
        return out

    def seams(self, got, z0, z1):
        """Lofts of one ring that nearly meet do meet: no slab of a few tenths is left between two of them."""
        got.sort(key=lambda x: x[0]["plane"]["offset"])
        near, move = max(2.0, 0.025 * (self.hi - self.lo)), self.move
        for (f, _), (g, _) in zip(got, got[1:]):
            a, b = f["plane2"]["offset"], g["plane"]["offset"]
            if -LAP / 2 < b - a < near:
                move(*((g, "plane", a - LAP) if g["distance"] > f["distance"] else (f, "plane2", b + LAP)))
        if got and 1e-6 < got[0][0]["plane"]["offset"] - z0 < near:
            move(got[0][0], "plane", z0)
        if got and 1e-6 < z1 - got[-1][0]["plane2"]["offset"] < near:
            move(got[-1][0], "plane2", z1)
        return got

    def jump(self, good, bad, P):
        """Between two heights, how far does a ring keep its shape?"""
        first, slope = good, 0.5
        for _ in range(11):
            z = (good + bad) / 2
            if self.like(z, P, 0.15 + slope * abs(z - first)) is None:
                bad = z
            else:
                good = z
        z = (good + bad) / 2
        return round(z, 1) if abs(z - round(z, 1)) < 0.02 else round(z, 2) if abs(z - round(z, 2)) < 6e-3 else z

    def lofts(self, close, until):
        """[(depth, feature)] from the outside in"""
        out = []
        size = lambda t: len(t) * abs(area2(t[len(t) // 2][1]))
        rest = sum(np.sqrt(size(t)) for t in self.tracks)
        for t in sorted(self.tracks, key=lambda t: -size(t)):
            part, rest = np.sqrt(size(t)) / max(rest, 1e-9), rest - np.sqrt(size(t))
            i0, i1 = t[0][0], t[-1][0]
            P = t[len(t) // 2][1]
            rim = np.hypot(*(np.roll(P, -1, 0) - P).T).sum()
            if rim < 0.5 * self.size or time.time() > until or self.wrap and len(t) < 4:
                continue
            z0 = self.lo if i0 == 0 else self.end(self.zs[i0], self.zs[i0 - 1], t[0][1])
            z1 = self.hi if i1 == len(self.zs) - 1 else self.end(self.zs[i1], self.zs[i1 + 1], t[-1][1])
            h = z1 - z0
            if h < max(0.4, 0.004 * (self.hi - self.lo)) or len(t) < 3 and h < 0.02 * (self.hi - self.lo) and len(self.tracks) > 12:
                continue
            now = time.time()                     # a skin that is all steps and ledges must not take the time of what comes after it
            for f, off in self.seams(self.stretches(z0, z1, dict(t), close, now + max(0.15, min(0.5, 1.5 * part)) * (until - now), len(t) < 6), z0, z1):
                f["body"] = 0
                out.append(({i: P for i, P in t if f["plane"]["offset"] <= self.zs[i] <= f["plane2"]["offset"]}, f, off))
        out = self.united(out, close, time.time() + 0.3 * (until - time.time()))
        out = [(at, *self.closer(f, off)) for at, f, off in out]
        for _, f, off in out:
            f.pop("followed", None)
            trace("    ring", f["op"], "corners", len(f["loops"][0].ents), "z %.2f..%.2f" % (f["plane"]["offset"], f["plane2"]["offset"]), "sections", 2 + len(f.get("mids", [])), "off", round(off, 3))
        out = [(at, f) for at, f, _ in out]
        return self.nested(self.handed(self.bridge(out)))

    @staticmethod
    def nested(out):
        """[(depth, feature)] in an order in which whatever stands inside something else comes after it, at every height"""
        n, before = len(out), [set() for _ in out]
        for x in range(n):
            for y in range(n):
                both = sorted(set(out[x][0]) & set(out[y][0])) if x != y else []
                if both:
                    i = both[len(both) // 2]
                    P, Q = out[x][0][i], out[y][0][i]
                    if abs(area2(P)) > abs(area2(Q)) and mostly_inside(P, Q):
                        before[y].add(x)
        depth, todo, done = [len(b) for b in before], set(range(n)), []
        while todo:
            free = [y for y in todo if not before[y] & todo] or [min(todo, key=lambda y: depth[y])]
            y = min(free, key=lambda y: (depth[y], -out[y][1]["distance"]))
            done.append((depth[y], out[y][1]))
            todo.discard(y)
        return done


def mostly_inside(P, Q):
    """Does the outline Q lie in P? A single point does not tell: the hollow of an open shell reaches a little way out of it"""
    import manifold3d as md
    p, q = (md.CrossSection([w if area2(w) > 0 else w[::-1]]) for w in (P, Q))
    return (p ^ q).area() > 0.5 * q.area()


def inside(P, q):
    a, b = P, np.roll(P, -1, 0)
    k = (a[:, 1] > q[1]) != (b[:, 1] > q[1])
    x = a[k, 0] + (q[1] - a[k, 1]) / (b[k, 1] - a[k, 1]) * (b[k, 0] - a[k, 0])
    return bool((x > q[0]).sum() % 2)


def bulk(q, d):
    """The stretch of a piece along d where it is not merely a sliver -> that stretch, or None if it is all of it"""
    u, v = frame(d)
    t = q.transform(np.c_[np.array([u, v, d]), np.zeros(3)].astype(float))
    lo, hi = t.bounding_box()[2], t.bounding_box()[5]
    zs = np.linspace(lo, hi, 27)[1:-1]
    A = np.array([t.slice(float(z)).area() for z in zs])
    full = np.median(A[A > 0.5 * A.max()]) if A.max() > 0 else 0
    ok = np.nonzero(A > 0.5 * full)[0]
    if not len(ok) or len(ok) == len(zs):
        return None

    def end(good, bad):
        for _ in range(11):
            z = (good + bad) / 2
            good, bad = (z, bad) if t.slice(float(z)).area() > 0.5 * full else (good, z)
        return good
    a = end(zs[ok[0]], zs[ok[0] - 1]) if ok[0] else lo
    b = end(zs[ok[-1]], zs[ok[-1] + 1]) if ok[-1] < len(zs) - 1 else hi
    if b - a > 0.99 * (hi - lo) or b - a < 1e-3:
        return None
    n = np.asarray(d, float)
    w = q.trim_by_plane(n.tolist(), float(a)).trim_by_plane((-n).tolist(), float(-b))
    return None if w.is_empty() else w


def details(teller, left, op, ds, until, most=60):
    """What is left between the skins and the part, piece by piece: straight bars wherever they fit."""
    import manifold3d as md
    solid, feats = teller.solid, []
    todo = [q for q in left.decompose() if q.volume() > 2e-5 * teller.volume and 2 * q.volume() > 0.12 * q.surface_area()]
    todo.sort(key=lambda q: -q.volume())
    trace("    details", op, len(todo), [round(q.volume(), 1) for q in todo[:8]])
    done = None
    for q in todo[:most]:
        if done is not None:
            q = q - done
        whole = q.volume()
        for _ in range(5):                        # the straight bars that take most of it away, one after the other
            if time.time() > until or q.is_empty() or q.volume() < max(2e-5 * teller.volume, 0.03 * whole):
                break
            best = None
            for d, w in [(d, w) for d in ds for w in (q, bulk(q, d)) if w is not None]:
                s, l0, l1 = shadow(w, d)
                e = min(0.08, 0.1 * (l1 - l0))    # a curved end may graze the part by a few hundredths
                bar = air.prism(s, d, l0 + e, l1 - e)
                wrong = (bar ^ solid) if op == "cut" else (bar - solid)
                if not wrong.is_empty():          # only the lines that stay clear of the part all the way
                    s = s - shadow(wrong, d)[0].simplify(1e-3)
                for c in parts(s, 0.05):
                    bar = air.prism(c, d, l0, l1)
                    gain = (bar ^ q).volume()
                    value = gain * (1 - 0.001 * min(c.num_vert(), 400))
                    if best is None or value > best[0]:
                        best = value, c, d, l0, l1, bar, gain
            if best is None or best[6] < 0.12 * whole:
                break
            _, c, d, l0, l1, bar, _ = best
            fs = teller.draw(c, d, l0, l1, op)
            if not fs:
                break
            feats += fs
            q = q - bar
            done = bar if done is None else done + bar
        rest = [w for w in q.decompose() if w.volume() > max(2e-5 * teller.volume, 0.05 * whole)] if not q.is_empty() else []
        for w in rest[:4]:                        # not to be had with straight bars
            if time.time() > until:
                break
            r = air.mesh_of(w, teller.tol)
            fs = teller.solve(r, op) if r is not None and len(r.F) < 1000 else None
            if fs:
                feats += fs
                done = w if done is None else done + w
            else:
                teller.missed = getattr(teller, "missed", 0) + w.volume()
    return feats


def change(b, a, n=24):
    """How much the slices of a solid change from one to the next along a: -0.5 where they stay the same (the sign
    makes the steadiest direction come first when sorting), 0 where they have nothing in common."""
    u, v = frame(a)
    t = b.transform(np.c_[np.array([u, v, a]), np.zeros(3)].astype(float))
    lo, hi = t.bounding_box()[2], t.bounding_box()[5]
    S = [t.slice(float(z)) for z in np.linspace(lo, hi, n + 2)[1:-1]]
    return sum((p ^ q).area() for p, q in zip(S, S[1:])) / -max(1e-9, sum(p.area() + q.area() for p, q in zip(S, S[1:])))


class Gauge:
    """How much of the part a solid lacks or has too much, by their surfaces, as a share of its volume. The volume itself says the wrong
    thing of a thin wall: as long as its hollow is not cut, the part comes out closer without that stretch of the wall altogether"""

    def __init__(self, m, b, n=1500):
        from .verify import sample
        self.m, self.n, self.volume = m, n, b.volume()
        self.P, _ = sample(m, n, np.random.default_rng(3))
        self.whole = lumps(b) < 2

    def __call__(self, H):
        from .hand import mesh
        from .verify import closest, sample
        if H.is_empty():
            return 9e99
        M = mesh(H)
        Q, _ = sample(M, self.n, np.random.default_rng(3))
        a, b = closest(self.P, M, 2.5)[0], closest(Q, self.m, 2.5)[0]
        return self.volume * float(1 - np.mean([(a < t).mean() + (b < t).mean() for t in (0.1, 0.5, 2.0)]) / 2)


class Sieve:
    """What Gauge says, for many choices out of the same bars, a thousand times as fast. Beside every point of the part, and on both sides
    of every bar's own skin, it is known once and for all in which bars the place lies; joins and cuts are then mere ands and ors"""
    STEPS = np.array([-2.0, -1.0, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1.0, 2.0])

    def __init__(self, gauge, bars, each=300):
        from .hand import mesh
        from .verify import closest, sample
        g, rng = gauge, np.random.default_rng(4)
        _, f = sample(g.m, g.n, np.random.default_rng(3))
        self.volume, self.n, self.k = g.volume, len(g.P), len(self.STEPS)
        X, W, D = [(g.P[:, None] + self.STEPS[None, :, None] * g.m.N[f][:, None]).reshape(-1, 3)], [], []
        skin = [q.surface_area() for _, q in bars]
        for (_, q), a in zip(bars, skin):
            M = mesh(q)
            k = int(np.clip(each * len(bars) * a / sum(skin), 60, 3 * each))
            Q, f = sample(M, k, rng)
            X.append(np.stack([Q - 0.02 * M.N[f], Q + 0.02 * M.N[f]], 1).reshape(-1, 3))
            W.append(np.full(len(Q), a / len(Q)))
            D.append(closest(Q, g.m, 2.5)[0])
        X = np.ascontiguousarray(np.vstack(X))
        self.w, D = np.concatenate(W), np.concatenate(D)
        self.near = np.array([D < t for t in (0.1, 0.5, 2.0)], float) * self.w
        self.within = [np.asarray(q.winding_number(X)) != 0 for _, q in bars]
        self.cut = [f["op"] != "join" for f, _ in bars]
        self.own = np.repeat(np.arange(len(bars)), [len(w) for w in W])

    def solid(self, chosen):
        """Which of the places lie in the solid these bars make, one after the other"""
        H = np.zeros(len(self.within[0]), bool)
        for i in chosen:
            if self.cut[i]:
                H &= ~self.within[i]
            else:
                H |= self.within[i]
        return H

    def miss(self, chosen):
        H = self.solid(chosen)
        part, own = H[:self.n * self.k].reshape(self.n, self.k), H[self.n * self.k:].reshape(-1, 2)
        ends = part[:, :-1] & ~part[:, 1:]        # the skin lies between these two, with the solid on the right side of it
        mid = self.k // 2 - 1
        there = [ends[:, mid], ends[:, mid - 2:mid + 3].any(1), ends.any(1)]
        skin = own[:, 0] != own[:, 1]             # the skin of a cut has the solid outside
        full = float(self.w[skin].sum())
        if not full:
            return 9e99
        return self.volume * float(1 - np.mean([t.mean() + n[skin].sum() / full for t, n in zip(there, self.near)]) / 2)


    def idle(self, chosen):
        """Those that change nothing: no place at all is in or out because of them"""
        H = self.solid(chosen)
        return [i for i in chosen[1:] if (self.solid([j for j in chosen if j != i]) == H).all()]


def lumps(b, least=1e-3):
    """Of how many pieces a solid consists, leaving out crumbs"""
    v = np.array([q.volume() for q in b.decompose()]) if not b.is_empty() else np.zeros(0)
    return int((v > least * v.sum()).sum())


def solids(feats):
    """[(step, its solid)], without those that make none"""
    from .verify import simulate
    bars = []
    for f in feats:
        try:
            q = simulate([dict(f, op="new")], 1, rough=True)[0]
            if not q.is_empty():
                bars.append((f, q))
        except (ValueError, RuntimeError, IndexError):
            pass
    return bars


def weed(feats, b, until, gauge=None, others=()):
    """Leave out every loft without which the rest comes closer to the solid b -> (lofts, solid, how much is missed). By the volume, if
    there is no gauge. others: what else was found, slicing the part in other directions: lists of lofts, each a history of its own"""
    bars = solids(feats)
    while bars and bars[0][0]["op"] != "join":
        bars.pop(0)

    def build(bars):
        H = bars[0][1]
        for f, q in bars[1:]:
            H = H + q if f["op"] == "join" else H - q
        return H, gauge(H) if gauge else (b - H).volume() + (H - b).volume()
    if not bars:
        return [], None, 9e99
    if gauge:
        sets = [list(range(len(bars)))]
        for w in others:
            w = solids(w)
            if w and w[0][0]["op"] == "join":
                sets.append([len(bars) + i for i in range(len(w))])
                bars = bars + w
        return sifted(bars, sets, b, until, gauge, build)
    H, miss = build(bars)
    for _ in range(3):
        before = miss
        for f, q in sorted(bars[1:], key=lambda x: -x[1].volume()):
            if time.time() > until:
                break
            less = [x for x in bars if x[0] is not f]
            G, now = build(less)
            if now < miss - 1e-5 * b.volume():
                trace("    without", f["type"], f["op"], "z %.2f..%.2f" % (f["plane"]["offset"], f["plane2"]["offset"]) if "plane2" in f else "", round(miss), "->", round(now))
                bars, H, miss = less, G, now
        if miss > before - 1e-3 * b.volume():
            break
    return [f for f, _ in bars], H, miss


def sifted(bars, sets, b, until, gauge, build):
    """weed() by the surface the bars make. They may come from several ways of slicing the part: each of the sets is tried as a beginning,
    and then whatever helps most is added, left out or exchanged, as long as it is worth a step"""
    sieve, whole = Sieve(gauge, bars), b.volume()
    big = [q.volume() for _, q in bars]
    price = [whole * (1e-3 + 1e-4 * sum(len(q.ents) for q in f["loops"])) for f, _ in bars]
    best = None
    for s, chosen in enumerate(sets):
        chosen, never, loose = list(chosen), set(), None
        now, end = sieve.miss(chosen), time.time() + (until - time.time()) / (len(sets) - s)
        while time.time() < end:
            free = [j for j in range(len(bars)) if j not in chosen]
            moves = [(sieve.miss(c) + sum(price[j] for j in c if j not in chosen) - sum(price[j] for j in chosen if j not in c), -big[i], c, (i, None))
                     for i in chosen[1:] for c in [[j for j in chosen if j != i]] if (i, None) not in never]
            if free:
                last = max((x for x, j in enumerate(chosen) if bars[j][0]["op"] == "join"), default=0) + 1
                for j in free:
                    spots = {len(chosen)} if bars[j][0]["op"] != "join" else {len(chosen), last}
                    for p in spots:               # at the end, or a block before the cuts that end the history
                        if (p, j) not in never:
                            c = chosen[:p] + [j] + chosen[p:]
                            moves.append((sieve.miss(c) + price[j], big[j], c, (p, j)))
                    for x, i in enumerate(chosen):
                        if bars[i][0]["op"] == bars[j][0]["op"] and (-1 - i, j) not in never:
                            c = chosen[:x] + [j] + chosen[x + 1:]
                            moves.append((sieve.miss(c) + price[j] - price[i], big[j], c, (-1 - i, j)))
                            if time.time() > end:
                                break
            moves = [q for q in moves if q[0] < now]
            if not moves:
                break
            cost, _, c, move = min(moves, key=lambda q: q[:2])
            if gauge.whole:
                H = loose if loose is not None else lumps(build([bars[j] for j in chosen])[0])
                G = lumps(build([bars[j] for j in c])[0])
                if G > H:                         # better by itself, but what it held together falls apart
                    never.add(move)
                    continue
                loose = G
            trace("    %d steps -> %d: %d ->" % (len(chosen), len(c), now), round(sieve.miss(c)))
            chosen, now = c, sieve.miss(c)
        while len(chosen) > 1 and (none := sieve.idle(chosen)):
            chosen.remove(min(none, key=lambda i: big[i]))
        total = sieve.miss(chosen) + sum(price[j] for j in chosen)
        if best is None or total < best[0]:
            best = total, chosen
    H, miss = build([bars[j] for j in best[1]])
    return [bars[j][0] for j in best[1]], H, miss


def skin_along(b, a, until):
    """How well a few lofts along a follow the outer skin: the share of the height they cover, less a little for each. Slices that
    lie well on each other say little about that: those of a thin wall hardly do in any direction"""
    S = Stack(b, a, 41, TAUT)
    if not S.tracks or time.time() > until:
        return -1.0
    S.tracks = [max(S.tracks, key=lambda t: len(t) * abs(area2(t[len(t) // 2][1])))]
    got = [f for _, f in S.lofts(0.25, until)]
    return sum(f["distance"] for f in got) / (S.hi - S.lo) - 0.04 * len(got)


def walls_along(b, a, until, gauge):
    """The same for the walls as they are: the share of the surface that lofts along a put right -> (that, the lofts)"""
    S = Stack(b, a, 41)
    if not S.tracks or time.time() > until:
        return -1.0, []
    got, _, miss = weed([upright(f) for _, f in S.lofts(0.25, until)], b, until + 5, gauge)
    return max(-1.0, 1 - miss / b.volume()), got


def along_first(b, ds, until, gap=TAUT, gauge=None, found=None):
    """The directions to slice a part in, the likeliest first: those its outer skin can be followed in, or its walls if they are read as
    they are, as long as there is time to try. found: a list for the lofts that were made on the way, the best ones first"""
    ds = sorted(ds, key=lambda a: change(b, a))
    ds = [a for k, a in enumerate(ds) if not any(abs(a @ q) > 0.999 for q in ds[:k])]
    tried = []
    for k, a in enumerate(ds[:5]):
        left = until - time.time()
        if left < 2:
            break
        # in the direction the slices change least in, a part is mostly as it was made
        end = time.time() + left / (min(5, len(ds)) - k) * 1.5
        how, got = walls_along(b, a, end, gauge) if gap == 0 else (skin_along(b, a, end), [])
        tried.append((-how * (1.0 if k else 1.2 if gap else 1.05), k, got))
        trace("  skin along" if gap else "  walls along", a.round(3), "follows", round(-tried[-1][0], 2))
    tried.sort(key=lambda x: x[:2])
    if found is not None:
        found += [got for how, _, got in tried if got and how < -0.2]
    return [ds[k] for _, k, _ in tried] + ds[len(tried):]


def upright(f):
    """A loft that stays the same from end to end is an extrusion"""
    if f["type"] != "loft" or f.get("mids"):
        return f
    P, Q = f["loops"][0].polygon(0.02), f["loops2"][0].polygon(0.02)
    if max(skins.gap(P, Q).max(), skins.gap(Q, P).max()) > 0.03:
        return f
    return dict({k: v for k, v in f.items() if k not in ("loops2", "plane2", "mids")}, type="extrude", on_face=False)


def openings(b, lofts, most=12):
    """The lofted openings among these, each by itself: those that are plain to draw and stay clear of the solid b"""
    from .verify import simulate
    out = []
    for f in lofts:
        if f["op"] != "cut" or max(len(q.ents) for q in f["loops"] + f.get("loops2", [])) > 16:
            continue
        try:
            q = simulate([dict(f, op="new")], 1)[0]
            if q.volume() > 2e-3 * b.volume() and (q ^ b).volume() < 0.04 * q.volume():
                out.append((q.volume(), len(out), f))
        except (ValueError, RuntimeError, IndexError):
            continue
    return [f for *_, f in sorted(out, reverse=True)[:most]]


def walled(skin, b, m, t, gauge):
    """The outer skin made solid, and one Shell for all that is hollow in it, as anybody would make a wall of one thickness
    -> (features, solid, volume missed) or None"""
    from .verify import simulate
    if not skin:
        return None
    try:
        fs = [dict(f, op="join" if k else "new", body=0) for k, f in enumerate(sorted(skin, key=lambda f: -f["distance"]))]
        H = simulate(fs, 1)[0]
        open_ = hollow.gaps(H, m, t)
        if not open_:
            return None
        f = dict(type="shell", op="shell", thickness=round(t, 4), open_faces=[p for p, _ in open_], normals=[n for _, n in open_], normal=open_[0][1], body=0)
        H = simulate(fs + [f], 1)[0]
    except (ValueError, RuntimeError, IndexError):
        return None
    return fs + [f], H, gauge(H)


def shell(rec, m, tol, pick=0, patience=200):
    """A complete history for a lofted, hollow part, or None. pick: how to read its slices; as they are, with the
    openings bridged, or with a skin stretched round them; from 3 on, the same with fewer sections. 8: that skin made solid,
    and a Shell for the hollow, where the wall is of one thickness. From 9 on: the same ones again, sliced in the second best
    direction."""
    from .retell import ways
    other, pick = divmod(pick, 9)
    until = time.time() + patience
    b = air.solid_of(m)
    teller, part = Teller(rec, m, tol), m
    sheet = getattr(rec, "sheet", None)           # without the bosses and holes on it: nobody lofts round those, they come afterwards
    if sheet is not None:
        m, b = sheet, air.solid_of(sheet)
    # square to the world or to a big flat face; facets of a curved skin only come close to that
    key, inv = np.unique(np.round(m.N * np.sign(m.N[np.arange(len(m.N)), np.abs(m.N).argmax(1)])[:, None], 4), axis=0, return_inverse=True)
    w = np.bincount(inv.reshape(-1), m.area)
    ds = list(np.eye(3)) + [key[k] / np.linalg.norm(key[k]) for k in np.argsort(-w)[:3]]
    ds += [d for d in ways(m, 6) if not any(abs(d @ q) > 0.999 for q in ds)]
    best, seen, all_, gap = None, [], [], (0.0, 0.08, TAUT)[pick % 3]
    gauge = Gauge(m, b)
    thick = hollow.wall(m) if pick > 5 else (0.0, 0.0)
    if pick > 5 and thick[1] < 0.25:
        return None
    quick = []
    for a in along_first(b, ds, time.time() + 0.2 * patience, gap, gauge, quick)[other:]:
        if any(abs(a @ q) > 0.999 for q in seen) or best and (best[2] < 0.04 * m.volume or time.time() > until - 0.6 * patience or len(seen) > 2):
            continue
        seen.append(a)
        told = [(depth, upright(f)) for depth, f in Stack(b, a, 81, gap).lofts(0.25 if 2 < pick < 6 else 0.05, until - 0.3 * patience)]
        lofts = [f for _, f in told]
        quick, before = quick + [lofts], quick
        all_ += lofts
        got = walled([f for depth, f in told if not depth and f["op"] == "join"], b, m, thick[0], gauge) if thick[1] else weed(list(lofts), b, until - 0.2 * patience, gauge, before)
        if got is None:
            continue
        trace("  along", a.round(3), gap or "", "misses", round(got[2], 1), "of", round(m.volume, 1))
        if best is None or got[2] < best[2]:
            best = got
    if best is None:
        return None
    feats, H, miss = best
    trace("  misses", round(miss, 1))
    if miss > 0.6 * m.volume:
        # no skin to be had; but the ducts in it may be just what every other way of telling the part lacks (see convert.pooled)
        feats = openings(b, all_)
        if not feats:
            return None
        s, lo, hi = shadow(b, np.array(feats[0]["plane"]["n"], float))
        body = teller.draw(max(s.decompose(), key=lambda q: q.area()).simplify(0.05), np.array(feats[0]["plane"]["n"], float), lo, hi, "join")
        if not body:
            return None
        feats = body + feats
        feats[0]["op"] = "new"
        for q in feats:
            q["body"] = 0
        return feats
    feats[0]["op"] = "new"
    from .hand import Hand
    from .worth import earned
    whole = [dict(f, body=0) for f in feats]
    feats = islands.added(whole, getattr(rec, "details", ()), part, tol)
    if len(feats) > len(whole):
        from .verify import simulate
        try:
            H = simulate(feats, 1)[0]
        except (ValueError, RuntimeError, IndexError):
            feats = whole
    m = part
    h = Hand(rec, m, tol, until)                  # what is still to come has to put more of the surface right, step by step
    hit = h.far(h.P, H, 0.08) < 0.08
    got = h.grow(feats, H, hit)
    trace("  then, step by step: right %.1f%% -> %.1f%%" % (100 * hit.mean(), 100 * got[2]), "steps", len(got[1]))
    for q in got[1]:
        q["body"] = 0
    return earned(got[1], m, until + 0.3 * patience, log=trace)
