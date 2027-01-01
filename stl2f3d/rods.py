"""Bars, handles and frames: round rods, straight or bent, led along their centre lines.

Move every point of a round rod inwards by its radius and all of them end up on its centre line, however the rod
runs. So the centre lines are traced through the crowd of such points; what is added to the rods or cut out of
them comes after."""
import time
import numpy as np
from . import air, skins
from .retell import Teller, ways
from .segment import unit
from .shells import details, weed

trace = lambda *a: None


class Run:
    """A straight stretch of centre line from a to b."""

    def __init__(self, a, b, faces):
        self.a, self.b, self.faces = a, b, faces

    @property
    def d(self):
        return unit(self.b - self.a)

    @property
    def long(self):
        return float(np.linalg.norm(self.b - self.a))


def rims(m):
    """Points along the gently bent edges: (point, outward normal between its two faces, share of the length, radius
    the bend suggests)"""
    tw = m.twin
    h = np.nonzero((tw >= 0) & (np.arange(len(tw)) < tw))[0]
    f, g = h // 3, tw[h] // 3
    a, b = m.V[m.F.reshape(-1)[h]], m.V[m.F[:, [1, 2, 0]].reshape(-1)[h]]
    c = np.clip((m.N[f] * m.N[g]).sum(1), -1, 1)
    e = b - a
    L = np.linalg.norm(e, axis=1)
    X = m.V[m.F].mean(1)
    out = ((X[g] - X[f]) * m.N[f]).sum(1) < 0     # only where the solid bulges
    keep = out & (c < np.cos(np.radians(1.5))) & (c > np.cos(np.radians(46))) & (L > 1e-6)
    a, e, L, f, g, c = a[keep], e[keep], L[keep], f[keep], g[keep], c[keep]
    n = unit_rows(m.N[f] + m.N[g])
    d = e / L[:, None]
    # how wide the two faces are across the edge: the middle of a strip is half its width away
    wide = lambda k: 2 * m.area[k] / L
    half = np.arccos(c) / 2
    return a, e, L, n, np.minimum(wide(f), wide(g)) / 2 / np.tan(half), d


def radius(m, R, L):
    """The radii most of the bent edges agree on, best first"""
    ok = (R > 0.004 * m.diag) & (R < 0.12 * m.diag)
    if ok.sum() < 20:
        return []
    x = np.log(R[ok])
    H, at = np.histogram(x, np.arange(x.min(), x.max() + 0.03, 0.02), weights=L[ok])
    S = np.convolve(H, [1, 1, 1], "same")
    out = []
    for k in np.argsort(-S):
        if S[k] < 0.06 * S.sum() / 3 or len(out) > 3:
            break
        r = float(np.exp(at[min(k, len(at) - 1)] + 0.01))
        if all(abs(r - q) > 0.06 * q for q in out):
            out.append(r)
    return out


def middles(rim, r):
    """The points of the rims moved inwards by r, where they gather from all around -> points, directions, how many"""
    from scipy.spatial import cKDTree
    a, e, L, n, _, _ = rim
    k = np.maximum(1, np.ceil(L / (0.35 * r)).astype(int))
    if k.sum() > 60000:
        return None
    i = np.repeat(np.arange(len(L)), k)
    t = (np.concatenate([np.arange(q) for q in k]) + 0.5) / k[i]
    Q, N = a[i] + t[:, None] * e[i] - r * n[i], n[i]
    if len(Q) > 60000:
        return None
    tree, P, D, W = cKDTree(Q), [], [], []
    # all of them are neighbours, but not each has to be asked: a dozen or more point at the same middle
    ask = Q[::max(1, len(Q) // 5000)]
    for near in tree.query_ball_point(ask, 0.4 * r):
        if len(near) < 8:
            continue
        M = N[near]
        w, U = np.linalg.eigh(M.T @ M)
        x = Q[near]
        off = np.linalg.norm(np.cross(x - x.mean(0), U[:, 0]), axis=1)
        tight = off < 0.1 * r
        if w[0] < 0.08 * w.sum() and w[1] > 0.2 * w.sum() and np.linalg.norm(M.mean(0)) < 0.55 and tight.mean() > 0.6:
            P.append(x[tight].mean(0))
            D.append(U[:, 0])
            W.append(tight.sum())
    return (np.array(P), np.array(D), np.array(W)) if len(P) > 5 else None


def trace_lines(C, r):
    """Follow the centre lines -> [points along each]"""
    from scipy.spatial import cKDTree
    P, D, W = C
    tree, used, out, step = cKDTree(P), np.zeros(len(P), bool), [], 0.3 * r

    def follow(p, d):
        way, start = [], p
        for _ in range(4000):
            if len(way) > 20 and np.linalg.norm(p - start) < 0.6 * step:
                return way                        # once round
            hit = None
            for jump in (1, 2, 3, 5, 7, 10):      # past a hole or a joint
                q = p + jump * step * d
                near = [i for i in tree.query_ball_point(q, 0.35 * r) if not used[i] and abs(D[i] @ d) > (0.8 if jump < 3 else 0.97)]
                if near:
                    hit = near
                    break
            if hit is None:
                return way
            c = np.average(P[hit], axis=0, weights=W[hit])
            v = (D[hit] * np.sign(D[hit] @ d)[:, None] * W[hit][:, None]).sum(0)
            d2 = unit(v)
            c = c + ((q - c) @ d2) * d2           # beside where we are, not ahead or behind
            if (c - p) @ d < 0.2 * step:
                return way
            p, d = c, d2
            way.append(p)
        return way
    for s in np.argsort(-W):
        if used[s]:
            continue
        ahead, back = follow(P[s], D[s]), follow(P[s], -D[s])
        Q = np.array(back[::-1] + [P[s]] + ahead)
        for i in tree.query_ball_point(Q, 0.6 * r):
            used[i] = True
        if len(Q) > 3 and np.linalg.norm(np.diff(Q, axis=0), axis=1).sum() > 0.8 * r:
            out.append(Q)
    return out


def smooth(Q):
    """Each point on the parabola through its neighbours, without the scatter of the facets"""
    if len(Q) < 7:
        return Q
    out = Q.copy()
    for i in range(len(Q)):
        k = slice(max(0, i - 3), min(len(Q), i + 4))
        t = np.arange(k.start, k.stop) - i
        out[i] = np.array([np.polyval(np.polyfit(t, Q[k, c], 2), 0.0) for c in range(3)])
    return out


def centred(rim, Q, r):
    """Each point moved to where the wall around it is r away on all sides"""
    from scipy.spatial import cKDTree
    a, e, L = rim[0], rim[1], rim[2]
    D = np.gradient(Q, axis=0)
    D = unit_rows(D)
    k = np.maximum(1, np.ceil(L / (0.25 * r)).astype(int))
    i = np.repeat(np.arange(len(L)), k + 1)
    t = np.concatenate([np.linspace(0, 1, q + 1) for q in k])
    X, run, end = a[i] + t[:, None] * e[i], rim[5][i], (t == 0) | (t == 1)
    tree, out = cKDTree(X), Q.copy()
    for j, (q, d) in enumerate(zip(Q, D)):
        near = np.array(tree.query_ball_point(q, 1.2 * r), int)
        if len(near) < 6:
            continue
        near = near[end[near] | (np.abs(run[near] @ d) > 0.95)]      # an edge across the rod cuts its corners
        c = q
        for _ in range(3):
            w = X[near] - c
            along = w @ d
            w = w - along[:, None] * d
            o = np.linalg.norm(w, axis=1)
            ok = (np.abs(o - r) < 0.05 * r) & (np.abs(along) < 0.45 * r)
            n = w[ok] / o[ok][:, None]
            if ok.sum() < 6 or np.linalg.norm(n.mean(0)) > 0.75:
                break
            move = np.linalg.lstsq(np.vstack([n, 10 * d]), np.r_[o[ok] - r, 0.0], rcond=None)[0]
            if np.linalg.norm(move) > 0.1 * r:
                break
            c = c + move
        out[j] = c
    return out


def wall(rim, lines, r):
    """The radius: how far the corners of the facets really are from the centre lines"""
    from scipy.spatial import cKDTree
    A = np.vstack(lines)
    D = np.vstack([np.gradient(Q, axis=0) for Q in lines])
    X = rim[0]
    _, k = cKDTree(A).query(X)
    w = X - A[k]
    d = unit_rows(D[k])
    o = np.linalg.norm(w - (w * d).sum(1)[:, None] * d, axis=1)
    o = o[(o > 0.95 * r) & (o < 1.06 * r) & (np.abs((w * d).sum(1)) < 0.3 * r)]
    if len(o) < 20:
        return r
    H, at = np.histogram(o / r, np.arange(0.95, 1.061, 0.002))
    k = int(np.argmax(np.convolve(H, np.ones(5), "same")))         # where most of them are, not their middle
    near = o[np.abs(o / r - at[k] - 0.001) < 0.006]
    return float(np.median(near)) if len(near) else r


def longer(m, p, d, r):
    """How far beyond p, in the direction d, the round wall goes on"""
    X = m.V - p
    t = X @ d
    out = X - t[:, None] * d
    off = np.linalg.norm(out, axis=1)
    on = (np.abs(off - r) < 0.05 * r) & (t > -0.5 * r) & (t < 8 * r)
    f = np.nonzero((on[m.F].sum(1) > 1) & (np.abs(m.N @ d) < 0.3))[0]  # only facets that face away from the line: not the rim of a foot
    k = np.unique(m.F[f][on[m.F[f]] & ((m.N[f][:, None] * out[m.F[f]]).sum(2) > 0.8 * r)])
    ok = np.sort(t[k])
    far = 0.0
    for x in ok:
        if x > far + 2.0 * r:
            break
        far = max(far, float(x))
    return p + far * d


def unit_rows(X):
    return X / np.maximum(np.linalg.norm(X, axis=1), 1e-12)[:, None]


def bend(x, y, r):
    """Do two stretches meet in a bend? -> (which end of x, which of y, corner, how far the arc begins from it) or None"""
    best = None
    for i, p in enumerate((x.a, x.b)):
        for j, q in enumerate((y.a, y.b)):
            dx, dy = (x.b - x.a) if i else (x.a - x.b), (y.b - y.a) if j else (y.a - y.b)
            dx, dy = unit(dx), unit(dy)           # both point at the bend
            c = float(dx @ dy)
            if c > 0.98 or c < -0.9998:           # hairpin, or one line
                continue
            A = np.c_[dx, -dy]
            t, _, _, _ = np.linalg.lstsq(A, q - p, rcond=None)
            X, Y = p + t[0] * dx, q + t[1] * dy
            if np.linalg.norm(X - Y) > 0.12 * r + 0.02 or min(t) < -1.5 * r or max(t) > 25 * r or abs(t[0] - t[1]) > 1.5 * r + 0.2 * max(t):
                continue
            g = float(max(t))
            if best is None or g < best[0]:
                best = g, i, j, (X + Y) / 2, max(0.0, float(t.mean()))
    return best


def beside(p, x):
    """Distance of a point from a stretch, away from its two ends"""
    t = (p - x.a) @ x.d
    return float(np.linalg.norm(p - x.a - t * x.d)) if 0.1 * x.long < t < 0.9 * x.long else 9e9


def chains(R, r):
    """Stretches joined end to end -> [[(corner, arc length to its start)]] as paths of points"""
    pairs = sorted(((q[0], a, b, q) for a in range(len(R)) for b in range(a + 1, len(R)) for q in [bend(R[a], R[b], r)] if q), key=lambda x: x[0])
    at = [{} for _ in R]                          # run -> end -> (other run, its end, corner, start)
    ends = [(k, p) for k, x in enumerate(R) for p in (x.a, x.b)]
    for _, a, b, (_, i, j, X, g) in pairs:
        # three or more that meet are a joint of a frame: each stays a rod of its own
        if sum(np.linalg.norm(p - X) < max(2.5 * r, 1.2 * g) or R[k].long > 1 and beside(X, R[k]) < 0.7 * r for k, p in ends) > 2:
            continue
        root = lambda k: next(n for n, c in enumerate(groups) if k in c)
        groups = linked(at)
        if i in at[a] or j in at[b] or root(a) == root(b):
            continue
        at[a][i], at[b][j] = (b, j, X, g), (a, i, X, g)
    out, seen = [], set()
    for k in sorted(range(len(R)), key=lambda k: len(at[k])):
        if k in seen:
            continue
        end = next((e for e in (0, 1) if e not in at[k]), 0)      # start at a free end
        path, x, e = [((R[x_].a, R[x_].b)[end], None) for x_ in (k,)], k, end
        while True:
            seen.add(x)
            far = 1 - e
            if far not in at[x] or at[x][far][0] in seen:
                path.append(((R[x].a, R[x].b)[far], None))
                break
            y, j, X, g = at[x][far]
            path.append((X, g))
            x, e = y, j
        out.append(path)
    return out


def linked(at):
    groups = [{k} for k in range(len(at))]
    for k, q in enumerate(at):
        for o in q.values():
            a, b = next(g for g in groups if k in g), next(g for g in groups if o[0] in g)
            if a is not b:
                a |= b
                groups.remove(b)
    return groups


def drawn(path, r):
    """A path of corners as lines and arcs, or None when the bends leave no room"""
    P, out = [p for p, _ in path], []
    last = P[0]
    for k in range(1, len(P) - 1):
        g, X = path[k][1], P[k]
        u, w = unit(P[k - 1] - X), unit(P[k + 1] - X)
        half = np.arccos(np.clip(u @ w, -1, 1)) / 2
        R = g * np.tan(half)
        room = min(np.linalg.norm(X - last), np.linalg.norm(P[k + 1] - X))
        if g < 0.05 * r or R < 1.02 * r and g > 0.3 * r or g > room + 1e-6:
            g = 0.0
        a, b = X + g * u, X + g * w
        if np.linalg.norm(a - last) > 1e-3:
            out.append(dict(t="line", a=last.tolist(), b=a.tolist()))
        if g:
            m = unit(u + w)
            c = X + m * (R / np.sin(half))
            out.append(dict(t="arc", a=a.tolist(), b=b.tolist(), mid=(c - R * m).tolist(), c=c.tolist(), r=float(R)))
        last = b
    out.append(dict(t="line", a=last.tolist(), b=P[-1].tolist()))
    return out


def steady(Q, r):
    """The first points of a line wander where the bar runs into something. If it is straight right after, they go onto that."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    if s[-1] < 4 * r:
        return Q
    i = (s > 0.7 * r) & (s < 2.7 * r)
    if i.sum() < 4:
        return Q
    c = Q[i].mean(0)
    d = np.linalg.svd(Q[i] - c, full_matrices=False)[2][0]
    on = lambda X: c + ((X - c) @ d)[:, None] * d
    if np.linalg.norm(on(Q[i]) - Q[i], axis=1).max() > 0.01 + 0.012 * r:
        return Q
    Q, first = Q.copy(), s <= 0.7 * r
    Q[first] = on(Q[first])
    way = np.sign((Q[-1] - Q[0]) @ d) if abs((Q[i][-1] - Q[i][0]) @ d) < 1e-9 else np.sign((Q[i][-1] - Q[i][0]) @ d)
    t = (Q @ d) * way
    keep = np.ones(len(Q), bool)
    keep[first] = t[first] < t[np.nonzero(i)[0][0]]
    return Q[keep]


def cornered(Q, r):
    """A line in space as straight stretches with an arc between them, the way a person draws a bent pipe that does not
    lie in one plane; or None if it is no such thing"""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    X = np.c_[[np.interp(np.linspace(0, s[-1], max(40, int(s[-1] / (0.15 * r)))), s, Q[:, k]) for k in range(3)]].T
    near = 0.015 + 0.012 * r

    def straight(i, j):
        d = unit(X[j] - X[i])
        w = X[i:j + 1] - X[i]
        return np.linalg.norm(w - (w @ d)[:, None] * d, axis=1).max() < near
    runs, i, least = [], 0, max(4, int(1.0 * r / np.linalg.norm(X[1] - X[0])))
    while i + least < len(X):
        if not straight(i, i + least):
            i += 1
            continue
        j = i + least
        while j + 1 < len(X) and straight(i, j + 1):
            j += 1
        c = X[i:j + 1].mean(0)
        d = np.linalg.svd(X[i:j + 1] - c, full_matrices=False)[2][0]
        runs.append((c, d * np.sign(d @ (X[j] - X[i])), i, j))
        i = j
        if len(runs) > 1:                         # the same stretch, with a small jog where another bar joins it
            (c, d, a, b), (e, w, p, q) = runs[-2:]
            if d @ w > 0.9985 and np.linalg.norm(np.cross(X[p] - c, d)) < 0.15 * r and np.linalg.norm(np.cross(X[b] - e, w)) < 0.15 * r:
                runs[-2:] = [(c, d, a, q) if b - a >= q - p else (e, w, a, q)]
    # on a wide bend a short piece looks straight as well
    runs = [q for k, q in enumerate(runs) if k in (0, len(runs) - 1) or np.linalg.norm(X[q[3]] - X[q[2]]) > 2 * r]
    if not 2 <= len(runs) <= 12:
        return None
    c, d, *_ = runs[0]
    path = [(c + ((X[0] - c) @ d) * d, None)]
    for (c, d, _, j), (e, w, i, _) in zip(runs, runs[1:]):
        t = np.linalg.lstsq(np.c_[d, -w], e - c, rcond=None)[0]
        p, q = c + t[0] * d, e + t[1] * w
        turn = float(np.arccos(np.clip(d @ w, -1, 1)))
        if np.linalg.norm(p - q) > 0.15 * r + 0.05 or turn < 0.02:
            return None
        o, half = (p + q) / 2, (np.pi - turn) / 2
        room = np.linalg.norm(X[max(j - 2, 0):i + 3] - o, axis=1).min()
        R = room / (1 / np.sin(half) - 1)         # how closely the line passes the corner tells the radius
        R = round(R, 1) if abs(round(R, 1) - R) < 0.05 * R else R
        path.append((o, float(R / np.tan(half)) if R > 1.02 * r else 0.0))       # tighter than the bar is thick: a sharp corner
    c, d, *_ = runs[-1]
    path.append((c + ((X[-1] - c) @ d) * d, None))
    for k in range(len(path) - 1):                # an arc after the other: they may not run into each other
        g = sum(q[1] or 0 for q in path[k:k + 2])
        long = np.linalg.norm(path[k + 1][0] - path[k][0])
        if g > long:
            path[k:k + 2] = [(o, a and a * long / g * 0.999) for o, a in path[k:k + 2]]
    out = drawn(path, r)
    many = lambda e: int(np.linalg.norm(np.subtract(e["b"], e["a"])) * 1.6 / (0.05 * r)) + 2
    P = np.vstack([np.linspace(e["a"], e["b"], many(e)) if e["t"] == "line" else _arc(e, many(e)) for e in out])
    far = np.array([np.linalg.norm(P - x, axis=1).min() for x in X[::3]])
    return out if np.percentile(far, 80) < 0.04 + 0.01 * r and far.max() < 0.25 * r else None      # neat, but not at the cost of being right


def _arc(e, count=30):
    c = np.array(e["c"])
    a, m = np.array(e["a"]) - c, np.array(e["mid"]) - c
    n = unit(np.cross(a, m))
    t = np.linspace(0, 2 * np.arccos(np.clip(unit(a) @ unit(m), -1, 1)), count)[:, None]
    return c + np.cos(t) * a + np.sin(t) * np.cross(n, a)


def round_the_corner(path, r):
    """Tight bends as one arc. In a bend hardly wider than the bar itself the middle of the wall is hard to tell, and comes
    out as a few wobbly pieces of curve, which no bar can be led along."""
    out, i = [], 0
    while i < len(path):
        j = i
        while j < len(path) and (path[j]["t"] == "spline" or j > i and path[j]["t"] == "line" and np.linalg.norm(np.subtract(path[j]["b"], path[j]["a"])) < 0.5 * r):
            j += 1
        while j > i and path[j - 1]["t"] == "line":
            j -= 1
        if j == i or not out or j == len(path) or out[-1]["t"] != "line" or path[j]["t"] != "line":
            out += path[i:max(j, i + 1)]
            i = max(j, i + 1)
            continue
        x, y = out[-1], path[j]
        a, b, c, d = (np.array(q, float) for q in (x["a"], x["b"], y["a"], y["b"]))
        Q = np.vstack([np.array(e["pts"], float) if e["t"] == "spline" else np.array([e["a"], e["b"]], float) for e in path[i:j]])
        u, w = unit(a - b), unit(d - c)           # both point away from the bend
        t = np.linalg.lstsq(np.c_[-u, w], b - c, rcond=None)[0]
        p, q = b + t[0] * u, c + t[1] * w
        X, half, best = (p + q) / 2, np.arccos(np.clip(u @ w, -1, 1)) / 2, None
        lo, hi = 1.05 * r / np.tan(half), 0.98 * min((a - X) @ u, (d - X) @ w)
        if np.linalg.norm(p - q) < 0.1 * r and 0.6 < half < 1.5 and (a - X) @ u > 0.3 * r and (d - X) @ w > 0.3 * r:      # mitred, without an arc
            best = float(np.minimum(*(np.linalg.norm(Q - X - ((Q - X) @ e)[:, None] * e, axis=1) for e in (u, w))).max()), 0.0, 0.0, X
        if np.linalg.norm(p - q) < 0.1 * r and 0.2 < half < 1.5 and hi > lo:
            m = unit(u + w)
            for g in np.linspace(lo, min(hi, max(lo, 3 * max((b - X) @ u, (c - X) @ w))), 40):
                R = g * np.tan(half)
                o = X + m * (R / np.sin(half))
                v = Q - o
                on = (v @ u < 0) & (v @ w < 0)    # beside the arc; else beside one of the two lines
                away = np.where(on, np.abs(np.linalg.norm(v, axis=1) - R), np.minimum(*(np.linalg.norm(Q - X - ((Q - X) @ e)[:, None] * e, axis=1) for e in (u, w))))
                if best is None or away.max() < best[0]:
                    best = float(away.max()), g, R, o
        if best is None or best[0] > 0.1 * r + 0.03:
            out += path[i:j]
            i = j
            continue
        _, g, R, o = best
        s, e = X + g * u, X + g * w
        out[-1] = dict(t="line", a=a.tolist(), b=s.tolist())
        if g:
            out.append(dict(t="arc", a=s.tolist(), b=e.tolist(), mid=(o - R * unit(u + w)).tolist(), c=o.tolist(), r=float(R)))
        path = path[:j] + [dict(t="line", a=e.tolist(), b=d.tolist())] + path[j + 1:]
        i = j
    return out


def likely(m):
    """Is this part made of round bars? Volume and surface say how thick and how long a bar would have to be; the
    curvature of the surface has to agree."""
    thick = 2 * abs(m.volume) / m.area.sum()
    if abs(m.volume) / np.pi / max(thick, 1e-9) ** 3 < 18:
        return False
    try:
        rim = rims(m)
        r = next(iter(radius(m, rim[4], rim[2])), None)
    except (IndexError, ValueError):
        return False
    return r is not None and 0.72 * r < thick < 1.02 * r


def swept(m, rim, lines, r):
    """The sweeps along the middle lines of round bars -> (features, the straight ones)"""
    lines = [centred(rim, Q, r) for Q in lines]
    straight, feats = [], []
    sweep = lambda path: feats.append(dict(type="sweep", op="join", diameter=round(2 * r, 4), path=path, body=0))
    for Q in lines:
        Q = steady(steady(Q, r)[::-1], r)[::-1]
        Q = np.vstack([longer(m, Q[0], unit(Q[0] - Q[min(3, len(Q) - 1)]), r), Q, longer(m, Q[-1], unit(Q[-1] - Q[-min(4, len(Q))]), r)])
        o = Q.mean(0)
        _, _, Vt = np.linalg.svd(Q - o, full_matrices=False)
        side, up = np.abs((Q - o) @ Vt[1]).max(), np.abs((Q - o) @ Vt[2]).max()
        if max(side, up) < 0.03:
            t = (Q - o) @ Vt[0]
            straight.append(Run(o + t.min() * Vt[0], o + t.max() * Vt[0], []))
            continue
        Q = Q[np.r_[True, np.linalg.norm(np.diff(Q, axis=0), axis=1) > 0.05 * r]]
        if up < 0.04 + 0.04 * r:              # nobody bends a bar out of its plane by a hair
            sweep(round_the_corner(skins.flat_path(Q, Vt[2], 0.02, r), r))
        else:
            sweep(cornered(Q, r) or [dict(t="spline", pts=skins.few_points(Q, 0.03 + 0.005 * r).tolist())])
    for p in chains(straight, r):
        sweep(drawn(p, r))
    return feats, straight


def some(m, share=0.3):
    """Is enough of the surface round and bulging for a bar to be worth looking for?"""
    tw = m.twin
    h = np.nonzero((tw >= 0) & (np.arange(len(tw)) < tw))[0]
    f, g = h // 3, tw[h] // 3
    c = (m.N[f] * m.N[g]).sum(1)
    X = m.V[m.F].mean(1)
    keep = (((X[g] - X[f]) * m.N[f]).sum(1) < 0) & (c < np.cos(np.radians(1.5))) & (c > np.cos(np.radians(46)))
    on = np.zeros(len(m.F), bool)
    on[f[keep]], on[g[keep]] = True, True
    on &= m.area < 0.02 * m.area.sum()            # not the flat faces that only end at a rounding
    return m.area[on].sum() > share * m.area.sum()


def loose(m, until, most=12):
    """Round bars that are only a part of the part: every sweep that lies in it nearly everywhere, the longest first"""
    from .verify import simulate
    out, rim, b = [], rims(m), air.solid_of(m)
    if rim is None or not len(rim[4]):
        return out
    for r in radius(m, rim[4], rim[2]):
        lines = None
        for turn in range(3):
            if time.time() > until:
                return out
            C = middles(rim, r)
            got = [smooth(Q) for Q in trace_lines(C, r)] if C is not None else []
            if not got or len(got) > 60:
                break
            lines, before = got, r
            r = neat(wall(rim, lines, r)) if turn < 2 else r
            if abs(r - before) < 5e-4 * r:
                break
        for f in swept(m, rim, lines, r)[0] if lines else ():
            if reach(f) < 4 * r or time.time() > until:
                continue
            try:
                q = simulate([dict(f, op="new")], 1)[0]
            except (ValueError, RuntimeError, IndexError):
                continue
            if not q.is_empty() and (q - b).volume() < 0.12 * q.volume():
                out.append((q.volume(), f))
    return joined([f for _, f in sorted(out, key=lambda x: -x[0])[:most]], b, until + 3)


def turned(path):
    """The same path from its other end"""
    return [dict(e, pts=e["pts"][::-1]) if e["t"] == "spline" else dict(e, a=e["b"], b=e["a"]) for e in path[::-1]]


def way_out(path):
    """(last point, direction it leaves in, how far back it runs straight)"""
    e = path[-1]
    if e["t"] == "line":
        a, b = np.array(e["a"], float), np.array(e["b"], float)
        return b, (b - a) / max(np.linalg.norm(b - a), 1e-12), float(np.linalg.norm(b - a))
    if e["t"] == "arc":
        b, c, m = (np.array(e[k], float) for k in ("b", "c", "mid"))
        h = (b - m) - ((b - m) @ (b - c)) * (b - c) / max((b - c) @ (b - c), 1e-12)
        return b, h / np.linalg.norm(h), 0.0
    P = np.array(e["pts"], float)
    return P[-1], (P[-1] - P[-2]) / np.linalg.norm(P[-1] - P[-2]), 0.0


def corner(one, two, r, b):
    """One path out of two whose ends point at each other: straight on, or round a tangent bend of the radius that fits the part best"""
    from .verify import simulate
    p, g, back = way_out(one)
    q, h, room = way_out(turned(two))
    if np.linalg.norm(q - p) > 9 * r:
        return None
    turn = float(np.arccos(np.clip(g @ -h, -1, 1)))
    t = lambda x: [float(y) for y in x]
    if turn < np.radians(2.5):                    # on one line
        side = (q - p) - ((q - p) @ g) * g
        if np.linalg.norm(side) > 0.12 * r or not back or not room:
            return None
        return one[:-1] + [dict(t="line", a=one[-1]["a"], b=two[0]["b"])] + two[1:]
    if turn > np.radians(125):
        return None
    k = g @ h                                     # where the two lines come closest
    s, u = np.linalg.solve([[1, -k], [k, -1]], [(q - p) @ g, (q - p) @ h])
    x, y = p + s * g, q + u * h
    if np.linalg.norm(x - y) > 0.25 * r or s < -0.6 * back - 0.5 * r or u < -0.6 * room - 0.5 * r or max(s, u) > 9 * r:
        return None
    m, best = (x + y) / 2, None
    most = min(s + back, u + room, 14 * r) * 0.98
    for w in np.geomspace(max(0.08 * r, 0.02 * most), most, 14) if most > 0 else ():
        a, c = m - w * g, m - w * h
        R = w / np.tan(turn / 2)
        mid = -(g + h) / np.linalg.norm(g + h)
        o = m + mid * R / np.cos(turn / 2)
        bend = dict(t="arc", a=t(a), b=t(c), c=t(o), r=float(R), mid=t(o + R * (m - o) / np.linalg.norm(m - o)))
        A = one[:-1] + [dict(t="line", a=one[-1]["a"], b=t(a))] if back else one + ([dict(t="line", a=t(p), b=t(a))] if (a - p) @ g > 0.02 else [])
        C = [dict(t="line", a=t(c), b=two[0]["b"])] + two[1:] if room else ([dict(t="line", a=t(c), b=t(q))] if (c - q) @ h > 0.02 else []) + two
        try:
            H = simulate([dict(type="sweep", op="new", body=0, diameter=2 * r, path=A + [bend] + C)], 1)[0]
        except (ValueError, RuntimeError, IndexError):
            continue
        good = (H ^ b).volume() - 2 * (H - b).volume()
        if best is None or good > best[0]:
            best = good, A + [bend] + C, (H - b).volume() / max(H.volume(), 1e-9)
    return best[1] if best and best[2] < 0.12 else None


def joined(feats, b, until):
    """Pieces of one bar: the middle line is lost in tight bends and where something is joined on. A person draws one path"""
    feats, again = list(feats), True
    while again and time.time() < until:
        again, pairs = False, []
        for i, f in enumerate(feats):
            for j, g in enumerate(feats[:i]):
                if abs(f["diameter"] - g["diameter"]) < 0.03 * f["diameter"]:
                    for one in (f["path"], turned(f["path"])):
                        for two in (g["path"], turned(g["path"])):
                            pairs.append((float(np.linalg.norm(way_out(one)[0] - way_out(turned(two))[0])), i, j, one, two))
        for _, i, j, one, two in sorted(pairs, key=lambda q: q[0]):          # what lies closest belongs together
            path = corner(one, two, feats[i]["diameter"] / 2, b) if time.time() < until else None
            if path:
                feats, again = [dict(feats[i], path=path)] + [x for k, x in enumerate(feats) if k not in (i, j)], True
                break
    return sorted(feats, key=lambda f: -reach(f))


def rods(rec, m, tol, patience=120, bare=False):
    """A complete history for a part made of round rods, or None."""
    until, best = time.time() + patience, None
    rim = rims(m)
    b = air.solid_of(m)
    for r in radius(m, rim[4], rim[2]):
        lines = None
        for turn in range(3):                     # a better radius gives better lines, and the other way round
            C = middles(rim, r) if time.time() < until - 0.5 * patience else None
            got = [smooth(Q) for Q in trace_lines(C, r)] if C is not None else []
            if not got or len(got) > 60:
                break
            lines, before = got, r
            r = neat(wall(rim, lines, r)) if turn < 2 else r
            if abs(r - before) < 5e-4 * r:
                break
        if not lines:
            continue
        feats, straight = swept(m, rim, lines, r)
        for f in feats:
            trace("  rod", round(r, 3), [(q["t"], round(q.get("r", 0), 2)) for q in f["path"]])
        feats, H, miss = weed(sorted(feats, key=lambda f: -reach(f)), b, until)
        trace("  misses", round(miss, 1), "of", round(m.volume, 1))
        if feats and (best is None or miss < best[2]):
            best = feats, H, miss, straight
        if best and best[2] < 0.3 * m.volume:
            break
    if best is None or best[2] > 0.6 * m.volume:
        return None
    feats, H, miss, straight = best
    if bare:                                      # only the rods themselves
        return feats, H
    feats[0]["op"] = "new"
    from .hand import NEAR, Hand
    from .worth import earned
    h = Hand(rec, m, tol, until)                  # plates, ears and holes: whatever puts most of the rest right, step by step
    lean = [x.d for x in sorted(straight, key=lambda x: -x.long)[:4]]
    h.ds = list(h.ds) + [d for d in lean if not any(abs(d @ q) > 0.999 for q in h.ds)]
    hit = h.far(h.P, H, NEAR) < NEAR
    got = h.grow(feats, H, hit)
    trace("  then, step by step: right %.1f%% -> %.1f%%" % (100 * hit.mean(), 100 * got[2]), "steps", len(got[1]))
    for q in got[1]:
        q["body"] = 0
    return earned(got[1], m, until + 0.3 * patience, log=trace)


def reach(f):
    P = np.array([p for e in f["path"] for p in (e["pts"] if e["t"] == "spline" else [e["a"], e["b"]])])
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())


def neat(r):
    return next((round(r, k) for k, e in ((1, 0.008 * r), (2, 0.006)) if abs(round(r, k) - r) < e), r)
