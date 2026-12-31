"""A bar of any profile that is led along a path: straight for the most part, and bent where it ends.

The profile is seen in the middle. The path cannot be followed by its middle line, because the ends of such a bar are often
flattened, drilled or cut off. But one of its sides usually runs on through the bend untouched; seen from the side, that is
the silhouette from the straight stretch up to the first real corner, and the path runs half a profile inside it."""
import numpy as np

from .mesh import area2, frame
from .retell import shadow


def profile(b, d, at):
    """(outline round its middle, middle in space, the two directions it is measured in) of the section square to d"""
    u, v = frame(d)
    s = b.transform(np.c_[np.array([u, v, d]), np.array([0, 0, -at])].astype(float)).slice(0.0)
    rings = [np.asarray(p, float) for p in s.to_polygons()]
    rings = [p for p in rings if area2(p) > 0]
    if len(rings) != 1 or len(s.to_polygons()) != 1:
        return None
    P = rings[0]
    w, axes = np.linalg.eigh(np.cov((P - P.mean(0)).T))
    e = axes[:, 0]                                # the thin way: that is how a bar is bent, if it has one
    c = (P.min(0) + P.max(0)) / 2
    return P, c, [e, axes[:, 1]], u, v


def side_line(S, x, z, corner=20.0):
    """The silhouette S from the straight stretch at the height z, near x, to the first corner both ways -> (upwards, downwards)"""
    n = len(S)
    a, b = S, np.roll(S, -1, 0)
    along = (np.minimum(a[:, 1], b[:, 1]) <= z) & (np.maximum(a[:, 1], b[:, 1]) >= z) & (np.abs(a[:, 0] - x) < 0.08) & (np.abs(b[:, 0] - x) < 0.08)
    if not along.any():
        return None
    k = int(np.flatnonzero(along)[0])
    out = []
    for step in (1, -1):
        i = (k + 1) % n if step > 0 else k
        line = [S[i]]
        d = S[i] - (a[k] if step > 0 else b[k])
        for _ in range(n - 2):
            j = (i + step) % n
            e = S[j] - S[i]
            L = np.hypot(*e)
            if L > 1e-9:
                turn = np.degrees(np.arccos(np.clip(d @ e / max(np.hypot(*d) * L, 1e-12), -1, 1)))
                if turn > corner:
                    break
                d = e
                line.append(S[j])
            i = j
        out.append(np.array(line))
    return out if out[0][-1, 1] > out[1][-1, 1] else out[::-1]


def inside(line, start, half, sign):
    """The line moved inwards by half a profile: (points, by how many degrees it turns)"""
    P = np.vstack([start, line])
    P = P[np.r_[True, np.hypot(*np.diff(P, axis=0).T) > 1e-6]]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    if s[-1] < 1e-3:
        return None
    t = np.linspace(0, s[-1], max(8, int(s[-1] / 0.25)))
    X = np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]
    g = np.gradient(X, axis=0)
    w = np.ones(5) / 5
    g = np.c_[np.convolve(np.pad(g[:, 0], 2, mode="edge"), w, "valid"), np.convolve(np.pad(g[:, 1], 2, mode="edge"), w, "valid")]
    g /= np.maximum(np.hypot(*g.T), 1e-12)[:, None]
    turn = np.degrees(np.arccos(np.clip(g[0] @ g[-1], -1, 1)))
    return X + sign * half * np.c_[-g[:, 1], g[:, 0]], turn


def bend(X, most=0.15):
    """From the middle to one end as a person draws it: straight on, one arc, straight on -> [line's end, arc's end and centre and
    radius and middle, end] or None where it is not that. X: evenly spaced points"""
    g = (X[4] - X[0]) / np.hypot(*(X[4] - X[0]))
    n = np.array([-g[1], g[0]])
    off = np.abs((X - X[0]) @ n)
    k = int(np.argmax(off > 0.05)) if (off > 0.05).any() else len(X)
    tail = X[k:]
    if len(tail) < 8:
        return [X[-1]]
    last = tail[int(0.6 * len(tail)):]
    c = last.mean(0)
    h = np.linalg.svd(last - c)[2][0]
    h = h * np.sign(h @ (last[-1] - last[0]))
    cross = g[0] * h[1] - g[1] * h[0]
    w = float(np.arctan2(cross, g @ h))
    if abs(w) < np.radians(3):
        return [X[-1]]
    t = ((c - X[0])[0] * h[1] - (c - X[0])[1] * h[0]) / cross
    corner, best = X[0] + t * g, None
    room = min(t, float((X[-1] - corner) @ h))
    if room <= 0:
        return None
    for r in np.geomspace(0.3, 120, 160):
        a = r * np.tan(abs(w) / 2)
        if a > room:
            break
        p, q = corner - a * g, corner + a * h
        m = p + np.sign(w) * r * n
        s, e = (tail - p) @ g, (tail - q) @ h
        dist = np.where(s < 0, np.abs((tail - p) @ n), np.where(e > 0, np.abs((tail - q) @ np.array([-h[1], h[0]])), np.abs(np.hypot(*(tail - m).T) - r)))
        if best is None or dist.max() < best[0]:
            half = (p + q) / 2 - m
            best = float(dist.max()), p, q, m, r, m + r * half / np.hypot(*half)
    if best is None or best[0] > most:
        return None
    r = next((round(best[4], k) for k in (0, 1) if abs(round(best[4], k) - best[4]) < 0.02 * best[4] and round(best[4], k) > 0), best[4])
    if r != best[4]:                              # a radius somebody would type in
        a = r * np.tan(abs(w) / 2)
        p, q = corner - a * g, corner + a * h
        m = p + np.sign(w) * r * n
        half = (p + q) / 2 - m
        best = best[0], p, q, m, r, m + r * half / np.hypot(*half)
    return [best[1], best[2:], corner + float((X[-1] - corner) @ h) * h]


def sweeps(b, V, d, tol=0.06):
    """[sweep] of the bar that runs along d in the middle and is bent at one end or both"""
    from . import curves, rods, skins
    d = np.asarray(d, float)
    z = V @ d
    lo, hi = float(z.min()), float(z.max())
    got = profile(b, d, (lo + hi) / 2)
    if got is None:
        return []
    P, c, axes, u, v = got
    out = []
    for g in axes:
        e = g[0] * u + g[1] * v
        w = np.cross(d, e)
        a, q = frame(w)
        S = [np.asarray(p, float) for p in shadow(b, w)[0].simplify(0.002).to_polygons()]
        S = max(S, key=area2)
        X = S[:, :1] * a + S[:, 1:] * q
        S = np.c_[X @ e, X @ d]
        mid = c[0] * u + c[1] * v
        x0 = float(mid @ e)
        half = np.ptp(P @ g) / 2
        if hi - lo < 5 * half:
            continue
        ends = [None, None]
        for side in (-1, 1):
            lines = side_line(S, x0 + side * half, (lo + hi) / 2)
            if lines is None or max(len(q) for q in lines) > 0.8 * len(S):       # all the way round: no straight side at all
                continue
            for k, line in enumerate(lines):      # 0 upwards, 1 downwards
                start = np.array([x0 + side * half, (lo + hi) / 2])
                # to the left of the way it goes, or to the right: always towards the middle of the bar
                got = inside(line, start, half, side if k == 0 else -side)
                if got is not None and (ends[k] is None or got[1] > ends[k][1] + 2):
                    ends[k] = got
        if any(q is None for q in ends) or max(q[1] for q in ends) < 4:
            continue
        up = lambda x: [float(y) for y in x[0] * e + x[1] * d + float(mid @ w) * w]
        low, high = bend(ends[1][0]), bend(ends[0][0])
        if low is not None and high is not None:
            path = []
            for q in (low, high):
                part = []
                if len(q) > 1:
                    end, stop, centre, r, over = q[0], q[1][0], q[1][1], q[1][2], q[1][3]
                    part = [dict(t="arc", a=up(end), b=up(stop), mid=up(over), c=up(centre), r=float(r)), dict(t="line", a=up(stop), b=up(q[-1]))]
                    part = part if np.hypot(*(q[-1] - stop)) > 0.05 else part[:1]
                if q is low:                      # that one is walked the other way
                    path = [dict(g_, a=g_["b"], b=g_["a"]) for g_ in part[::-1]]
                    path.append(dict(t="line", a=up(low[0]), b=up(high[0])))
                else:
                    path += part
        else:
            way = np.vstack([ends[1][0][::-1], ends[0][0][1:]])
            path = skins.flat_path(way[:, :1] * e + way[:, 1:] * d + float(mid @ w) * w, w, tol)
            path = path and rods.round_the_corner(path, half)
        if not path or len(path) > 9:
            continue
        p0 = np.array(path[0]["a"] if path[0]["t"] != "spline" else path[0]["pts"][0], float)
        n = tangent(path[0])
        U = np.cross(w, n)
        R = np.c_[(P - c) @ g + p0 @ U, ((P[:, :1] - c[0]) * (u @ w) + (P[:, 1:] - c[1]) * (v @ w))[:, 0] + p0 @ w]
        loop = curves.drawn(R if area2(R) > 0 else R[::-1], 1e-3, 0.05)
        if loop is None:
            continue
        t = lambda x: [float(y) for y in x]
        out.append(dict(type="sweep", op="join", body=0, path=path, loops=[loop], plane=dict(n=t(n), u=t(U), v=t(w), o=t(n * (p0 @ n)), offset=float(p0 @ n))))
    return out


def tangent(e):
    """Which way a path begins"""
    if e["t"] == "arc":
        a, b, c, m = (np.array(e[k], float) for k in ("a", "b", "c", "mid"))
        g = (m - a) - ((m - a) @ (a - c)) * (a - c) / max((a - c) @ (a - c), 1e-12)
    elif e["t"] == "line":
        g = np.array(e["b"], float) - np.array(e["a"], float)
    else:
        g = np.array(e["pts"][1], float) - np.array(e["pts"][0], float)
    return g / np.linalg.norm(g)
