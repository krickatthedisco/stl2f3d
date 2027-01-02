"""Turn labelled section polylines into exact sketch loops of lines, arcs and circles.

Each section segment knows which surface it came from, so sketch curves are the
exact section of that surface and sketch points are curve/curve intersections."""
import numpy as np
from .mesh import area2

AXIS = -99                       # pseudo label: the revolve axis


def rot(d):
    return np.array([-d[1], d[0]])


def line_curve(n, d):
    L = np.hypot(*n)
    return ("line", np.asarray(n, float) / L, d / L)


def same_curve(p, q, tol):
    if p is None and q is None:
        return True                              # neighbouring free curves run into one spline
    if p is None or q is None or p[0] != q[0]:
        return False
    if p[0] == "line":
        s = np.sign(p[1] @ q[1])
        return abs(p[1] @ q[1]) > 1 - 1e-7 and abs(p[2] - s * q[2]) < tol
    return np.hypot(*(p[1] - q[1])) < tol and abs(p[2] - q[2]) < tol


def foot(c, p):
    if c is None:
        return p
    if c[0] == "line":
        return p - c[1] * (c[1] @ p - c[2])
    d = p - c[1]
    return c[1] + d * c[2] / max(np.hypot(*d), 1e-12)


def meet(p, q, t, tol, far):
    """Intersection of curves p and q nearest to t (or best tangent point)."""
    if p is None or q is None:
        return foot(q if p is None else p, t)
    cand = []
    if p[0] == q[0] == "line":
        det = p[1][0] * q[1][1] - p[1][1] * q[1][0]
        if abs(det) > 2e-3:
            cand = [np.array([p[2] * q[1][1] - q[2] * p[1][1], p[1][0] * q[2] - q[1][0] * p[2]]) / det]
    else:
        if q[0] == "line":
            p, q = q, p
        if p[0] == "line":
            n, d, c, r = p[1], p[2], q[1], q[2]
        else:                                    # radical line of two circles
            w = q[1] - p[1]
            L = np.hypot(*w)
            if L < tol:
                return foot(p, t)
            n, c, r = w / L, p[1], p[2]
            d = n @ p[1] + (L * L + p[2] ** 2 - q[2] ** 2) / (2 * L)
        h = d - n @ c
        base = c + n * h
        s2 = r * r - h * h
        if s2 < 2 * r * 4 * tol:                 # tangent within tolerance
            cand = [c + n * np.sign(h) * r] if abs(abs(h) - r) < 8 * tol else []
        else:
            cand = [base + rot(n) * np.sqrt(s2), base - rot(n) * np.sqrt(s2)]
    if cand:
        b = min(cand, key=lambda x: np.hypot(*(x - t)))
        if far or np.hypot(*(b - t)) < max(60 * tol, 0.05):
            return b
    return foot(q, foot(p, t))


def seat(e):
    """An arc whose ends were moved after it was fitted: put its centre where both ends lie on the circle. -> was that needed"""
    a, b, c = (np.asarray(e[k], float) for k in "abc")
    if max(abs(np.hypot(*(a - c)) - e["r"]), abs(np.hypot(*(b - c)) - e["r"])) < 1e-6:
        return False
    long = np.hypot(*(b - a))
    if long < 1e-9:
        return False
    # to where both ends are equally far away, by the shortest way; the radius follows. (Keeping the radius instead would throw the
    # centre of a half circle about for a hair's difference)
    u = (b - a) / long
    e["c"] = c + u * (((a + b) / 2 - c) @ u)
    e["r"] = float(np.hypot(*(a - e["c"])))
    return True


class Loop:
    """ents: dicts t=line(a,b) | arc(a,b,c,r,ccw) | circle(c,r) | spline(pts)."""

    def __init__(self, ents, raw):
        self.ents, self.raw = ents, raw

    def tidy(self):
        """Reduce splines to a few fit points (done once, for the loops that are kept)."""
        for e in self.ents:                       # in place: fillet records point at these curves
            if e["t"] == "spline" and e.pop("raw", False):
                e["pts"] = thin(np.asarray(e["pts"]), e["tol"], e.get("closed", False))
                e.pop("_line", None)
                self.__dict__.pop("_poly", None)
            elif e["t"] == "arc" and seat(e):
                self.__dict__.pop("_poly", None)
        return self

    @property
    def area(self):
        return area2(self.polygon())

    def polygon(self, step=0.1, lean=False, sides=False):
        """Points along the outline. lean: no more of them on a spline than it needs to be right to 0.003 mm. sides: and the number of
        the curve that each point begins a piece of"""
        out = []
        for e in self.ents:
            if e["t"] == "line":
                out.append(e["a"][None])
            elif e["t"] == "spline":
                Q = np.asarray(e["pts"]) if e.get("raw") else spline_curve(np.asarray(e["pts"]), 8, e.get("closed", False))
                if not e.get("raw") and len(Q) > 2:                        # a tight bend: finer, or its bits look like corners
                    d = np.diff(Q, axis=0)
                    w = np.arctan2(d[:, 1], d[:, 0])
                    turn = np.abs((np.diff(w) + np.pi) % (2 * np.pi) - np.pi).max()
                    if turn > 0.14:
                        Q = spline_curve(np.asarray(e["pts"]), int(min(48, 8 * np.ceil(turn / 0.1))), e.get("closed", False))
                out.append((evened(Q) if lean and not e.get("raw") else Q)[:-1])
            elif e["t"] == "ellipse":
                k = np.linspace(0, 2 * np.pi, max(64, int(4 * np.pi / step)) + 1)[:-1]
                k = k if e.get("ccw", True) else k[::-1]
                out.append(e["c"] + e["ra"] * np.cos(k)[:, None] * e["d"] + e["rb"] * np.sin(k)[:, None] * rot(e["d"]))
            elif e["t"] == "circle":
                k = np.arange(0, 2 * np.pi, 2 * np.pi / max(16, int(2 * np.pi / min(step, np.sqrt(0.08 / max(e["r"], 1e-6))))))
                if not e.get("ccw", True):
                    k = k[::-1]
                out.append(e["c"] + e["r"] * np.c_[np.cos(k), np.sin(k)])
            else:
                a0, sw = arc_angles(e)
                fine = min(step, np.sqrt(0.032 / max(e["r"], 1e-6)))        # chords stay within 0.004 mm of a wide arc
                k = a0 + sw * np.linspace(0, 1, max(3, int(abs(sw) / fine) + 2))[:-1]
                out.append(e["c"] + e["r"] * np.c_[np.cos(k), np.sin(k)])
        P = np.vstack(out)
        return (P, np.repeat(np.arange(len(out)), [len(q) for q in out])) if sides else P

    def key_points(self):
        if self.ents[0]["t"] == "ellipse":
            e = self.ents[0]
            return np.array([e["c"], e["c"] + e["ra"] * e["d"], e["c"] - e["ra"] * e["d"], e["c"] + e["rb"] * rot(e["d"])])
        if self.ents[0]["t"] == "circle":
            return np.array([self.ents[0]["c"], self.ents[0]["c"] + [self.ents[0]["r"], 0]])
        return np.array([e["a"] if "a" in e else e["pts"][0] for e in self.ents])

    def same(self, other, tol):
        if len(self.ents) != len(other.ents) or np.sign(self.area) != np.sign(other.area):
            return False
        A, B = self.key_points(), other.key_points()
        d = np.linalg.norm(A[:, None] - B[None], axis=2)
        return d.min(1).max() < tol and d.min(0).max() < tol and \
            abs(self.area - other.area) < tol * 4 * (np.ptp(A, 0).sum() + 1)


def arc_angles(e):
    a = e["a"] - e["c"]
    b = e["b"] - e["c"]
    a0 = np.arctan2(a[1], a[0])
    sw = (np.arctan2(b[1], b[0]) - a0) % (2 * np.pi)
    if not e["ccw"]:
        sw -= 2 * np.pi
    return a0, sw


def build(pts, labels, curve, tol, far=False, wall=None):
    """Exact loop, or the plain outline if the exact one strays from the mesh."""
    q = build_exact(pts, labels, curve, tol, far, wall)
    if far or (q is not None and faithful(q, pts, tol)):
        return q
    k = int(np.argmin(pts @ np.array([0.8, 0.6])))   # an extreme point: a safe place to start
    P = np.roll(pts, -k, 0)
    h = len(P) // 2
    if len(P) < 4:
        return Loop([dict(t="line", a=P[i], b=P[(i + 1) % len(P)]) for i in range(len(P))], pts)
    S = simplify(pts, tol)
    if len(S) <= 12:
        return Loop([dict(t="line", a=S[i], b=S[(i + 1) % len(S)]) for i in range(len(S))], pts)
    return Loop(free_ents(np.vstack([P, P[:1]]), tol, True), pts)


def faithful(q, pts, tol):
    """Every raw outline point lies near the clean loop, and the areas agree."""
    A = q.polygon(0.05)
    B = np.roll(A, -1, 0) - A
    w = pts[:, None] - A[None]
    t = np.clip((w * B).sum(2) / np.maximum((B * B).sum(1), 1e-30), 0, 1)
    d = np.sqrt(((w - t[..., None] * B) ** 2).sum(2)).min(1).max()
    a, b = area2(A), area2(pts)
    size = np.ptp(pts, 0).sum()
    return d < max(20 * tol, 0.03, 2e-3 * size) and abs(a - b) < 0.03 * abs(b) + 0.02 * size


def on_wall(P, labels, wall):
    """Swap section points for the mesh vertices of the same wall: those lie exactly on the
    curve, while a section halfway up a facet cuts slightly inside it."""
    if wall is None:
        return P
    X = [wall(l) for l in set(labels)]
    X = np.vstack([x for x in X if x is not None and len(x)] or [np.zeros((0, 2))])
    if len(X) < 4:
        return P
    A, B = P[:-1], np.diff(P, axis=0)
    L = np.hypot(*B.T)
    w = X[:, None] - A[None]
    t = np.clip((w * B).sum(2) / np.maximum((B * B).sum(1), 1e-30), 0, 1)
    d = np.hypot(*np.moveaxis(w - t[..., None] * B, 2, 0))
    k = d.argmin(1)
    i = np.arange(len(X))
    s = np.r_[0, np.cumsum(L)][k] + t[i, k] * L[k]
    ok = (d[i, k] < 0.02 + 0.06 * np.median(L)) & (s > 0) & (s < L.sum())
    if ok.sum() < 3:
        return P
    o = np.argsort(s[ok])
    X, s = X[ok][o], s[ok][o]
    keep = np.r_[True, np.diff(s) > max(1e-4 * L.sum(), 0.01)]
    X, s = X[keep], s[keep]
    if np.diff(np.r_[0, s, L.sum()]).max() > 3.5 * L.max():
        return P                                 # not enough of them along the way
    return np.vstack([P[0], X, P[-1]])


def absorb_slivers(pts, labels, curves):
    """A scrap of arc or line next to a free curve is a misread piece of that curve."""
    n = len(labels)
    if n < 3 or not any(c is None for c in curves.values()):
        return
    L = np.hypot(*(np.roll(pts, -1, 0) - pts).T)
    total = L.sum()
    size, count, touch = {}, {}, set()
    for i, l in enumerate(labels):
        size[l] = size.get(l, 0) + L[i]
        count[l] = count.get(l, 0) + 1
        if curves[l] is not None and (curves[labels[i - 1]] is None or curves[labels[(i + 1) % n]] is None):
            touch.add(l)
    for l in touch:
        if size[l] < 0.012 * total and count[l] <= 40 and (size[l] < 0.6 or curves[l][0] == "circle"):
            curves[l] = None


def build_exact(pts, labels, curve, tol, far=False, wall=None):
    """Collapse a labelled closed polyline to a Loop. curve(label) -> 2D curve or None."""
    n = len(pts)
    raw = pts
    curves = {l: curve(l) for l in set(labels)}
    if not far:
        absorb_slivers(pts, labels, curves)
    runs = []                                    # [label, [point indices incl. both ends]]
    parts = {}
    for i, l in enumerate(labels):
        parts[i] = l
        if runs and (runs[-1][0] == l or same_curve(curves[runs[-1][0]], curves[l], 4 * tol)):
            runs[-1][1].append(i + 1)
        else:
            runs.append([l, [i, i + 1]])
    if len(runs) > 1 and (runs[0][0] == runs[-1][0] or same_curve(curves[runs[0][0]], curves[runs[-1][0]], 4 * tol)):
        last = runs.pop()
        runs[0][1] = last[1] + runs[0][1][1:]
    # drop slivers left by welding noise
    def length(r):
        P = pts[np.array(r[1]) % n]
        return np.hypot(*np.diff(P, axis=0).T).sum()
    while len(runs) > 2:
        k = min(range(len(runs)), key=lambda j: length(runs[j]))
        if length(runs[k]) > 3 * tol:
            break
        runs.pop(k)
    if len(runs) > 2 and (runs[0][0] == runs[-1][0]):
        last = runs.pop()
        runs[0][1] = last[1] + runs[0][1]
    if len(runs) == 1:
        c = curves[runs[0][0]]
        if c is not None and c[0] == "circle":
            return Loop([dict(t="circle", c=c[1], r=c[2], ccw=area2(pts) > 0)], raw)
        if c is None and len(pts) > 12:          # closed free curve: start at its sharpest point
            d = np.roll(pts, -1, 0) - pts
            t = np.arctan2(d[:, 1], d[:, 0])
            k = int(np.argmax(np.abs((t - np.roll(t, 1) + np.pi) % (2 * np.pi) - np.pi)))
            P = np.roll(pts, -k, 0)
            P = on_wall(np.vstack([P, P[:1]]), labels, wall)[:-1]
            oval = fit_ellipse(P, max(6 * tol, 0.012))
            return Loop([oval] if oval else free_ents(np.vstack([P, P[:1]]), tol, True), raw)
        P = simplify(pts, tol)
        return Loop([dict(t="line", a=P[i], b=P[(i + 1) % len(P)]) for i in range(len(P))], raw)
    m = len(runs)
    if len(pts) > 20 and all(curves[r[0]] is None or curves[r[0]][0] == "circle" for r in runs):
        oval = fit_ellipse(pts, max(6 * tol, 0.015))     # one oval whose wall was read as several
        if oval:
            return Loop([oval], raw)
    joint = [meet(curves[runs[i - 1][0]], curves[runs[i][0]],
                  (pts[runs[i - 1][1][-1] % n] + pts[runs[i][1][0] % n]) / 2, tol, far) for i in range(m)]
    ents = []
    for i, (l, idx) in enumerate(runs):
        a, b, c = joint[i], joint[(i + 1) % m], curves[l]
        P = pts[np.array(idx) % n]
        if c is None:
            who = [parts[j % n] for j in idx[:-1]]
            ents += free_ents(on_wall(np.vstack([a, P[1:-1], b]), who, wall), tol)
        elif c[0] == "line":
            if np.hypot(*(a - b)) > tol:
                ents.append(dict(t="line", a=a, b=b, label=l))
        else:
            d = np.diff(P, axis=0)
            mid = (P[1:] + P[:-1]) / 2 - c[1]
            turn = (mid[:, 0] * d[:, 1] - mid[:, 1] * d[:, 0]).sum()
            if np.hypot(*(a - b)) > tol or length(runs[i]) > c[2]:
                ents.append(dict(t="arc", a=a, b=b, c=c[1], r=c[2], ccw=bool(turn > 0), label=l))
    # close tiny gaps where an entity was dropped
    for i in range(len(ents)):
        e, f = ents[i], ents[(i + 1) % len(ents)]
        if "b" in e and "a" in f:
            f["a"] = e["b"]
    ents = tidy_ents(ents, tol)
    trim_corners(ents)
    return Loop(ents, raw) if len(ents) > 1 else None


def restore_corners(Q):
    """A tiny facet that cuts across a sharp corner is replaced by the corner itself."""
    Q = np.asarray(Q, float)
    i = 1
    while len(Q) > 5 and i < len(Q) - 2:
        d = np.diff(Q, axis=0)
        L = np.hypot(*d.T)
        t = np.arctan2(d[:, 1], d[:, 0])
        w = lambda x: (x + np.pi) % (2 * np.pi) - np.pi
        a, b = w(t[i] - t[i - 1]), w(t[i + 1] - t[i])
        around = [abs(w(t[j + 1] - t[j])) for j in (i - 3, i - 2, i + 1, i + 2) if 0 <= j < len(t) - 1]
        if L[i] < 0.8 and L[i] < 0.4 * min(L[i - 1], L[i + 1]) and a * b > 0 and abs(a + b) > 0.3 and \
                min(abs(a), abs(b)) > 0.08 and abs(a + b) > 4 * max(around, default=0):
            c = meet(as_line(dict(a=Q[i - 1], b=Q[i])), as_line(dict(a=Q[i + 1], b=Q[i + 2])), (Q[i] + Q[i + 1]) / 2, 1e-3, True)
            if np.hypot(*(c - Q[i])) < 1:
                Q = np.vstack([Q[:i], c, Q[i + 2:]])
        i += 1
    return Q


def free_ents(Q, tol, closed=False):
    """Free polyline -> smooth splines, split only at real corners and straight stretches.
    closed: Q[0] == Q[-1] and the curve may run smoothly through that point."""
    keep = np.r_[True, np.hypot(*np.diff(Q, axis=0).T) > max(tol, 0.01)]
    keep[-1] = True
    if len(keep) > 2 and not keep[:-1].all():
        Q = Q[keep]
    if len(Q) > 3 and np.hypot(*(Q[-1] - Q[-2])) < max(tol, 0.01):
        Q = np.delete(Q, -2, 0)
    if len(Q) > 3:                                # points on a facet's straight edge are not on the curve
        h = len(Q) // 2 if closed else 0
        Q = np.vstack([simplify_open(Q[:h + 1], 2e-3)[:-1], simplify_open(Q[h:], 2e-3)]) if h else simplify_open(Q, 2e-3)
    Q = restore_corners(Q)
    d = np.diff(Q, axis=0)
    seg = np.hypot(*d.T)
    t = np.arctan2(d[:, 1], d[:, 0])
    wrap = lambda x: np.abs((x + np.pi) % (2 * np.pi) - np.pi)
    turn = wrap(np.diff(t))                       # turn[i] is at point i + 1
    m = len(turn)
    cuts = set()
    for i in range(m):
        # on a smooth curve neighbouring turns are alike; a corner sticks out
        near = [turn[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < m]
        if turn[i] > 0.6 or turn[i] > 0.1 and turn[i] > 3.5 * np.median(near or [0]) + 0.02:
            cuts.add(i + 1)
    for i in range(len(seg)):                     # a flat run between curves
        near = [seg[j] for j in (i - 1, i + 1) if 0 <= j < len(seg)]
        near = [min(near)] if near else near      # beside another flat, compare with the curve side
        sides = [turn[j] for j in (i - 1, i) if 0 <= j < m]
        bends = [turn[j] / max((seg[j] + seg[j + 1]) / 2, 1e-9) for j in (i - 2, i - 3, i + 1, i + 2) if 0 <= j < m]
        # were this stretch part of the curve, its ends would turn in proportion to its length
        due = max(bends, default=0) * (seg[i] + max(near, default=0)) / 2
        flat = seg[i] > 2.5 * max(near, default=9e9) and all(x < 0.5 * due or x > 0.3 for x in sides)
        if len(seg) > 3 and near and flat and seg[i] > 0.05 * seg.sum():
            cuts |= {i, i + 1}
    end = wrap(t[0] - t[-1]) if closed else 9.0
    near = [turn[0], turn[-1]] if m > 1 else [0]
    smooth_end = closed and not (end > 0.6 or end > 0.1 and end > 3.5 * max(near) + 0.02)
    cuts -= {0, len(Q) - 1}
    if closed and smooth_end:
        if not cuts:
            oval = fit_ellipse(Q[:-1], max(6 * tol, 0.012))
            if oval:
                return [oval]
            return [dict(t="spline", pts=Q, raw=True, closed=True, tol=max(4 * tol, 0.008))]
        k = min(cuts)                             # start at a corner instead
        Q = np.vstack([Q[k:], Q[1:k + 1]])
        n = len(Q) - 1
        cuts = {(c - k) % n for c in cuts} - {0}
    cuts = [0] + sorted(cuts) + [len(Q) - 1]
    out = []
    for i, j in zip(cuts, cuts[1:]):
        P = Q[i:j + 1]
        S = simplify_open(P, 2 * tol)
        if len(S) == 2:
            out.append(dict(t="line", a=P[0], b=P[-1]))
        elif len(P) >= 4 and as_arc(P, max(4 * tol, 0.006)):
            out.append(as_arc(P, max(4 * tol, 0.006)))
        elif len(P) >= 6 and turn[i:max(i, j - 1)].sum() > 1.0 and as_arc(P, min(0.03 * np.ptp(P, 0).max(), 0.035)):
            out.append(as_arc(P, min(0.03 * np.ptp(P, 0).max(), 0.035)))     # small roundings are coarsely meshed
        elif len(P) < 3 or max_turn(P) > 0.9:
            out += [dict(t="line", a=P[k], b=P[k + 1]) for k in range(len(P) - 1)]
        else:
            out += arc_chain(P, max(1.5 * tol, 0.004)) or arc_chain(P, 0.02) or [dict(t="spline", pts=P, raw=True, tol=max(4 * tol, 0.008))]
    return out


def plainest(P, err, shut=True, free=3.0):
    """A closed outline of points as the fewest lines, arcs and, where neither fits, splines that stay within err.
    Every way of dividing it is weighed (shortest path over its points), so noise does not split what belongs together.
    shut: the points go all the way round; free: what a spline costs, where a line costs 1"""
    from .segment import nice
    n = len(P)
    d = np.roll(P, -1, 0) - P
    w = np.arctan2(d[:, 1], d[:, 0])
    turn = (w - np.roll(w, 1) + np.pi) % (2 * np.pi) - np.pi                 # at every point
    seg = np.hypot(*d.T)
    # begin where one piece ends for sure: beside the longest stretch, or at the sharpest corner
    if not shut:
        n, k, turn = n - 1, 0, np.r_[0.0, turn[1:]]
    k = 0 if not shut else int(np.argmax(seg)) if seg.max() > 1.9 * np.median(seg) else int(np.argmax(np.abs(turn) * np.minimum(seg, np.roll(seg, 1)) ** 0.25))
    Q, turn, seg = (np.vstack([np.roll(P, -k, 0), P[k]]), np.roll(turn, -k), np.roll(seg, -k)) if shut else (P.copy(), turn[:n], seg[:n])
    size = np.ptp(P, axis=0).max()
    cost, back = np.full(n + 1, np.inf), [None] * (n + 1)
    cost[0] = 0.0
    for i in range(n):
        if not np.isfinite(cost[i]):
            continue
        X = Q[i:] - Q[i]
        m = len(X)
        j = np.arange(1, m)
        # straight?
        c = X[1:]
        L = np.maximum(np.hypot(*c.T), 1e-12)
        off = np.abs(X[None, :, 0] * c[:, None, 1] - X[None, :, 1] * c[:, None, 0]) / L[:, None]
        along = (X[None] * c[:, None]).sum(2) / L[:, None]
        upto = np.arange(m)[None] <= j[:, None]
        bad = np.where(upto, np.maximum(off, np.maximum(-along, along - L[:, None])), 0).max(1)
        opts = [(1.0, "line", bad <= err, None)]
        # one circle? (least squares through all points of the run at once)
        if m > 3:
            x, y = X.T
            z = x * x + y * y
            C = lambda v: np.cumsum(v)[3:]
            A = np.empty((m - 3, 3, 3))
            A[:, 0, 0], A[:, 0, 1], A[:, 0, 2] = C(x * x), C(x * y), C(x)
            A[:, 1, 0], A[:, 1, 1], A[:, 1, 2] = A[:, 0, 1], C(y * y), C(y)
            A[:, 2, 0], A[:, 2, 1], A[:, 2, 2] = A[:, 0, 2], A[:, 1, 2], np.arange(4, m + 1)
            A += 1e-12 * np.eye(3) * (1 + size ** 2)
            s = np.linalg.solve(A, np.stack([C(x * z), C(y * z), C(z)], 1)[..., None])[..., 0]
            o = s[:, :2] / 2
            r = np.sqrt(np.maximum(s[:, 2] + (o ** 2).sum(1), 0))
            miss = np.abs(np.hypot(X[None, :, 0] - o[:, None, 0], X[None, :, 1] - o[:, None, 1]) - r[:, None])
            top = np.where(upto[2:], miss, 0).max(1)
            g = seg[i:]
            q = np.arange(2, len(g))               # a flat has both its ends on the circle too, but it is longer than a facet
            longest = (np.maximum.accumulate(g) * np.cumsum(g) / np.cumsum(g * g))[q]
            w = turn[i + 1:i + m - 1]              # all one way, but for a stray point on a facet
            total = np.cumsum(w)[1:]
            low, high = np.minimum.accumulate(w)[1:], np.maximum.accumulate(w)[1:]
            one = (np.where(total > 0, -low, high) < 0.06) & (np.maximum(high, -low) < 0.9)
            swept = np.abs(total)
            fine = (top <= err) & (r < 25 * size) & (longest < 1.9) & one & (swept > 0.12)
            fine &= (r * swept > 6 * err) & ((np.arange(3, m) > 3) | (r < 2 * size))
            ok = np.zeros(m - 1, bool)
            ok[2:] = fine
            opts.append((1.3, "arc", ok, (o + Q[i], r)))
            # a free curve bends all along: a long straight stretch in it means that it is made of several pieces
            soft = np.zeros(m - 1, bool)
            for q in range(5, m):
                soft[q - 1] = np.abs(turn[i + 1:i + q]).max() < 0.6 and g[:q].max() < 3 * np.median(g[:q])
            opts.append((free, "spline", soft, None))
        for price, kind, ok, more in opts:
            if i == 0 and shut:
                ok[-1] = False                    # all the way round and back to its start: no single piece does that
            for q in np.nonzero(ok)[0]:
                e = i + q + 1
                if cost[i] + price < cost[e] - 1e-9 or cost[i] + price < cost[e] + 1e-9 and back[e] is not None and i < back[e][0]:
                    cost[e] = cost[i] + price
                    back[e] = i, kind, None if more is None else (more[0][q - 2], more[1][q - 2])
    out, e = [], n
    while e > 0:
        i, kind, more = back[e]
        a, b = Q[i].copy(), Q[e].copy()
        if kind == "line":
            out.append(dict(t="line", a=a, b=b))
        elif kind == "arc":
            out.append(dict(t="arc", a=a, b=b, c=more[0], r=nice(float(more[1]), max(5e-3, 0.5 * err)), ccw=bool(turn[i + 1:e].sum() > 0)))
        else:
            out.append(dict(t="spline", pts=Q[i:e + 1].copy(), raw=True, tol=max(err, 0.008)))
        e = i
    return out[::-1]


def arc_chain(P, err):
    """A smooth run made of two to four true arcs with round radii that flow into each other."""
    from .segment import fit_circle
    n, i, arcs = len(P), 0, []
    if n < 8:
        return None
    while i < n - 1:
        j, best = i + 4, None                     # the longest arc from here
        while j <= n:
            f = fit_circle(P[i:j])
            if f is None or f[2] > err:
                break
            best, j = (f, j - 1), j + 1
        if best is None or len(arcs) == 4:
            return None
        f, e = best
        r = round(f[1] * 20) / 20 if err < 0.01 else round(f[1] * 10) / 10
        if abs(r - f[1]) > max(0.008 if err < 0.01 else 0.04, 1.5e-3 * r) or r < 0.3 or r > 20 * np.ptp(P, 0).max():
            return None
        c = f[0].copy()
        for _ in range(8):                        # best centre for the rounded radius
            w = P[i:e + 1] - c
            d = np.hypot(*w.T)
            c = c + np.linalg.lstsq(w / d[:, None], d - r, rcond=None)[0]
        arcs.append([c, r, i, e])
        i = e
    if len(arcs) < 2:
        return None
    ends = [P[0]]
    for (c, r, _, e), (d, s, _, _) in zip(arcs, arcs[1:]):
        gap = np.hypot(*(d - c))                  # tangent arcs: centres and joint on one line
        if gap < 1e-6 or min(abs(gap - abs(r - s)), abs(gap - r - s)) > max(0.02, 2 * err) + 2e-3 * max(r, s):
            return None
        u = (d - c) / gap
        q = min((c + r * u, c - r * u), key=lambda q: np.hypot(*(q - P[e])))
        if np.hypot(*(q - P[e])) > max(1.5 * np.hypot(*(P[e] - P[e - 1])), 0.15 * min(r, s)):
            return None
        ends.append(q)
    ends.append(P[-1])
    if max(min(abs(np.hypot(*(p - c)) - r) for c, r, _, _ in arcs) for p in P) > max(0.03, 2 * err):
        return None
    out = []
    for (c, r, i, e), a, b in zip(arcs, ends, ends[1:]):
        Q = P[i:e + 1]
        w, d = (Q[1:] + Q[:-1]) / 2 - c, np.diff(Q, axis=0)
        out.append(dict(t="arc", a=a, b=b, c=c, r=r, ccw=bool((w[:, 0] * d[:, 1] - w[:, 1] * d[:, 0]).sum() > 0)))
    return out


def as_arc(P, err):
    """A free run that is really one circular arc, or None."""
    from .segment import fit_circle, nice
    f = fit_circle(P)
    if f is not None and f[2] > err and len(P) >= 7:      # the ends may belong to the neighbours
        f = fit_circle(P[1:-1])
        if f is not None and max(abs(np.hypot(*(P[k] - f[0])) - f[1]) for k in (0, -1)) > 5 * err:
            f = None
    if f is None or f[2] > err or f[1] > 40 * np.ptp(P, 0).max():
        return None
    c, r = f[0], nice(f[1], max(5e-3, 0.5 * err))
    if len(P) < 6 and r > 3 * np.ptp(P, 0).max():
        return None                               # too little evidence for a shallow arc
    d = np.diff(P, axis=0)
    m = (P[1:] + P[:-1]) / 2 - c
    turn = (m[:, 0] * d[:, 1] - m[:, 1] * d[:, 0]).sum()
    return dict(t="arc", a=P[0], b=P[-1], c=c, r=r, ccw=bool(turn > 0))


def fit_ellipse(P, err):
    """Ellipse through all points, or None. Sizes are rounded when that stays within err."""
    from .segment import nice
    if len(P) < 8:
        return None
    o = P.mean(0)
    s = np.abs(P - o).max()
    if not 1e-9 < s < 1e9:                        # all in one place, or no numbers at all
        return None
    x, y = ((P - o) / s).T
    A = np.c_[x * x, x * y, y * y, x, y]
    k = np.linalg.lstsq(A, np.ones(len(x)), rcond=None)[0]
    M = np.array([[k[0], k[1] / 2], [k[1] / 2, k[2]]])
    if np.linalg.det(M) <= 1e-12:
        return None
    c = -np.linalg.solve(M, k[3:]) / 2
    f = 1 + c @ M @ c
    w, V = np.linalg.eigh(M / f)
    if w.min() <= 0:
        return None
    ra, rb = s / np.sqrt(w[0]), s / np.sqrt(w[1])
    d, c = V[:, 0], o + s * c
    if d[int(np.argmax(np.abs(d)))] < 0:
        d = -d
    if np.abs(d).max() > np.cos(np.radians(0.3)):
        d = np.round(np.abs(d)) * np.sign(d) + 0.0

    def off(c, d, ra, rb):
        e = dict(t="ellipse", c=c, d=d, ra=ra, rb=rb)
        C = Loop([e], None).polygon(0.02)
        B = np.roll(C, -1, 0) - C
        q = P[:, None] - C[None]
        t = np.clip((q * B).sum(2) / np.maximum((B * B).sum(1), 1e-30), 0, 1)
        return np.sqrt(((q - t[..., None] * B) ** 2).sum(2)).min(1).max(), e
    snap = off(np.array([nice(v, 5e-3) for v in c]), d, nice(ra, 6e-3), nice(rb, 6e-3))
    best = snap if snap[0] < err else off(c, d, ra, rb)
    if best[0] > err or ra > 200 * rb:
        return None
    e = best[1]
    if abs(e["ra"] - e["rb"]) < 3e-3 * e["ra"] + 0.01:
        return dict(t="circle", c=e["c"], r=nice((e["ra"] + e["rb"]) / 2, 0.012), ccw=area2(P) > 0)
    e["ccw"] = area2(P) > 0
    return e


class Cubic:
    """The cubic through the points P at s, as scipy makes it (not-a-knot, natural for three points, or closed), but for a few dozen
    points ten times as fast. Curves are drawn tens of thousands of times"""

    def __init__(self, s, P, closed=False):
        n, h = len(s), np.diff(s)
        slope = np.diff(P, axis=0) / h[:, None]
        if closed:                                # the last point is the first one again
            n -= 1
            i = np.arange(n)
            A, b = np.zeros((n, n)), np.zeros((n, P.shape[1]))
            A[i, i] = 2 * (h[i - 1] + h)
            A[i, i - 1] += h
            A[i, (i + 1) % n] += h[i - 1]
            b[:] = 3 * (h[:, None] * slope[i - 1] + h[i - 1][:, None] * slope)
        else:
            i = np.arange(1, n - 1)
            A, b = np.zeros((n, n)), np.zeros((n, P.shape[1]))
            A[i, i] = 2 * (h[:-1] + h[1:])
            A[i, i - 1] = h[1:]
            A[i, i + 1] = h[:-1]
            b[1:-1] = 3 * (h[1:, None] * slope[:-1] + h[:-1, None] * slope[1:])
            if n > 3:
                d, e = s[2] - s[0], s[-1] - s[-3]
                A[0, :2], A[-1, -2:] = (h[1], d), (e, h[-2])
                b[0] = ((h[0] + 2 * d) * h[1] * slope[0] + h[0] ** 2 * slope[1]) / d
                b[-1] = (h[-1] ** 2 * slope[-2] + (2 * e + h[-1]) * h[-2] * slope[-1]) / e
            else:
                A[0, :2], A[-1, -2:] = (2 * h[0], h[0]), (h[-1], 2 * h[-1])
                b[0], b[-1] = 3 * (P[1] - P[0]), 3 * (P[-1] - P[-2])
        g = np.linalg.solve(A, b)
        self.s, self.h, self.P, self.g, self.slope = s, h, P, np.vstack([g, g[:1]]) if closed else g, slope

    def __call__(self, x):
        k = np.clip(np.searchsorted(self.s, x, side="right") - 1, 0, len(self.h) - 1)
        h, t = self.h[k][:, None], (x - self.s[k])[:, None]
        a, b, m = self.g[k], self.g[k + 1], self.slope[k]
        c = (a + b - 2 * m) / h
        return self.P[k] + t * (a + t * ((m - a) / h - c + t * c / h))


def cubic(s, P, closed=False):
    """Cubic for a few points, scipy's own for many: there a full matrix no longer pays"""
    if len(s) < (4 if closed else 3) or len(s) > 60:
        from scipy.interpolate import CubicSpline
        return CubicSpline(s, P, bc_type="periodic" if closed else "not-a-knot" if len(s) > 3 else "natural")
    return Cubic(s, P, closed)


def spline_curve(P, n=8, closed=False):
    """Smooth curve through fit points, as Fusion draws it: a cubic whose parameter grows
    with the square root of the point distance (measured on Fusion's own output)."""
    if len(P) < 3:
        return P
    s = np.r_[0, np.cumsum(np.sqrt(np.maximum(np.hypot(*np.diff(P, axis=0).T), 1e-12)))]
    if closed:
        P = np.vstack([P[:-1], P[:1]])
    c = cubic(s, np.asarray(P, float), closed)
    u = np.unique(np.r_[s, np.linspace(0, s[-1], n * (len(P) - 1) + 1)])
    return c(u)


def evened(Q, off=0.003, turn=0.14):
    """A finely drawn curve with as few points as it takes: chords stay within `off` of it and turn by no more than `turn` from one to
    the next. Their length changes little by little, so that what stands on them still looks like one round face"""
    Q = np.asarray(Q, float)
    Q = Q[np.r_[True, np.hypot(*np.diff(Q, axis=0).T) > 1e-5]]
    if len(Q) < 6:
        return Q
    d = np.diff(Q, axis=0)
    long = np.hypot(*d.T)
    w = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    bend = np.r_[0, np.abs(np.diff(w)) / ((long[1:] + long[:-1]) / 2), 0]
    bend[0], bend[-1] = bend[1], bend[-2]
    s = np.r_[0, np.cumsum(long)]
    size = np.minimum(np.minimum(np.sqrt(8 * off / np.maximum(bend, 1e-9)), turn / np.maximum(bend, 1e-9)), s[-1] / 3)
    size = np.minimum(np.minimum.accumulate(size - 0.4 * s) + 0.4 * s, np.minimum.accumulate((size + 0.4 * s)[::-1])[::-1] - 0.4 * s)
    many = np.r_[0, np.cumsum(long * (1 / size[1:] + 1 / size[:-1]) / 2)]
    n = int(np.ceil(many[-1]))
    if n + 1 >= len(Q):
        return Q
    at = np.interp(np.linspace(0, many[-1], n + 1), many, s)
    P = np.c_[np.interp(at, s, Q[:, 0]), np.interp(at, s, Q[:, 1])]
    P[0], P[-1] = Q[0], Q[-1]
    return P


def thin(P, err, closed=False):
    """Few fit points for Fusion's spline. The mesh points define an accurate, lightly smoothed
    curve; fit points are then spread along it with smoothly varying spacing, closer together
    where it bends more."""
    from scipy.interpolate import make_splrep, CubicSpline
    P = np.asarray(P, float)
    n = len(P)
    if n <= 4:
        return P
    x = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    if closed or n < 7:
        ref = CubicSpline(x, np.vstack([P[:-1], P[:1]]) if closed else P, bc_type="periodic" if closed else "not-a-knot")
        fx = ref
    else:
        w = np.ones(n)
        w[[0, -1]] = 1e3                          # ends stay put
        tol2 = n * (0.35 * err) ** 2
        parts = [make_splrep(x, P[:, k], w=w, k=3, s=tol2) for k in (0, 1)]
        fx = lambda t, d=0: np.stack([p.derivative(d)(t) if d else p(t) for p in parts], -1)
    t = np.linspace(0, x[-1], max(400, 12 * n))
    C = fx(t)
    d1, d2 = fx(t, 1), fx(t, 2)
    bend = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(np.hypot(*d1.T), 1e-9) ** 3
    size = np.ptp(P, 0).max()
    dens = np.sqrt(np.minimum(bend, 50 / size) * size + 0.4)
    k = max(3, len(t) // 25)                      # even out the spacing
    pad = np.pad(dens, k, mode="wrap" if closed else "edge")
    dens = np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), "valid")
    cum = np.r_[0, np.cumsum((dens[1:] + dens[:-1]) / 2)]
    m = 5 if closed else 4

    def off(p, A, B):                             # how far these points are from the polyline
        w = p[:, None] - A[None]
        u = np.clip((w * B).sum(2) / np.maximum((B * B).sum(1), 1e-30), 0, 1)
        return np.sqrt(((w - u[..., None] * B) ** 2).sum(2)).min(1)
    worst = None
    while True:
        T = np.interp(np.linspace(0, cum[-1], m + (1 if closed else 0)), cum, t)
        Q = fx(T)
        Q[0], Q[-1] = P[0], P[-1]
        D = spline_curve(Q, 24, closed)
        A, B = D[:-1], np.diff(D, axis=0)
        # the points that were furthest off last time tell most of the time that it is not enough yet
        if m >= min(n, 180):
            return Q
        if worst is None or off(P[worst], A, B).max() < err:
            d = off(P, A, B)
            if d.max() < err:
                return Q
            worst = np.unique(np.r_[np.argsort(d)[-16:], np.arange(0, n, max(1, n // 16))])
        m += 1 if m < 40 else 6


def tidy_ents(E, tol):
    """Remove micro-edges and join lines that continue each other."""
    ends = lambda e: (e["a"], e["b"]) if "a" in e else (e["pts"][0], e["pts"][-1])

    def move(e, which, p):
        if "a" in e:
            e["a" if which == 0 else "b"] = p
        else:
            Q = np.array(e["pts"])
            Q[0 if which == 0 else -1] = p
            e["pts"] = Q
    i = 0
    while i < len(E) and len(E) > 2:
        e = E[i]
        a, b = ends(e)
        if e["t"] == "line" and np.hypot(*(b - a)) < max(12 * tol, 0.03):
            p, q = E[i - 1], E[(i + 1) % len(E)]
            c = (a + b) / 2
            if p["t"] == q["t"] == "line":
                c = meet(as_line(p), as_line(q), c, tol, False)
            elif p["t"] != "line":
                c = a                             # do not disturb a curve's end
            elif q["t"] != "line":
                c = b
            for x in (p, q):                      # the circle as the walls have it, for convert.bumps
                if x["t"] == "arc":
                    x.setdefault("was", (np.array(x["c"], float), float(x["r"])))
            move(p, 1, c)
            move(q, 0, c)
            E.pop(i)
            i = max(i - 1, 0)
            continue
        i += 1
    i = 0
    while i < len(E) and len(E) > 3:
        e, f = E[i], E[(i + 1) % len(E)]
        if e["t"] == f["t"] == "line" and e is not f:
            d = f["b"] - e["a"]
            L = np.hypot(*d)
            if L > 1e-9 and abs((e["b"] - e["a"]) @ rot(d / L)) < max(4 * tol, 0.01) and (e["b"] - e["a"]) @ d > 0 and \
                    (f["b"] - f["a"]) @ d > 0:
                e["b"] = f["b"]
                E.pop((i + 1) % len(E))
                i = max(i - 1, 0)
                continue
        i += 1
    return one_circle(E)


def one_circle(E, err=0.015):
    """Pieces beside an arc that lie on the same circle belong to it."""
    ends = lambda e: (e["a"], e["b"]) if "a" in e else (e["pts"][0], e["pts"][-1])

    def samples(e):
        if e["t"] == "spline":
            Q = np.asarray(e["pts"])
        elif e["t"] == "line":
            Q = e["a"] + np.linspace(0, 1, 9)[:, None] * (e["b"] - e["a"])
        elif e["t"] == "arc":
            a0, sw = arc_angles(e)
            k = a0 + sw * np.linspace(0, 1, 9)
            Q = e["c"] + e["r"] * np.c_[np.cos(k), np.sin(k)]
        else:
            return None
        return Q if len(Q) > 1 else None
    i = 0
    while i < len(E) and len(E) > 3:
        e, hit = E[i], False
        if e["t"] == "arc":
            for j in ((i + 1) % len(E), (i - 1) % len(E)):
                f = E[j]
                Q = samples(f)
                if Q is None or np.hypot(*(Q[-1] - Q[0])) > np.hypot(*(e["b"] - e["a"])):
                    continue
                w = Q - e["c"]
                turn = (w[:-1, 0] * np.diff(Q[:, 1]) - w[:-1, 1] * np.diff(Q[:, 0])).sum()
                if np.abs(np.hypot(*w.T) - e["r"]).max() > err or (turn > 0) != e["ccw"] or \
                        abs(np.hypot(*(ends(f)[0 if j == i - 1 or i == 0 and j else 1] - e["c"])) - e["r"]) > 0.005:
                    continue
                if j == (i + 1) % len(E):
                    e["b"] = ends(f)[1]
                else:
                    e["a"] = ends(f)[0]
                E.pop(j)
                i, hit = max(i - 1, 0), True
                break
        i += not hit
    return E


def trim_corners(E):
    """A tiny facet across the corner between a curve and a line: restore the sharp corner."""
    i = 0
    while i < len(E) and len(E) > 3:
        e, p, q = E[i], E[i - 1], E[(i + 1) % len(E)]
        if e["t"] == "line" and np.hypot(*(e["b"] - e["a"])) < 0.8 and "spline" in (p["t"], q["t"]) and \
                {p["t"], q["t"]} <= {"spline", "line"} and p is not q:
            def ray(x, end):
                if x["t"] == "line":
                    return as_line(x)
                P = np.asarray(x["pts"])
                return as_line(dict(a=P[-2], b=P[-1]) if end else dict(a=P[0], b=P[1]))
            u, v, w = p, q, e
            dirs = [x["b"] - x["a"] if x["t"] == "line" else (np.asarray(x["pts"])[-1] - np.asarray(x["pts"])[-2] if k == 0
                    else np.asarray(x["pts"])[1] - np.asarray(x["pts"])[0]) for k, x in ((0, u), (1, v))]
            s1 = np.cross([*dirs[0], 0], [*(w["b"] - w["a"]), 0])[2]
            s2 = np.cross([*(w["b"] - w["a"]), 0], [*dirs[1], 0])[2]
            c = meet(ray(p, True), ray(q, False), (e["a"] + e["b"]) / 2, 1e-3, True)
            if s1 * s2 > 0 and np.hypot(*(c - e["a"])) < 0.8 and np.hypot(*(c - e["b"])) < 0.8:
                for x, end in ((p, True), (q, False)):
                    if x["t"] == "line":
                        x["b" if end else "a"] = c
                    else:
                        P = np.asarray(x["pts"])
                        x["pts"] = np.vstack([P, c]) if end else np.vstack([c, P])
                E.pop(i)
                continue
        i += 1


def as_line(e):
    d = e["b"] - e["a"]
    L = np.hypot(*d)
    if L < 1e-9:
        return None
    n = -rot(d / L)
    return ("line", n, float(n @ e["a"]))


def max_turn(Q):
    d = np.diff(Q, axis=0)
    a = np.arctan2(d[:, 1], d[:, 0])
    return np.abs((np.diff(a) + np.pi) % (2 * np.pi) - np.pi).max() if len(a) > 1 else 0


def simplify_open(P, tol):
    if len(P) < 3:
        return P
    d = P[-1] - P[0]
    L = np.hypot(*d)
    dist = np.abs((P - P[0]) @ rot(d / L)) if L > 1e-12 else np.hypot(*(P - P[0]).T)
    k = int(np.argmax(dist))
    if dist[k] <= tol:
        return P[[0, -1]]
    return np.vstack([simplify_open(P[:k + 1], tol)[:-1], simplify_open(P[k:], tol)])


def simplify(P, tol):
    k = int(np.argmax(np.hypot(*(P - P[0]).T)))
    if k == 0:
        return P
    return np.vstack([simplify_open(P[:k + 1], tol)[:-1], simplify_open(np.vstack([P[k:], P[:1]]), tol)[:-1]])


def curved_corner(p, e, q, tol):
    """Where the neighbours p and q would meet without the small rounding e between them."""
    if any(x["t"] == "arc" and x["r"] < 2.5 * e["r"] for x in (p, q)) or abs(arc_angles(e)[1]) < 0.35:
        return None

    def heading(x, at):
        if x["t"] == "line":
            return (x["b"] - x["a"]) / np.hypot(*(x["b"] - x["a"]))
        w = (at - x["c"]) / np.hypot(*(at - x["c"]))
        return rot(w) if x.get("ccw", True) else -rot(w)
    for x, at in ((p, e["a"]), (q, e["b"])):      # smooth on both sides
        if heading(x, at) @ heading(e, at) < 0.997:
            return None
    curve = lambda x: ("circle", x["c"], x["r"]) if x["t"] == "arc" else as_line(x)
    mid = (e["a"] + e["b"]) / 2
    out = mid - e["c"]
    out = out / max(np.hypot(*out), 1e-9)
    half = abs(arc_angles(e)[1]) / 2
    if half > 1.3:
        return None
    guess = e["c"] + out * e["r"] / np.cos(half)
    c = meet(curve(p), curve(q), guess, tol, True)
    if c is None or np.hypot(*(c - guess)) > 0.6 * e["r"]:
        return None
    # both neighbours must run on towards the corner
    if (c - e["a"]) @ heading(p, e["a"]) <= 0 or (c - e["b"]) @ heading(q, e["b"]) >= 0:
        return None
    return c


def strip_corners(loop, tol):
    """Replace tangent corner arcs and small 45-degree corner cuts by sharp corners.
    Returns (new loop, [(kind, size, corner)])."""
    E = [dict(e) for e in loop.ents]
    found = []
    wide = 0.35 * np.hypot(*np.ptp(loop.polygon(0.2), axis=0))       # a bend of the whole part is no rounded corner
    i = 0
    while i < len(E) and len(E) > 3:
        p, e, q = E[i - 1], E[i], E[(i + 1) % len(E)]
        if e["t"] == "arc" and e["r"] > wide:
            i += 1
            continue
        if e["t"] == "arc" and p is not q and "arc" in (p["t"], q["t"]) and {p["t"], q["t"]} <= {"arc", "line"}:
            corner = curved_corner(p, e, q, tol)
            if corner is None:
                i += 1
                continue
            found.append(("fillet", e["r"], corner))
            p["b"] = q["a"] = corner
            E.pop(i)
            continue
        if e["t"] not in ("arc", "line") or p["t"] != "line" or q["t"] != "line" or p is q:
            i += 1
            continue
        dp, dq = p["b"] - p["a"], q["b"] - q["a"]
        lp, lq = np.hypot(*dp), np.hypot(*dq)
        dp, dq = dp / lp, dq / lq
        det = dp[0] * dq[1] - dp[1] * dq[0]
        corner = None
        if abs(det) > 0.2:
            t = ((q["a"] - p["b"])[0] * dq[1] - (q["a"] - p["b"])[1] * dq[0]) / det
            corner = p["b"] + t * dp
            s = (corner - q["a"]) @ dq
        if corner is None or t <= 0 or s >= 0:
            i += 1
            continue
        kind = None
        if e["t"] == "arc":
            ok = all(abs((x - e["c"]) @ d) < max(6 * tol, 0.01 * e["r"]) for x, d in ((e["a"], dp), (e["b"], dq)))
            if ok and abs(arc_angles(e)[1]) < 2.7:
                kind = ("fillet", e["r"], corner)
        elif abs(dp @ dq) < 1e-3 and abs(t + s) < 4 * tol and t < 0.25 * min(lp, lq):
            kind = ("chamfer", t, corner)
        if kind is None:
            i += 1
            continue
        found.append(kind)
        p["b"] = q["a"] = corner
        E.pop(i)
    return Loop(E, loop.raw), found
