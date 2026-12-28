"""Fully constrain a sketch: add constraints/dimensions only while each one removes
a real degree of freedom (rank of the constraint Jacobian), so Fusion never
reports an over-constrained sketch."""
import numpy as np

MAX_VARS = 260


class Sketch:
    def __init__(self):
        self.x, self.pts, self.curves = [], [], []

    def var(self, v):
        self.x.append(float(v))
        return len(self.x) - 1

    def point(self, p):
        for i, (a, b) in enumerate(self.pts):
            if abs(self.x[a] - p[0]) < 1e-6 and abs(self.x[b] - p[1]) < 1e-6:
                return i
        self.pts.append((self.var(p[0]), self.var(p[1])))
        return len(self.pts) - 1


def spline_joints(s, loops):
    """Splines that run smoothly into their neighbour get a tangent constraint."""
    from .loops import spline_curve
    C, out = s.curves, []
    at = lambda i: np.array([s.x[s.pts[i][0]], s.x[s.pts[i][1]]])

    def heading(c, end):
        if c["t"] == "line":
            d = at(c["b"]) - at(c["a"])
        elif c["t"] == "arc":
            q = at(c["b"] if end else c["a"]) - at(c["c"])
            d = np.array([-q[1], q[0]]) * (1 if c["ccw"] else -1)
        else:
            X = spline_curve(np.asarray(c["pts"], float), 24)
            d = X[-1] - X[-2] if end else X[1] - X[0]
        return d / max(np.hypot(*d), 1e-12)
    for i, a in enumerate(C):
        for j, b in enumerate(C):
            if i == j or "b" not in a or "a" not in b or a["b"] != b["a"] or "spline" not in (a["t"], b["t"]) or \
                    a.get("closed") or b.get("closed"):
                continue
            u, v = heading(a, True), heading(b, False)
            if u @ v > 0 and abs(u[0] * v[1] - u[1] * v[0]) < 0.03:
                out.append(dict(t="tangent", a=i, b=j))
    return out


def square(at, x, a, b, kind):
    """How far two lines are from being parallel or square, in mm at the end of the shorter one -> (value, gradient)"""
    u, w = at(x, a["b"]) - at(x, a["a"]), at(x, b["b"]) - at(x, b["a"])
    k = max(np.hypot(*u), np.hypot(*w), 1e-9)
    turn = (lambda q: np.array([q[1], -q[0]])) if kind == "parallel" else (lambda q: q)
    du, dw = turn(w) / k, (-turn(u) if kind == "parallel" else u) / k
    f = (u[0] * w[1] - u[1] * w[0]) / k if kind == "parallel" else u @ w / k
    return f, [(a["b"], du), (a["a"], -du), (b["b"], dw), (b["a"], -dw)]


def even(s, at, x, lines):
    """What keeps a ring of lines a regular polygon: each side is the one before it, turned -> [(value, gradient)]"""
    n = len(lines)
    P = [s.curves[i]["a"] for i in lines]
    d = [at(x, P[(k + 1) % n]) - at(x, P[k]) for k in range(n)]
    g = 2 * np.pi / n * np.sign(d[0][0] * d[1][1] - d[0][1] * d[1][0])
    R, out = np.array([[np.cos(g), -np.sin(g)], [np.sin(g), np.cos(g)]]), []
    for k in range(n - 2):
        e = d[k + 1] - R @ d[k]
        for i in (0, 1):
            h = np.eye(2)[i]
            out.append((e[i], [(P[(k + 2) % n], h), (P[(k + 1) % n], -h - R[i]), (P[k], R[i])]))
    return out


def regular(q):
    """A ring of five to twelve lines that is nearly a regular polygon, made exactly one -> its corners, or None"""
    E = q.ents
    if not 5 <= len(E) <= 12 or any(e["t"] != "line" for e in E):
        return None
    P = np.array([e["a"] for e in E], float)
    c, n = P.mean(0), len(P)
    z = (P - c) @ np.array([1, 1j])
    for way in (1, -1):
        w = np.exp(way * 2j * np.pi * np.arange(n) / n)
        r = (z * w.conj()).mean()
        if np.abs(z - r * w).max() < 0.004 * abs(r) + 0.004:
            size, flat = abs(r), 2 * abs(r) * np.cos(np.pi / n)       # a round number across flats, or across corners
            size = round(flat, 1) / 2 / np.cos(np.pi / n) if abs(flat - round(flat, 1)) < 0.012 else round(size, 2) if abs(size - round(size, 2)) < 0.004 else size
            z = r / abs(r) * size * w
            return np.c_[z.real, z.imag] + c
    return None


def follows(a, b):
    """Is the outline b the outline a, moved in or out by the same distance everywhere? -> distance (out: positive) or None"""
    if len(a.ents) != len(b.ents) or not a.ents or {e["t"] for e in a.ents + b.ents} - {"line", "arc", "circle"}:
        return None
    from .skins import gap
    P, Q = a.polygon(0.05), b.polygon(0.05)
    g = gap(np.vstack([Q[::max(1, len(Q) // 200)]]), P)
    if a.ents[0]["t"] == "circle":
        d = abs(a.ents[0]["r"] - b.ents[0]["r"])
        return None if np.hypot(*(np.asarray(a.ents[0]["c"]) - b.ents[0]["c"])) > 1e-4 or d < 0.1 else d * np.sign(b.ents[0]["r"] - a.ents[0]["r"])
    line = [(e, i) for i, e in enumerate(b.ents) if e["t"] == "line"]
    mids = np.array([(np.asarray(e["a"]) + e["b"]) / 2 for e, _ in line]) if line else Q[:1]
    d = float(np.median(gap(mids, P)))
    if d < 0.1 or np.abs(gap(mids, P) - d).max() > 2e-3 or g.min() < d - 3e-3:
        return None
    kinds = [e["t"] for e in a.ents]
    if not any(kinds == [e["t"] for e in b.ents[k:] + b.ents[:k]] for k in range(len(kinds))):
        return None
    from .mesh import area2
    out = abs(area2(Q)) > abs(area2(P))
    for e in a.ents:                              # a round corner stays one, about the same centre
        if e["t"] == "arc" and not any(f["t"] == "arc" and np.hypot(*(np.asarray(e["c"]) - f["c"])) < 3e-3 and abs(abs(f["r"] - e["r"]) - d) < 3e-3 for f in b.ents):
            return None
    return d if out else -d


def mirror_axis(s, k, x):
    """Is everything drawn so far the same on both sides of a line along the other axis? -> (where, pairs, points on it)"""
    ends = sorted({i for c in s.curves for i in (c.get("a"), c.get("b"), c.get("c")) if i is not None})
    P = np.array([[x[s.pts[i][0]], x[s.pts[i][1]]] for i in ends])
    if len(P) < 4 or any(c["t"] == "ellipse" for c in s.curves):
        return None
    rim = np.array([[x[s.pts[i][0]], x[s.pts[i][1]]] for c in s.curves for i in (c.get("a"), c.get("b")) if i is not None] or P)
    m = (rim[:, k].min() + rim[:, k].max()) / 2
    M = P.copy()
    M[:, k] = 2 * m - M[:, k]
    D = np.abs(P[:, None] - M[None]).max(2)
    j = D.argmin(1)
    if (D[np.arange(len(P)), j] > 2e-6).any():
        return None
    at = {i: ends[j[n]] for n, i in enumerate(ends)}
    key = lambda c, f: (c["t"], round(c.get("r", 0), 4), frozenset(f(c[q]) for q in ("a", "b") if q in c), f(c["c"]) if "c" in c else None)
    have = {key(c, lambda i: i) for c in s.curves}
    if any(key(c, lambda i: at[i]) not in have for c in s.curves) or any(c["t"] == "spline" for c in s.curves):
        return None
    pairs = sorted({tuple(sorted((i, w))) for i, w in at.items() if i != w})
    return (m, pairs, [i for i, w in at.items() if i == w]) if len(pairs) > 1 else None


def exact(s, con, held):
    """Move the points so that every constraint holds to the last digit. Fusion's solver would do it
    otherwise, and shift walls that must stay flush with other features. Rounds give way, straight
    walls and circles do not. -> (positions, straight walls that had to move), or None"""
    x0 = np.array(s.x)
    n = len(x0)
    at = lambda x, i: x[list(s.pts[i])]
    size = lambda x, c: x[c["rv"]] if c["t"] == "circle" else np.hypot(*(at(x, c["a"]) - at(x, c["c"])))

    def system(x):
        J, R = [], []

        def add(f, p=(), v=()):
            r = np.zeros(n)
            for i, g in p:
                r[list(s.pts[i])] += g
            for i, g in v:
                r[i] += g
            J.append(r)
            R.append(f)

        def grow(c):                              # gradient of a radius
            if c["t"] == "circle":
                return [], [(c["rv"], 1.0)]
            u = at(x, c["a"]) - at(x, c["c"])
            u = u / max(np.hypot(*u), 1e-12)
            return [(c["a"], u), (c["c"], -u)], []
        for c in s.curves:
            if c["t"] == "arc":
                u, w = at(x, c["a"]) - at(x, c["c"]), at(x, c["b"]) - at(x, c["c"])
                k = max(c["r"], 1e-9)
                add((u @ u - w @ w) / 2 / k, [(c["a"], u / k), (c["b"], -w / k), (c["c"], (w - u) / k)])
        for q in con:
            t = q["t"]
            if t in ("horizontal", "vertical"):
                c, g = s.curves[q["line"]], np.array([0, 1.0] if t == "horizontal" else [1.0, 0])
                add((at(x, c["a"]) - at(x, c["b"])) @ g, [(c["a"], g), (c["b"], -g)])
            elif t == "tangent":
                a, b = s.curves[q["a"]], s.curves[q["b"]]
                j = a["b"]
                p = at(x, j)
                if a["t"] == "arc" and b["t"] == "arc":
                    u, w = at(x, a["c"]) - p, at(x, b["c"]) - p
                    k = max(np.hypot(*u), np.hypot(*w))
                    add((u[0] * w[1] - u[1] * w[0]) / k, [(a["c"], np.array([w[1], -w[0]]) / k), (b["c"], np.array([-u[1], u[0]]) / k),
                                                          (j, np.array([u[1] - w[1], w[0] - u[0]]) / k)])
                elif "spline" not in (a["t"], b["t"]):
                    l, r = (a, b) if a["t"] == "line" else (b, a)
                    o = l["a"] if l["b"] == j else l["b"]
                    d, w = at(x, o) - p, at(x, r["c"]) - p
                    k = max(np.hypot(*d), 1e-9)
                    add(w @ d / k, [(r["c"], d / k), (o, w / k), (j, -(d + w) / k)])
            elif t == "equal":
                a, b = s.curves[q["a"]], s.curves[q["b"]]
                (pa, va), (pb, vb) = grow(a), grow(b)
                add(size(x, a) - size(x, b), pa + [(i, -g) for i, g in pb], va + [(i, -g) for i, g in vb])
            elif t == "concentric":
                a, b = s.curves[q["a"]]["c"], s.curves[q["b"]]["c"]
                for g in np.eye(2):
                    add((at(x, a) - at(x, b)) @ g, [(a, g), (b, -g)])
            elif t in ("parallel", "perpendicular"):
                f, p = square(at, x, s.curves[q["a"]], s.curves[q["b"]], t)
                add(f, p)
            elif t == "symmetric":
                k, m = q["axis"], s.curves[q["line"]]["a"]
                g, h = np.eye(2)[k], np.eye(2)[1 - k]
                add((at(x, q["p"]) + at(x, q["q"]) - 2 * at(x, m)) @ g / 2, [(q["p"], g / 2), (q["q"], g / 2), (m, -g)])
                add((at(x, q["p"]) - at(x, q["q"])) @ h, [(q["p"], h), (q["q"], -h)])
            elif t == "polygon":
                for f, p in even(s, at, x, q["lines"]):
                    add(f, p)
            elif t in ("align_x", "align_y"):
                g = np.array([1.0, 0] if t == "align_x" else [0, 1.0])
                if q["q"] is None:
                    add(at(x, q["p"]) @ g, [(q["p"], g)])
                else:
                    add((at(x, q["p"]) - at(x, q["q"])) @ g, [(q["p"], g), (q["q"], -g)])
        return np.array(J).reshape(-1, n), np.array(R)
    J, R = system(x0)
    if not len(R) or np.abs(R).max() < 1e-9:
        return x0, set()
    W, walls = np.eye(n), []
    neat = lambda v: abs(v - round(v, 2)) < 1e-6
    loose = {k for q in con if q["t"] in ("parallel", "perpendicular") for k in (q["a"], q["b"])} | {k for q in con if q["t"] == "polygon" for k in q["lines"]}
    for i, c in enumerate(s.curves):
        if c["t"] == "line":
            d = at(x0, c["b"]) - at(x0, c["a"])
            m = np.array([d[1], -d[0]]) / max(np.hypot(*d), 1e-12)
            for k in (c["a"], c["b"]):
                r = np.zeros(n)
                r[list(s.pts[k])] = m
                walls.append((i, r))
                W += 1e7 * np.outer(r, r)
        elif c["t"] in ("circle", "ellipse"):
            for k in s.pts[c["c"]] + ((c["rv"],) if "rv" in c else ()):
                W[k, k] += 1e7
        elif c["t"] == "arc":
            u = at(x0, c["a"]) - at(x0, c["c"])
            r = np.zeros(n)
            u = u / max(np.hypot(*u), 1e-12)
            r[list(s.pts[c["a"]])], r[list(s.pts[c["c"]])] = u, -u
            W += (1e5 if i in held else 1e3 if neat(c["r"]) else 1.0) * np.outer(r, r)
            for k in s.pts[c["c"]]:
                W[k, k] += 1e5 if i in held else 0.0
        else:
            for k in s.pts[c["a"]] + s.pts[c["b"]]:
                W[k, k] += 10.0
    x = x0.copy()
    for _ in range(12):
        m = len(R)
        A = np.block([[W, J.T], [J, np.zeros((m, m))]])
        try:
            x = x + np.linalg.lstsq(A, np.r_[-W @ (x - x0), -R], rcond=1e-13)[0][:n]
        except np.linalg.LinAlgError:
            return None
        J, R = system(x)
        if np.abs(R).max() < 1e-10:
            break
    if not np.isfinite(x).all() or np.abs(R).max() > 1e-7:
        return None
    return x, {i for i, r in walls if abs(r @ (x - x0)) > (2e-3 if i in loose else 2e-6)}


def settle(s, out, loops):
    """Make the plan exact. -> None, or the curves whose smooth joints cannot hold unless a straight wall moves"""
    held = {i for i, e in enumerate(e for q in loops for e in q.ents) if e.get("held")}
    got = exact(s, out["constraints"], held)
    if got is None:
        return set(range(len(s.curves)))
    x, moved = got
    ends = [i for c in s.curves for i in (c.get("a"), c.get("b")) if i is not None]
    far = max([np.hypot(*(x[list(s.pts[i])] - np.array(s.x)[list(s.pts[i])])) for i in ends] or [0])
    if moved or far > 0.05:
        return moved or set(range(len(s.curves)))
    con = out["constraints"]
    out["constraints"], s.x = con, list(x)
    P = lambda i: np.array([x[s.pts[i][0]], x[s.pts[i][1]]])
    out["points"] = [[round(float(x[a]), 9), round(float(x[b]), 9)] for a, b in s.pts]
    for c, w in zip(s.curves, out["curves"]):
        if c["t"] == "arc":
            w["r"] = round(float(np.hypot(*(P(c["a"]) - P(c["c"])))), 9)
        elif c["t"] == "circle":
            w["r"] = round(float(x[c["rv"]]), 9)
    for d in out["dims"]:
        if d["t"] in ("radius", "diameter"):
            d["value"] = round(out["curves"][d["curve"]]["r"], 6)
        elif d["t"] in ("x", "y"):
            k = "xy".index(d["t"])
            d["value"] = round(abs(float(P(d["p"])[k] - (P(d["q"])[k] if d["q"] is not None else 0))), 6)
        elif d["t"] == "length":
            d["value"] = round(float(np.hypot(*(P(d["p"]) - P(d["q"])))), 6)


def plan(loops, points=(), aligned=True, rough=(), equal=True, mirror=True):
    """-> json-ready dict(points, curves, constraints, dims, dof_left)."""
    s = Sketch()
    first, offsets, polygons = [], [], []
    if equal and not rough:
        for k in range(1, len(loops)):            # an inner outline that follows the outer one: Offset
            d = follows(loops[0], loops[k])
            if d is not None and len(loops) - len(offsets) > 1:
                offsets.append((k, d))
        if offsets:
            out = plan([q for k, q in enumerate(loops) if k not in {k for k, _ in offsets}], points, aligned, rough, equal, mirror)
            n = len(loops[0].ents)
            out["offsets"] = [dict(curves=list(range(n)), d=round(float(d), 4), ents=[{a: (np.asarray(v).round(6).tolist() if isinstance(v, np.ndarray) else v)
                              for a, v in e.items() if a in ("t", "a", "b", "c", "r", "ccw")} for e in loops[k].ents]) for k, d in offsets]
            return out
    for q in loops:
        start = len(s.pts)
        ents = [e for e in q.ents]
        even_ = regular(q) if equal and not rough else None
        if even_ is not None:
            ents = [dict(e, a=p, b=w) for e, p, w in zip(ents, even_, np.roll(even_, -1, 0))]
            polygons.append(list(range(len(s.curves), len(s.curves) + len(ents))))
        ids = {}
        for i, e in enumerate(ents):             # one shared point per corner
            if e["t"] == "ellipse":
                c = len(s.pts)
                M = np.asarray(e["c"]) + e["ra"] * np.asarray(e["d"])
                s.pts.append((s.var(e["c"][0]), s.var(e["c"][1])))
                s.pts.append((s.var(M[0]), s.var(M[1])))
                s.curves.append(dict(t="ellipse", c=c, m=c + 1, ra=float(e["ra"]), rb=float(e["rb"]), rv=s.var(e["rb"])))
            elif e["t"] == "circle":
                c = len(s.pts)
                s.pts.append((s.var(e["c"][0]), s.var(e["c"][1])))
                s.curves.append(dict(t="circle", c=c, r=float(e["r"]), rv=s.var(e["r"])))
            else:
                ids[i] = len(s.pts)
                a = e["a"] if "a" in e else e["pts"][0]
                s.pts.append((s.var(a[0]), s.var(a[1])))
        for i, e in enumerate(ents):
            if e["t"] in ("circle", "ellipse"):
                continue
            a, b = ids[i], ids[(i + 1) % len(ents)]
            if e["t"] == "line":
                s.curves.append(dict(t="line", a=a, b=b))
            elif e["t"] == "arc":
                c = len(s.pts)
                s.pts.append((s.var(e["c"][0]), s.var(e["c"][1])))
                s.curves.append(dict(t="arc", a=a, b=b, c=c, r=float(e["r"]), ccw=bool(e["ccw"])))
            else:
                s.curves.append(dict(t="spline", a=a, b=b, pts=np.round(e["pts"], 6).tolist(),
                                     **({"closed": True} if e.get("closed") else {})))
        first.append(start)
    axes = []
    if mirror and aligned and equal and not rough and len(s.curves) > 5:      # the same on both sides of a centre line
        for k in (0, 1):
            got = mirror_axis(s, k, s.x)
            if got:
                axes.append((k, *got))
    for k, m, pairs, on in axes:
        Y = [(s.x[s.pts[i][1 - k]], i) for pq in pairs for i in pq]
        (lo, i0), (hi, i1) = min(Y), max(Y)
        e = [[0, 0], [0, 0]]
        for p, v in zip(e, (lo, hi)):
            p[k], p[1 - k] = m, v
        a = len(s.pts)
        s.pts += [(s.var(p[0]), s.var(p[1])) for p in e]
        s.curves.append(dict(t="line", a=a, b=a + 1, construction=True, ties=(i0, i1), axis=k))
    free = []
    for p in points:
        free.append(len(s.pts))
        s.pts.append((s.var(p[0]), s.var(p[1])))
    out = dict(points=[[round(s.x[a], 6), round(s.x[b], 6)] for a, b in s.pts],
               curves=[{k: v for k, v in c.items() if k not in ("rv", "ties", "axis")} for c in s.curves], hole_points=free,
               constraints=[], dims=[], dof_left=None)
    joints = spline_joints(s, loops)
    if len(s.x) > MAX_VARS:
        return out
    x = np.array(s.x)
    n = len(x)
    P = lambda i: np.array([x[s.pts[i][0]], x[s.pts[i][1]]])
    Q = np.zeros((0, n))                          # orthonormal rows already used

    def use(rows):
        """Accept a constraint only if every row is independent of the previous ones."""
        nonlocal Q
        T = Q
        for r in rows:
            r = r / max(np.linalg.norm(r), 1e-300)
            q = r - T.T @ (T @ r)
            q = q - T.T @ (T @ q)
            L = np.linalg.norm(q)
            if L < 1e-5:
                return False
            T = np.vstack([T, q / L])
        Q = T
        return True

    def row(**kv):
        r = np.zeros(n)
        for i, g in kv.pop("p", []):
            r[s.pts[i][0]] += g[0]
            r[s.pts[i][1]] += g[1]
        for v, g in kv.pop("v", []):
            r[v] += g
        return r

    def radius(c):                                # d(radius)
        if c["t"] == "circle":
            return row(v=[(c["rv"], 1.0)])
        u = (P(c["a"]) - P(c["c"])) / c["r"]
        return row(p=[(c["a"], u), (c["c"], -u)])

    for c in s.curves:                            # built into every arc
        if c["t"] == "arc":
            u, w = P(c["a"]) - P(c["c"]), P(c["b"]) - P(c["c"])
            use([row(p=[(c["a"], u), (c["b"], -w), (c["c"], w - u)])])
    con, dim = out["constraints"], out["dims"]
    lines = [(i, c) for i, c in enumerate(s.curves) if c["t"] == "line" and not c.get("construction")]
    ex, ey = np.array([1.0, 0]), np.array([0, 1.0])
    for ring in polygons:
        if use([row(p=p) for _, p in even(s, lambda x, i: x[list(s.pts[i])], x, ring)]):
            con.append(dict(t="polygon", lines=ring))
    centres = [(i, c) for i, c in enumerate(s.curves) if c.get("construction")]
    for i, c in centres:
        k = c.pop("axis")
        i0, i1 = c.pop("ties")
        g, h, name = np.eye(2)[k], np.eye(2)[1 - k], "xy"[1 - k]
        if use([row(p=[(c["a"], g), (c["b"], -g)])]):
            con.append(dict(t="vertical" if k == 0 else "horizontal", line=i))
        for w, o in ((c["a"], i0), (c["b"], i1)):
            if use([row(p=[(w, h), (o, -h)])]):
                con.append(dict(t="align_" + name, p=w, q=o))
        for _, m, pairs, on in [q for q in axes if q[0] == k]:
            for p, q in pairs:
                if use([row(p=[(p, g / 2), (q, g / 2), (c["a"], -g)]), row(p=[(p, h), (q, -h)])]):
                    con.append(dict(t="symmetric", p=p, q=q, line=i, axis=k))
            for p in on:
                if use([row(p=[(p, g), (c["a"], -g)])]):
                    con.append(dict(t="align_" + "xy"[k], p=p, q=c["a"]))
    if aligned:
        for i, c in lines:
            d = P(c["b"]) - P(c["a"])
            for name, g, k in (("horizontal", ey, 1), ("vertical", ex, 0)):
                if abs(d[k]) < 1e-4 and use([row(p=[(c["a"], g), (c["b"], -g)])]):
                    con.append(dict(t=name, line=i))
    if equal and not rough:                       # tilted ones that are parallel or square to each other
        tilted = [(i, c) for i, c in lines if min(abs(P(c["b"]) - P(c["a"]))) > 1e-3]
        for n_, (i, c) in enumerate(tilted):
            for j, d in tilted[:n_]:
                f = [(kind, *square(lambda x, i: x[list(s.pts[i])], x, d, c, kind)) for kind in ("parallel", "perpendicular")]
                kind, v, p = min(f, key=lambda q: abs(q[1]))
                if abs(v) < 1e-3 and use([row(p=p)]):
                    con.append(dict(t=kind, a=j, b=i))
                    break
        for i, c in tilted:
            if any(i in (q["a"], q["b"]) for q in con if q["t"] in ("parallel", "perpendicular")):
                u = P(c["b"]) - P(c["a"])
                if use([row(p=[(c["b"], u / np.hypot(*u)), (c["a"], -u / np.hypot(*u))])]):
                    dim.append(dict(t="length", p=c["b"], q=c["a"], value=round(float(np.hypot(*u)), 6)))
    # tangency at shared points
    N = len(s.curves)
    for i in range(N):
        for j in range(N):
            a, b = s.curves[i], s.curves[j]
            if i in rough or j in rough or a.get("construction") or b.get("construction") or {a["t"], b["t"]} & {"circle", "ellipse"} or a["b"] != b["a"] or i == j or "arc" not in (a["t"], b["t"]) or \
                    "spline" in (a["t"], b["t"]):
                continue
            q = P(a["b"])

            def direction(c):
                if c["t"] == "line":
                    d = P(c["b"]) - P(c["a"])
                else:
                    d = q - P(c["c"])
                    d = np.array([-d[1], d[0]])
                return d / np.hypot(*d)
            da, db = direction(a), direction(b)
            if abs(da[0] * db[1] - da[1] * db[0]) > 2e-3:
                continue
            l, r = (a, b) if a["t"] == "line" else (b, a)
            if l["t"] == "arc" and np.hypot(*(P(a["c"]) - P(b["c"]))) < 0.1 * max(a["r"], b["r"]):
                continue                          # nearly the same circle: solvers cannot handle that
            if l["t"] == "line":                  # (centre - q) . d = 0
                o = l["b"] if l["a"] in (r["a"], r["b"]) and P(l["a"]) is not None and np.allclose(P(l["a"]), q) else l["a"]
                k = l["a"] if o == l["b"] else l["b"]
                d, w = P(o) - q, P(r["c"]) - q
                g = [row(p=[(r["c"], d), (o, w), (k, -d - w)])]
            else:                                 # centres and joint are collinear
                k = a["b"]
                u, w = P(a["c"]) - q, P(b["c"]) - q
                g = [row(p=[(a["c"], np.array([w[1], -w[0]])), (b["c"], np.array([-u[1], u[0]])),
                            (k, np.array([u[1] - w[1], w[0] - u[0]]))])]
            if use(g):
                con.append(dict(t="tangent", a=i, b=j))
    # equal radii, then one dimension per distinct size
    rounds = [(i, c) for i, c in enumerate(s.curves) if c["t"] in ("arc", "circle")]
    for k, (i, c) in enumerate(rounds):
        twin = next(((j, d) for j, d in rounds[:k] if abs(d["r"] - c["r"]) < 1e-4), None)
        if twin and equal and use([radius(c) - radius(twin[1])]):
            con.append(dict(t="equal", a=twin[0], b=i))
        elif not twin and use([radius(c)]):
            dim.append(dict(t="diameter" if c["t"] == "circle" else "radius", curve=i, value=round(c["r"], 6)))
    for i, c in enumerate(s.curves):              # ellipse: two radii, and its axis square to the sketch
        if c["t"] == "ellipse":
            d = (P(c["m"]) - P(c["c"])) / c["ra"]
            if use([row(p=[(c["m"], d), (c["c"], -d)])]):
                dim.append(dict(t="major", curve=i, value=round(c["ra"], 6)))
            if use([row(v=[(c["rv"], 1.0)])]):
                dim.append(dict(t="minor", curve=i, value=round(c["rb"], 6)))
            for ax, g, k in (("y", ey, 1), ("x", ex, 0)):
                if aligned and abs(d[k]) < 1e-6 and use([row(p=[(c["m"], g), (c["c"], -g)])]):
                    con.append(dict(t="align_" + ax, p=c["m"], q=c["c"]))
    # concentric arcs share a centre
    for k, (i, c) in enumerate(rounds):
        for j, d in rounds[:k]:
            if np.hypot(*(P(c["c"]) - P(d["c"]))) < 1e-5 and \
                    use([row(p=[(c["c"], ex), (d["c"], -ex)]), row(p=[(c["c"], ey), (d["c"], -ey)])]):
                con.append(dict(t="concentric", a=j, b=i))
                break

    def span(i, j, axis):
        """Dimension (or alignment) between two points; j=None means the sketch origin."""
        g = ex if axis == "x" else ey
        k = 0 if axis == "x" else 1
        d = P(i)[k] - (0 if j is None else P(j)[k])
        if use([row(p=[(i, g)] + ([(j, -g)] if j is not None else []))]):
            if abs(d) < 1e-6:
                con.append(dict(t="align_" + axis, p=i, q=j))
            else:
                dim.append(dict(t=axis, p=i, q=j, value=round(abs(float(d)), 6)))
    if aligned:
        for i, c in centres:                      # where the centre line lies, in one number or none
            span(c["a"], None, "x" if abs(P(c["a"])[0] - P(c["b"])[0]) < 1e-9 else "y")
        smooth = {k for q in con if q["t"] == "tangent" for k in (q["a"], q["b"])}
        neat = lambda v: abs(v - round(v, 2)) < 1e-6
        for i, c in rounds:                       # an arc about a chosen centre: the centre is given, the ends follow
            if c["t"] == "arc" and i not in smooth and neat(c["r"]) and all(neat(v) for v in P(c["c"])):
                for k, ax in enumerate("xy"):
                    span(c["c"], None, ax)
        for i, c in lines:                        # overall lengths first
            d = P(c["b"]) - P(c["a"])
            if abs(d[1]) < 1e-4:
                span(c["a"], c["b"], "x")
            elif abs(d[0]) < 1e-4:
                span(c["a"], c["b"], "y")
        ref = [c["c"] for _, c in rounds if c["t"] == "circle"] + [c["c"] for c in s.curves if c["t"] == "ellipse"] + free
        for i in ref + sorted(range(len(s.pts)), key=lambda i: P(i).sum()):
            if len(Q) == n:
                break
            for k, ax in enumerate("xy"):
                # line holes up with each other and dimension the spacing; the first one
                # is placed from the origin
                prev = [j for j in ref[:ref.index(i)]] if i in ref else []
                same = [j for j in prev if abs(P(j)[k] - P(i)[k]) < 1e-5]
                if abs(P(i)[k]) < 1e-6 or not prev:
                    span(i, None, ax)
                else:
                    span(i, same[0] if same else prev[0], ax)
        out["dof_left"] = n - len(Q)
        # the inner fit points of a spline stay free to drag
        out["dof_left"] += sum(2 * (len(c["pts"]) - (1 if c.get("closed") else 2)) for c in s.curves if c["t"] == "spline")
    if len(rough) <= len(s.curves):               # curves given as rough get no tangents: next time some more
        worse = settle(s, out, loops)
        if worse:
            every = set(range(len(s.curves)))
            around = {k for i, c in enumerate(s.curves) if i in worse for k, d in enumerate(s.curves)
                      if {c.get("a"), c.get("b")} & {d.get("a"), d.get("b")} - {None}}
            if set(rough) < every:
                return plan(loops, points, aligned, set(rough) | around if around - set(rough) else every, equal)
            if equal:
                return plan(loops, points, aligned, every, False)
    out["constraints"] += joints                  # last, so that only the splines give way
    if centres:                                   # a centre line is worth it only if it saves dimensions
        plain = plan(loops, points, aligned, rough, equal, False)
        if len(plain["dims"]) <= len(out["dims"]):
            return plain
    return out
