"""How a part is made, not only what comes out.

A designer sketches the outline that is wanted, curves and all, and extrudes it; then the next one on top of that. Holes
and pockets are cut, edges are rounded at the end. Nobody starts from a block that is too large and trims it from all
sides, and nobody draws an outline with sharp corners to round each of them by a fillet of its own afterwards."""
import numpy as np

from .loops import Loop, rot

CHOP, WASTE = 0.9, 6.0                            # points for a cut that trims the outside, and for cutting off as much as the part has


# ------------------------------------------------------------------ built up, or chopped off?

def chopped(feats, volume, bodies=1):
    """How many cuts trim the outside of what was made before, and how much of it they throw away, as a share of the part.
    A hole, a pocket or a slot has its own walls round about; a cut that trims takes the old ones with it."""
    from .verify import simulate
    if bodies != 1:
        return 0, 0.0
    H, n, waste = None, 0, 0.0
    for f in feats:
        k = f["type"]
        if k in ("fillet", "chamfer", "thread"):
            continue
        seeds = [f] if not f.get("of") else [q for q in f["of"] if q["type"] != "hole"]
        cut = k not in ("hole", "shell") and H is not None and bool(seeds) and seeds[0].get("op") == "cut"
        try:
            G = simulate([f], 1, start=[H] if H is not None else None)
        except (ValueError, RuntimeError, KeyError, AttributeError, IndexError):
            return n, waste
        if not G:
            return n, waste
        G = G[0]
        if cut and "plane" in seeds[0] and seeds[0]["type"] in ("extrude", "loft", "sweep"):
            A = H.as_original()
            R = A - G
            if not R.is_empty() and R.volume() > 2e-4 * volume:
                share = skin(R, A.original_id(), np.asarray(seeds[0]["plane"]["n"], float))
                if share > 0.35:
                    n += 1
                    waste += R.volume() / max(volume, 1e-9)
        H = G
    return n, float(waste)


def skin(R, mark, n):
    """Of the side walls of what was cut away, the share that had been the outside of the body"""
    g = R.to_mesh64()
    V, F = np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int)
    w = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = np.linalg.norm(w, axis=1)
    side = area * (np.abs(w @ n) < 0.5 * area)
    old = np.zeros(len(F), bool)
    runs, ids = np.asarray(g.run_index).astype(int) // 3, np.asarray(g.run_original_id)
    for a, b, i in zip(runs[:-1], runs[1:], ids):
        old[a:b] = i == mark
    return float(side[old].sum() / max(side.sum(), 1e-12))


def spare(H, b, n, volume):
    """The same for a body somebody means to start from: what is too much of it, and has to be trimmed off"""
    A = H.as_original()
    k, waste = 0, 0.0
    for q in (A - b).decompose():
        if q.volume() > 2e-3 * volume and skin(q, A.original_id(), n) > 0.35:
            k, waste = k + 1, waste + q.volume() / volume
    return min(k, 4), waste


def fine(chops, waste):
    """Points for the way it is made"""
    return CHOP * chops + WASTE * min(waste, 1.5)


# ------------------------------------------------------------------ corners into the sketch

def round_corner(E, k, r):
    """The outline with the corner between its curves k-1 and k rounded, or None. They may be lines and arcs."""
    p, q = E[k - 1], E[k]
    if p is q or p["t"] not in ("line", "arc") or q["t"] not in ("line", "arc"):
        return None
    X = np.asarray(q["a"], float)

    def heading(e, x):
        if e["t"] == "line":
            d = e["b"] - e["a"]
            return d / max(np.hypot(*d), 1e-12)
        d = rot(x - e["c"]) / e["r"]
        return d if e.get("ccw", True) else -d

    def beside(e, s):
        """The curve moved sideways by r"""
        if e["t"] == "line":
            n = rot(heading(e, None))
            return "line", n, float(n @ e["a"]) + s * r
        return "arc", e["c"], e["r"] + (-s if e.get("ccw", True) else s) * r

    def touch(e, c):
        if e["t"] == "line":
            d = heading(e, None)
            return e["a"] + ((c - e["a"]) @ d) * d
        d = c - e["c"]
        return e["c"] + e["r"] * d / max(np.hypot(*d), 1e-12)

    def crossings(a, b):
        if a[0] == "line" and b[0] == "line":
            M = np.array([a[1], b[1]])
            return [np.linalg.solve(M, [a[2], b[2]])] if abs(np.linalg.det(M)) > 1e-6 else []
        if a[0] == "arc" and b[0] == "line":
            a, b = b, a
        if a[0] == "line":
            h = a[2] - a[1] @ b[1]
            w = b[2] ** 2 - h * h
            if b[2] <= 0 or w < 0:
                return []
            return [b[1] + h * a[1] + s * np.sqrt(w) * rot(a[1]) for s in (1, -1)]
        d = b[1] - a[1]
        L = np.hypot(*d)
        if min(a[2], b[2]) <= 0 or L < 1e-9:
            return []
        x = (L * L + a[2] ** 2 - b[2] ** 2) / (2 * L)
        w = a[2] ** 2 - x * x
        return [a[1] + x * d / L + s * np.sqrt(w) * rot(d / L) for s in (1, -1)] if w >= 0 else []

    best = None
    for s in (1, -1):                             # the centre lies to the left of both, or to the right
        for c in crossings(beside(p, s), beside(q, s)):
            a, b = touch(p, c), touch(q, c)
            if abs(np.hypot(*(a - c)) - r) > 1e-6 * max(r, 1) or abs(np.hypot(*(b - c)) - r) > 1e-6 * max(r, 1):
                continue
            if (heading(p, a) @ (s * rot(a - c)) / r) < 0.999 or (heading(q, b) @ (s * rot(b - c)) / r) < 0.999:
                continue
            if not on(p, a) or not on(q, b):
                continue
            off = np.hypot(*(c - X))
            if off < 12 * r and (best is None or off < best[0]):
                best = off, a, b, c, s > 0
    if best is None:
        return None
    _, a, b, c, ccw = best
    E[k - 1], E[k] = dict(p, b=a), dict(q, a=b)
    E.insert(k, dict(t="arc", a=a, b=b, c=c, r=float(r), ccw=bool(ccw)))
    return E


def on(e, x):
    """Is this point between the two ends of a line or an arc?"""
    if e["t"] == "line":
        d = e["b"] - e["a"]
        t = ((x - e["a"]) @ d) / max(d @ d, 1e-18)
        return -1e-6 < t < 1 + 1e-6
    w = lambda y: np.arctan2(*(y - e["c"])[::-1])
    s = 1 if e.get("ccw", True) else -1
    turn = lambda y: (s * (w(y) - w(e["a"]))) % (2 * np.pi)
    return turn(x) < turn(e["b"]) + 1e-6


def bevel_corner(E, k, a, b):
    p, q = E[k - 1], E[k]
    if p is q or p["t"] != "line" or q["t"] != "line":
        return None
    dp, dq = p["b"] - p["a"], q["b"] - q["a"]
    lp, lq = np.hypot(*dp), np.hypot(*dq)
    if a > lp - 1e-6 or b > lq - 1e-6:
        return None
    x, y = p["b"] - a * dp / lp, q["a"] + b * dq / lq
    E[k - 1], E[k] = dict(p, b=x), dict(q, a=y)
    E.insert(k, dict(t="line", a=x, b=y))
    return E


def corners_of(feats):
    """The roundings and bevels that are corners of an outline: [(blend, edge, block, outline, which corner)]"""
    out, blocks = [], []
    for h, g in enumerate(feats):
        if g["type"] == "extrude" and "taper" not in g and "until" not in g:
            pl = g["plane"]
            z = sorted((pl["offset"], pl["offset"] + g["dir"] * g["distance"]))
            blocks.append((h, np.asarray(pl["n"], float), np.c_[pl["u"], pl["v"]].astype(float), np.asarray(pl["o"], float), z,
                           [(i, np.asarray(q.key_points(), float)) for i, q in enumerate(g["loops"]) if len(q.ents) > 1]))
    for f in feats:
        if f["type"] not in ("fillet", "chamfer") or "variable" in f:
            continue
        for e in f["edges"]:
            p, best = np.asarray(e["p"], float), None
            for h, n, uv, o, z, L in blocks:
                if not z[0] - 0.02 < p @ n < z[1] + 0.02:
                    continue
                for i, K in L:                    # the middle of an edge lies over a corner only if the edge stands upright on it
                    d = np.hypot(*(K - (p - o) @ uv).T)
                    k = int(np.argmin(d))
                    if d[k] < 0.03 and (best is None or d[k] < best[0] - 1e-4):
                        best = d[k], h, i, k
            if best:
                out.append((f, e, *best[1:]))
    return out


def into_sketch(feats, few=8, kinds=2):
    """The same history with the corners of its outlines drawn as they are, or None if nothing changes. A handful of equal
    ones may stay the fillets they probably were."""
    found = corners_of(feats)
    if not found or len(found) <= few and len({id(f) for f, *_ in found}) <= kinds:
        return None
    work, gone = {}, set()
    for f, e, h, i, k in found:
        work.setdefault((h, i), []).append((k, f, e))
    new = [dict(f) for f in feats]
    for (h, i), L in work.items():
        g = new[h]
        E = [dict(x) for x in g["loops"][i].ents]
        for k, f, e in sorted(L, key=lambda x: -x[0]):      # from the back, so that the numbers of the others stay
            if id(e) in gone:
                continue
            F = [dict(x) for x in E]
            F = round_corner(F, k, f["size"]) if f["type"] == "fillet" else bevel_corner(F, k, f["size"], f["size2"]) if abs(f["size"] - f["size2"]) < 1e-6 else None
            if F is None:
                continue
            E = F
            gone.add(id(e))
        q = Loop(E, None)
        q.raw = q.polygon(0.05)
        g["loops"] = g["loops"][:i] + [q] + g["loops"][i + 1:]
    if not gone:
        return None
    index = {id(a): b for a, b in zip(feats, new)}
    for f in new:
        if "of" in f:
            f["of"] = [index.get(id(q), q) for q in f["of"]]
        if f["type"] in ("fillet", "chamfer"):
            f["edges"] = [e for e in f["edges"] if id(e) not in gone]
    return [f for f in new if f["type"] not in ("fillet", "chamfer") or f["edges"]]


def still_there(feats, N):
    """Without the edges that are no edges any more: a copy of a block has its corners drawn as well now"""
    from .verify import closest
    P = [(f, e) for f in feats if f["type"] in ("fillet", "chamfer") for e in f["edges"]]
    if not P:
        return feats
    d = closest(np.array([e["p"] for _, e in P], float), N)[0]
    lost = {id(e) for (f, e), x in zip(P, d) if x > 0.01 + 0.1 * min(f["size"], f["size2"])}
    if not lost:
        return feats
    index, out = {}, []
    for f in feats:
        g = dict(f, edges=[e for e in f["edges"] if id(e) not in lost]) if f["type"] in ("fillet", "chamfer") else f
        index[id(f)] = g
        if "edges" not in g or g["edges"]:
            out.append(g)
    return out
