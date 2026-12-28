"""Make the sketches of one part share their numbers.

Every outline is measured on its own, so a corner that several sketches have in common comes
out as 1.9, 1.90132 and 1.89899. CAD kernels then build slivers a thousandth wide and refuse
fillets there. Positions of flat faces and hole centres are measured best; near-equal values
elsewhere take them over, and what is left is rounded to 0.01 where that changes next to nothing."""
import numpy as np

NEAR = 0.012                                      # weak values this close to a strong one are the same
AX = np.eye(3)


def world_axes(pl):
    """Which world axis (and sign) u and v follow, or None for a tilted sketch."""
    out = []
    for d in (pl["u"], pl["v"]):
        d = np.asarray(d, float)
        k = int(np.argmax(np.abs(d)))
        if abs(abs(d[k]) - 1) > 1e-9:
            return None
        out.append((k, np.sign(d[k])))
    return out


def strong_values(feats):
    """axis -> sorted positions known from flat faces, straight square edges and hole centres."""
    S = {0: [], 1: [], 2: []}
    for f in feats:
        pl = f.get("plane")
        if f["type"] == "hole":
            d = np.abs(np.asarray(f["dir"], float))
            for p in f["points"]:
                for k in range(3):
                    if d[k] < 1e-6:
                        S[k].append((float(p[k]), 3))
            continue
        if not pl or "loops" not in f:
            continue
        n = np.asarray(pl["n"], float)
        k = int(np.argmax(np.abs(n)))
        if abs(abs(n[k]) - 1) < 1e-9:
            S[k].append((pl["offset"] * np.sign(n[k]), 5))
            if "distance" in f:
                S[k].append(((pl["offset"] + f.get("dir", 1) * f["distance"]) * np.sign(n[k]), 5))
        ax = world_axes(pl)
        if not ax:
            continue
        o = np.asarray(pl["o"], float)
        for q in f["loops"]:
            for e in q.ents:
                if e["t"] == "line":
                    d = np.abs(e["b"] - e["a"])
                    for i in (0, 1):
                        if d[i] < 1e-6 and d[1 - i] > 0.5:
                            S[ax[i][0]].append((o[ax[i][0]] + ax[i][1] * e["a"][i], 2 + min(d[1 - i], 50) / 25))
                elif e["t"] in ("circle", "arc"):
                    for i in (0, 1):
                        S[ax[i][0]].append((o[ax[i][0]] + ax[i][1] * e["c"][i], 3 if e["t"] == "circle" else 1))
    out = {}
    for k, L in S.items():
        L = sorted(L)
        groups = []
        for v, w in L:
            if groups and v - groups[-1][-1][0] < 0.004:
                groups[-1].append((v, w))
            else:
                groups.append([(v, w)])
        out[k] = np.array([neat(max(g, key=lambda t: (t[1], -abs(t[0] - round(t[0], 2))))[0]) for g in groups])
    return out


def neat(x):
    return round(x, 2) if abs(x - round(x, 2)) < 0.003 else float(x)


def share(feats):
    """Snap the outlines of all square sketches in place."""
    S = strong_values(feats)

    def fix(x, k):
        if len(S[k]):
            j = int(np.argmin(np.abs(S[k] - x)))
            if abs(S[k][j] - x) < NEAR:
                return float(S[k][j]), True
        return neat(x), False
    work = []
    for f in feats:
        if f["type"] not in ("extrude", "revolve") or "taper" in f or "until" in f or not world_axes(f["plane"]):
            continue
        ax, o = world_axes(f["plane"]), np.asarray(f["plane"]["o"], float)

        def snap(p):
            q, sure = np.array(p, float), [False, False]
            for i in (0, 1):
                k, s = ax[i]
                w, sure[i] = fix(o[k] + s * p[i], k)
                q[i] = (w - o[k]) * s
            return q, sure
        if f["type"] == "revolve":
            continue                              # radii, not positions: already rounded
        work.append((f, f["loops"], snap, ax, o))
    # An arc drawn in several sketches (one wall through several blocks) must stay one circle
    seen = []
    for f, loops, snap, ax, o in work:
        f["loops"] = [settle(q, snap) for q in loops]
        up = int(np.argmax(np.abs(np.asarray(f["plane"]["n"], float))))
        world = lambda c: np.array([o[k] + s * c[i] for i, (k, s) in enumerate(ax)])[np.argsort([k for k, _ in ax])]
        for q, w in zip(loops, f["loops"]):
            if len(q.ents) > 1:
                seen += [(up, world(e["c"]), e["r"], np.hypot(*(e["b"] - e["a"])), id(e), world(g["c"]), g["r"])
                         for e, g in zip(q.ents, w.ents) if e["t"] == "arc"]
    given = {}
    for up, c, r, chord, i, c1, r1 in sorted(seen, key=lambda x: -x[3]):
        if i in given:
            continue
        same = [x for x in seen if x[0] == up and x[4] not in given and abs(x[2] - r) < 0.02 and np.hypot(*(x[1] - c)) < 0.02]
        if any(np.hypot(*(x[5] - c1)) > 1e-7 or abs(x[6] - r1) > 1e-7 for x in same):
            given.update({x[4]: (c1, r1) for x in same})
    for f, loops, snap, ax, o in work if given else ():
        order = np.argsort([k for k, _ in ax])
        local = lambda c: np.array([(c[int(np.nonzero(order == i)[0][0])] - o[k]) * s for i, (k, s) in enumerate(ax)])
        f["loops"] = [settle(q, snap, {i: (local(given[id(e)][0]), given[id(e)][1]) for i, e in enumerate(q.ents) if id(e) in given})
                      if any(id(e) in given for e in q.ents) else w for q, w in zip(loops, f["loops"])]


def meet(e, g, p):
    """Where two circles cross or touch, close to p."""
    d = g["c"] - e["c"]
    L = np.hypot(*d)
    if L < 1e-6:
        return p
    x = (L * L + e["r"] ** 2 - g["r"] ** 2) / (2 * L)
    h = np.sqrt(max(e["r"] ** 2 - x * x, 0))
    n = np.array([-d[1], d[0]]) / L
    return min((e["c"] + d / L * x + s * h * n for s in (1, -1)), key=lambda q: np.hypot(*(q - p)))


def settle(loop, snap, given={}):
    from .loops import Loop
    E = [dict(e) for e in loop.ents]
    if len(E) == 1:
        if E[0]["t"] in ("circle", "ellipse"):
            E[0]["c"] = snap(E[0]["c"])[0]
        return Loop(E, loop.raw)
    if any(e["t"] in ("ellipse", "circle") for e in E):
        return loop
    n = len(E)
    first = lambda e: e["a"] if "a" in e else np.asarray(e["pts"][0])
    V = [snap(first(e)) for e in E]
    P, sure = [v[0] for v in V], [v[1] for v in V]
    square = lambda e, i: e["t"] == "line" and abs(e["b"][i] - e["a"][i]) < 1e-6
    for i, e in enumerate(E):                     # square lines stay square
        j = (i + 1) % n
        for c in (0, 1):
            if square(e, c) and P[i][c] != P[j][c]:
                P[i][c] = P[j][c] = P[i][c] if sure[i][c] or not sure[j][c] else P[j][c]
    from .loops import arc_angles
    for i, e in enumerate(E):
        if i in given:
            e["c"], e["r"], e["hub"] = np.array(given[i][0]), given[i][1], True
        elif e["t"] == "arc":
            c, known = snap(e["c"])
            drawn = np.abs(np.r_[e["c"], e["r"]] - np.round(np.r_[e["c"], e["r"]], 2)).max() < 6e-4     # round numbers all three
            if abs(arc_angles(e)[1]) > 1.0 and all(known) or drawn and np.hypot(*(c - e["c"])) < 2e-3:
                e["c"], e["hub"] = c, True        # a round about a known centre: its ends slide
    for _ in range(3):
        for i, e in enumerate(E):                 # arc ends lie on their circle
            if e["t"] != "arc" or not e.get("hub"):
                continue
            for k, other in ((i, E[i - 1]), ((i + 1) % n, E[(i + 1) % n])):
                w = P[k] - e["c"]
                if abs(np.hypot(*w) - e["r"]) < 1e-7:
                    continue
                held = [c for c in (0, 1) if square(other, c)]
                if held and abs(w[held[0]]) <= e["r"]:
                    c = held[0]                   # slide along the straight edge
                    h = np.sqrt(max(e["r"] ** 2 - w[c] ** 2, 0))
                    P[k][1 - c] = e["c"][1 - c] + (h if w[1 - c] >= 0 else -h)
                elif other.get("hub"):
                    P[k] = meet(e, other, P[k])
                else:
                    P[k] = e["c"] + w / np.hypot(*w) * e["r"]
    for i, e in enumerate(E):
        a, b = P[i], P[(i + 1) % n]
        if e["t"] == "arc" and not (e.pop("hub", False) and max(abs(np.hypot(*(q - e["c"])) - e["r"]) for q in (a, b)) < 1e-6):
            h = (b - a) / 2                       # a shallow arc: the ends count, the centre follows
            L = np.hypot(*h)
            e["r"] = max(neat(e["r"]), L)
            side = np.array([-h[1], h[0]]) / max(L, 1e-12)
            d = np.sqrt(max(e["r"] ** 2 - L ** 2, 0))
            e["c"] = (a + b) / 2 + side * (d if (e["c"] - (a + b) / 2) @ side > 0 else -d)
        if "a" in e:
            e["a"], e["b"] = a.copy(), b.copy()
        else:
            Q = np.array(e["pts"], float)
            Q[0], Q[-1] = a, b
            e["pts"] = Q
    if not all(np.isfinite(np.asarray(v, float)).all() for e in E for k, v in e.items() if k in ("a", "b", "c", "r", "pts")):
        return loop                               # an end that fell onto the centre of its own arc
    out = Loop(E, loop.raw)
    ends = np.array([first(e) for e in loop.ents])
    if np.abs(np.array(P) - ends).max() > 0.03 or any(np.hypot(*(p - q)) < 1e-3 for p, q in zip(P, P[1:] + P[:1])):
        return loop                               # moved too far: better leave it as measured
    if abs(abs(out.area) - abs(loop.area)) > 2e-3 * abs(loop.area) + 0.02 * np.abs(np.diff(ends, axis=0)).sum():
        return loop
    return out
