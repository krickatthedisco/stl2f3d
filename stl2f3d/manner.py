"""How a history is told: the order of the steps, and what is drawn in which sketch.

The order is a person's: the biggest shape first, then what is added to it, large before small, then what is cut out, holes, and the
edges at the end. What is here may not change the shape."""
import numpy as np

from .loops import Loop, rot
from .semantics import CALLED, called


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


def into_sketch(feats, few=8, kinds=1):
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
        done = {}
        for k, f, e in sorted(L, key=lambda x: (-x[0], -x[1]["size"])):      # from the back, so that the numbers of the others stay
            if id(e) in gone:
                continue
            if k in done:                         # another mark on the same corner: of the same rounding, or it stays
                if abs(done[k] - f["size"]) < 0.02 + 0.05 * f["size"]:
                    gone.add(id(e))
                continue
            F = [dict(x) for x in E]
            F = round_corner(F, k, f["size"]) if f["type"] == "fillet" else bevel_corner(F, k, f["size"], f["size2"]) if abs(f["size"] - f["size2"]) < 1e-6 else None
            if F is None:
                continue
            E, done[k] = F, f["size"]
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


# ------------------------------------------------------------------ the order of the steps

def thin(H, most=0.015):
    """Nothing, or no more than films of a hundredth of a millimetre"""
    return all(q.volume() < 1e-4 or min(np.ptp(np.array(q.bounding_box()).reshape(2, 3), axis=0)) < most for q in H.decompose())


def apart(H, A):
    """How much two bodies differ"""
    return (H - A).volume() + (A - H).volume()


def halfway(feats, solid, tol=1e-3):
    """Every outline as the part itself has it halfway up the step. Near the ends of a wall its rim may be rounded, or another wall
    comes in; an outline taken there is frayed into bits of a few hundredths, and Fusion then has no clean edge to round."""
    import manifold3d as md

    from . import curves
    from .mesh import area2
    own = {}
    for f in feats:
        if f["type"] != "extrude" or "until" in f or f.get("taper"):
            continue
        pl, d = f["plane"], float(f.get("dir", 1))
        u, v, n, o = (np.asarray(pl[k], float) for k in "uvno")
        key = tuple(np.round(np.r_[u, v, n], 9))
        if key not in own:
            own[key] = solid.transform(np.c_[np.array([u, v, n]), np.zeros(3)])
        box = own[key].bounding_box()
        z = sorted((o @ n, o @ n + d * f["distance"]))
        z = max(z[0], box[2]), min(z[1], box[5])
        if z[1] - z[0] < 0.3:
            continue
        at = np.array([o @ u, o @ v])             # the sketch counts from its own origin
        cuts = None
        for i, q in enumerate(f["loops"]):
            if len(q.ents) <= 4 and not any(e["t"] == "spline" for e in q.ents) and len({e["t"] for e in q.ents}) < 2:
                continue
            P = q.polygon(0.02)
            A = area2(P)
            if abs(A) < 0.05:
                continue
            if cuts is None:
                cuts = [[np.asarray(p, float) - at for p in own[key].slice(float(z[0] + k * (z[1] - z[0]))).to_polygons()] for k in (0.2, 0.35, 0.5, 0.65, 0.8)]
            R = md.CrossSection([P if A > 0 else P[::-1]])
            found = []
            for rows in cuts:
                for Q in rows:
                    B = area2(Q)
                    if not 0.8 < abs(B / A) < 1.25 or np.linalg.norm(Q.mean(axis=0) - P.mean(axis=0)) > 0.5 * np.sqrt(abs(A)):
                        continue
                    T = md.CrossSection([Q if B > 0 else Q[::-1]])
                    if (R ^ T).area() > 0.88 * (R + T).area():
                        found.append((abs(B), Q))
            if len(found) < 3:
                continue
            found.sort(key=lambda q: q[0])
            size, Q = found[len(found) // 2]
            if sum(abs(a - size) < 0.004 * size for a, _ in found) < 3:          # not the same all along: a slope
                continue
            Q = Q if (area2(Q) > 0) == (A > 0) else Q[::-1]
            new = curves.drawn(Q, tol, 0.045)
            if new is not None and curves.price(new) < curves.price(q) - 0.5:
                f["loops"][i] = new
    return feats


def bare(feats, volume, solid, bodies=1):
    """What a boss adds is drawn, not what the others have already: a side view that takes in half of the plate it stands on leaves
    hairs and small steps where its edges and those of the plate almost meet. If less of it has a plainer outline, that is drawn,
    and the body it stands on comes first."""
    import manifold3d as md

    from . import curves
    from .mesh import area2
    from .verify import simulate
    blends = ("fillet", "chamfer", "thread")
    if bodies != 1 or any(f["type"] in ("shell", "copy") for f in feats) or sum(f.get("op") in ("new", "join") for f in feats) < 2:
        return feats
    used = {id(q) for f in feats for q in f.get("of") or ()}
    drawn = lambda f: f["type"] == "extrude" and f.get("op") in ("new", "join") and not f.get("of") and id(f) not in used and "until" not in f and \
        not f.get("taper") and len(f["loops"]) == 1 and len(f["loops"][0].ents) >= 6
    if not any(map(drawn, feats)):
        return feats
    try:
        body = [f for f in feats if f["type"] not in blends]
        whole = simulate(body, 1, rough=True)[0]
        wrong = apart(whole, solid)
        tool = {id(f): simulate([dict(f, op="new")], 1, rough=True)[0] for f in body if f.get("op") in ("new", "join") and not f.get("of")}
        for i, f in enumerate(feats):
            if not drawn(f):
                continue
            others = [q for q in feats if id(q) in tool and q is not f]
            rest = md.Manifold.batch_boolean([tool[id(q)] for q in others], md.OpType.Add)
            pl, d = f["plane"], float(f.get("dir", 1))
            u, v, n, o = (np.asarray(pl[k], float) for k in "uvno")
            T = np.c_[np.array([u, v, n]), -np.array([u @ o, v @ o, n @ o])]
            shows = ((tool[id(f)] ^ solid) - rest).transform(T).project()             # seen along the way it was drawn
            shows = shows.offset(-0.15, md.JoinType.Miter, 4.0).offset(0.15, md.JoinType.Miter, 4.0)
            old = md.CrossSection([f["loops"][0].polygon(0.02)[::1 if f["loops"][0].area > 0 else -1]])
            if shows.is_empty() or shows.area() > 0.8 * old.area():
                continue
            loops = [curves.drawn(np.asarray(p, float), 1e-3, 0.03) for p in shows.simplify(0.01).to_polygons()]
            if any(q is None or q.area <= 0 for q in loops) or sum(map(curves.price, loops)) > curves.price(f["loops"][0]) - 1.5:
                continue
            g = dict(f, loops=loops, op="join")
            base = max(others, key=lambda q: tool[id(q)].volume())
            order = [base] + [q for q in feats if q is not base and q is not f and q.get("op") in ("new", "join") and id(q) in tool] + [g] + \
                    [q for q in feats if q is not f and q is not base and id(q) not in tool]
            if any(q.get("of") and any(x is f for x in q["of"]) for q in feats):
                continue
            new = [dict(q, op="new") if k == 0 else dict(q, op="join") if q.get("op") == "new" else q for k, q in enumerate(order)]
            for q in new[1:]:
                if q.get("name", "").split(" (")[0] in CALLED:
                    q["name"] = called(q)
            if "name" in new[0]:
                new[0]["name"] = called(new[0])
            swap = {id(a): b for a, b in zip(order, new)}
            for q in new:
                if q.get("of"):
                    q["of"] = [swap.get(id(x), x) for x in q["of"]]
            H = simulate([q for q in new if q["type"] not in blends], 1, rough=True)
            if len(H) == 1 and apart(H[0], solid) <= wrong + 1e-3 * abs(volume) and len(H[0].decompose()) <= len(whole.decompose()):
                return bare(new, volume, solid, bodies)
    except (ValueError, RuntimeError, KeyError, IndexError, AttributeError, TypeError):
        return feats
    return feats


def written(shapes, deep):
    """Are these letters? Several of about one size, far larger than they are deep, and each close to the next. What is scattered
    over a face are scraps of something else that has not been found yet."""
    B = np.array([q.bounds() for q in shapes], float)
    size = (B[:, 2:] - B[:, :2]).max(1)
    usual = float(np.median(size))
    if len(B) < 3 or size.max() > 3.5 * usual or deep > 0.6 * usual:
        return False
    if np.mean([q.area() for q in shapes] / np.maximum((B[:, 2:] - B[:, :2]).prod(1), 1e-9)) < 0.25:
        return False                              # slivers
    gap = np.linalg.norm(np.maximum(0, np.maximum(B[:, None, :2] - B[None, :, 2:], B[None, :, :2] - B[:, None, 2:])), axis=2)
    word = np.arange(len(B))
    for _ in B:                                   # what stands close together is a word
        word = np.where(gap < 1.2 * usual, word[None], len(B)).min(1)
    return float((np.bincount(word)[word] >= 3).mean()) >= 0.8


def marks(feats, m, solid, volume, tol=1e-3):
    """Letters, numbers and logos: small shapes of one depth in one flat face, all of them one sketch and one shallow cut (or boss).
    Each by itself is too little to be missed; without them a part is not finished all the same. They are looked for in slices
    halfway between a large flat face and a small one close by: there every letter stands alone."""
    import manifold3d as md

    from . import curves
    from .mesh import area2, frame
    from .verify import simulate
    blends = ("fillet", "chamfer", "thread")
    if any(f["type"] in ("shell", "copy") for f in feats):
        return feats
    try:
        k = next((i for i, f in enumerate(feats) if f["type"] in blends), len(feats))
        H = simulate([f for f in feats if f["type"] not in blends], 1)[0]
        X = np.asarray(m.V, float)[m.F]
        w = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]) / 2
        a = np.linalg.norm(w, axis=1)
        N = w / (a[:, None] + 1e-15)
        kinds, which = np.unique(np.round(N, 3), axis=0, return_inverse=True)
        share = np.bincount(which.ravel(), a)
        big = float(np.linalg.norm(np.ptp(m.V, axis=0)))
        new = []
        done = apart(H, solid) < 4e-3 * abs(volume)          # nothing else is missing: then it is what it looks like
        for d in np.argsort(-share)[:8]:          # the sides with the largest flat faces; d looks out of the part
            n = kinds[d] / np.linalg.norm(kinds[d])
            on = N @ n > 0.99999
            if share[d] < 0.02 * a.sum():
                break
            h = X[on].mean(axis=1) @ n
            order = np.argsort(h)
            level, size = [], []
            for i in order:                       # heights of the flat faces on this side
                if level and h[i] - level[-1] < 0.02:
                    size[-1] += a[on][i]
                else:
                    level.append(float(h[i]))
                    size.append(float(a[on][i]))
            u, v = frame(n)
            T = np.c_[np.array([u, v, n]), np.zeros(3)]
            A, B = solid.transform(T), H.transform(T)
            for face, area in zip(level, size):
                if area < 0.01 * a.sum():
                    continue
                for other, small in zip(level, size):
                    deep = abs(other - face)
                    if not 0.12 < deep < 3.5 or small > 0.3 * area or small < 0.1:
                        continue
                    op = "cut" if other < face else "join"
                    z = (face + other) / 2
                    P, Q = A.slice(z), B.slice(z)
                    left = [q for q in ((Q - P) if op == "cut" else (P - Q)).decompose()
                            if q.area() > 0.05 and q.offset(-0.05).area() > 0.35 * q.area() and np.linalg.norm(np.ptp(np.array(q.bounds()).reshape(2, 2), axis=0)) < 0.35 * big]
                    if not left or len(left) > 80 or not 0.6 < sum(q.area() for q in left) / small < 1.5:      # their floors are what lies at that height
                        continue
                    text = written(left, deep)
                    if not text and not done:
                        continue
                    loops = []
                    for q in left:
                        for p in q.simplify(0.003).to_polygons():
                            p = np.asarray(p, float)
                            if abs(area2(p)) < 0.03:
                                continue
                            s = 1 if area2(p) > 0 else -1
                            c = curves.drawn(p[::s], tol, 0.03)
                            if c is None:
                                e = np.asarray(max(md.CrossSection([p[::s]]).simplify(0.015).to_polygons(), key=area2), float)
                                c = Loop([dict(t="line", a=e[i], b=e[(i + 1) % len(e)]) for i in range(len(e))], e)
                            loops.append(c if s > 0 else Loop([curves.turned(e) for e in c.ents[::-1]], p))
                    if not loops or sum(len(q.ents) for q in loops) > 500:
                        continue
                    lo = min(face, other)
                    f = dict(type="extrude", op=op, loops=loops, dir=1, distance=deep, on_face=False, body=0, mark=True,
                             name=("Lettering" if op == "cut" else "Raised Lettering") if text else "Extrude Cut" if op == "cut" else "Extrude Join",
                             plane=dict(n=n.tolist(), u=np.asarray(u).tolist(), v=np.asarray(v).tolist(), o=(n * lo).tolist(), offset=lo))
                    G = simulate([f], 1, start=[H])[0]
                    if apart(H, solid) - apart(G, solid) > 0.6 * deep * sum(q.area() for q in left):
                        new.append(f)
                        H, B = G, G.transform(T)
        return feats[:k] + new + feats[k:]
    except (ValueError, RuntimeError, KeyError, IndexError, AttributeError, TypeError):
        return feats


def sooner(feats, source=None):
    """A rim is rounded before something else is put on it: a bar that stands across the edge of a plate leaves no room for the
    fillet to end, and Fusion refuses it. So the roundings of an edge that a later boss touches come right after the step that
    makes the edge. The others stay at the end."""
    from .mesh import Mesh
    from .verify import closest, simulate
    blends = ("fillet", "chamfer")
    k = next((i for i, f in enumerate(feats) if f["type"] in blends), len(feats))
    if any(f["type"] not in blends for f in feats[k:]) or k < 2 or any(f["type"] in ("shell", "copy", "mirror") for f in feats[:k]):
        return feats
    try:
        tools = {}
        for j, f in enumerate(feats[:k]):
            if j and f.get("op") == "join" and not f.get("of"):
                g = simulate([dict(f, op="new", body=0)], 1)[0].to_mesh64()
                tools[j] = Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))
        early, late = {}, []

        def rim(h, p):
            """All of the outline this edge belongs to: a fillet runs on round it, whatever part of it was pointed at"""
            f = feats[h]
            ends = [(f["plane"], f["loops"], 0.0)]
            if f["type"] == "loft":
                ends.append((f["plane2"], f["loops2"], 0.0))
            elif f["type"] == "extrude":
                ends.append((f["plane"], f["loops"], float(f.get("dir", 1)) * f["distance"]))
            for pl, loops, up in ends:
                u, v, n, o = (np.asarray(pl[x], float) for x in "uvno")
                if abs((p - o) @ n - up) > 0.03:
                    continue
                for q in loops:
                    R = q.polygon(0.05)
                    A = np.vstack([a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 0.5) + 1))[:, None] for a, b in zip(R, np.roll(R, -1, axis=0))])
                    W = o + A[:, :1] * u + A[:, 1:] * v + up * n
                    if np.linalg.norm(W - p, axis=1).min() < 0.35:
                        return W
            return np.array([p])
        for f in feats[k:]:
            hosts = {}
            for e in f["edges"]:
                hosts.setdefault(e.get("host"), []).append(e)
            for h, es in hosts.items():
                P = np.array([p for e in es for p in [e["p"], *(e.get("along") or [])]], float)
                if h is not None and feats[h]["type"] in ("extrude", "loft"):
                    P = np.vstack([P] + [rim(h, np.asarray(e["p"], float)) for e in es])
                first = h is not None and not f.get("vertical") and "variable" not in f and feats[h].get("op") in ("new", "join") and \
                    any(j > h and closest(P, T)[0].min() < 1.1 * max(f["size"], f["size2"]) + 0.05 for j, T in tools.items())
                if first and source is not None and feats[h]["type"] == "extrude":
                    # A later pad may continue a wall straight through this rim.
                    # Rounding the entire rim early would leave a groove at the join.
                    axis = np.asarray(feats[h]["plane"]["n"])
                    offset = axis * min(.3, .4*f["size"])
                    for j, tool in tools.items():
                        if j <= h:
                            continue
                        near = P[closest(P, tool)[0] < .03]
                        if len(near) < 2:
                            continue
                        a, b = (closest(near + sign*offset, source)[0] for sign in (-1,1))
                        if np.count_nonzero((a < .025) & (b < .025)) >= 2:
                            first = False
                            break
                (early.setdefault(h, []) if first else late).append((f, es))
        if not early:
            return feats
        out, place = [], {}
        for i, f in enumerate(feats[:k]):
            place[i] = len(out)
            out.append(f)
            out += [dict(q, edges=es) for q, es in early.get(i, [])]
        rest = {}
        for f, es in late:
            rest.setdefault(id(f), (f, []))[1].extend(es)
        out += [dict(f, edges=es) for f, es in rest.values()]
        n = {}
        for f in out:                             # one feature may have become two
            if f["type"] in blends:
                f["edges"] = [dict(e, host=place[e["host"]]) if e.get("host") is not None else e for e in f["edges"]]
                base = f.get("name", f["type"].capitalize()).split(" (")[0]
                n[base] = n.get(base, 0) + 1
                f["name"] = base if n[base] == 1 else "%s (%d)" % (base, n[base])
        return out
    except (ValueError, RuntimeError, KeyError, IndexError, AttributeError, TypeError):
        return feats


def as_holes(feats, bodies=1, most=30.0):
    """A round cut that goes in from an open side, with material all around, is a Hole: with a flat bottom, or right through"""
    from .verify import simulate
    if bodies != 1 or not feats or any(f["type"] in ("shell", "copy") for f in feats):
        return feats
    used = {id(q) for f in feats for q in f.get("of") or ()}
    round_ = lambda f: f["type"] == "extrude" and f.get("op") == "cut" and id(f) not in used and not f.get("of") and "until" not in f and \
        not f.get("taper") and all(len(q.ents) == 1 and q.ents[0]["t"] == "circle" for q in f["loops"])
    last = max((i for i, f in enumerate(feats) if round_(f)), default=-1)
    out, H = [], None
    try:
        whole = None
        for i, f in enumerate(feats):
            if i > last or f["type"] in ("fillet", "chamfer", "thread"):
                out.append(f)
                continue
            g = None
            if H is not None and round_(f):
                r = [float(q.ents[0]["r"]) for q in f["loops"]]
                u, v, n, o = (np.asarray(f["plane"][k], float) for k in "uvno")
                n, deep = n * float(f.get("dir", 1)), float(f["distance"])
                if max(r) - min(r) < 1e-3 and 2 * r[0] <= most:
                    w = np.linspace(0, 2 * np.pi, 16, endpoint=False)
                    rim = np.outer(np.cos(w), u) + np.outer(np.sin(w), v)
                    C = [o + q.ents[0]["c"][0] * u + q.ents[0]["c"][1] * v for q in f["loops"]]
                    inside = lambda P: float((np.abs(H.winding_number(P)) > 0.5).mean())
                    ends = [np.mean([inside(c + 0.6 * r[0] * rim + n * h) for c in C]) for h in (-0.05, deep + 0.05)]
                    wall = min(inside(c + (r[0] + 0.05) * rim + n * k * deep) for c in C for k in (0.1, 0.5, 0.9))
                    if wall <= 0.9 and max(ends) < 0.05:        # drilled through the two walls of a pipe or a box, with nothing between them
                        full = [[inside(c + (r[0] + 0.05) * rim + n * k * deep) for k in np.linspace(0.03, 0.97, 33)] for c in C]
                        wall = min(min(max(q[:12]), max(q[-12:])) for q in full)
                    if wall > 0.9 and min(ends) < 0.05 and (max(ends) < 0.05 or max(ends) > 0.95):
                        down = ends[0] < 0.05     # from here into the material, or the other way about
                        through = bool(max(ends) < 0.05)
                        a = n if down else -n
                        P = [c if down else c + n * deep for c in C]
                        g = dict(kind="simple", through=through, tip_angle=180.0, diameter=2 * r[0], depth=deep, type="hole", op="cut",
                                 points=[[float(x) for x in p] for p in P], dir=[float(x) for x in a], through_all=False, body=f.get("body", 0))
                        if "name" in f:
                            g["name"] = "Hole D%g" % round(2 * r[0], 2)
                        for k in ("piece", "residual", "id"):
                            if k in f:
                                g[k] = f[k]
            # (lofts only roughly: it is the same body on both sides of every comparison)
            G = simulate([g or f], 1, start=[H] if H is not None else None, rough=True)[0] if not (f.get("of")) else \
                simulate([q for q in out if q["type"] not in ("fillet", "chamfer", "thread")] + [f], 1, rough=True)[0]
            if g is not None:
                whole = simulate([f], 1, start=[H], rough=True)[0]
                # a film of two hundredths over its wall and bottom: circles are drawn with more or fewer facets here and there
                film = 0.02 * len(g["points"]) * np.pi * g["diameter"] * (g["depth"] + g["diameter"] / 4)
                if (G - whole).volume() + (whole - G).volume() > film:
                    g, G = None, whole
            out.append(g or f)
            H = G
    except (ValueError, RuntimeError, KeyError, IndexError, AttributeError, TypeError, StopIteration):
        return feats
    return out


def in_order(feats, bodies=1):
    """The same history the way a person models: the biggest shape first, then what is added to it, large before small, then
    what is cut out, holes last. A step may only go ahead of another if neither touches what the other does, or if both add
    or both cut. Roundings come after all of it anyway."""
    import manifold3d as md
    from .verify import simulate
    blends = ("fillet", "chamfer", "thread")
    if bodies != 1 or any(f["type"] in ("shell", "copy") for f in feats):
        return feats
    body, tail = [f for f in feats if f["type"] not in blends], [f for f in feats if f["type"] in blends]
    if tail and any(a["type"] in blends and b["type"] not in blends for a, b in zip(feats, feats[1:])):
        return feats
    groups, own = [], {}                          # what repeats a step goes with it
    for f in body:
        of = {own[id(q)] for q in f.get("of") or () if id(q) in own}
        if f.get("of"):
            if len(of) != 1 or groups[next(iter(of))][-1].get("late"):
                return feats
            k = next(iter(of))
            if k != len(groups) - 1:              # something was done in between
                return feats
            groups[k].append(f)
        else:
            k = len(groups)
            groups.append([f])
        own[id(f)] = k
    is_cut = [g[0]["type"] == "hole" or g[0].get("op") == "cut" for g in groups]
    if len(groups) < 2 or is_cut[0]:
        return feats
    make = lambda fs, start=None: simulate(fs, 1, start=start, rough=True)[0]       # lofts only roughly: it is them before and after
    try:
        whole = make(body)
        if whole.is_empty():
            return feats
        lo, hi = np.array(whole.bounding_box()).reshape(2, 3) - [[50.0], [-50.0]]
        block = md.Manifold.cube(tuple(hi - lo)).translate(tuple(lo))

        def tool(g, cut):
            if cut:
                return block - make(g, [block])
            new = {id(q): dict(q, op="new" if q is g[0] else q.get("op")) for q in g}
            for q in new.values():
                if q.get("of"):
                    q["of"] = [new[id(x)] for x in q["of"]]
            return make(list(new.values()))
        tools = [tool(g, c) for g, c in zip(groups, is_cut)]
        order, skins = biggest_first(tools, is_cut, [drilled(g[0]) for g in groups], [bool(g[0].get("late")) for g in groups], whole)
        if order == list(range(len(groups))):
            return feats
        out, hair = [f for k in order for f in groups[k]], 0.0
        if order[0]:                              # another step is the first body now
            a, b = groups[order[0]][0], groups[0][0]
            far = md.Manifold.cube((1, 1, 1)).translate(tuple(hi + 50))
            for f in (a, b):                      # what is joined is drawn a hair larger than a first body, see verify.simulate
                hair += abs(make([dict(f, op="join")], [far]).volume() - 1 - make([dict(f, op="new")]).volume())
            swap = {id(a): dict(a, op="new"), id(b): dict(b, op="join")}
            out = [swap.get(id(f), f) for f in out]
            out = [dict(f, of=[swap.get(id(q), q) for q in f["of"]]) if any(id(q) in swap for q in f.get("of") or ()) else f for f in out]
        now = make(out)
        if (now - whole).volume() + (whole - now).volume() > 1e-5 * abs(whole.volume()) + 1e-3 + min(1.05 * skins, 3e-4 * abs(whole.volume())) + 1.05 * hair:
            return feats
    except (ValueError, RuntimeError, KeyError, IndexError, AttributeError, TypeError):
        return feats
    return numbered(out) + tail


def numbered(feats):
    """The plain names again, counted in the new order"""
    n, out = {}, []
    for f in feats:
        base = f.get("name", "").split(" (")[0]
        if base in CALLED:
            base = called(f)
            n[base] = n.get(base, 0) + 1
            f["name"] = base if n[base] == 1 else "%s (%d)" % (base, n[base])
        out.append(f)
    return out


def md_sum(solids):
    out = solids[0]                               # never start a sum from an empty solid: see verify.simulate
    for q in solids[1:]:
        out = out + q
    return out


def drilled(f):
    """A hole, or a cut that will become one: these come last, as in the books"""
    return f["type"] == "hole" or f.get("op") == "cut" and f["type"] == "extrude" and all(len(q.ents) == 1 and q.ents[0]["t"] == "circle" for q in f["loops"])


def biggest_first(tools, is_cut, is_hole, late, whole, patience=4.0):
    """(order of the steps, volume of the films that are neglected). What adds and what cuts keep their order where they meet;
    what could not be looked at in time is taken to meet."""
    import time
    until = time.time() + patience
    n, skins = len(tools), 0.0
    tools = [t.simplify(0.004) if t.num_tri() > 3000 else t for t in tools]
    box = np.array([t.bounding_box() for t in tools]).reshape(n, 2, 3)
    far = lambda i, j: (box[i, 0] > box[j, 1] + 0.02).any() or (box[j, 0] > box[i, 1] + 0.02).any()
    known = {}

    def touch(i, j):
        key = min(i, j), max(i, j)
        if key not in known:
            known[key] = not far(i, j) and (time.time() > until or tools[i].min_gap(tools[j], 0.05) < 0.02)
        return known[key]
    before = [set() for _ in range(n)]
    for j in range(n):
        for i in range(j):
            if late[j] and not late[i]:
                before[j].add(i)
            elif is_cut[i] != is_cut[j] and not far(i, j):
                if time.time() > until:
                    before[j].add(i)
                    continue
                both = tools[i] ^ tools[j]
                if thin(both):                    # a film, where one was drawn a little into the other, does not count
                    skins += both.volume()
                else:
                    before[j].add(i)
    solid = md_sum([t for t, c in zip(tools, is_cut) if not c])
    size = [(t ^ (solid if c else whole)).volume() for t, c in zip(tools, is_cut)]      # what a cut really takes away
    left = set(range(n))
    start = max((k for k in left if not is_cut[k] and not before[k]), key=lambda k: (round(size[k], 6), -k))
    order = [start]
    left.discard(start)
    while left:
        free = [k for k in left if not before[k] & left]
        add = [k for k in free if not is_cut[k]]
        near = [k for k in add if any(touch(k, i) for i in order if not is_cut[i])]
        if near:
            k = max(near, key=lambda k: (round(size[k], 6), -k))
        else:
            cuts = [k for k in free if is_cut[k]]
            later = [k for k in left if not is_cut[k]]
            if later and cuts:                    # something can only be added once these are cut: as few as possible
                want = max(later, key=lambda k: size[k])
                need, more = set(), [want]
                while more:
                    for i in before[more.pop()] & left - need:
                        need.add(i)
                        more.append(i)
                cuts = [k for k in cuts if k in need] or cuts
            k = max(cuts, key=lambda k: (not late[k], not is_hole[k], round(size[k], 6), -k)) if cuts else min(add)
        order.append(k)
        left.discard(k)
    return order, skins


def limit_chains(features):
    """Keep late rim fillets on the measured edges when several pads meet."""
    rims = []
    for f in reversed(features):
        if f["type"] not in ("chamfer", "fillet"):
            break
        if f["type"] == "fillet" and not f.get("vertical") and "variable" not in f:
            rims.append(f)
    for f in rims:
        hosts = {e["host"] for e in f["edges"] if e.get("host") is not None}
        if len(hosts) > 1:
            for g in rims:
                if g["size"] == f["size"] and any(e.get("host") in hosts for e in g["edges"]):
                    g["solo"] = True
