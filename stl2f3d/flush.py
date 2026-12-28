"""Walls of different features that lie in one plane must lie in it exactly.

Each outline is measured on its own, so a pocket wall ends up two thousandths of a millimetre beside the
edge it belongs to, and the CAD kernel dutifully builds a face two thousandths wide. Here the largest of
several nearly equal planes (or cylinders) is the one that counts; the others are moved onto it."""
import numpy as np
from .loops import Loop, arc_angles
from .mesh import area2

NEAR = 0.012                                      # closer than this is the same wall


def canon(n):
    k = int(np.argmax(np.abs(n)))
    return 1.0 if n[k] > 0 else -1.0


def usable(f):
    return f["type"] == "extrude" and "until" not in f and "plane" in f and f.get("loops")


def lofted(f):
    """A loft from one flat end to another: its ends count, its outlines are left alone"""
    return f["type"] == "loft" and "plane2" in f and "swing" not in f and f.get("loops")


def ends(f):
    a = f["plane"]["offset"]
    return a, a + f["dir"] * f["distance"]


def straighten(feats, near=6e-4):
    """Sketches and holes that face the same way within a hair face exactly the same way."""
    dirs = [(np.eye(3)[k], 9e99, None) for k in range(3)]
    for f in feats:
        if f["type"] == "hole":
            dirs.append((np.asarray(f["dir"], float), 0.0, f))
        elif usable(f):
            pl = f["plane"]
            dirs.append((np.asarray(pl["n"], float), sum(abs(q.area) for q in f["loops"]), f))
            E = np.array([pl["u"], pl["v"]], float)
            for q in f["loops"] if "taper" not in f else ():
                for e in q.ents:
                    if e["t"] == "line":
                        d = (e["b"] - e["a"]) @ E
                        L = np.linalg.norm(d)
                        if L > 0.5:
                            dirs.append((np.cross(d / L, np.asarray(pl["n"], float)), L * f["distance"], None))
    lead = []
    for n, w, f in sorted(dirs, key=lambda x: -x[1]):
        n = n / np.linalg.norm(n)
        N = next((N for N in lead if abs(n @ N) > 1 - near ** 2 / 2), None)
        if N is None:
            lead.append(n)
            continue
        N = N * np.sign(n @ N)
        if f is None or np.abs(n - N).max() < 1e-13:
            continue
        if f["type"] == "hole":
            f["dir"] = N.tolist()
            continue
        pl = f["plane"]
        u = np.asarray(pl["u"], float)
        u = u - N * (u @ N)
        u = u / np.linalg.norm(u)
        v = np.cross(N, u)
        v = v * np.sign(v @ np.asarray(pl["v"], float))
        o = np.asarray(pl["o"], float)
        # turn it about the middle of its outline, so that it moves as little as possible
        c = f["loops"][0].polygon(0.3).mean(0)
        o = o + c @ np.array([pl["u"], pl["v"]], float) - c @ np.array([u, v])
        f["plane"] = dict(pl, n=N.tolist(), u=u.tolist(), v=v.tolist(), o=o.tolist(), offset=float(o @ N))
    return lead


def full_circle(q):
    """An outline of arcs about one centre with only hairs between them is a circle."""
    arcs = [e for e in q.ents if e["t"] == "arc"]
    if len(q.ents) < 2 or not arcs or any(e["t"] not in ("arc", "line") for e in q.ents):
        return None
    big = max(arcs, key=lambda e: abs(arc_angles(e)[1]) * e["r"])
    neat = lambda v: round(v, 2) if abs(v - round(v, 2)) < 2e-3 else float(v)
    c, r = np.array([neat(v) for v in big["c"]]), neat(big["r"])
    P = q.polygon(0.05)
    if np.abs(np.hypot(*(P - c).T) - r).max() > 6e-3 or abs(abs(area2(P)) - np.pi * r * r) > 0.02 * r * r:
        return None
    mids = np.array([(np.asarray(e["a"]) + e["b"]) / 2 for e in q.ents if e["t"] == "line"]).reshape(-1, 2)
    if len(mids) and np.abs(np.hypot(*(mids - c).T) - r).max() > 6e-3:
        return None
    return Loop([dict(t="circle", c=c, r=float(r), ccw=area2(P) > 0)], q.raw)


def flush(feats):
    """Moves planes, outlines and hole starts in place. -> number of walls moved"""
    for f in feats:
        if f["type"] == "extrude" and "until" not in f and f.get("loops"):
            f["loops"] = [full_circle(q) or q for q in f["loops"]]
    facing = straighten(feats)
    planes, rounds = [], []                       # [normal, offset, weight, feature, what]
    for f in feats:
        if f["type"] == "hole":
            d = np.asarray(f["dir"], float)
            s = canon(d)
            planes.append([d * s, float(np.asarray(f["points"][0], float) @ d) * s, 0.0, f, "mouth"])
            continue
        if lofted(f):
            for what, pl, L in (("start", f["plane"], f["loops"]), ("end", f["plane2"], f.get("loops2") or f["loops"])):
                n = np.asarray(pl["n"], float)
                s, z = canon(n), float(pl["offset"])
                w = sum(abs(q.area) for q in L) * (3 if np.abs(n).max() > 1 - 1e-9 and abs(z - round(z, 2)) < 1e-6 else 1)
                planes.append([n * s, z * s, w, f, what])
            continue
        if not usable(f):
            continue
        pl = f["plane"]
        u, v, n, o = (np.asarray(pl[k], float) for k in "uvno")
        area = sum(abs(q.area) for q in f["loops"])
        for what, z in zip(("start", "end"), ends(f)):
            s = canon(n)
            w = area * (3 if np.abs(n).max() > 1 - 1e-9 and abs(z - round(z, 2)) < 1e-6 else 1)
            planes.append([n * s, z * s, w, f, what])
        if "taper" in f:
            continue
        for i, q in enumerate(f["loops"]):
            for j, e in enumerate(q.ents):
                if e["t"] == "line":
                    a, b = o + e["a"] @ np.array([u, v]), o + e["b"] @ np.array([u, v])
                    L = np.linalg.norm(b - a)
                    if L > 0.03:
                        m = np.cross((b - a) / L, n)
                        s = canon(m)
                        square = np.abs(m).max() > 1 - 1e-12
                        planes.append([m * s, float(a @ m) * s, L * f["distance"] * (3 if square else 1), f, (i, j, a, b)])
                elif e["t"] in ("arc", "circle"):
                    c = o + e["c"] @ np.array([u, v])
                    sweep = abs(arc_angles(e)[1]) if e["t"] == "arc" else 2 * np.pi
                    rounds.append([n * canon(n), c, float(e["r"]), sweep * e["r"] * f["distance"] * (2 if e["t"] == "circle" else 1), f, (i, j)])
    lead, move = [], {}
    for n, d, w, f, what in sorted(planes, key=lambda x: -x[2]):
        hit, own = None, False
        if isinstance(what, tuple):               # nearly parallel to other walls: exactly parallel
            a, b = what[2:]
            near = max(facing, key=lambda N: abs(n @ N), default=n)
            near = near * canon(near)
            if 1e-13 < np.abs(n - near).max() < 2e-3 and abs(near @ (b - a)) < 0.01:
                n, own = near, True
                m = near @ (a + b) / 2
                what, d = (*what[:2], a + near * (m - a @ near), b + near * (m - b @ near)), float(m)
        for N, D in lead:
            c = abs(n @ N)
            if c < np.cos(np.radians(1.0)):
                continue
            if isinstance(what, tuple):
                if max(abs(what[2] @ N - D), abs(what[3] @ N - D)) < NEAR and (hit is None or c > hit[2]):
                    hit = (N, D, c)
            elif c > 1 - (1e-9 if lofted(f) else 1e-12) and abs(d * np.sign(n @ N) - D) < NEAR:
                hit = (N, D, c)
                break
        if hit is None:
            if what != "mouth":
                lead.append((n, d))
            if own and abs(n @ np.asarray(f["plane"]["n"], float)) < 1e-7:
                move.setdefault(id(f), (f, {}))[1][what[:2]] = ("line", n, d)
            continue
        if isinstance(what, tuple):
            m = np.asarray(f["plane"]["n"], float)
            off = max(abs(what[2] @ hit[0] - hit[1]), abs(what[3] @ hit[0] - hit[1]))
            if (off > 1e-8 or own) and abs(hit[0] @ m) < 1e-7:
                move.setdefault(id(f), (f, {}))[1][what[:2]] = ("line", hit[0], hit[1])
        elif abs(d * np.sign(n @ hit[0]) - hit[1]) > 1e-9:
            move.setdefault(id(f), (f, {}))[1][what] = hit[1] * np.sign(n @ hit[0])
    lead = []
    for n, c, r, w, f, what in sorted(rounds, key=lambda x: -x[3]):
        e = f["loops"][what[0]].ents[what[1]]
        hit = None
        for N, C, R in lead:
            if abs(n @ N) < 1 - 1e-10 or np.linalg.norm(np.cross(c - C, N)) > 0.4 * R:
                continue
            pl = f["plane"]
            P = Loop([e], None).polygon(0.3) if e["t"] == "circle" else np.array(
                [e["c"] + e["r"] * np.array([np.cos(t), np.sin(t)]) for t in arc_angles(e)[0] + arc_angles(e)[1] * np.linspace(0, 1, 7)])
            X = np.asarray(pl["o"], float) + P @ np.array([pl["u"], pl["v"]], float)
            if np.abs(np.linalg.norm(np.cross(X - C, N), axis=1) - R).max() < NEAR:
                hit = (N, C, R)
                break
        if hit is None:
            lead.append((n, c, r))
        elif np.linalg.norm(np.cross(c - hit[1], n)) > 1e-8 or abs(r - hit[2]) > 1e-8:
            move.setdefault(id(f), (f, {}))[1][what] = ("round", hit[1], hit[2])
    count = 0
    for f, todo in move.values():
        count += shift(f, todo)
    return count


def shift(f, todo):
    done = 0
    if f["type"] == "hole":
        d = np.asarray(f["dir"], float)
        z = todo["mouth"] * canon(d)
        by = z - float(np.asarray(f["points"][0], float) @ d)
        f["points"] = [(np.asarray(p, float) + d * (z - float(np.asarray(p, float) @ d))).tolist() for p in f["points"]]
        if not f.get("through_all") and "depth" in f:
            f["depth"] = float(f["depth"] - by)
        return 1
    if lofted(f):
        for what, key in (("start", "plane"), ("end", "plane2")):
            if what in todo:
                pl, n = f[key], np.asarray(f[key]["n"], float)
                z = float(todo[what] * canon(n))
                other = f["plane2" if key == "plane" else "plane"]
                between = [q["plane"]["offset"] for q in f.get("mids", [])] + [other["offset"] * np.sign(n @ np.asarray(other["n"], float))]
                if min(abs(z - q) for q in between) < 0.02:
                    continue
                f[key] = dict(pl, o=(np.asarray(pl["o"], float) + (z - pl["offset"]) * n).tolist(), offset=z)
                done += 1
        n = np.asarray(f["plane"]["n"], float)
        f["distance"] = float(abs(f["plane2"]["offset"] * np.sign(n @ np.asarray(f["plane2"]["n"], float)) - f["plane"]["offset"]))
        return done
    pl = f["plane"]
    s = canon(np.asarray(pl["n"], float))
    a, b = ends(f)
    a, b = todo.get("start", a * s) * s, todo.get("end", b * s) * s
    if ("start" in todo or "end" in todo) and (b - a) * f["dir"] > 1e-3:
        o = np.asarray(pl["o"], float) + (a - pl["offset"]) * np.asarray(pl["n"], float)
        f["plane"] = pl = dict(pl, o=[float(x) for x in o], offset=float(a))
        f["distance"] = float(abs(b - a))
        done += 1
    E3 = np.array([pl["u"], pl["v"]], float)
    o = np.asarray(pl["o"], float)
    loops = list(f["loops"])
    for i in sorted({k[0] for k in todo if isinstance(k, tuple)}):
        new = redraw(loops[i], {k[1]: ((lambda N, D: (E3 @ N, D - o @ N))(*w[1:]) if w[0] == "line" else (E3 @ (w[1] - o), w[2]))
                                for k, w in todo.items() if isinstance(k, tuple) and k[0] == i})
        if new is not None:
            loops[i] = new
            done += 1
    f["loops"] = loops
    return done


def cross_at(e, g, p):
    """Where two carriers meet close to p. Carriers: ("line", normal, offset) or ("round", centre, radius)."""
    if e[0] == "round" and g[0] == "line":
        e, g = g, e
    if e[0] == "line" and g[0] == "line":
        M = np.array([e[1], g[1]])
        return np.linalg.solve(M, [e[2], g[2]]) if abs(np.linalg.det(M)) > 0.02 else None
    if e[0] == "line":
        c, r = g[1:]
        h = e[2] - c @ e[1]
        if abs(h) > 0.995 * r:                    # touching: no crossing to speak of
            return None
        t = np.array([-e[1][1], e[1][0]])
        k = np.sqrt(r * r - h * h)
        return min((c + h * e[1] + s * k * t for s in (1, -1)), key=lambda q: np.hypot(*(q - p)))
    d = g[1] - e[1]
    L = np.hypot(*d)
    if L < 1e-3 or L > 0.999 * (e[2] + g[2]) or L < 1.001 * abs(e[2] - g[2]):
        return None
    x = (L * L + e[2] ** 2 - g[2] ** 2) / (2 * L)
    h = np.sqrt(max(e[2] ** 2 - x * x, 0))
    n = np.array([-d[1], d[0]]) / L
    if h < 0.1 * min(e[2], g[2]):
        return None
    return min((e[1] + d / L * x + s * h * n for s in (1, -1)), key=lambda q: np.hypot(*(q - p)))


def redraw(loop, todo):
    """The outline with some of its edges on new carriers, the others where they were."""
    E = [{k: v for k, v in e.items() if k not in ("_line", "_next")} for e in loop.ents]
    if len(E) == 1:
        if E[0]["t"] != "circle":
            return None
        E[0]["c"], E[0]["r"] = np.array(todo[0][0]), float(todo[0][1])
        return Loop(E, loop.raw)
    n = len(E)
    first = lambda e: np.asarray(e["a"] if "a" in e else e["pts"][0], float)

    def carrier(i):
        e = E[i]
        if e["t"] == "line":
            if i in todo:
                return ("line", *todo[i])
            d = np.asarray(e["b"], float) - e["a"]
            m = np.array([d[1], -d[0]]) / max(np.hypot(*d), 1e-12)
            return "line", m, float(m @ e["a"])
        if e["t"] == "arc":
            return ("round", *todo[i]) if i in todo else ("round", np.asarray(e["c"], float), float(e["r"]))
        return None
    def drop(c, p):
        """The point of a carrier next to p."""
        if c[0] == "line":
            return p + c[1] * (c[2] - c[1] @ p)
        w = p - c[1]
        return c[1] + w / np.hypot(*w) * c[2]
    C, P = [carrier(i) for i in range(n)], [first(e) for e in E]
    keep = list(P)
    for i in range(n):
        j = i - 1 if i else n - 1
        if i not in todo and j not in todo:
            continue
        a, b = C[j], C[i]
        q = cross_at(a, b, P[i]) if a and b else None
        if q is None:                             # smooth joint: straight walls count more than rounds
            order = sorted((c for c, k in ((a, j), (b, i)) if c and k in todo), key=lambda c: c[0] != "line")
            q = drop(order[0], P[i])
        P[i] = q
    if max(np.hypot(*(p - q)) for p, q in zip(P, keep)) > 0.05 or \
            any(np.hypot(*(p - q)) < 1e-3 for p, q in zip(P, P[1:] + P[:1])):
        return None
    for i, e in enumerate(E):
        a, b = P[i], P[(i + 1) % n]
        if e["t"] == "arc":
            c, r = C[i][1:]
            if max(abs(np.hypot(*(q - c)) - r) for q in (a, b)) > 1e-9:       # the ends count, the centre follows
                h = (b - a) / 2
                L = np.hypot(*h)
                side = np.array([-h[1], h[0]]) / max(L, 1e-12)
                r = max(r, L)
                d = np.sqrt(max(r * r - L * L, 0))
                c = (a + b) / 2 + side * (d if (c - (a + b) / 2) @ side > 0 else -d)
            elif i in todo:
                e["held"] = True
            e["c"], e["r"] = np.array(c), float(r)
        if "a" in e:
            e["a"], e["b"] = a.copy(), b.copy()
        else:
            Q = np.array(e["pts"], float)
            Q[0], Q[-1] = a, b
            e["pts"] = Q
    out = Loop(E, loop.raw)
    if abs(abs(out.area) - abs(loop.area)) > 2e-3 * abs(loop.area) + 0.02 * sum(np.hypot(*(p - q)) for p, q in zip(P, P[1:] + P[:1])):
        return None
    return out
