"""Rewrite plain extrudes and cuts as the feature a designer would have used."""
import numpy as np
from .loops import strip_corners
from .mesh import area2
from .segment import nice


def called(f):
    """A step's name in Fusion's own words: the command, and its operation"""
    kind = dict(extrude="Extrude", loft="Loft", revolve="Revolve", sweep="Sweep", coil="Coil", twist="Twisted Extrude").get(f["type"], "Extrude")
    return kind + " " + dict(new="New Body", join="Join").get(f.get("op"), "Cut")


CALLED = {called(dict(type=t, op=o)) for t in ("extrude", "loft", "revolve", "sweep", "coil", "twist") for o in ("new", "join", "cut")}


def _to3(pl, q):
    return np.array(pl["o"]) + q[0] * np.array(pl["u"]) + q[1] * np.array(pl["v"])


def _in_plane(loop, src, dst):
    """Loop re-expressed in another plane's 2D frame."""
    from .loops import Loop
    A = np.array([dst["u"], dst["v"]]) @ np.array([src["u"], src["v"]]).T
    f = lambda q: A @ q
    flip = np.linalg.det(A) < 0
    E = []
    for e in loop.ents:
        g = dict(e)
        for k in ("a", "b", "c", "d"):
            if k in g:
                g[k] = f(g[k])
        if "pts" in g:
            g["pts"] = np.array([f(q) for q in g["pts"]])
        if flip:
            if "a" in g:
                g["a"], g["b"] = g["b"], g["a"]
            if "pts" in g:
                g["pts"] = g["pts"][::-1]
        E.append(g)
    return Loop(E[::-1] if flip else E, np.array([f(q) for q in loop.raw]))


def wall_thickness(outer, inner, tol=0.01):
    """t if `inner` is `outer` moved inwards by t everywhere, else None. Lines, arcs or free curves, it is all the same."""
    import manifold3d as md
    from .skins import gap
    P, Q = outer.polygon(0.05), inner.polygon(0.05)
    P, Q = P if area2(P) > 0 else P[::-1], Q if area2(Q) > 0 else Q[::-1]
    d = gap(Q, P)
    t = float(np.median(d))
    if t < 2 * tol or np.abs(d - t).max() > tol + 2e-3 * t:
        return None
    want = md.CrossSection([P]).offset(-t, md.JoinType.Miter, 4.0)
    if want.is_empty() or want.num_contour() != 1 or md.CrossSection([Q]).area() < want.area() - 2 * tol * np.hypot(*(np.roll(Q, -1, 0) - Q).T).sum():
        return None
    return round(t, 2) if abs(t - round(t, 2)) < tol / 2 else t


def shells(feats):
    base = next((f for f in feats if f["type"] == "extrude" and f["op"] == "join"), None)
    if base is None or "taper" in base or "until" in base or len(base["loops"]) != 1:
        return feats
    n = np.array(base["plane"]["n"])
    lo = base["plane"]["offset"]
    hi = lo + base["dir"] * base["distance"]
    lo, hi = min(lo, hi), max(lo, hi)
    for f in feats:
        if f["type"] != "extrude" or f["op"] != "cut" or "taper" in f or "until" in f or abs(n @ np.array(f["plane"]["n"])) < 1 - 1e-9:
            continue
        s = np.sign(n @ np.array(f["plane"]["n"]))
        z = f["plane"]["offset"] * s
        e = z + f["dir"] * s * f["distance"]
        a, b = min(z, e), max(z, e)
        if len(f["loops"]) != 1:
            continue
        hollow, corners = _in_plane(f["loops"][0], f["plane"], base["plane"]), []
        t = wall_thickness(base["loops"][0], hollow)
        if t is None:                             # its rounded corners are drawn, while those outside are fillets
            hollow, corners = strip_corners(hollow, 1e-3)
            t = wall_thickness(base["loops"][0], hollow) if corners and all(c[0] == "fillet" for c in corners) else None
        if t is None:
            continue
        opens = [q for q, w in ((lo, a), (hi, b)) if abs(q - w) < 0.01]
        floor = [abs(w - q) for q, w in ((lo, a), (hi, b)) if abs(q - w) >= 0.01]
        if not opens or any(abs(x - t) > 0.02 for x in floor):
            continue
        # inner corner radii must follow from the outer ones
        mine = [g for g in feats if g.get("piece") == f["piece"] and g is not f]
        outer = {round(g["size"] - t, 2) for g in feats if g["type"] == "fillet" and g.get("piece") == base["piece"]}
        if any(g["type"] != "fillet" or round(g["size"], 2) not in outer for g in mine) or any(all(abs(c[1] - q) > 0.02 for q in outer) for c in corners) or \
                corners and np.ptp([c[1] for c in corners]) > 0.02:
            continue
        if not mine and not corners and any(q > 0.02 for q in outer):
            continue
        c = base["loops"][0].polygon().mean(0)
        faces = [(_to3(base["plane"], c) + n * (q - base["plane"]["offset"])).tolist() for q in opens]
        sh = dict(type="shell", op="shell", thickness=round(t, 4), open_faces=faces, normal=n.tolist(), piece=f["piece"])
        if corners:
            sh["corner"] = round(float(corners[0][1]), 4)
        keep = [g for g in feats if g is not f and not any(g is x for x in mine)]
        k = max(i for i, g in enumerate(keep) if g.get("piece") == base["piece"]) + 1
        return keep[:k] + [sh] + keep[k:]
    return feats


def corner_rounds(feats):
    """A small cut shaped like the waste of a rounded corner is a fillet."""
    from .segment import nice
    out, rounds = [], []
    for f in feats:
        E = f["loops"][0].ents if f["type"] == "extrude" and f["op"] == "cut" and "taper" not in f and "until" not in f else []
        arc = [e for e in E if e["t"] == "arc"]
        line = [e for e in E if e["t"] == "line"]
        hit = None
        if len(E) == 3 and len(arc) == 1 and len(line) == 2:
            a = arc[0]
            i = E.index(a)
            q = E[(i + 1) % 3]["b"]                  # the corner opposite the arc
            u, v, r = a["a"] - q, a["b"] - q, a["r"]
            L = (np.hypot(*u), np.hypot(*v))
            if abs(u @ v) < 0.02 * r * r and max(abs(L[0] - r), abs(L[1] - r)) < 0.03 * r + 0.01 and \
                    np.hypot(*(a["c"] - (q + u + v))) < 0.04 * r + 0.01:
                ax = np.array(f["plane"]["n"])
                mid = _to3(f["plane"], q) + np.array(f["plane"]["n"]) * f["dir"] * f["distance"] / 2
                hit = dict(type="fillet", size=round(nice(float(r), 0.02), 3), size2=round(nice(float(r), 0.02), 3), vertical=True,
                           edges=[dict(p=[round(float(x), 7) for x in mid], check=None)], piece=f.get("piece"))
                for g in feats:                      # already listed as a fillet on the same edge
                    if g["type"] == "fillet" and abs(g["size"] - hit["size"]) < 0.03 * r + 0.01:
                        for e in g["edges"]:
                            w = np.array(e["p"]) - mid
                            if np.linalg.norm(w - ax * (w @ ax)) < 0.03 and abs(w @ ax) < f["distance"] / 2 + 0.01:
                                hit["edges"] = []
        (rounds if hit else out).append(hit or f)
    return out + [f for f in rounds if f["edges"]]


def ribs(feats):
    """Thin joined webs. Only a label: it stays an extrude, which Fusion edits the same way."""
    for f in feats:
        if f["type"] == "extrude" and f["op"] == "join" and f is not feats[0] and "taper" not in f and "until" not in f:
            P = f["loops"][0].polygon()
            if f["loops"][0].ents[0]["t"] == "circle":
                continue
            if f.get("residual") and f["distance"] < 0.35 * min(np.ptp(P, 0)):
                f["role"] = "rib"
    return feats


def _alike(f, g):
    """Same kind of feature with the same size (within measuring error)."""
    a, b = abs(f["loops"][0].area), abs(g["loops"][0].area)
    return "until" not in f and "until" not in g and \
        (f["type"], f["op"], len(f["loops"]), [len(q.ents) for q in f["loops"]]) == \
        (g["type"], g["op"], len(g["loops"]), [len(q.ents) for q in g["loops"]]) and \
        abs(f.get("distance", 0) - g.get("distance", 0)) < 0.02 and abs(f.get("taper", 0) - g.get("taper", 0)) < 0.05 and \
        abs(a - b) < 0.05 + 2e-3 * a and abs(np.dot(f["plane"]["n"], g["plane"]["n"])) > 1 - 1e-6 and \
        abs(np.dot(np.array(f["plane"]["o"]) - g["plane"]["o"], f["plane"]["n"])) < 0.02


def _key3(f):
    pl = f["plane"]
    P = np.array([_to3(pl, q) for q in f["loops"][0].key_points()]) if f["loops"][0].ents[0]["t"] != "circle" else \
        np.array([_to3(pl, f["loops"][0].ents[0]["c"])])
    return P


def _same_set(A, B, tol=0.02):
    d = np.linalg.norm(A[:, None] - B[None], axis=2)
    return len(A) == len(B) and d.min(1).max() < tol and d.min(0).max() < tol


def _rot(P, c, n, ang):
    d = P - c
    return c + d * np.cos(ang) + np.cross(n, d) * np.sin(ang) + np.outer(d @ n, n) * (1 - np.cos(ang))


def grid(C, tol=0.02):
    """Centres on a line or rectangular grid -> [(direction, spacing, count)], start index."""
    o = min(range(len(C)), key=lambda i: tuple(np.round(C[i], 3)))
    D = C - C[o]
    L = np.linalg.norm(D, axis=1)
    order = np.argsort(L)
    dirs = []
    for i in order[1:]:
        d = D[i] / L[i]
        if all(abs(d @ e) < 1e-3 for e, _, _ in dirs):
            on = [j for j in range(len(C)) if np.linalg.norm(np.cross(D[j], d)) < tol and D[j] @ d > -tol]
            n = len(on)
            if n < 2:
                return None
            t = np.sort([D[j] @ d for j in on])
            if np.abs(t - L[i] * np.arange(n)).max() > tol:
                return None
            dirs.append((d, float(L[i]), n))
        if len(dirs) == 2:
            break
    total = int(np.prod([n for _, _, n in dirs]))
    if total != len(C):
        return None
    for i in range(dirs[0][2]):
        for j in range(dirs[1][2] if len(dirs) > 1 else 1):
            q = i * dirs[0][1] * dirs[0][0] + (j * dirs[1][1] * dirs[1][0] if len(dirs) > 1 else 0)
            if np.linalg.norm(D - q, axis=1).min() > tol:
                return None
    return [dict(dir=np.round(d, 7).tolist(), spacing=round(s, 4), count=n) for d, s, n in dirs], o


def ring(C, n, tol=0.02):
    """Centres equally spaced on a full circle about direction n -> centre."""
    c = C.mean(0)
    r = np.linalg.norm(C - c, axis=1)
    if len(C) < 3 or r.min() < tol or np.ptp(r) > tol or np.ptp(C @ n) > tol:
        return None
    u = (C[0] - c) / r[0]
    v = np.cross(n, u)
    t = np.sort(np.arctan2((C - c) @ v, (C - c) @ u) % (2 * np.pi))
    t[t > 2 * np.pi - 1e-3] = 0
    t.sort()
    return c if np.abs(t - 2 * np.pi * np.arange(len(C)) / len(C)).max() < tol / r[0] + 1e-3 else None


def arc(C, n, tol=0.02):
    """Centres evenly spaced on part of a circle about n -> (centre, start index, step)."""
    from .segment import basis, fit_circle, nice
    if len(C) < 3 or not np.isfinite(C).all() or np.ptp(C @ n) > tol:
        return None
    u, v = basis(np.asarray(n, float))
    f = fit_circle(np.c_[C @ u, C @ v])
    if f is None or f[2] > tol or f[1] > 40 * np.ptp(C, 0).max():
        return None
    c = f[0][0] * u + f[0][1] * v + (C[0] @ n) * n
    t = np.arctan2((C - c) @ v, (C - c) @ u) % (2 * np.pi)
    o = np.argsort(t)
    gaps = np.diff(np.r_[t[o], t[o[0]] + 2 * np.pi])
    k = int(np.argmax(gaps))                     # the opening
    o = np.roll(o, -(k + 1))
    step = np.diff(np.unwrap(t[o]))
    if np.ptp(step) > tol / f[1] + 1e-3:
        return None
    return c, o, float(step.mean())


def find_pattern(g):
    """Layout of congruent features g -> (pattern dict, index of the seed) or None."""
    n = np.array(g[0]["plane"]["n"])
    K = [_key3(f) for f in g]
    circles = len(K[0]) == 1
    C = np.array([k[0] for k in K]) if circles else np.array(
        [_to3(f["plane"], _centroid(f["loops"][0].polygon())) for f in g])
    r = grid(C)
    if r and all(_same_set(K[i], K[r[1]] + C[i] - C[r[1]]) for i in range(len(g))):
        return dict(type="pattern_rect", directions=r[0]), r[1]
    c = ring(C, n)
    if c is not None and all(any(_same_set(K[i], _rot(K[0], c, n, 2 * np.pi * j / len(g))) for j in range(len(g)))
                             for i in range(len(g))):
        return dict(type="pattern_circ", axis=np.round(n, 7).tolist(), point=np.round(c, 6).tolist(), count=len(g)), 0
    a = arc(C, n)
    if a:
        c, o, step = a
        if all(_same_set(K[o[i]], _rot(K[o[0]], c, n, step * i)) for i in range(len(g))):
            return dict(type="pattern_circ", axis=np.round(n, 7).tolist(), point=np.round(c, 6).tolist(), count=len(g),
                        angle=nice(float(np.degrees(step * (len(g) - 1))), 0.03)), int(o[0])
    return None


def families(g):
    """Congruent features that form no single pattern may still form several: pairs round a circle,
    or rows of different length -> [(pattern, [features], index of the seed)]"""
    hit = find_pattern(g)
    if hit:
        return [(hit[0], g, hit[1])]
    n = np.array(g[0]["plane"]["n"], float)
    circles = g[0]["loops"][0].ents[0]["t"] == "circle"
    K = [_key3(f) for f in g]
    C = np.array([k[0] for k in K]) if circles else np.array([_to3(f["plane"], _centroid(f["loops"][0].polygon())) for f in g])
    out, left = [], list(range(len(g)))
    # round a common centre
    c = C.mean(0)
    r = np.linalg.norm(np.cross(C - c, n), axis=1)
    for q in sorted({round(float(x), 1) for x in r}):
        on = [i for i in left if abs(r[i] - q) < 0.08]
        if len(on) < 6 or q < 0.5:
            continue
        u = (C[on[0]] - c) - n * ((C[on[0]] - c) @ n)
        u = u / np.linalg.norm(u)
        t = np.arctan2((C[on] - c) @ np.cross(n, u), (C[on] - c) @ u) % (2 * np.pi)
        on = [on[i] for i in np.argsort(t)]
        for d in (1, 2, 3, 4, 5, 6):
            if len(on) % d or len(on) // d < 3:
                continue
            got = [find_pattern([g[i] for i in on[k::d]]) for k in range(d)]
            if all(h and h[0]["type"] == "pattern_circ" for h in got):
                out += [(h[0], [g[i] for i in on[k::d]], h[1]) for k, h in enumerate(got)]
                left = [i for i in left if i not in on]
                break
    # rows: the longest first
    while len(left) >= 3 and len(g) <= 80:
        best = []
        for i in left:
            for j in left:
                step = C[j] - C[i]
                if i == j or np.linalg.norm(step) < 1e-3:
                    continue
                run, k = [i], 1
                while True:
                    q = next((m for m in left if np.abs(C[m] - C[i] - k * step).max() < 0.02), None)
                    if q is None or not _same_set(K[q], K[i] + k * step):
                        break
                    run.append(q)
                    k += 1
                if len(run) > len(best):
                    best = run
        if len(best) < 3:
            break
        h = find_pattern([g[i] for i in best])
        if h:
            out.append((h[0], [g[i] for i in best], h[1]))
        left = [i for i in left if i not in best]
    return out


def patterns(feats):
    """Repeated shapes -> one seed plus a pattern. Repeats may carry fillets (those are
    applied to all copies later) and may be groups, such as a boss with a pocket in it."""
    body = {}
    for f in feats:
        if f["type"] not in ("fillet", "chamfer"):
            body.setdefault(f.get("piece"), []).append(f)
    groups, taken = [], {id(q) for f in feats for q in f.get("of", ())}
    for i, f in enumerate(feats):
        if f["type"] == "extrude" and i and id(f) not in taken and f.get("piece") is not None and \
                len([q for q in body[f["piece"]] if q["type"] != "sweep"]) <= 3:
            g = next((g for g in groups if _alike(g[0], f)), None)
            groups.append([f]) if g is None else g.append(f)
    rim = {id(a): b for a, b in zip(feats, feats[1:]) if a["type"] == "extrude" and b["type"] == "sweep" and
           "path_loops" in b and a.get("piece") == b.get("piece")}
    drop, last = set(), {}
    pats = []
    for pat, g, first in [x for g in groups if len(g) >= 3 for x in families(g)]:
        seed = g[first]
        same = next((p for p in pats if _same_layout(p, pat, seed)), None)
        drop |= {id(f) for f in g if f is not seed}
        if same:                                 # part of the same repeated group
            same["of"].append(seed)
            pat = same
        else:
            pat.update(op="pattern", of=[seed], piece=None)
            pats.append(pat)
        last[id(pat)] = id(seed)
        rims = [rim.get(id(f)) for f in g]       # an edge profile led round every copy goes along
        if all(r is not None for r in rims) and _same_profile(rims):
            drop |= {id(r) for r in rims if r is not rims[first]}
            pat["of"].append(rims[first])
    # a pattern goes after its last seed, seeds in their original order
    pos = {id(f): i for i, f in enumerate(feats)}
    after = {}
    for p in pats:
        p["of"].sort(key=lambda f: pos[id(f)])
        after.setdefault(id(p["of"][-1]), []).append(p)
    out = []
    for f in feats:
        if id(f) not in drop:
            out.append(f)
            out += after.get(id(f), [])
    for f in out:                                # hole groups: note the layout for the sketch
        if f["type"] == "hole" and len(f["points"]) >= 3:
            C, n = np.array(f["points"]), np.array(f["dir"])
            r, c = grid(C), ring(C, n)
            if c is not None and not (r and len(r[0]) == 2 and len(C) > 4):
                f["layout"] = dict(kind="circular", center=np.round(c, 6).tolist(),
                                   diameter=round(2 * float(np.linalg.norm(C[0] - c)), 4))
            elif r:
                f["layout"] = dict(kind="grid", directions=r[0])
    return out


def plain_lofts(feats, part):
    """A loft from one circle to another is something plainer: about one axis a cone, which is turned; between equal circles that
    lie beside each other a hole drilled at an angle. Kept where the body comes out at least as close to the part."""
    from . import turned
    from .loops import Loop
    from .verify import simulate
    from .mesh import frame

    def plain(f):
        L = [f["loops"], f["loops2"]] if f["type"] == "loft" and "loops2" in f and not f.get("mids") and not f.get("rails") else []
        if not L or any(len(q) != 1 or len(q[0].ents) != 1 or q[0].ents[0]["t"] != "circle" for q in L):
            return None
        (c0, r0), (c1, r1) = [(_to3(pl, q[0].ents[0]["c"]), q[0].ents[0]["r"]) for pl, q in zip((f["plane"], f["plane2"]), L)]
        n, d = np.asarray(f["plane"]["n"], float), c1 - c0
        h = float(abs(d @ n))
        aside = float(np.linalg.norm(d - (d @ n) * n))
        if h < 0.05:
            return None
        if aside < 0.03 and abs(r1 - r0) > 0.02:
            c = (c0 + c1) / 2
            z = sorted([(float(c0 @ n), r0), (float(c1 @ n), r1)])
            g = turned.ring([[0, z[0][0]], [z[0][1], z[0][0]], [z[1][1], z[1][0]], [0, z[1][0]]], n, c)
            return g and dict(g, op=f["op"], body=f["body"])
        if abs(r1 - r0) > 0.02 * r0 + 0.01:
            return None
        a = n * np.sign(d @ n) if aside < 0.03 else d / np.linalg.norm(d)
        cos = abs(float(a @ n))
        lean = np.degrees(np.arccos(min(cos, 1.0)))
        if 0.05 < abs(lean - round(2 * lean) / 2) + 0.05 < 0.11 and lean > 1:      # 10 degrees, not 9.97
            w, up = a - (a @ n) * n, n * np.sign(a @ n)
            lean = np.radians(round(2 * lean) / 2)
            a = np.cos(lean) * up + np.sin(lean) * w / np.linalg.norm(w)
            cos = float(np.cos(lean))
        if cos < 0.5 or cos < 0.9999 and f["op"] != "cut":      # its ends would be slanted
            return None
        r = (r0 + r1) / (1 + 1 / cos)             # its slices are ellipses, a little longer than wide
        r = next((q for q in (round(2 * r, 1) / 2, round(2 * r, 2) / 2) if abs(q - r) < 0.012), r)
        more = r * np.sqrt(1 - cos ** 2) / cos if cos < 0.9999 else 0.0
        u, v = frame(a)
        long = h / cos
        o = (c0 + c1) / 2 - a * (long / 2 + more)
        pl = dict(n=a.tolist(), u=u.tolist(), v=v.tolist(), o=(a * float(o @ a)).tolist(), offset=float(o @ a))
        q = Loop([dict(t="circle", c=np.array([o @ u, o @ v]), r=float(r), ccw=True)], None)
        q.raw = q.polygon(0.01)
        return dict(type="extrude", op=f["op"], body=f["body"], plane=pl, loops=[q], dir=1, distance=float(long + 2 * more), on_face=False)
    told = {id(f): plain(f) for f in feats if f["type"] == "loft" and not any(f is q for g in feats for q in g.get("of", ()))}
    told = {k: g for k, g in told.items() if g}
    off = lambda fs: sum((H - part).volume() + (part - H).volume() for H in simulate(fs, 1)[:1])
    if not told or part is None:
        return feats
    try:
        was = off(feats)
        for k, g in told.items():
            new = [g if id(f) == k else f for f in feats]
            now = off(new)
            f = next(f for f in feats if id(f) == k)
            if "name" in f:
                g["name"] = called(g)
            if now < was + 0.004 * 2 * np.pi * f["loops"][0].ents[0]["r"] * f["distance"]:      # a few thousandths all round
                feats, was = new, now
    except (ValueError, RuntimeError, KeyError, IndexError):
        pass
    return feats


def around(feats, same_solid):
    """What repeats round an axis but is drawn on planes of its own (the ribs of a knob, spokes, holes drilled
    towards the middle) -> one of them plus a circular pattern. None if there is nothing of the kind.
    same_solid(a, b): do two histories give the same solid?"""
    linked = {id(q) for f in feats for q in f.get("of", ())}

    def shape(f):
        if f["type"] == "hole":
            return ("hole", f["kind"], f["through_all"]), (f["diameter"], f["depth"], f.get("cs_diameter") or 0, f.get("cb_diameter") or 0)
        if f["type"] == "loft":
            A = [abs(f[k][0].area) for k in ("loops", "loops2")]
            return ("loft", f["op"]), (f["distance"], A[0] ** 0.5, A[1] ** 0.5)
        b = prism(f)                              # the same rib may be drawn from its end or from its side
        return (f["type"], f["op"]), (b.volume() ** (1 / 3), b.surface_area() ** 0.5)

    def marks(f):
        """The solid it adds or takes away (the end points of a hole), and its middle."""
        if f["type"] == "hole":
            A = np.array(f["points"], float)
            A = np.vstack([A, A + np.array(f["dir"], float) * min(f["depth"], 5.0)])
            return A, A.mean(0)
        if f["type"] == "loft":
            return None, sum(np.asarray(_to3(f[p], _centroid(f[k][0].polygon())), float) for p, k in (("plane", "loops"), ("plane2", "loops2"))) / 2
        go = np.array(f["plane"]["n"], float) * f["dir"] * f["distance"]
        return prism(f), np.asarray(_to3(f["plane"], _centroid(f["loops"][0].polygon())), float) + go / 2

    def prism(f):
        import manifold3d as md
        pl, q = f["plane"], f["loops"][0].polygon(0.1)
        s = md.CrossSection([q if area2(q) > 0 else q[::-1]]).extrude(f["distance"])
        if f["dir"] < 0:
            s = s.translate([0, 0, -f["distance"]])
        return s.transform(np.c_[pl["u"], pl["v"], pl["n"], pl["o"]].astype(float))

    def middles(n):
        """Axes in this direction that the part has anyway."""
        out = []
        for f in feats:
            if f["type"] == "revolve":
                a, p = np.array(f["axis"], float), np.array(f["point"], float)
            elif f["type"] == "extrude" and f["loops"][0].ents[0]["t"] == "circle":
                a, p = np.array(f["plane"]["n"], float), np.asarray(_to3(f["plane"], f["loops"][0].ents[0]["c"]), float)
            else:
                continue
            if abs(a @ n) > 1 - 1e-6:
                out.append(p)
        return out
    groups = []
    for i, f in enumerate(feats):
        plain = i and id(f) not in linked and not f.get("residual") and (
            f["type"] == "hole" and len(f["points"]) == 1 or
            f["type"] == "extrude" and f["op"] in ("join", "cut") and len(f["loops"]) == 1 and "until" not in f and "taper" not in f or
            f["type"] == "loft" and f["op"] in ("join", "cut") and len(f["loops"]) == 1 and "plane2" in f and "distance" in f and not f.get("closed"))
        if not plain:
            continue
        kind, size = shape(f)
        for g in groups:
            if g[0] == (kind, f.get("body", 0)) and all(abs(a - b) < 0.03 + (0.006 if kind[0] == "hole" else 0.04) * abs(a) for a, b in zip(g[1], size)):
                g[2].append(f)
                break
        else:
            groups.append(((kind, f.get("body", 0)), size, [f]))
    now = feats
    for _, _, g in groups:
        if not 3 <= len(g) <= 60:
            continue
        M = [marks(f) for f in g]
        C = np.array([c for _, c in M])
        w, V = np.linalg.eigh(np.cov((C - C.mean(0)).T))
        if w[1] < 1e-3 or w[0] > 2e-3:            # in one line, or not in one plane
            continue
        n = V[:, 0] * np.sign(V[np.argmax(np.abs(V[:, 0])), 0])
        if abs(n).max() > 1 - 1e-4:
            n = np.round(n)
        c = ring(C, n, 0.25)                      # roughly: the bottom of a rib may be drawn flat or round
        if c is None:
            continue
        c = min((p + n * ((c - p) @ n) for p in middles(n)), key=lambda p: np.linalg.norm(p - c), default=c) if any(
            np.linalg.norm(np.cross(p - c, n)) < 0.25 for p in middles(n)) else c
        rank = lambda f: 0 if f["type"] == "hole" else len(f["loops"][0].ents)
        for seed in sorted(g, key=rank)[:3]:      # the plainest one is drawn
            had = next((f for f in now if f["type"] == "pattern_circ" and f.get("ringed") and f["count"] == len(g) and f["body"] == seed.get("body", 0) and
                        abs(n @ f["axis"]) > 1 - 1e-6 and np.linalg.norm(np.cross(c - f["point"], n)) < 0.03), None)
            pat = dict(had, of=had["of"] + [seed]) if had else dict(
                type="pattern_circ", axis=np.round(n, 7).tolist(), point=np.round(c, 6).tolist(), count=len(g), op="pattern", of=[seed],
                piece=None, body=seed.get("body", 0), name="Circular Pattern", ringed=True)
            gone = {id(f) for f in g if f is not seed} | ({id(had)} if had else set())
            told = []
            first = next(i for i, f in enumerate(now) if any(f is q for q in g))
            for i, f in enumerate(now):
                if i == first:                    # where the first of them stood
                    told.append(seed)
                if id(f) not in gone and f is not seed:
                    told.append(f)
            k = max(next(i for i, f in enumerate(told) if f is q) for q in pat["of"])
            told.insert(k + 1, pat)
            if same_solid(now, told):
                now = told
                break
    return now if now is not feats else None


def _same_profile(rims):
    P = [r["loops"][0].polygon(0.05) for r in rims]
    size = np.array([np.r_[np.ptp(p, axis=0), abs(area2(p))] for p in P])
    return bool((np.ptp(size, axis=0) < 0.03 * size.max(0) + 0.02).all()) and len({r["op"] for r in rims}) == 1


def _same_layout(p, q, seed):
    if p["type"] != q["type"]:
        return False
    if p["type"] == "pattern_rect":
        ok = len(p["directions"]) == len(q["directions"]) and all(
            a["count"] == b["count"] and abs(a["spacing"] - b["spacing"]) < 0.02 and np.dot(a["dir"], b["dir"]) > 1 - 1e-5
            for a, b in zip(p["directions"], q["directions"]))
    else:
        d = np.array(p["point"]) - np.array(q["point"])
        n = np.array(p["axis"])
        ok = p["count"] == q["count"] and abs(p.get("angle", 360) - q.get("angle", 360)) < 0.05 and \
            abs(n @ np.array(q["axis"])) > 1 - 1e-6 and np.linalg.norm(d - n * (d @ n)) < 0.02
    if not ok:
        return False
    # the seeds must belong to the same copy, not to different ones
    a, b = p["of"][0], seed
    ca, cb = (np.asarray(_to3(f["plane"], _centroid(f["loops"][0].polygon()))) for f in (a, b))
    if p["type"] == "pattern_rect":
        return np.linalg.norm(ca - cb) < min(x["spacing"] for x in p["directions"])
    return a.get("piece") == b.get("piece") or np.linalg.norm(ca - cb) < 1e-2 + abs((ca - cb) @ np.array(p["axis"]))


def _centroid(P):
    x, y = P[:, 0], P[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    w = x * y2 - x2 * y
    return np.array([((x + x2) * w).sum(), ((y + y2) * w).sum()]) / (3 * w.sum())



def mirrors(feats):
    """Features that come in left/right pairs -> one side plus a mirror. None if there are none."""
    from .skins import gap
    usable = lambda f: f["type"] == "extrude" and "taper" not in f and "until" not in f and len(f["loops"]) == 1 and not f.get("late")
    linked = {id(q) for f in feats if "of" in f for q in f["of"]}
    items = [(i, f) for i, f in enumerate(feats) if i and usable(f) and id(f) not in linked]
    info = {}
    for i, f in items:
        P = f["loops"][0].polygon(0.1)
        c = _centroid(P)
        n = np.asarray(f["plane"]["n"], float)
        mid = np.asarray(_to3(f["plane"], c)) + n * f["dir"] * f["distance"] / 2
        info[i] = (P, mid, n, abs(area2(P)))
    pairs = []
    for x, (i, f) in enumerate(items):
        for j, g in items[x + 1:]:
            (P, a, n, s), (Q, b, m, t) = info[i], info[j]
            if f["op"] != g["op"] or abs(f["distance"] - g["distance"]) > 0.01 or abs(s - t) > 2e-3 * s + 0.02:
                continue
            d = b - a
            L = np.linalg.norm(d)
            if L < 0.5:
                continue
            d = d / L
            k = int(np.argmax(np.abs(d)))
            if abs(d[k]) > 0.99999:
                d = np.eye(3)[k] * np.sign(d[k])
            off = float((a + b) @ d / 2)
            flip = lambda V: V - 2 * ((V @ d) - off)[..., None] * d
            if abs(abs((n - 2 * (n @ d) * d) @ m) - 1) > 1e-5:
                continue
            up = lambda pl, R: R[:, :1] * np.asarray(pl["u"]) + R[:, 1:] * np.asarray(pl["v"]) + np.asarray(pl["o"])
            W = flip(up(f["plane"], P) + n * f["dir"] * f["distance"] / 2)
            h = (np.asarray(g["plane"]["o"]) + m * g["dir"] * g["distance"] / 2) @ m
            if np.abs(W @ m - h).max() > 0.02:
                continue
            w = W - np.asarray(g["plane"]["o"])
            w = np.c_[w @ np.asarray(g["plane"]["u"]), w @ np.asarray(g["plane"]["v"])]
            if max(gap(w, Q).max(), gap(Q, w).max()) > 0.04:
                continue
            if d[int(np.argmax(np.abs(d)))] < 0:
                d, off = -d, -off
            pairs.append((i, j, d, off))
    if not pairs:
        return None
    planes = []                                   # the plane that explains most pairs comes first
    for i, j, d, off in pairs:
        g = next((g for g in planes if g[0] @ d > 0.999999 and abs(g[1] - off) < 0.01), None)
        if g:
            g[2].append((i, j))
        else:
            planes.append([d, off, [(i, j)]])
    # one pair alone fits a mirror plane at any odd angle: nobody draws that
    planes = [g for g in planes if len(g[2]) > 1 or np.abs(g[0]).max() > 1 - 1e-9]
    planes.sort(key=lambda g: -len(g[2]))
    drop, after, used = set(), {}, set()
    for d, off, L in planes:
        # neighbours in the timeline go into one mirror
        run = []
        L = [(i, j) for i, j in sorted(L) if not {i, j} & used]
        seen = set()
        L = [p for p in L if not (p[0] in seen or p[1] in seen or seen.update(p))]
        for i, j in L:
            used |= {i, j}
        block, k, last = {}, 0, None              # joins may trade places with joins, cuts with cuts
        for x, f in enumerate(feats):
            o = f.get("op")
            o = "cut" if (f["of"][0].get("op") if o == "pattern" and f.get("of") else o) == "cut" else "join"
            if last is not None and o != last:
                k += 1
            last, block[x] = o, k
        for b in sorted(set(block.values())):
            S = [i for i, j in L if block[i] == b and block[j] == b]
            if not S:
                continue
            drop |= {j for i, j in L if i in S}
            pl = _plane_of(d, off)
            gone = {j for i, j in L if i in S}   # last in its group, so that both sides are attached
            end = max(x for x in block if block[x] == b and x not in gone | drop and feats[x]["type"] not in ("fillet", "chamfer", "thread"))
            after.setdefault(end, []).append(dict(type="mirror", op="pattern", plane=pl, of=[feats[i] for i in S], piece=None,
                                                     body=feats[S[0]].get("body", 0)))
    if not drop:
        return None
    out, wait = [], []
    for i, f in enumerate(feats):
        wait += after.get(i, [])                  # never lose a mirror whose neighbour was itself replaced
        if i not in drop:
            out += [f] + wait
            wait = []
    return out + wait


def _plane_of(n, off):
    from .mesh import frame
    u, v = frame(n)
    t = lambda w: [float(x) for x in w]
    return dict(n=t(n), u=t(u), v=t(v), o=t(np.asarray(n) * off), offset=round(float(off), 7))
