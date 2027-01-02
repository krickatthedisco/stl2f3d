"""STL -> recipe (JSON-ready dict) with verification."""
import copy
import os
import pickle
import re
import sys
import tempfile
import time
import numpy as np
from . import __version__, air, bends, blades, bores, constrain, curves, faces, halves, hand, hardware, islands, manner, numbers, puzzle, relief, retell, rings, rods, semantics, sharpen, shells, toothed, tube_hull, twins, unrounded, verify, wings, worth
from .mesh import Mesh, load
from .flush import flush
from .recognize import SLACK, Recognizer
from .segment import nice, unit

SKETCHED = ("extrude", "revolve", "loft", "twist")


def alignment(m):
    """Rotation that puts the part square to the world axes, or None."""
    R = square_faces(m)
    return turned_flat(m) if R is None else R


def even(t, w, angle):
    """How alike the two sides of a part are, seen from above with its walls facing the ways t (degrees), if it is turned by this
    angle: 1 if one is the mirror image of the other. A part that lies like that was not turned."""
    count = lambda t: sum(np.roll(np.bincount(np.floor(t % 360).astype(int) % 360, w, minlength=360), s) for s in (-1, 0, 1)) / (3 * w.sum())
    t = t - angle
    return max(float(np.minimum(count(t), count(q)).sum()) for q in (-t, 180 - t))


def turned_flat(m):
    """Rotation about one world axis, for a part that stands upright but was turned on its base, as people do to fit it on a print
    bed. Its walls may lean, so that no two faces are square to each other; seen from above they still run the same way. None if
    they do not: the legs of a V lean to both sides, and that is how it was drawn."""
    best, bins = None, 1800                       # of 0.05 degrees
    total = float(m.area.sum())
    for a in range(3):
        u = [i for i in range(3) if i != a]
        P = m.N[:, u]
        wall = np.hypot(*P.T) > 0.3
        w, flat = m.area[wall], float(m.area[np.abs(m.N[:, a]) > 0.99999].sum()) / total
        if w.sum() < 0.15 * total:
            continue
        t = np.degrees(np.arctan2(P[wall, 1], P[wall, 0])) % 90
        h = np.bincount((t * 20).astype(int) % bins, w, minlength=bins) / w.sum()
        h = sum(np.roll(h, s) for s in range(-5, 6))
        at = (int(h.argmax()) + 0.5) / 20
        off = (t - at + 45) % 90 - 45
        near = np.abs(off) < 0.3
        angle = (at + float((off[near] * w[near]).sum() / w[near].sum()) + 45) % 90 - 45
        share = float(w[near].sum() / w.sum())
        square = float(w[np.abs((t + 45) % 90 - 45) < 0.3].sum() / w.sum())
        far = np.abs(((np.arange(bins) + 0.5) / 20 - at + 45) % 90 - 45) > 1.5
        second = float(h[far].max())
        if abs(angle) > 0.1 and share > 0.35 and second < 0.6 * share and (flat > 0.02 or share > 0.9) and \
                (square < 0.03 * share or share > 0.6 and square < 0.25 * share) and (best is None or share > best[0]) and \
                even(t_all := np.degrees(np.arctan2(P[wall, 1], P[wall, 0])), w, angle) > even(t_all, w, 0) - 0.05:
            best = share, a, angle
    if best is None:
        return None
    _, a, angle = best
    i, j = [k for k in range(3) if k != a]
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, s, -s, c
    return R


def square_faces(m):
    """Rotation that puts the two dominant flat directions on world axes, or None."""
    N, A = m.N, m.area
    key = np.round(N * np.sign(N[np.arange(len(N)), np.abs(N).argmax(1)])[:, None], 3)
    U, inv = np.unique(key, axis=0, return_inverse=True)
    U = U / np.linalg.norm(U, axis=1)[:, None]
    w = np.bincount(inv.reshape(-1), A)
    order = np.argsort(-w)
    pick = lambda k: unit((N * np.sign(N @ U[k])[:, None] * A[:, None])[np.abs(N @ U[k]) > 1 - 1e-5].sum(0))
    d1 = pick(order[0])
    if w[order[0]] < 0.03 * A.sum() or np.abs(d1).max() > np.cos(np.radians(0.02)):
        # first direction already square (or nothing flat): check the second
        if w[order[0]] < 0.03 * A.sum():
            return None
        d1 = np.eye(3)[np.abs(d1).argmax()]
    d2 = next((pick(k) for k in order[1:] if abs(U[k] @ d1) < 2e-3 and w[k] > 0.04 * A.sum()), None)
    if d2 is None:
        if np.abs(d1).max() > np.cos(np.radians(0.02)):
            return None                              # round part, already upright
        d2 = np.eye(3)[int(np.argmin(np.abs(d1)))]
    d2 = unit(d2 - d1 * (d1 @ d2))
    if min(np.abs(d1).max(), np.abs(d2).max()) > np.cos(np.radians(0.02)):
        return None
    i = int(np.argmax(np.abs(d1)))
    e1 = np.eye(3)[i] * np.sign(d1[i])
    r = np.abs(d2).copy()
    r[i] = -1
    j = int(np.argmax(r))
    e2 = np.eye(3)[j] * (np.sign(d2[j]) or 1)
    R = np.c_[e1, e2, np.cross(e1, e2)] @ np.c_[d1, d2, np.cross(d1, d2)].T
    # worth it only if nearly all flat faces end up square: a V drawn upright must not be tipped
    # over just to square one of its legs
    big = w > 0.004 * A.sum()
    square = lambda D: w[big][np.abs(D).max(1) > np.cos(np.radians(0.3))].sum() / max(w[big].sum(), 1e-12)
    before, after = square(U[big]), square(U[big] @ R.T)
    return R if after > before + 0.05 and (after > 0.85 or before < 0.1 and after > 0.6) else None


def dress_up_last(feats):
    """Fillets/chamfers go to the end of each body, except those a shell depends on."""
    out = []
    for b in sorted({f["body"] for f in feats}):
        fs = [f for f in feats if f["body"] == b]
        cut = max((i for i, f in enumerate(fs) if f["type"] == "shell"), default=-1)
        head, rest = fs[:cut + 1], fs[cut + 1:]
        blend = [f for f in rest if f["type"] in ("fillet", "chamfer")]
        out += head + [f for f in rest if f not in blend]
        merged = []
        for f in blend:                              # same size -> one feature
            near = lambda a, b: abs(a - b) < 2e-3 + 0.015 * a
            hit = next((g for g in merged if (g["type"], g["vertical"], g.get("first")) == (f["type"], f["vertical"], f.get("first")) and
                        near(g["size"], f["size"]) and near(g["size2"], f["size2"])), None)
            if hit:
                if len(f["edges"]) > len(hit["edges"]):   # the better supported value wins
                    hit["size"], hit["size2"], hit["name"] = f["size"], f["size2"], f["name"]
                seen = [np.array(e["p"]) for e in hit["edges"]]
                hit["edges"] = hit["edges"] + [e for e in f["edges"] if
                                               all(np.linalg.norm(np.array(e["p"]) - q) > 0.01 for q in seen)]
            else:
                merged.append(dict(f))
        merged.sort(key=lambda f: (not f.get("first"), -f["size"], not f["vertical"]))   # big rounds first: small ones follow them
        out += merged
    return out


def same_solid(a, b, bodies, strict=False):
    """Do two histories give the same solid (before edge blends)? strict: but for films thinner than the simulation's own play"""
    try:
        A, B = verify.simulate(a, bodies), verify.simulate(b, bodies)
    except (ValueError, RuntimeError, KeyError):
        return False
    if len(A) != len(B):
        return False
    # not even the smallest of the replaced features may have gone missing
    size = [abs(q["loops"][0].area) * q["distance"] for f in b if f["type"] == "mirror" or f.get("ringed") for q in f["of"] if q["type"] == "extrude" or q["type"] == "loft" and "distance" in q]
    lim = lambda v: min([4e-3 * v] + [0.3 * s for s in size])
    off = [(x - y, y - x) for x, y in zip(A, B)]
    return all(p.volume() + q.volume() < lim(abs(x.volume())) for x, (p, q) in zip(A, off)) and \
        not (strict and any(retell.thick(d) for pair in off for d in pair))


def tight(feats):
    """Points on fillets that leave nothing of a wall between them and the fillet across from them: Fusion cannot make
    those, and what looks like that is a round bar, no plate."""
    out = []
    for i, f in enumerate(feats):
        if f["type"] != "extrude" or "taper" in f or "until" in f:
            continue
        # along the rims only: the bend of a plate has two round corners as well, one inside the other
        own = [(np.asarray(e["p"], float), b["size"]) for b in feats if b["type"] == "fillet" and not b["vertical"] for e in b["edges"] if e.get("host") == i]
        if len(own) < 2:
            continue
        pl = f["plane"]
        uv, o, n = np.c_[pl["u"], pl["v"]].astype(float), np.asarray(pl["o"], float), np.asarray(pl["n"], float)
        polys = [q.polygon(0.05) for q in f["loops"]]
        A = np.vstack(polys)
        d = np.vstack([np.roll(q, -1, 0) - q for q in polys])
        for p, r in own:
            q = (p - o) @ uv
            t = np.clip(((q - A) * d).sum(1) / np.maximum((d * d).sum(1), 1e-18), 0, 1)
            gap = np.hypot(*(A + t[:, None] * d - q).T)
            k = int(np.argmin(gap))
            if gap[k] > 0.05 or r < 0.3:
                continue
            w = np.array([-d[k][1], d[k][0]]) / max(np.hypot(*d[k]), 1e-12)          # the solid is on the left
            den = w[0] * d[:, 1] - w[1] * d[:, 0]                                    # straight across to the other wall
            with np.errstate(divide="ignore", invalid="ignore"):
                s = ((A - q)[:, 0] * d[:, 1] - (A - q)[:, 1] * d[:, 0]) / den
                x = ((A - q)[:, 0] * w[1] - (A - q)[:, 1] * w[0]) / den
            s = s[np.isfinite(s) & (x >= 0) & (x <= 1) & (s > 0.02)]
            if not len(s):
                continue
            far = p + uv @ w * float(s.min())
            if any(np.linalg.norm(a - far) < 0.8 * r and abs((a - p) @ n) < 0.05 and r + c > 0.96 * s.min() for a, c in own):
                out.append((p, r))
    return out


def backed(blends, feats):
    """The rounded surfaces that a fillet or chamfer of this history really makes. One that nothing makes excuses nothing."""
    B = [(np.array([e["p"]] + list(e.get("along") or []), float), max(f["size"], f["size2"])) for f in feats if f["type"] in ("fillet", "chamfer") for e in f["edges"]]
    out = []
    for s, lo, hi in blends:
        r = getattr(s, "r", None) if s.kind in ("cyl", "torus", "sphere") else None
        for P, z in B:
            e = 1.2 * z + 0.05
            if (r is None or s.kind == "sphere" or abs(r - z) < 0.05 + 0.1 * z) and ((P > lo - e) & (P < hi + e)).all(1).any():
                out.append((s, lo, hi))
                break
    return out


def hosts(feats):
    """Note on every fillet/chamfer edge which feature first creates it."""
    outline = {}
    for i, f in enumerate(feats):
        if f["type"] == "extrude" and "taper" not in f and "until" not in f:
            pl = f["plane"]
            polys = [q.polygon(0.05) for q in f["loops"]]
            z = sorted((pl["offset"], pl["offset"] + f["dir"] * f["distance"]))
            outline[i] = [(np.asarray(pl["n"], float), np.c_[pl["u"], pl["v"]].astype(float), np.asarray(pl["o"], float), z, polys)]
        elif f["type"] == "loft" and "swing" not in f:                 # the rims of its two sketches
            outline[i] = [(np.asarray(pl["n"], float), np.c_[pl["u"], pl["v"]].astype(float), np.asarray(pl["o"], float), [pl["offset"]] * 2, [q.polygon(0.02) for q in qs])
                          for pl, qs in ((f["plane"], f["loops"]), (f["plane2"], f["loops2"]))]

    def away(p, part):
        n, uv, o, z, polys = part
        h, q = p @ n, (p - o) @ uv
        best = 9.0
        for P in polys:
            A, d = P, np.roll(P, -1, 0) - P
            t = np.clip(((q - A) * d).sum(1) / np.maximum((d * d).sum(1), 1e-18), 0, 1)
            best = min(best, float(np.hypot(*(A + t[:, None] * d - q).T).min()))
        return best, min(abs(h - z[0]), abs(h - z[1])), z[0] - 0.01 < h < z[1] + 0.01
    for f in feats:
        if f["type"] not in ("fillet", "chamfer"):
            continue
        for e in f["edges"]:
            p = np.asarray(e["p"], float)
            for i, part in ((i, part) for i, parts in outline.items() for part in parts):
                side, cap, within = away(p, part)
                if side < (0.03 if part[3][0] != part[3][1] else 0.06) and (cap < 0.02 or f["vertical"] and within):
                    e["host"] = i
                    n, z = part[0], part[3]
                    if f["vertical"] and not e.get("along"):      # part of an upright edge may be bevelled away first
                        e["along"] = [[round(float(x), 6) for x in p + n * (z[0] + w * (z[1] - z[0]) - p @ n)] for w in (0.1, 0.9)]
                    break


def corner_like_next(feats, f, p, q, X):
    """Corner points that replace a bite between lines p and q: like the block right beside
    this one where that has the same edge, else simply where the two lines meet."""
    pl = f["plane"]
    z = {round(pl["offset"], 3), round(pl["offset"] + f["dir"] * f["distance"], 3)}
    for g in feats:
        if g is f or g["type"] != "extrude" or g["op"] == "cut" or "taper" in g or "until" in g or abs(np.dot(g["plane"]["n"], pl["n"])) < 0.9999 or \
                not np.allclose(g["plane"]["u"], pl["u"]) or \
                not z & {round(g["plane"]["offset"], 3), round(g["plane"]["offset"] + g["dir"] * g["distance"], 3)}:
            continue
        E = g["loops"][0].ents
        for a, b in zip(E, E[1:] + E[:1]):
            if a["t"] != "line" or b["t"] != "line":
                continue
            V, da, db = a["b"], a["b"] - a["a"], b["b"] - b["a"]
            for line, start, other, d in ((q, q["a"], p, da), (p, p["b"], q, db)):
                w, r = X - start, line["b"] - line["a"]
                k = (V - start) @ w / max(w @ w, 1e-12)
                if not 0.02 < k < 0.98 or np.hypot(*(start + k * w - V)) > 0.02:
                    continue
                mate = db if line is q else da       # the same edge continues beside us
                if abs(mate[0] * r[1] - mate[1] * r[0]) > 1e-3 * np.hypot(*mate) * np.hypot(*r):
                    continue
                o = other["b"] - other["a"]
                det = d[0] * o[1] - d[1] * o[0]
                if abs(det) < 0.05 * np.hypot(*d) * np.hypot(*o):
                    continue
                h = other["a"] - V
                Y = V + (h[0] * o[1] - h[1] * o[0]) / det * d
                return [Y, V.copy()] if line is q else [V.copy(), Y]
    return [X]


def inner_first(feats):
    """A sharp pocket corner can poke through the wall once the outer corner is rounded. Round such
    inner corners before the outer ones."""
    def cut(e):
        """Does the material lie round this corner (an inside corner)?"""
        if e.get("host") is None:
            return False
        g = feats[e["host"]]
        if g["type"] != "extrude":
            return g["op"] == "cut"
        pl = g["plane"]
        q = (np.asarray(e["p"], float) - pl["o"]) @ np.array([pl["u"], pl["v"]], float).T
        best = None
        for w in g["loops"]:
            P = w.polygon(0.3)
            k = int(np.argmin(np.hypot(*(P - q).T)))
            d = float(np.hypot(*(P[k] - q)))
            if best is None or d < best[0]:
                a, b, c = P[k - 1], P[k], P[(k + 1) % len(P)]
                best = d, ((b - a)[0] * (c - b)[1] - (b - a)[1] * (c - b)[0]) * np.sign(w.area) < 0
        inward = bool(best and best[0] < 0.1 and best[1])       # the outline turns inwards here
        return inward != (g["op"] == "cut")
    blends = [f for f in feats if f["type"] in ("fillet", "chamfer")]
    upright = [f for f in blends if f["type"] == "fillet" and f["vertical"]]
    outer = [(np.asarray(e["p"], float), f["size"], feats[e["host"]]["plane"]["n"]) for f in upright for e in f["edges"]
             if e.get("host") is not None and not cut(e)]

    def clash(e, size):
        p = np.asarray(e["p"], float)
        for q, r, n in outer:
            d = p - q
            d = d - np.asarray(n) * (d @ np.asarray(n))
            if np.linalg.norm(d) < 1.05 * r:      # inside what the outer rounding takes away
                return True
        return False
    first = []
    for f in upright:
        hit = [e for e in f["edges"] if cut(e) and clash(e, f["size"])]
        if hit:
            inner = [e for e in f["edges"] if cut(e)]
            first.append(dict(f, edges=inner, inner=True))
            f["edges"] = [e for e in f["edges"] if not cut(e)]
    if not first:
        return feats
    k = min(i for i, f in enumerate(feats) if f in blends)
    out = feats[:k] + first + [f for f in feats[k:] if f["type"] not in ("fillet", "chamfer") or f["edges"]]
    rename(out)
    return out


def real_openings(feats, bodies):
    """The faces a Shell takes away, as they are when its turn comes: Fusion has to find them"""
    from . import hollow
    for k, f in enumerate(feats):
        if f["type"] != "shell" or "general" not in f:
            continue
        try:
            b = verify.simulate(feats[:k], bodies)[f.get("body", 0)]
        except (ValueError, RuntimeError, IndexError):
            continue
        n = np.asarray(f["normal"], float)
        good = hollow.openings(b, f["thickness"], [(p, n * s) for p, s in zip(f["open_faces"], f["general"])])
        if good:
            f["open_faces"], f["general"] = [np.asarray(x, float).tolist() for _, x in good], [f["general"][i] for i, _ in good]


def from_a_body(feats):
    """The history without what comes before there is a body: a cut into nothing does nothing, and Fusion refuses it"""
    k = next((i for i, f in enumerate(feats) if f.get("op") in ("new", "join")), 0)
    if not k or feats[k]["op"] == "new":
        return feats
    idle = {id(f) for f in feats[:k]}
    if any(id(q) in idle for f in feats[k:] for q in f.get("of", [])):
        return feats                              # (repeated later on, where there is something to cut)
    feats[k]["op"] = "new"
    return feats[k:]


def bites(feats):
    """Another history: where a round bite ends a rounded edge, model the block without it,
    round the edge, and cut the bite last. Returns None if there is no such place."""
    from . import loops as L2
    out, late = [dict(f) for f in feats], []
    for i, f in enumerate(out):
        if f["type"] != "extrude" or f["op"] == "cut" or "taper" in f or "until" in f or len(f["loops"]) != 1 or f["loops"][0].area < 0:
            continue
        E = [dict(e) for e in f["loops"][0].ents]
        pl = f["plane"]
        uv, o = np.c_[pl["u"], pl["v"]].astype(float), np.asarray(pl["o"], float)
        marks = [(np.asarray(e["p"], float) - o) @ uv for b in feats if b["type"] in ("fillet", "chamfer") and not b["vertical"]
                 for e in b["edges"] if e.get("host") == i]
        on = lambda q, e: abs((q - e["a"]) @ L2.rot(e["b"] - e["a"])) < 0.03 * np.hypot(*(e["b"] - e["a"])) and \
            -0.01 < (q - e["a"]) @ (e["b"] - e["a"]) / ((e["b"] - e["a"]) @ (e["b"] - e["a"])) < 1.01
        k = 0
        while k < len(E) and len(E) > 3:
            p, e, q = E[k - 1], E[k], E[(k + 1) % len(E)]
            if e["t"] == "arc" and not e.get("ccw", True) and p["t"] == q["t"] == "line" and any(on(m, x) for m in marks for x in (p, q)):
                dp, dq = p["b"] - p["a"], q["b"] - q["a"]
                det = dp[0] * dq[1] - dp[1] * dq[0]
                w = q["a"] - p["b"]
                if abs(det) > 0.1 * np.hypot(*dp) * np.hypot(*dq):
                    t, s = (w[0] * dq[1] - w[1] * dq[0]) / det, (w[0] * dp[1] - w[1] * dp[0]) / det
                    X = p["b"] + t * dp
                    if t > 0 and s < 0 and np.hypot(*(X - e["c"])) < 2.5 * e["r"]:
                        way = corner_like_next(out, f, p, q, X)
                        bite = [dict(t="line", a=a, b=b) for a, b in zip([p["b"]] + way, way + [q["a"]])] + [
                                dict(t="arc", a=q["a"], b=p["b"], c=e["c"], r=e["r"], ccw=not e.get("ccw", True))]
                        lp = L2.Loop(bite, None)
                        lp.raw = lp.polygon(0.05)
                        late.append(dict(type="extrude", op="cut", plane=pl, loops=[lp], dir=f["dir"], distance=f["distance"],
                                         on_face=True, body=f["body"], name="Extrude Cut", late=True))
                        p["b"], q["a"] = way[0].copy(), way[-1].copy()
                        E[k:k + 1] = [dict(t="line", a=a, b=b) for a, b in zip(way, way[1:])]
                        continue
            k += 1
        if any(g["plane"] is pl and g["dir"] == f["dir"] for g in late):
            lp = L2.Loop(E, None)
            lp.raw = lp.polygon(0.05)
            f["loops"] = [lp]
    if not late:
        return None
    index = {id(a): b for a, b in zip(feats, out)}
    for f in out:
        if "of" in f:
            f["of"] = [index.get(id(q), q) for q in f["of"]]
    out += late
    rename(out)
    return out


def ledges(feats, m):
    """Another history: a rounded edge whose end meets a rounding drawn in the outline. A blend would flow
    on round that rounding; where the two meet in a crisp line instead, the outline had a sharp corner there
    when its edge was rounded, and the corner was rounded after it. Returns None if there is no such place."""
    found = []
    _ledges(feats, found, True, m)
    return _ledges(feats, found, False, m) if found else None


def _ledges(feats, found, look, m):
    from . import air, loops as L2
    out, late = [dict(f) for f in feats], {}
    for i, f in enumerate(out):
        if f["type"] != "extrude" or f["op"] == "cut" or "taper" in f or "until" in f or len(f["loops"]) != 1 or f["loops"][0].area < 0:
            continue
        pl = f["plane"]
        uv, o, n = np.c_[pl["u"], pl["v"]].astype(float), np.asarray(pl["o"], float), np.asarray(pl["n"], float)
        marks = [(np.asarray(e["p"], float) - o) @ uv for b in feats if b["type"] in ("fillet", "chamfer") and not b["vertical"]
                 for e in b["edges"] if e.get("host") == i]
        E, k, hit = [dict(e) for e in f["loops"][0].ents], 0, False
        while k < len(E) and len(E) > 3:
            p, e, q = E[k - 1], E[k], E[(k + 1) % len(E)]
            k += 1
            if e["t"] != "arc" or not e.get("ccw", True) or not (p["t"] == q["t"] == "line"):
                continue
            a, b, c = e["a"] - e["c"], e["b"] - e["c"], e["c"]
            turn = np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)
            if not 0.5 < turn < 2.6:
                continue
            X = c + (a + b) / (1 + np.cos(turn))          # where the tangents at both ends meet
            straight = lambda w, d: abs(w[0] * d[1] - w[1] * d[0]) < 0.02 * np.hypot(*w) * np.hypot(*d) and w @ d > 0
            ends = [straight(e["a"] - p["a"], X - e["a"]), straight(q["b"] - e["b"], e["b"] - X)]
            on = lambda g: any(abs((m - g["a"]) @ L2.rot(g["b"] - g["a"])) < 0.03 * np.hypot(*(g["b"] - g["a"])) and
                               -0.01 < (m - g["a"]) @ (g["b"] - g["a"]) / ((g["b"] - g["a"]) @ (g["b"] - g["a"])) < 1.01 for m in marks)
            here = np.r_[1e3 * f["body"], 1e3 * n, c, X]
            key = next((j for j, w in enumerate(found) if np.abs(w - here).max() < 0.02), None)
            if look and key is None and (ends[0] and on(p) or ends[1] and on(q)):
                found.append(here)
            if look or key is None:               # the same corner on every block of a stack
                continue
            waste = L2.Loop([dict(t="line", a=e["a"], b=X), dict(t="line", a=X, b=e["b"]),
                             dict(t="arc", a=e["b"], b=e["a"], c=c, r=e["r"], ccw=False)], None)
            waste.raw = waste.polygon(0.05)
            z = sorted((pl["offset"], pl["offset"] + f["dir"] * f["distance"]))
            late.setdefault((f["body"], key), []).append((z, pl, waste))
            new = [] if ends[0] else [dict(t="line", a=e["a"], b=X)]
            if ends[0]:
                p["b"] = X
            if ends[1]:
                q["a"] = X
            else:
                new.append(dict(t="line", a=X, b=e["b"]))
            E[k - 1:k] = new
            hit, k = True, max(k - 1, 0)
        if hit:
            w = L2.Loop(E, None)
            w.raw = w.polygon(0.05)
            f["loops"] = [w]
    if not late:
        return None
    index = {id(a): b for a, b in zip(feats, out)}
    for f in out:
        if "of" in f:
            f["of"] = [index.get(id(q), q) for q in f["of"]]
    for (body, *_), spans in late.items():       # the same corner on blocks end to end is one cut
        spans.sort(key=lambda s: s[0][0])
        run = []

        def clear(pl, waste, z0, z1):             # a copy of a block may stand between: the cut runs on through it
            n = np.asarray(pl["n"], float)
            P = waste.raw @ np.array([pl["u"], pl["v"]], float) @ np.array(air.frame(n)).T      # its own axes -> prism's
            bar = air.prism([P], n, z0, z1)
            return (bar ^ air.solid_of(m)).volume() < 2e-3 * bar.surface_area()
        for (z0, z1), pl, waste in spans:
            if run and (z0 < run[-1][1] + 1e-3 or clear(pl, waste, run[-1][1], z0)):
                run[-1][1] = max(run[-1][1], z1)
            else:
                run.append([z0, z1, pl, waste])
        for z0, z1, pl, waste in run:
            pl = dict(pl, o=[float(x) for x in np.asarray(pl["n"], float) * z0], offset=round(float(z0), 10))
            out.append(dict(type="extrude", op="cut", plane=pl, loops=[waste], dir=1, distance=float(z1 - z0), on_face=False,
                            body=body, name="Extrude Cut", late=True))
    rename(out)
    return out


def crossing(p, d, e, near):
    """Where the line through p along d meets the curve e, closest to `near`."""
    d = d / np.hypot(*d)
    if e["t"] == "line":
        w = e["b"] - e["a"]
        det = d[0] * w[1] - d[1] * w[0]
        if abs(det) < 0.05 * np.hypot(*w):
            return None
        return p + d * ((e["a"] - p)[0] * w[1] - (e["a"] - p)[1] * w[0]) / det
    if e["t"] != "arc":
        return None
    b = (e["c"] - p) @ d
    h = e["r"] ** 2 - ((e["c"] - p) @ (e["c"] - p) - b * b)
    if h < 0:
        return None
    return min((p + (b + q * np.sqrt(h)) * d for q in (1, -1)), key=lambda x: np.hypot(*(x - near)))


def bumps(feats):
    """Another history: a round bump on a straight side is a cylinder of its own, and the side runs on
    straight beneath it. Returns None if there is no such place."""
    import manifold3d as md
    from . import loops as L2
    out, found = [], False
    index = {}
    for f in feats:
        g = index[id(f)] = dict(f)
        out.append(g)
        if f["type"] != "extrude" or f["op"] == "cut" or "taper" in f or "until" in f or f["loops"][0].area < 0:
            continue
        E = [dict(e) for e in f["loops"][0].ents]
        more, k = [], 0
        while k < len(E) and len(E) > 3:
            e, n = E[k], len(E)
            k += 1
            if e["t"] != "arc" or not e.get("ccw", True):
                continue
            for side, far, a, b, x, y in ((E[k - 2], E[k % n], "a", "b", "b", "a"), (E[k % n], E[k - 2], "b", "a", "a", "b")):
                # `side` is the straight one: it joins the bump at its end x, the bump ends on it again at e[b]
                if side["t"] != "line" or far is side:
                    continue
                d = side[x] - side[y]
                L = np.hypot(*d)
                if L < 0.1 or abs(d[0] * (e[b] - e[a])[1] - d[1] * (e[b] - e[a])[0]) / L > 0.03 or (e[b] - e[a]) @ d <= 0:
                    continue
                if "was" in far:                  # a scrap of the straight side was dropped here
                    far = dict(far, c=far["was"][0], r=far["was"][1])
                along = far["t"] == "line" and abs(d[0] * (far[x] - far[y])[1] - d[1] * (far[x] - far[y])[0]) < 1e-3 * L * np.hypot(*(far[x] - far[y]))
                X = far[x] if along else crossing(side[x], d, far, e[b])      # the same straight side goes on
                if X is None or not along and np.hypot(*(X - e[b])) > 0.1:
                    continue
                q = L2.Loop([dict(t="circle", c=np.array(e["c"]), r=float(e["r"]), ccw=True)], None)
                q.raw = q.polygon(0.05)
                F = [dict(w) for w in E]
                i, j = ((k - 2) % n, k % n) if side is E[k - 2] else (k % n, (k - 2) % n)
                F[j].update({w: far[w] for w in ("c", "r") if w in far})
                F[i][x] = F[j][y] = X
                F = [w for q_, w in enumerate(F) if q_ != k - 1 and not (along and q_ == j)]
                w = L2.Loop(F, None)
                w.raw = w.polygon(0.05)
                block, bump, old = (md.CrossSection([z.polygon(0.05)]) for z in (w, q, f["loops"][0]))
                if (bump - old).area() > 0.1 or (old ^ (block + bump)).area() < old.area() - 0.5:
                    continue                      # the full circle would show elsewhere
                E, k = F, k - 1
                more.append(q)
                break
        if more:
            found = True
            w = L2.Loop(E, None)
            w.raw = w.polygon(0.05)
            g["loops"] = [w] + f["loops"][1:]
            out += [dict(f, op="join", loops=[q], on_face=False, name="Extrude Join") for q in more]
    if not found:
        return None
    for g in out:
        if "of" in g:
            g["of"] = [index.get(id(q), q) for q in g["of"]]
        if g["type"] in ("fillet", "chamfer"):
            g["edges"] = [dict(e) for e in g["edges"]]
    # holes and cuts through the bumps come after them already: blocks precede their cuts
    rename(out)
    hosts(out)
    return out


def evened(feats):
    """Roundings of nearly the same size were meant to be the same, and neighbours of one size are one feature."""
    B = [f for f in feats if f["type"] in ("fillet", "chamfer") and "variable" not in f and f["size"] == f["size2"]]
    left = sorted(B, key=lambda f: -len(f["edges"]))
    while left:
        z = left[0]["size"]
        same = [f for f in left if (f["type"], f.get("body")) == (left[0]["type"], left[0].get("body")) and abs(f["size"] - z) < min(0.05, 0.02 + 0.06 * z) + 1e-6]
        n = np.array([len(f["edges"]) for f in same], float)
        mean = float((np.array([f["size"] for f in same]) * n).sum() / n.sum())
        size = z if len(same) < 2 else round(float(nice(mean, 0.015 + 0.03 * mean)), 3)
        for f in same:
            f["size"] = f["size2"] = size
        left = [f for f in left if all(f is not q for q in same)]
    out = []
    for f in feats:
        p = out[-1] if out else None
        if p and any(f is q for q in B) and any(p is q for q in B) and not f.get("first") and not p.get("first") and \
                (p["type"], p["size"], p.get("body"), p.get("solo")) == (f["type"], f["size"], f.get("body"), f.get("solo")):
            p["edges"], p["vertical"] = p["edges"] + f["edges"], p["vertical"] and f["vertical"]
        else:
            out.append(f)
    return out


def rename_blends(feats):
    """Names for blends found late."""
    seen = {}
    for f in feats:
        if f["type"] in ("fillet", "chamfer"):
            base = "Variable Fillet" if "variable" in f else "%s %g" % (f["type"].capitalize(), round(f["size"], 3))
            seen[base] = seen.get(base, 0) + 1
            f["name"] = base if seen[base] == 1 else "%s (%d)" % (base, seen[base])


def rename(feats):
    n = {}
    for f in feats:
        base = f["name"].split(" (")[0]
        n[base] = n.get(base, 0) + 1
        f["name"] = base if n[base] == 1 else "%s (%d)" % (base, n[base])


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, (np.floating, float)):
        return round(float(x), 10)                # a direction with six digits is 0.0003 mm off at 300 mm
    if isinstance(x, np.integer):
        return int(x)
    return bool(x) if isinstance(x, np.bool_) else x


def serialise(feats):
    from .loops import seat
    index, out = {}, []
    for f in feats:
        for q in [*f.get("loops", ()), *f.get("loops2", ()), *f.get("path_loops", ()), *(x for k in f.get("mids", ()) for x in k["loops"])]:
            for e in q.ents:
                if e["t"] == "arc":               # Fusion bends a sketch whose arcs do not end on their circles
                    seat(e)
        g = {k: v for k, v in f.items() if k not in ("loops", "loops2", "path_loops", "mids", "piece", "residual", "after", "of")}
        g["id"] = len(out)
        index[id(f)] = g["id"]
        if "path_loops" in f:
            g["path_sketch"] = constrain.plan(f["path_loops"])
        if f["type"] in SKETCHED or f["type"] == "sweep" and "loops" in f:
            g["sketch"] = constrain.plan(f["loops"])
            if f.get("mark"):                     # nobody dimensions letters, and solving them takes longer than all the rest
                g["sketch"] = dict(g["sketch"], constraints=[], dims=[])
                g["light"] = True
        if "mids" in f:
            g["mids"] = [dict(plane=q["plane"], sketch=constrain.plan(q["loops"])) for q in f["mids"]]
        if "loops2" in f:
            g["sketch2"] = constrain.plan(f["loops2"])
        if "swing" in f:                          # sections of a blade: many, and nothing to dimension in them
            for q in [g["sketch"], g["sketch2"]] + [k["sketch"] for k in g.get("mids", [])]:
                q["constraints"], q["dims"] = [], []
        if f["type"] == "hole":
            from .mesh import frame
            n = np.array(f["dir"])
            a = n * np.sign(n[np.abs(n).argmax()])
            u, v = frame(a)
            P = np.array(f["points"])
            o = a * (P[0] @ a)
            g["plane"] = dict(n=a, u=u, v=v, o=o, offset=float(P[0] @ a))
            g["sketch"] = constrain.plan([], np.c_[(P - o) @ u, (P - o) @ v])
        if "of" in f:
            if any(id(q) not in index for q in f["of"]):         # Fusion would repeat something else than was measured
                raise ValueError("%s repeats a step that is not in the history" % f.get("name", f["type"]))
            g["of"] = [index[id(q)] for q in f["of"]]
        out.append(plain(g))
    return out


def convert(path, unit_name="mm", align=True, max_angle=31.0, limit=0.1, log=lambda s: None):
    """-> (recipe dict, aligned Mesh, raw feature list)"""
    m, warnings = load(path, unit_name)
    log("%d triangles, %.4g x %.4g x %.4g mm" % (len(m.F), *(m.V.max(0) - m.V.min(0))))
    R = alignment(m) if align else None
    if R is not None:
        c = (m.V.min(0) + m.V.max(0)) / 2
        m = Mesh((m.V - c) @ R.T + c, m.F)
        warnings.append("the part was tilted, so it was rotated square to the axes")
    parts = separate(m)
    about = [(round(np.log(max(p.volume, 1e-9)) / 0.01), round(np.log(float(p.area.sum())) / 0.01)) for p in parts]
    # a whole machine may well have a hundred bodies, half of them in pairs; thousands are scraps and no bodies
    if len(parts) < 2 or len(set(about)) > 150:
        return thorough(m, path, unit_name, max_angle, limit, R, warnings, log, BUDGET)[:3]
    # every body gets a search of its own: what suits one may not suit the next
    end, out, known, solved = time.time() + 1.3 * BUDGET, [], [], []

    def recipe(p):
        def make(feats, dev, ok):
            for f in feats:
                f.setdefault("name", semantics.called(f))
            q = dict(out[-1][0], features=serialise(feats), deviation=dict(dev, volume=round(p.volume, 3)), complete=ok, unexplained=[], alternatives=[],
                     bodies=1, cost=round(float(retell.cost(feats, p.volume)), 1), slivers=0, longest=0)
            return plain(q)
        return make
    alike = lambda i, j: max(abs(a - b) for a, b in zip(about[i], about[j])) <= 1       # copies and mirror images need no time of their own
    lost = []
    for k, p in enumerate(parts):
        size = (len(p.F), round(p.volume, 2), round(float(p.area.sum()), 2))
        ahead = [i for i in range(k, len(parts)) if not any(alike(i, j) for j in range(k, i))]
        hint = next((h for q, h in known if q == size), None)
        log("body %d of %d: %d triangles" % (k + 1, len(parts), len(p.F)))
        # the mirror image or a copy of one that is done, perhaps with a small difference?
        same, key = None, None
        for q, i in solved:
            try:
                t = twins.twin(out[i][0], q, p, i, limit, recipe(p))
            except (RuntimeError, ValueError, IndexError, np.linalg.LinAlgError) as e:
                log("  not compared with body %d (%s)" % (i + 1, e))
                continue
            if t:                                 # as alike as possible, and best where a plain mirror will do
                c = t["features"][0]
                rank = len(t["features"]), bool(c["mirror"] and c["move"]), bool(c["mirror"])
                if key is None or rank < key:
                    same, key = t, rank
                if rank <= (1, False, True):
                    break
        if same:
            c = same["features"][0]
            log("  %s of body %d%s" % ("mirror image" if c["mirror"] else "copy", c["source"] + 1,
                                       ", with %d changes" % (len(same["features"]) - 1) if len(same["features"]) > 1 else ""))
        if same:
            solved.append((p, len(out)))
            out.append((same, [], float(p.area.sum())))
            continue
        if any(alike(k, i) for i in lost) and time.time() > end - 40:
            log("  like one that has no history")
            continue
        share = max(40 + min(60, len(p.F) / 2000), (end - time.time()) / len(ahead) * (1.5 if len(ahead) > 1 else 1))
        try:
            rec, _, feats, way = thorough(p, path, unit_name, max_angle, limit, R, warnings, log, share, hint)
        except (RuntimeError, ValueError, IndexError) as e:
            log("body %d has no history (%s)" % (k + 1, e))
            lost.append(k)
            continue
        if not rec["features"] or not rec["deviation"]:
            log("  nothing recognised")
            continue
        known.append((size, way))
        solved.append((p, len(out)))
        out.append((rec, feats, float(p.area.sum())))
    if not out:
        raise RuntimeError("no history found for any of the %d bodies" % len(parts))
    others = [r["alternatives"] for r, _, _ in out]
    rec = together([r for r, _, _ in out], m, len(parts), [a for _, _, a in out])
    rec["alternatives"] = [together([o[k] if k < len(o) else r for o, (r, _, _) in zip(others, out)], m, len(parts), [a for _, _, a in out])
                           for k in range(min(3, max(map(len, others), default=0)))]
    return rec, m, [f for _, feats, _ in out for f in feats]


def solids(m):
    """How many bodies there are; a hollow shut in on all sides is not one"""
    comp = m.components()
    if not comp.max():
        return 1
    T = m.V[m.F] - m.V.mean(0)
    return int((np.bincount(comp, np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2]))) > 0).sum())


def separate(m):
    """The bodies of a file, each with the voids inside it."""
    comp = m.components()
    shells_ = []
    for i in range(comp.max() + 1):
        used, inv = np.unique(m.F[comp == i], return_inverse=True)
        shells_.append(Mesh(m.V[used], inv.reshape(-1, 3)))
    solids, voids = [s for s in shells_ if s.volume > 0], [s for s in shells_ if s.volume <= 0]
    if len(solids) < 2:
        return [m]
    solids.sort(key=lambda s: -s.volume)
    mine = [[s] for s in solids]
    for v in voids:
        home = [k for k, s in enumerate(solids) if (v.V.min(0) > s.V.min(0) - 1e-6).all() and (v.V.max(0) < s.V.max(0) + 1e-6).all()]
        if home:
            mine[min(home, key=lambda k: solids[k].volume)].append(v)
    out = []
    for g in mine:
        n = np.cumsum([0] + [len(s.V) for s in g])
        out.append(Mesh(np.vstack([s.V for s in g]), np.vstack([s.F + k for s, k in zip(g, n)])))
    return out


def together(recs, m, bodies, weight):
    """The recipes of single bodies as one."""
    feats, names = [], {}
    for b, r in enumerate(recs):
        n = len(feats)
        for f in r["features"]:
            f = dict(f, id=f["id"] + n, body=b)
            if "of" in f:
                f["of"] = [i + n for i in f["of"]]
            if "edges" in f:
                f["edges"] = [dict(e, host=e["host"] + n) if e.get("host") is not None else e for e in f["edges"]]
            base = re.sub(r" \(\d+\)$", "", f["name"])
            names[base] = names.get(base, 0) + 1
            f["name"] = base if names[base] == 1 else "%s (%d)" % (base, names[base])
            feats.append(f)
    D = [r["deviation"] or dict(max=9e9, mean=9.0, within=0.0, spots=[], volume=0) for r in recs]
    w = np.array(weight) / max(sum(weight), float(m.area.sum()))        # a body that is missing is wrong all over
    dev = dict(max=max(d["max"] for d in D), mean=round(float(w @ [d["mean"] for d in D]), 5), within=round(float(w @ [d["within"] for d in D]), 4),
               limit=D[0].get("limit"), spots=[q for d in D for q in d["spots"]][:8], volume=round(sum(d.get("volume", 0) for d in D), 3),
               absurd=round(float(w @ [d.get("absurd", 0.0) for d in D]), 2))
    first = recs[0]
    seen = [r.get("faces") for r in recs]         # a copy has none of its own
    faced = dict(part=sum(q["part"] for q in seen), made=sum(q["made"] for q in seen), edges=sum(q["edges"] for q in seen),
                 pieces=max(q["pieces"] for q in seen), first=min(q["first"] for q in seen)) if all(seen) else None
    return dict(first, features=feats, bodies=len(recs), faces=faced, deviation=dev, complete=all(r["complete"] for r in recs) and len(recs) == bodies,
                source=dict(first["source"], triangles=len(m.F), volume=round(m.volume, 3), area=round(float(m.area.sum()), 3),
                            bbox=[m.V.min(0).tolist(), m.V.max(0).tolist()]),
                unexplained=[u for r in recs for u in r["unexplained"]], cost=round(sum(r.get("cost", 0) for r in recs), 1),
                slivers=sum(r.get("slivers", 0) for r in recs), longest=max(r.get("longest", 0) for r in recs),
                warnings=list(dict.fromkeys(x for r in recs for x in r["warnings"])) + ["one body could not be explained"] * (len(recs) < bodies), alternatives=[])


def kind(way):
    """The method of a way of telling a part, without what is done before and after it"""
    return way[0].strip("|=!@~")


def pooled(args, results, picks, patience, log):
    """The puzzle once more, with the steps of every history found so far to choose from, from several starts at once"""
    known = sorted((r for r in results if r is not None and r[0]["deviation"]), key=lambda r: rate(r[0], args[4]))
    # the best ones first, and then lofts, which the puzzle cannot draw itself: there may not be time for all of them
    lofted = [r for r in known[3:] if any(f["type"] == "loft" for f in r[2])][:4]
    feats = [r[2] for r in known[:3] + lofted + [r for r in known[3:14] if not any(r is q for q in lofted)]]
    for side in (True, False):                    # a few of the halves, and a few of the others
        feats += [r[2] for r in [r for r in known if halves.doubled(r[2]) == side][:3] if not any(r[2] is q for q in feats)]
    if any(map(halves.doubled, feats)):           # the better ones of both kinds go on first
        ahead = halves.doubled(known[0][2])
        picks = [w for q, k in picks for w in ([("|" + q, k), (q, k)] if ahead else [(q, k), ("|" + q, k)])]
    if not feats or solids(args[0]) > 1 or patience < 25:
        return []
    m = copy.copy(args[0])
    m.pool, m.end = feats, time.time() + 0.72 * patience     # the rest is for its roundings
    out = [(w, r) for w, r in zip(picks, search((m, *args[1:]), picks, patience)) if r is not None]
    if out:
        w, r = min(out, key=lambda x: rate(x[1][0], args[4]))
        log("pieced together from %d histories: %d features, %.1f%% right" % (len(feats), len(r[0]["features"]), 100 * (r[0]["deviation"] or dict(within=0))["within"]))
    return out


WHOLE = "relief", "blades", "rods", "hull", "story"            # these look for something that is not there in a half, or halve it themselves
PIECED = [("puzzle", 4), ("more", 0), ("=puzzle", 1), ("more", 1), ("puzzle", 3), ("puzzle", 2), ("=puzzle", 3), ("puzzle", 7)]


def much_alike(a, b):
    """Two histories Fusion would make the same of: as many steps of each kind, and as right"""
    from collections import Counter
    kinds = lambda r: Counter((f["type"], f.get("op")) for f in r["features"] if f["type"] not in ("fillet", "chamfer"))
    off = lambda r: (r["deviation"] or dict(within=0))["within"]
    return abs(off(a) - off(b)) < 0.004 and sum(((kinds(a) - kinds(b)) + (kinds(b) - kinds(a))).values()) <= 1


def redrawn(feats, tol):
    """Sketches that stray from the outline they were drawn after, or take many curves for it, are drawn once more"""
    from . import curves
    for f in feats:
        if f["type"] != "extrude":
            continue
        for i, q in enumerate(f["loops"]):
            if q.raw is None or len(q.raw) < 8 or len(q.ents) < 2 and q.ents[0]["t"] != "spline":
                continue
            P = np.asarray(q.raw, float)
            off = curves.two_way(q, P)            # sharp corners that are rounded by a fillet later are meant to be off
            if not 0.045 < off < 0.4 and len(q.ents) < 14 or any(b["type"] in ("fillet", "chamfer") and b.get("vertical") for b in feats) and off >= 0.045:
                continue
            new = curves.drawn(P, tol, 0.03)
            if new is not None and curves.price(new) <= curves.price(q) + (1.5 if off > 0.045 else -2) and np.sign(new.area) == np.sign(q.area):
                f["loops"][i] = new


def round_bar(r):
    """Does this history start with a circle led along a line, and is the part mostly that? (r: result of attempt())"""
    f = next((f for f in r[2] if f["type"] not in ("fillet", "chamfer")), None)
    return bool(f and f["type"] == "sweep" and "diameter" in f and (r[0]["deviation"] or {}).get("within", 0) > 0.6)


def by_coverage(items, deviation, preference, peak=0.0, reverse=False):
    """The best history comes first: what it covers, less the points for an absurd shape. Only what is within 0.3 points of the
    best one counts as equal, and there the shorter one wins. Measured from the best of all attempts: pairwise comparisons can
    drift at every step."""
    def coverage(x):
        dev = deviation(x) or {}
        return dev.get("within", 0.) - dev.get("absurd", 0.) / 100
    peak = max(peak, max(map(coverage, items), default=0.))
    ordered = sorted(items, key=preference, reverse=reverse)
    return sorted(ordered, key=lambda x: peak - coverage(x) > .003 + 1e-12)


def histories(items, preference=lambda x: x[:2], peak=0.0):
    return by_coverage(items, lambda x: x[2][0]["deviation"], preference, peak)


def perfect(rec):
    """Right everywhere, and with about as many faces as the part has: nothing is left to look for"""
    return bool(rec["complete"]) and absurd(rec) <= 3


HURRY = False


def thorough(m, path, unit_name, max_angle, limit, R, warnings, log, budget, hint=None):
    """As much time as the part needs (STL2F3D_PATIENT=1, see cli.py), or one search of this many seconds. Every further round has
    twice the time and starts from all that was found before; the last one is the second in a row that brought nothing."""
    global HURRY
    patient = os.environ.get("STL2F3D_PATIENT") == "1" and not HURRY
    past, best, idle, begun = dict(round=0, kept=[], settled=set(), poor=set()), None, 0, time.time()
    old = os.environ.get("STL2F3D_THINK")
    points = lambda r: rate(r[0], limit)[0] if r else 9e9
    try:
        while True:
            before, tries = points(best), past["round"]
            try:
                got = best_history(m, path, unit_name, max_angle, limit, R, warnings, log, budget, hint if not tries else None, past)
                if points(got) < points(best):
                    best = got
            except KeyboardInterrupt:             # somebody has seen enough: what there is counts
                if best is None:
                    raise
                log("stopped; the best so far it is")
                HURRY = True                      # other bodies of the same file get one search each
                break
            except (RuntimeError, ValueError, IndexError):
                # a body that is missing is worse than one that took longer: that much also without being asked for patience
                if best is None and (budget >= 4 * BUDGET if patient else tries or budget >= 0.5 * BUDGET):
                    raise
            if best is not None and (not patient or perfect(best[0])):
                break
            if best is not None:
                idle = 0 if before - points(best) > max(0.3, 0.02 * before) else idle + 1
                if idle > 1:
                    log("going on no longer helps")
                    break
            budget = min(budget * (2 if patient else 3), max(budget, 4 * BUDGET))
            log("so far %s after %d min, up to %d min more" % ("%.1f%% right, %s faces of %s," % (100 * (best[0]["deviation"] or dict(within=0))["within"],
                *((best[0].get("faces") or {}).get(k, "?") for k in ("made", "part"))) if best else "nothing", (time.time() - begun) / 60, np.ceil(budget / 60)))
            past["round"] += 1
            os.environ["STL2F3D_THINK"] = str(int(max(budget, BUDGET)))        # the workers read it: with more time every way goes deeper
    finally:
        if old is None:
            os.environ.pop("STL2F3D_THINK", None)
        else:
            os.environ["STL2F3D_THINK"] = old
    return best


def best_history(m, path, unit_name, max_angle, limit, R, warnings, log, budget, hint=None, past=None):
    """The best history of one body. If it is made for printing in one continuous line, with hair-thin slits that lead the
    nozzle inside: that of the same body without them, and the slits cut at the end."""
    from . import slits
    try:
        got = slits.all_closed(m, max(1e-3, 2e-5 * m.diag))
    except (ValueError, RuntimeError, IndexError, MemoryError, np.linalg.LinAlgError):
        got = None
    if got is None:
        return _history(m, path, unit_name, max_angle, limit, R, warnings, log, budget, hint, past)
    body, cuts, whole = *got, m
    log("%d hair-thin slits, as for printing in vase mode: they are cut last" % len(cuts))
    m = body
    rec, _, feats, won = _history(m, path, unit_name, max_angle, limit, R, warnings, log, budget, hint, past)
    return with_slits(rec, whole, feats, cuts, limit), whole, feats + cuts, won


def with_slits(rec, m, feats, cuts, limit):
    """Append the printing cuts and measure the resulting history."""
    # (the one without them is where the next round goes on)
    rec = dict(rec, warnings=list(rec["warnings"]), alternatives=[dict(r) for r in rec.get("alternatives", [])])
    k = sum(f["type"] == "extrude" for f in cuts)

    for n, f in enumerate(cuts, 1):
        base = "Slit" if f["type"] == "extrude" else "Slits"
        f["name"] = base + (" (%d)" % n if n > 1 else "")

    late = serialise(cuts)

    for r in [rec] + rec.get("alternatives", []):
        n = len(r["features"])

        more = [
            dict(
                f,
                id=f["id"] + n,
                **({"of": [q + n for q in f["of"]]}
                   if "of" in f else {})
            )
            for f in late
        ]

        r["features"] = r["features"] + more
        r["slits"] = k
        r["cost"] = round(r.get("cost", n) + 0.3 * k, 1)

        # The previous measurement belongs to the uncut blank.
        r["complete"] = False
        r["deviation"] = None

        r["source"] = dict(
            r["source"],
            triangles=len(m.F),
            volume=round(m.volume, 3),
            area=round(float(m.area.sum()), 3),
            bbox=[m.V.min(0).tolist(), m.V.max(0).tolist()],
        )

    try:
        B = verify.simulate(feats + cuts, rec["bodies"])

        if not B:
            raise ValueError("the slit cuts left no body")

        whole = B[0]
        for b in B[1:]:
            whole = whole + b

        g = whole.to_mesh64()
        if not len(g.tri_verts):
            raise ValueError("the slit cuts left an empty mesh")

        N = Mesh(
            np.asarray(g.vert_properties)[:, :3],
            np.asarray(g.tri_verts).astype(int)
        )

        dev = verify.compare(
            m, N, verify.thread_zone(rec),
            unrounded.CutBack(N, feats),
            limit=limit
        )

        rec["deviation"] = plain(
            dict(dev, volume=round(whole.volume(), 3))
        )
        rec["complete"] = bool(
            dev["max"] <= limit and not rec["unexplained"]
        )

    except (ValueError, RuntimeError, IndexError,
            MemoryError, np.linalg.LinAlgError) as e:
        rec["warnings"].append(
            "the slits could not be checked: %s" % e
        )

    return rec


def _history(m, path, unit_name, max_angle, limit, R, warnings, log, budget, hint=None, past=None):
    """Try several ways of explaining one body -> (recipe, mesh, raw features, the way that won). past: what earlier rounds have
    found (kept), and the ways that had all the time they wanted (settled): they would only say the same again"""
    past = past or dict(round=0, kept=[], settled=set(), poor=set())
    again, settled = past["round"], past["settled"]
    t0 = time.time()
    args = (prepared(m, limit), path, unit_name, max_angle, limit, R, list(warnings))
    if not hasattr(m, "mirror"):                  # drawn as one half, most likely, and mirrored
        m.mirror = halves.plane(m.ready[2] if hasattr(m, "ready") else m) if len(m.F) > 60 and solids(m) == 1 else None
        if m.mirror:
            log("the same on both sides of a plane: normal %s, %g mm from the origin" % (np.round(m.mirror[0], 4).tolist(), round(m.mirror[1], 3)))
            m.one_side = halves.half(m, *m.mirror)                     # once for all the ways that begin with one half of it
            if m.one_side:
                prepared(m.one_side, limit)
        bare_of_details(m, log)

    def both_sides(ways, after):
        """The ways of telling the part, and from the one named `after` on each of them for one half of it as well. What is plain is
        seen at once in the whole, and no half should get in the way of that"""
        k = next((i + 1 for i, w in enumerate(ways) if w[0] == after), 0)
        half = [("|" + q, p) for q, p in ways if q[0] != "!" and q not in WHOLE] if m.mirror else []
        late = [x for w in zip(half, ways[k:]) for x in w] + half[len(ways) - k:] + ways[k + len(half):]
        return list(dict.fromkeys(ways[:k] + late))
    if hint:                                      # what worked for its twin
        r = quiet(*args, *hint)
        if r is not None and not rate(r[0], limit)[1]:
            r[0].setdefault("alternatives", [])
            return r[0], r[1], r[2], hint
    # the best history found when the time is up is the one that counts
    left = lambda want: max(5, min(want, t0 + budget - time.time()))
    tried, done = set(), []                       # done: other histories that were worked out on the way
    if rods.likely(m) and not again:              # round bars: swept, most likely, and that is quick to see
        ways = [("hand", 3), ("=hand", 3)] + [("|hand", 3), ("|puzzle", 0)] * bool(m.mirror)
        both = [(rate(r[0], limit), k, r) for k, r in enumerate(search(args, ways, left(0.4 * budget))) if r is not None and round_bar(r)]
        both = [x for x in both if (x[2][0]["deviation"] or {}).get("within", 0) > 0.88]        # else the others are looked at as well
        if both and min(both, key=lambda x: x[:2])[0][2]:         # nearly right: the exact way takes longer, and may be
            ways.append(("first", 0))
            both += [(rate(r[0], limit), len(ways) - 1, r) for r in search(args, ways[-1:], left(180)) if r is not None and (round_bar(r) or not rate(r[0], limit)[2])]
        if both and max((x[2][0]["deviation"] or {}).get("within", 0) for x in both) < 0.97:      # the bars are, but much else is not
            past["kept"] += [(x[2], ways[x[1]]) for x in both]
            both = []
        if both:
            both = histories(both)
            _, k, best = both[0]
            best[0]["alternatives"] = best[0].get("alternatives", []) + [x[2][0] for x in both[1:]]
            for o in best[0]["alternatives"]:
                o.pop("alternatives", None)
            log("round bars, swept along their lines")
            return best[0], best[1], best[2], ways[k]
        tried = set(ways)
    if toothed.likely(m) and not again:           # gears, belt pulleys, sprockets: the wheel first, then its teeth
        known = toothed.standard(m)               # a ring of equal notches may be simpler to tell as one outline
        ways = [("@first", 0), ("@hand", 0), ("@=first", 0), ("@hand", 2), ("@divide", 0), ("@hand", 1)] if known else [("@first", 0), ("first", 0), ("@hand", 0), ("relief", 0)]
        both = histories([(rate(r[0], limit), k, r) for k, r in enumerate(search(args, ways, left(0.5 * budget))) if r is not None])
        if both and ((both[0][2][0]["deviation"] or {}).get("within", 0) > 0.9 if known else not both[0][0][2]):
            _, k, best = both[0]
            best[0]["alternatives"] = best[0].get("alternatives", []) + [x[2][0] for x in both[1:4]]
            for o in best[0]["alternatives"]:
                o.pop("alternatives", None)
            for f in best[2]:
                if "wheel" in f:
                    log("a toothed wheel: %s" % f["wheel"]["note"])
            return best[0], best[1], best[2], ways[k]
    try:
        if len(m.F) > 400:                        # many small faces: mostly roundings, or a skin that no sketch explains
            # those that see at once whether they are any use come early: most are done with a part in a second or two, and the one that
            # stays with it is likely the right one. Behind them those that always find something, and take their time
            ways = [("relief", 0), ("blades", 0), ("rods", 0), ("hull", 0), ("hand", 3), ("hand", 4),
                    ("puzzle", 0), ("first", 0), ("hand", 0), ("puzzle", 1), ("wing", 0), ("puzzle", 5), ("hull", 1), ("=puzzle", 0), ("hand", 1),
                    ("shell", 5), ("shell", 3), ("wing", 2), ("=first", 0), ("=hand", 0), ("hand", 2), ("=hand", 1), ("=story", 0), ("shell", 0)] + [("!first", 0)] * (len(m.F) > THIN)
            if free_form(m) > 0.3:                # mostly skin: sketches of it only come close, lofts are likely the answer
                # a skin with a hollow, walls as they are, and a Shell: which of them it is only shows once they are made
                lofts = [("shell", 5), ("shell", 3), ("shell", 8), ("wing", 0), ("shell", 9), ("shell", 14), ("shell", 0), ("wing", 2)]
                ways = ways[:4] + lofts[:3] + [("puzzle", 0), ("hand", 0)] + lofts[3:] + ways[4:]
            ways = list(dict.fromkeys(ways))
            # a part with a few faces is soon told as it is: halves of it only take the time of the exact ways
            hard = bool(m.mirror) and faces.of_part(m.ready[2] if hasattr(m, "ready") else m) > (24 if free_form(m) > 0.3 else 40)
            ways = [w for w in (both_sides(ways, "hull" if free_form(m) > 0.3 else "first") if hard else ways) if w not in tried and w not in settled]
            tried |= set(ways)
            both = [(rate(r[0], limit), k, r) for k, r in enumerate(search(args, ways, left((0.66 if len(m.F) > THIN else 0.6) * budget), settled)) if r is not None]
            for r, w in past["kept"]:
                ways.append(w)
                both.append((rate(r[0], limit), len(ways) - 1, r))
            if not both:
                raise RuntimeError("no history found in time; this looks like a sculpted shape")
            share, turn = 0.22, 0
            while min(x[0] for x in both)[1] and left(share * budget) > 25:        # not there yet: put the best steps of all together
                # (other picks are other starting points; the price of a step goes by pick % 3)
                was = min(x[0] for x in both)[0]
                for w, r in pooled(args, [x[2] for x in both], [(q, k + 12 * again + 48 * turn) for q, k in PIECED], left(share * budget), log):
                    both.append((rate(r[0], limit), len(ways), r))
                    ways.append(w)
                now = min(x[0] for x in both)[0]
                # as long as that leads on, and much is still missing, it is the best thing to do with the time
                if was - now < max(0.5, 0.01 * was) or now < 12:
                    break
                turn += 1
            _, k, first = histories(both)[0]
            start = ways[k]
            done = [x for x in both if x[2] is not first]
        else:
            first, start = attempt(*args, "first", 0, None, log), ("first", 0)
            if first is None:
                raise RuntimeError("nothing but cuts")
            done = [(rate(r[0], limit), 0, r) for r, _ in past["kept"]]
    except Exception as e:                        # try the others before giving up
        ways = [("divide", 0), ("repair", 0), ("first", 1), ("fair", 0), ("first~", 0)]
        found = [(rate(r[0], limit), k, r) for k, r in enumerate(search(args, ways, left(120))) if r is not None]
        if not found:
            raise
        log("the first history failed (%s: %s)" % (type(e).__name__, e))
        _, k, first = histories(found)[0]
        done = [x for x in found if x[2] is not first]
        start = ways[k]
    good = lambda x: (x[2][0]["deviation"] or {}).get("within", 0.) - (x[2][0]["deviation"] or {}).get("absurd", 0.) / 100
    peak = max(map(good, done), default=0.)
    took = time.time() - t0
    # are the points of this file only roughly on their surfaces?
    if rate(first[0], limit)[2] and start == ("first", 0):
        ways = [("first~", 0), ("first~~", 0)]
        near = [(rate(first[0], limit), -1, first)] + [(rate(r[0], limit), k, r) for k, r in enumerate(search(args, ways, left(60 + 4 * took))) if r is not None]
        # everything that follows is looked at as loosely: that has to be worth it, not a matter of a few hundredths
        prefer = lambda r: (r[0][0] + (0.8 + 0.4 * r[1] if r[1] >= 0 else 0), r[1])
        _, k, first = histories(near, prefer, peak)[0]
        peak = max(peak, max(map(good, near)))
        start = ways[k] if k >= 0 else start
        if k >= 0:
            log("the points of this file are up to %g mm off its surfaces" % SLACK[k + 1])
    soft = start[0][len(start[0].rstrip("~")):]
    found, more = [(rate(first[0], limit), 0, first)], []
    patched = sum(bool(f.get("residual")) for f in first[2]) >= 3      # it fits, but only with a lot of patching
    clumsy = found[0][0][0] > 5 * STEP and any(f["type"] == "loft" for f in first[2])       # right, but two plain steps may do instead
    if found[0][0][1] or patched or clumsy:
        # Not there yet: work out other complete histories (another build direction, or leftovers
        # treated differently), check each one like the first, and keep the best.
        more = [("divide", 0), ("divide", 1), ("first", 1), ("first", 2), ("repair", 0), ("repair", 1), ("both", 0),
                ("both", 1), ("divide", 2), ("fair", 0), ("fair", 1), ("even", 0), ("air", 0), ("air", 1)]
        far = (first[0]["deviation"] or {}).get("within", 0) < 0.97
        if (first[0]["deviation"] or {}).get("within", 0) < 0.5:     # sculpted, most likely: a quick second look only
            more = [("divide", 0), ("fair", 0), ("first", 1)] if start[0].lstrip("|") not in SKINS or kind(start) == "puzzle" else []
        elif not found[0][0][2] and not patched:  # right, only not pretty
            more = [("divide", 0), ("first", 1), ("fair", 0), ("even", 0)]
        more = [(q, k) for q, k in more if (k < first[4] or start[0] == "=story") and (k or start[0] == "=story" or first[3] or q in ("divide", "fair", "even", "air"))]
        more = [(q + soft, k) for q, k in more]
        if start[0].lstrip("|") not in SKINS or kind(start) == "puzzle" or not found[0][0][2]:        # (right, with lofts: then it may well be plain)
            more += [("story", 0), ("story", 1), ("story", 2)]
        steps = [("puzzle", 0), ("=puzzle", 0), ("puzzle", 1), ("puzzle", 5), ("hand", 4), ("hand", 0), ("=first", 0), ("=hand", 0), ("hand", 1), ("hand", 2), ("hand", 3), ("=hand", 1), ("=hand", 2)]
        rest, more = more, steps + more           # step by step, as a person would
        if far:                                   # also without its roundings; what helps most often goes first
            skins = [("wing", 0), ("wing", 2), ("rods", 0), ("blades", 0), ("shell", 5), ("shell", 3), ("shell", 14), ("shell", 9), ("shell", 0)]
            more = [("=story", 0), ("divide" + soft, 0), ("=first", 0)] + skins + [("=divide", 0), ("story", 0), ("first" + soft, 1), ("=story", 1), ("==story", 0),
                    ("story", 1), ("==first", 0), ("repair" + soft, 0), ("==divide", 0), ("=story", 2)] + rest
            more = steps + [("=divide", 0)] + more
        if m.mirror and far:
            more = both_sides(more, "puzzle")
        more = [w for w in dict.fromkeys(more) if w not in tried and w != start and w not in settled and w not in past["poor"]]
        for k, r in enumerate(search(args, more, left(max(0.6 * budget, 90) if far else min(240, 90 + 8 * took)), settled)):
            if r is not None:
                found.append((rate(r[0], limit), k + 1, r))
                # a plain reading of a part that is nothing of the kind: with more time it will not be one either
                if kind(more[k]) not in SKINS and found[-1][0][0] > 2 * min(x[0] for x in found)[0] + 20:
                    past["poor"].add(more[k])
                log("alternative %s/%d: %d features, off by %s mm" % (*more[k], len(r[0]["features"]), (r[0]["deviation"] or {}).get("max")))
        if min(x[0] for x in found)[1] and len(found) + len(done) > 1:
            for w, r in pooled(args, [x[2] for x in found + done], [(q, k + 4 + 12 * again) for q, k in PIECED], left(0.2 * budget), log):
                more.append(w)
                found.append((rate(r[0], limit), len(more), r))
    found = histories(found, peak=peak)
    best = found[0][2][0]
    k = found[0][1]
    if kind(start if not k else more[k - 1]) not in SKINS and time.time() < t0 + budget - 30 and (best["slivers"] or best["longest"] > 13 or len(best["features"]) > 9 or patched):
        # correct, but would a person tell it like this?
        way = start if not k else more[k - 1]
        right = not found[0][0][2] and not found[0][0][1]
        for t, r in enumerate(search(args, [(*way, t) for t in range(3)], left(min(40, 20 + 3 * took) if right else min(240, 90 + 8 * took)))):
            if r is not None:
                found.append((rate(r[0], limit), 100 + t, r))
                log("told differently (%d): %d features, off by %s mm" % (t, len(r[0]["features"]), (r[0]["deviation"] or {}).get("max")))
        found = histories(found, peak=peak)
    every = {id(x[2]): x[2] for x in sorted(found + done, key=lambda x: x[0]) if x[2][0]["deviation"]}
    past["kept"] = [(r, (r[0].get("way") or "puzzle", 0)) for r in list(every.values())[:14]]
    rec, m, feats = found[0][2][:3]
    k = found[0][1]
    won = (start if not k else more[k - 1]) if k < 100 else (*way, k - 100)
    spare = found[1:3] + [x for x in found[3:] if x[1] == 0]        # the plain first one stays in reach
    spare += sorted((x for x in done if x[2][0]["deviation"] and not any(x[2] is q[2] for q in spare)), key=lambda x: x[0])[:3]
    rec["alternatives"] = rec.get("alternatives", [])
    for x in spare:                               # the pieced ones often come to the same from several starts
        if not any(much_alike(x[2][0], o) for o in [rec] + rec["alternatives"]):
            rec["alternatives"].append(x[2][0])
    for o in rec["alternatives"]:
        o.pop("alternatives", None)
    return rec, m, feats, won


def straightened(path, unit_name, R):
    """The mesh as convert() measured it."""
    m, _ = load(path, unit_name)
    if R is None:
        return m
    c = (m.V.min(0) + m.V.max(0)) / 2
    return Mesh((m.V - c) @ np.array(R).T + c, m.F)


STEP = 0.1                                       # points for one step; what is "plain enough" is counted in steps too


def absurd(rec):
    """Points for what nobody would draw: more faces than the part has or too few, a part glued together from many pieces or in pieces that
    do not touch, a first step that is only a scrap of it, or smaller than what is added later. And where more than a tenth of the surface is
    off, it is another part, however tidy: there every percent counts twice. What is off by half a millimetre and more is
    not inaccurate but missing: a skin that runs a little beside is worth more than one flat wall of it and nothing else."""
    f = rec.get("faces") or {}
    if not f.get("part"):
        return 0.0
    dev = rec.get("deviation") or {}
    wrong = 100 * max(0.0, 0.9 - dev.get("within", 0.0)) + 60 * (1 - dev.get("near", 1.0))
    wrong += 1.2 * np.log2(1 + max(0.0, min(dev.get("max") or 0.0, 1e3) - 0.5))          # a spike that sticks out is next to nothing of the surface, and ugly
    return round(wrong + faces.amiss(f["part"], f["made"], f.get("films", 0), f.get("edges", 0), rec.get("complete")) + 1.0 * max(0, f["pieces"] - 5) + 15 * min(2, max(0, f.get("lumps", 1) - 1)) +
                 8 * max(0.0, 0.4 - f["first"]) + 12 * max(0.0, 0.85 * f.get("biggest", 0.0) - f["first"]), 2)


def loss(within, steps, right, worst=9.0):
    """What is wrong with a history, in points: one for each percent of surface that is off, and a tenth of one for each step.
    Accuracy decides, and the length only between histories that fit about equally well, as in the published methods. One
    that is right everywhere comes first: a missing groove covers next to nothing of the surface, but the part is useless
    without it. Where nothing is further off than a third of a millimetre (worst), nothing is missing either."""
    if right:
        return min(17.9, STEP * min(steps, 55) + 0.02 * max(0, steps - 55))
    if steps > 40:                                # a long history is a bad one, but not worse than one that is a quarter wrong
        steps = 40 + 27 * (1 - np.exp((40 - steps) / 60))
    return 100 * (1 - within) + STEP * steps + (8 if worst < 0.35 and within > 0.985 else 18)


def rate(rec, limit):
    """Sort key: what is wrong with it in points, whether anything is, whether the shape is, by how much."""
    size = [f["distance"] for f in rec["features"] if f["type"] in ("extrude", "loft") and "distance" in f and "until" not in f]
    odd = sum(abs(d * 100 - round(d * 100)) > 0.11 for d in size)          # 1.99299 mm: nobody draws that
    dev = rec["deviation"] or dict(max=1e9, within=0)
    wrong = dev["max"] > limit or bool(rec["unexplained"])
    steps = rec.get("cost", len(rec["features"])) + 3 * odd
    if not wrong:                                 # of two that are right, the one that says what its round openings are: Holes
        steps += min(6, sum(f["type"] == "extrude" and f.get("op") == "cut" and all(c["t"] == "circle" for c in f["sketch"]["curves"]) for f in rec["features"]))
    odd_shape = absurd(rec)
    if "halved" in rec:                           # one half and a Mirror: where that is no better than all of it at once, all of it is plainer
        odd_shape += 0.5 + 0.5 * rec["halved"]
    return round(loss(dev["within"], steps, not wrong, dev["max"]) + odd_shape, 2), bool(wrong or odd or rec.get("slivers") or odd_shape > 3), wrong, dev["max"]


BUDGET = int(os.environ.get("STL2F3D_THINK") or 400)          # seconds for one part, all attempts together
UNTIL = float("inf")                              # when the attempt that runs in this process will be cut off


def timely(want, m):
    """No more time for one way of telling a part than is left for it: one that is cut off in the middle hands in nothing at all.
    What it finds still has to be rounded and checked, and with many triangles that takes long."""
    return min(want, max(6.0, 0.75 * (UNTIL - time.time()) - 6e-4 * len(m.F)))


LONG = max(1.0, BUDGET / 400)                     # a second look with more time takes it, too
SKINS = dict(relief=lambda r, m, tol, pick: relief.relief(r, m, tol, pick, timely(min(90 * LONG, 0.35 * BUDGET), m)),
             wing=lambda r, m, tol, pick: wings.wing(r, m, tol, pick, timely(min(300 * LONG, 0.45 * BUDGET), m)),
             shell=lambda r, m, tol, pick: shells.shell(r, m, tol, pick, timely(min(200 * LONG, 0.33 * BUDGET), m)),
             blades=lambda r, m, tol, pick: blades.impeller(r, m, tol, timely(min(200 * LONG, 0.4 * BUDGET), m)),
             rods=lambda r, m, tol, pick: rods.rods(r, m, tol, timely(min(200 * LONG, 0.33 * BUDGET), m)),
             hand=lambda r, m, tol, pick: hand.model(r, m, tol, pick, timely(min(300 * LONG, 0.4 * BUDGET), m)),
             hull=lambda r, m, tol, pick: tube_hull.tube_hull(r, m, tol, pick, timely(min(400 * LONG, 0.48 * BUDGET), m)),
             puzzle=lambda r, m, tol, pick: puzzle.model(r, m, tol, pick, timely(min(300 * LONG, 0.35 * BUDGET, r.end - time.time()), m), r.pool),
             more=lambda r, m, tol, pick: worth.more(r, m, tol, pick % 4, timely(min(300 * LONG, r.end - time.time()), m), r.pool),
             story=retell.outright)
ROUGH = "hand", "hull", "wing", "puzzle", "shell", "more"       # these come close more often than they are exact


def quiet(*a):
    """attempt() for the workers; the last argument, how to retell, may be left out"""
    try:
        return attempt(*(a + (None,))[:10], lambda s: None)
    except Exception as e:                        # one odd variant must not spoil the others (MemoryError is one as well)
        log = os.environ.get("STL2F3D_ERRORS")
        if log:                                   # but a slip in the program has to be seen: everything that was not raised on purpose
            import traceback
            at = [q for q in traceback.extract_tb(e.__traceback__) if "stl2f3d" in q.filename][-1:]
            if at and not (at[0].line or "").startswith("raise"):
                with open(log, "a", encoding="utf-8") as f:
                    f.write("%s in %s:%d (%s), variant %s/%s, %s\n" % (type(e).__name__, os.path.basename(at[0].filename), at[0].lineno, str(e)[:80], a[7], a[8], os.path.basename(str(a[1]))))
        if os.environ.get("STL2F3D_DEBUG"):
            import traceback
            print("variant %s/%s:" % (a[7], a[8]), file=sys.stderr)
            traceback.print_exc()
        return None


def bounded(share=0.12):
    """No more memory for this process than a share of what the computer has: one odd part must not bring everything
    else down. It gets a MemoryError then, like any other mistake."""
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes as w

    class Basic(ctypes.Structure):
        _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("flags", w.DWORD), ("c", ctypes.c_size_t), ("d", ctypes.c_size_t),
                    ("e", w.DWORD), ("f", ctypes.c_size_t), ("g", w.DWORD), ("h", w.DWORD)]

    class Limits(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("process", ctypes.c_size_t), ("job", ctypes.c_size_t),
                    ("peak", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]

    class Memory(ctypes.Structure):
        _fields_ = [("size", w.DWORD), ("load", w.DWORD)] + [(n, ctypes.c_uint64) for n in "abcdefg"]
    try:
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateJobObjectW.restype, k.GetCurrentProcess.restype = w.HANDLE, w.HANDLE
        m = Memory(size=ctypes.sizeof(Memory))
        k.GlobalMemoryStatusEx(ctypes.byref(m))
        q = Limits()
        q.basic.flags, q.process = 0x100, int(max(3 << 30, share * m.a))
        job = w.HANDLE(k.CreateJobObjectW(None, None))
        k.SetInformationJobObject(job, 9, ctypes.byref(q), ctypes.sizeof(q))
        k.AssignProcessToJobObject(job, w.HANDLE(k.GetCurrentProcess()))
        # somebody is waiting for this: not to be slowed down like a chore in the background
        busy = (w.ULONG * 3)(1, 1, 0)
        k.SetProcessInformation(w.HANDLE(k.GetCurrentProcess()), 4, ctypes.byref(busy), ctypes.sizeof(busy))
    except (OSError, AttributeError, ValueError):
        pass


def leave_with_parent():
    """For the workers: end when the program that started them is gone, however it went."""
    import multiprocessing
    import threading
    boss = multiprocessing.parent_process()
    if boss:
        threading.Thread(target=lambda: (boss.join(), os._exit(1)), daemon=True).start()


EARLY = None                                      # in a worker: hands over what there is so far


def errand(line, path, variant, until=float("inf")):
    """What a worker process does: one variant, and back with the result. One that takes long is handed over early, and
    once more when it is finished."""
    global EARLY, UNTIL
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is for the program that started this: it still wants what there is
    UNTIL = until
    leave_with_parent()
    bounded()
    with open(path, "rb") as fh:
        args = pickle.load(fh)
    EARLY = lambda got: line.send((False, got))
    line.send((True, quiet(*args, *variant)))
    line.close()


def search(args, variants, patience=1e9, settled=None):
    """Run the variants side by side. What is not done after `patience` seconds is left out: now and
    then one of them gets lost in a heap of slivers. Every variant has a process and a line of its own: a shared
    queue can lock up for good when a process that is using it is ended. What they all need goes into a file: handed
    over directly, every start would wait until the new process is up and has read it. settled: a set for the variants that
    were done long before their time was up, and would say the same with more of it."""
    import multiprocessing
    from multiprocessing.connection import wait

    if not variants:
        return []

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    jobs = [(*args, *v) for v in variants]
    out = [None] * len(variants)

    workers = max(
        1,
        min(
            len(jobs),
            int(os.environ.get("STL2F3D_WORKERS")
                or (os.cpu_count() or 2) // 2)
        )
    )

    ctx = multiprocessing.get_context("spawn")
    todo = list(range(len(jobs)))
    busy = {}
    lost = set()
    last = False
    started = min(len(todo), workers)

    begun = time.time()
    deadline = begun + patience

    fallback = False
    path = None

    def stop(p):
        try:
            if p.is_alive():
                p.terminate()
            p.join(2)

            if p.is_alive():
                p.kill()
                p.join(2)

            if not p.is_alive():
                p.close()

        except (OSError, ValueError, AssertionError):
            pass

    try:
        fd, path = tempfile.mkstemp(".stl2f3d")

        with os.fdopen(fd, "wb") as fh:
            pickle.dump(tuple(args), fh, pickle.HIGHEST_PROTOCOL)

        while (todo or busy) and time.time() < deadline:
            while todo and len(busy) < workers:
                if time.time() >= deadline:
                    break

                i = todo.pop(0)
                mine, theirs = ctx.Pipe(False)

                p = ctx.Process(
                    target=errand,
                    args=(theirs, path, tuple(variants[i]), begun + patience),
                    daemon=True
                )

                try:
                    p.start()
                    busy[mine] = p, i, time.time()

                except BaseException:
                    mine.close()
                    stop(p)
                    raise

                finally:
                    theirs.close()

            if not busy:
                break

            ready = wait(
                list(busy),
                max(0., deadline - time.time())
            )

            for line in ready:
                p, i, since = busy[line]
                crashed = False

                try:
                    finished, got = line.recv()

                    if got is not None:
                        old = out[i]

                        out[i] = got if old is None else by_coverage(
                            [got, old], lambda x: x[0]["deviation"], lambda x: rate(x[0], args[4]))[0]

                    if not finished:
                        continue
                    if settled is not None and time.time() - since < 0.15 * min(BUDGET, patience):
                        settled.add(tuple(variants[i]))

                except (EOFError, OSError, pickle.UnpicklingError):
                    crashed = True

                del busy[line]
                line.close()

                # The complete result is already local, or the pipe
                # is gone. No useful work remains in this process.
                try:
                    p.join(0.1)
                except (OSError, ValueError):
                    pass

                stop(p)

                if crashed and i not in lost and out[i] is None:
                    lost.add(i)
                    todo.append(i)
                    continue

                if out[i] is None and time.time() - since < 20:
                    started = max(0, started - 1)

                if out[i] is not None:
                    points, dirty, *_ = rate(out[i][0], args[4])

                    now = time.time()
                    # (the puzzle has its answer long before the others: that says nothing about how long they need)
                    if dirty and (out[i][0]["deviation"] or {}).get("within", 0) > 0.985 and out[i][0].get("way") not in ("puzzle", "|puzzle"):
                        # all but right: the others may still do better, but not for ever
                        deadline = min(deadline, now + max(90., 2.5 * (now - begun)))

                    if not dirty and variants[i][0][0] == "|":         # right, but the whole may be told as plainly
                        deadline = min(deadline, now + max(60., 3 * (now - begun)))
                    elif not dirty:

                        # the plainest way of reading it knows most about what things are for: let it finish
                        first = any(variants[q][:2] in (("first", 0), ("@first", 0)) for _, q, _ in busy.values())
                        if points < 5 * STEP:     # right, with the faces the part has and a step or two: what more could the others find
                            deadline = min(deadline, now + first * min(25., max(8., now - begun)))
                        else:
                            factor = 0.5 if points < 10 * STEP else 1.
                            deadline = min(
                                deadline,
                                now + max(15., factor * (now - begun))
                            )

            plain = any(
                variants[i][:2] in (("first", 0), ("@first", 0))
                for _, i, _ in busy.values()
            )

            # the slowest are left behind, but only if there is something good already: skins of wings and floats take long
            good = max([(r[0]["deviation"] or {}).get("within", 0) for r in out if r is not None and r[0].get("way") not in ("puzzle", "|puzzle")] or [0])
            if (not last and not plain and good >= 0.99 and
                    len(busy) + len(todo) <= started // 2):
                now = time.time()
                deadline = min(
                    deadline, now + max(20., now - begun)
                )
                last = True

    except (OSError, RuntimeError):
        fallback = time.time() - begun <= 5.

    finally:
        for line, (p, _, _) in list(busy.items()):
            try:
                line.close()
            finally:
                stop(p)

        if path is not None:
            try:
                os.remove(path)
            except OSError:
                pass

    if fallback:
        # Existing processes have already stopped.
        for i, job in enumerate(jobs):
            if time.time() >= deadline:
                break

            if out[i] is None:
                out[i] = quiet(*job)

    return out


THIN = 10000


def thinned(m, most=0.004):
    """A very fine mesh with fewer triangles: the points that stay are the original ones, and no surface moves by more
    than that. It explains itself several times faster, and the result is compared with the full one."""
    import manifold3d as md
    try:
        got = air.mesh_of(air.solid_of(m).simplify(most), max(1e-3, 1e-5 * m.diag))
    except (md.ManifoldError, ValueError, RuntimeError):
        return m
    same = got is not None and len(got.F) < 0.7 * len(m.F) and abs(got.volume - m.volume) < 2e-3 * abs(m.volume)
    return got if same and got.components().max() == m.components().max() else m


def free_form(m):
    """How much of the surface is neither flat nor upright along x, y or z (as all that is extruded would be)"""
    w = m.area / m.area.sum()
    key = np.c_[np.round(m.N, 2), np.round((m.N * m.V[m.F[:, 0]]).sum(1) / (2e-3 * m.diag))]
    inv = np.unique(key, axis=0, return_inverse=True)[1].reshape(-1)
    return float(w[(np.bincount(inv, w)[inv] <= 0.004) & (np.abs(m.N) > 0.01).all(1)].sum())


def light(m, limit=0.1):
    """The mesh to look for a history with. With too many triangles nothing is found in time, and the finest ones say no
    more about the shape: a fifth of what the result may be off is given away for it, if that is what it takes."""
    got = m
    for most in (0.004, 0.01, 0.02) if len(m.F) < 8 * THIN else (0.02,):        # (each of them takes seconds with so many)
        if most > 0.2 * limit or len(got.F) <= 2 * THIN:
            break
        got = thinned(got, most)
    return got


def prepared(m, limit):
    """What every way of telling a part needs of a large mesh, worked out once for all of them."""
    if len(m.F) > THIN and not hasattr(m, "ready"):
        true, k = rings.true(m)
        thin = light(true, limit)
        true.faces = thin.faces = faces.of_part(true)           # with fewer triangles a round face may fall into flat ones
        m.ready = true, k, thin
    return m


def bare_of_details(m, log=lambda s: None):
    """What stands on the part or is drilled into it, known once for all ways of telling it: m.sheet, the part without that, and m.details"""
    thin = m.ready[2] if hasattr(m, "ready") else m
    got = islands.bare(thin, log=log) if solids(m) == 1 else None
    if not got:
        return
    m.sheet, m.details = got[0], islands.bars(thin, got[0], time.time() + 20, log)
    if getattr(m, "one_side", None):              # what the plane cuts through is put on after the Mirror, in one piece
        here, m.across = islands.sides(m.details, *m.mirror)
        m.one_side.sheet, m.one_side.details = halves.half(m.sheet, *m.mirror), here


def one_half(m, path, unit_name, max_angle, limit, R, warnings, mode, pick, tell, log):
    """The same way, but only for one half of the part, and a Mirror at the end"""
    global EARLY
    at = getattr(m, "mirror", None)
    g = at and (getattr(m, "one_side", None) or halves.half(m, *at))
    if not g:
        return None
    full = copy.copy(m)
    full.pool, full.mirror, full.one_side, full.sheet, full.details = (), None, None, None, ()
    g = copy.copy(prepared(g, limit))
    g.halved = True                               # its faces are counted once it is whole again, see halves.whole
    g.pool, g.end = tuple(halves.single(fs) for fs in getattr(m, "pool", ()) if halves.doubled(fs)), getattr(m, "end", 9e99)
    if hasattr(full, "ready"):                    # measured against the file as it is
        full.faces = full.__dict__.pop("ready")[0].faces
    early = EARLY
    try:
        if early:
            def soon(got):
                got = halves.whole(got, full, *at, limit)
                if got:
                    early(got)
            EARLY = soon
        return halves.whole(attempt(g, path, unit_name, max_angle, limit, R, warnings, mode, pick, tell, log), full, *at, limit)
    finally:
        EARLY = early


def attempt(m, path, unit_name, max_angle, limit, R, warnings, mode, pick, tell, log):
    args = (m, path, unit_name, max_angle, limit, R, warnings, mode, pick, tell, log)
    if mode.startswith("|"):
        return one_half(*args[:7], mode[1:], pick, tell, log)
    if mode == "first" and pick == 0 and tell is None and os.getenv("STL2F3D_GRAPH") == "1":
        # Isolate any relabeling from the original history and alternate searches.
        trial = copy.copy(m)
        trial.label = None if m.label is None else m.label.copy()
        used = []
        try:
            candidate = _attempt(trial, *args[1:], graph=used)
            if not used:
                return candidate
            if candidate and candidate[0]["complete"] and candidate[0]["deviation"]["max"] <= limit:
                return candidate
            log("Graph reconstruction outside tolerance, retrying original history")
        except (ArithmeticError, ValueError, RuntimeError, IndexError, KeyError, AssertionError) as exc:
            log("Graph attempt failed, retrying original history: %s" % exc)
    return _attempt(*args)


def _attempt(m, path, unit_name, max_angle, limit, R, warnings, mode, pick, tell, log, graph=None):
    """One complete history. tell: how to look for a better way of telling it (see retell.py)."""
    warnings, upto, pool, end, halved = list(warnings), None, getattr(m, "pool", ()), getattr(m, "end", 9e99), getattr(m, "halved", False)
    sheet, details = getattr(m, "sheet", None), getattr(m, "details", ())
    if mode != "more":                            # the steps of a half say nothing about the other one
        pool = tuple(fs for fs in pool if not halves.doubled(fs))
    if pool:                                      # it must not travel back with the answer
        m = copy.copy(m)
        m.pool = ()
    whole, thin = m, None
    if hasattr(m, "ready"):                       # (that does not travel back either)
        whole = copy.copy(m)
        whole.one_side = whole.sheet = whole.details = None
        m, k, thin = whole.__dict__.pop("ready")
    else:
        m, k = rings.true(m)                      # measured against the file as it is, explained without its rounding
    exact = m
    if k:
        log("put %d rings of points back on their circles" % k)
    teeth = []
    if mode.startswith("@"):                      # as it was before its teeth were cut; those are cut at the end
        got = toothed.told(m, max(1e-3, 2e-5 * m.diag))
        if got is None:
            return None
        (m, teeth), mode, thin = got, mode[1:], None
    if mode.startswith("!"):
        mode = mode[1:]
    elif len(m.F) > (THIN if not mode.startswith("=") else 4 * THIN):
        m = thinned(m) if mode == "relief" else thin or light(m, limit)      # (a knurl is a matter of hundredths)
    if mode.startswith("="):                      # explain it without its roundings, and find those again at the end
        got = sharpen.sharpen(m, max(1e-3, 2e-5 * m.diag), mode.startswith("=="))
        if got is None:
            return None
        m, upto, mode = got[0], got[1], mode.lstrip("=")
    r = Recognizer(m, max_angle, log, mode, pick)
    r.graph_enabled = graph is not None
    r.bare, r.pool, r.end = upto is not None, pool, end
    if mode in SKINS:                             # skins lofted through outlines or led round an axis
        if solids(m) > 1:                         # these look at one body as a whole
            return None
        r.tol, r.solid_volume, r.sheet, r.details = max(1e-3, 2e-5 * m.diag), m.volume, sheet if upto is None else None, details
        feats = SKINS[mode](r, m, r.tol, pick)
        if not feats or mode == "story" and max([len(q.ents) for f in feats for q in retell.loops_of(f)] or [0]) > 50:
            return None                           # nobody draws that
        next(f for f in feats if f["type"] in ("extrude", "revolve", "loft", "sweep", "coil", "twist"))["op"] = "new"
        r.features, r.bodies = feats, 1
        r.name()
    else:
        feats = dress_up_last(r.run())
        if graph is not None and getattr(r, "graph_used", False):
            graph.append(True)
        redrawn(feats, r.tol)
    numbers.share(feats)
    if tell is not None:
        full, bodies = r.full, r.bodies
        better = retell.retell(r, m, feats, r.tol, tell)
        r.full = full
        if not better or not same_solid(feats, better, bodies, True):
            return None
        r.features = feats = better
        r.name()
        numbers.share(feats)
    blank = m if teeth else None
    bare, m = upto is not None or bool(teeth), whole
    empty = {id(f) for f in feats if f["type"] == "extrude" and max(abs(q.area) for q in f["loops"]) < 0.01}
    feats = [f for f in feats if id(f) not in empty and not (f.get("of") and all(id(q) in empty for q in f["of"]))]
    flush(feats)
    if r.bodies == 1 and any(f["type"] == "loft" for f in feats):
        feats = semantics.plain_lofts(feats, air.solid_of(m))
    feats = semantics.around(feats, lambda a, b: same_solid(a, b, r.bodies)) or feats
    merged = retell.one_sketch(feats)             # equal cuts (or bosses) in one plane are one sketch
    if len(merged) < len(feats) and same_solid(feats, merged, r.bodies, True):
        feats = merged
    if not any(f.get("op") in ("new", "join") for f in feats):
        return None                               # nothing but cuts: no body to begin with
    feats = from_a_body(feats)
    if r.bodies == 1:
        solid = air.solid_of(m)
        if solid is not None and not solid.is_empty():
            feats = manner.bare(manner.halfway(feats, solid, r.tol), abs(m.volume), solid)
            feats = manner.marks(feats, m, solid, abs(m.volume), r.tol)
    if not teeth and not any(f["type"] in ("fillet", "chamfer") for f in feats):      # those know their curves by number
        feats = bends.smooth(feats)[0]            # after everything that draws an outline anew
    if r.bodies == 1 and not teeth:
        feats = bores.drill(islands.added(feats, details, m, r.tol), m)          # no hole may be missing, however little of the surface it is
    feats = manner.as_holes(manner.in_order(feats, r.bodies), r.bodies)
    curves.lighter(feats)
    real_openings(feats, r.bodies)
    plain_feats, half = feats, semantics.mirrors(feats)
    if half and same_solid(feats, half, r.bodies):
        for f in half:
            f.setdefault("name", "Mirror")
        feats = half
    else:
        half = None
    for fs in (plain_feats, feats):
        try:
            hardware.label(fs)
        except (KeyError, ValueError, IndexError, TypeError):
            log("could not look for standard parts")
    if blank is not None and r.bodies == 1:       # the blank gets its own roundings first: afterwards its rim is in pieces
        try:
            g = verify.simulate(feats, 1)[0].to_mesh64()
            N = Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))
            more = unrounded.add(feats, blank, N, r.tol, backed(r.blend_surfs, feats))[0]
            if verify.compare(blank, N, None, unrounded.CutBack(N, more), limit=limit)["within"] >= verify.compare(blank, N, None, unrounded.CutBack(N, feats), limit=limit)["within"]:
                feats = more
                rename_blends(feats)
        except (ValueError, RuntimeError, IndexError):
            pass
        plain_feats = feats if not half else plain_feats
    plain_feats, feats = plain_feats + teeth, feats + teeth
    if half:
        rename([dict(f) for f in plain_feats])
    rename(feats)
    hosts(feats)
    feats = inner_first(feats)
    blends = backed(r.blend_surfs, feats)

    def made(feats):
        """The history without the fillets that Fusion cannot make: those excuse nothing"""
        no = [p for p, _ in tight(feats)] if r.bodies == 1 else []
        stays = lambda e: all(np.linalg.norm(np.asarray(e["p"], float) - p) > 1e-6 for p in no)
        return [dict(f, edges=[e for e in f["edges"] if stays(e)]) if f["type"] == "fillet" else f for f in feats] if no else feats

    def told(feats, dev, ok):
        """The recipe for these features"""
        out = dict(format="stl2f3d-recipe", version=1, generator=__version__, units="mm", name=os.path.splitext(os.path.basename(path))[0],
                   source=dict(triangles=len(m.F), volume=round(m.volume, 3), area=round(float(m.area.sum()), 3),
                               bbox=[m.V.min(0).tolist(), m.V.max(0).tolist()], unit=unit_name),
                   rotation=None if R is None else R.tolist(), bodies=r.bodies, features=serialise(feats),
                   unexplained=r.unexplained, deviation=dev, complete=ok, warnings=warnings)
        if r.bodies == 1 and os.getenv("STL2F3D_GRAPH") == "1":
            from .bevels import finish_bevels
            # Serialisation shares edge lists with the search. Keep alternatives independent.
            for feature in out["features"]:
                if feature["type"] == "chamfer":
                    feature["edges"] = list(feature["edges"])
            finish_bevels(m, out["features"])
            from .pockets import pockets, align_loft
            out["features"] = pockets(out["features"])
            for f in out["features"]:
                align_loft(f)
            manner.limit_chains(out["features"])
            from .seats import seats, extend_slopes, bridge_rims
            out["features"] = seats(out["features"], m)
            out["features"] = extend_slopes(out["features"], m)
            bridge_rims(out["features"], m)
        if dev and N is not None and r.bodies == 1 and not halved:
            out["faces"] = faces.shape(exact, N, whole, feats)
            out["deviation"] = dict(dev, absurd=absurd(out))
        out["cost"], out["slivers"] = round(float(retell.cost(feats, m.volume)), 1), sum(retell.sliver(f, m.volume) for f in feats)
        out["way"] = mode
        out["longest"] = max([len(q.ents) for f in feats for q in retell.loops_of(f)] or [0])
        return plain(out)

    def blended(feats):
        """What the fillets and chamfers do. Those made before the teeth were cut: to the body as it was then"""
        fs = made(feats)
        k = next((i for i, f in enumerate(fs) if "wheel" in f), 0)
        cut = unrounded.CutBack(N, fs[k:])
        if any(f["type"] in ("fillet", "chamfer") for f in fs[:k]):
            g = verify.simulate(fs[:k], r.bodies)[0].to_mesh64()
            cut.lines += unrounded.CutBack(Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int)), fs[:k]).lines
        return cut
    threads = [f for f in feats if f["type"] == "thread"]

    def turns(P):
        """Points on threads"""
        ok = np.zeros(len(P), bool)
        for t in threads:
            a, c = np.array(t["axis"]), np.array(t["point"])
            z = P @ a
            rho = np.linalg.norm(np.cross(P - c, a), axis=1)
            ok |= (z > t["z0"] - .1) & (z < t["z1"] + .1) & (rho < t["major"] / 2 + .1) & (rho > t["minor"] / 2 - .1)
        return ok
    dev = N = None
    try:
        import manifold3d as md
        B = verify.simulate(feats, r.bodies)
        if not B:
            raise ValueError("no features were recognised; this looks like a sculpted or scanned shape")
        whole = B[0]
        for b in B[1:]:
            whole = whole + b
        g = whole.to_mesh64()
        if len(g.tri_verts):
            N = Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))
            if r.bodies == 1 and not teeth and os.getenv("STL2F3D_GRAPH") == "1":
                from .endplane import refine
                try:
                    feats, whole, N = refine(m, feats, r, whole, N, log)
                except (ValueError, ArithmeticError, RuntimeError, IndexError) as exc:
                    log("Keeping the flat end after plane comparison: %s" % exc)
            cut = blended(feats)
            dev = verify.compare(m, N, turns, cut, limit=limit)
            dev["volume"] = round(whole.volume(), 3)
            # a region nobody claimed is still fine if the rebuilt part (or a blend) covers it
            left = lambda V, cut: (~turns(V) & (cut(V, verify.closest(V, N)[0], False) > limit)).any()
            r.unexplained = [q for q in r.unexplained if "V" not in q or left(q["V"], cut)]
            if dev["within"] > (0.5 if bare or mode in ROUGH else 0.85 if mode == "story" else 0.97) and r.bodies == 1 and not threads:
                sharp = feats
                if EARLY and mode in ROUGH:      # finding the roundings can take long: this much is safe
                    EARLY((told(feats, dev, bool(dev["max"] <= limit and not r.unexplained)), m, feats, r.doubt, r.choices))
                feats, more = unrounded.add(sharp, exact, N, r.tol, blends, upto)
                if more and mode in ROUGH:       # on a shape that is only roughly right some are no roundings but errors: all, or the main ones?
                    def value(fs):
                        got = verify.compare(m, N, turns, blended(fs), limit=limit)
                        return loss(got["within"], retell.cost(fs, m.volume), got["max"] <= limit)
                    few = unrounded.add(sharp, exact, N, r.tol, blends, upto, 0.3)
                    if value(few[0]) < value(feats):
                        feats, more = few
                if more:
                    log("%d rounded or bevelled edge%s had been overlooked" % (len(more), "s" * (len(more) > 1)))
                    cut = blended(feats)          # measured again in any case: they may have made it worse
                    dev = dict(verify.compare(m, N, turns, cut, limit=limit), volume=dev["volume"])
                    r.unexplained = [q for q in r.unexplained if "V" not in q or left(q["V"], cut)]
                    rename_blends(feats)
                    hosts(feats)
                    feats = inner_first(feats)
    except (ValueError, RuntimeError) as e:
        warnings.append("could not simulate the result: %s" % e)
    before = [(f["size"], f["size2"]) for f in feats if f["type"] in ("fillet", "chamfer")]
    feats = evened(feats)
    k = max((i for i, f in enumerate(feats) if f["type"] not in ("fillet", "chamfer")), default=-1) + 1
    feats = feats[:k] + sorted(feats[k:], key=lambda f: (not f.get("inner"), not f.get("first"), -max(f["size"], f["size2"])))       # the big ones first: small ones run along them
    rename_blends(feats)
    if dev and N is not None and before != [(f["size"], f["size2"]) for f in feats if f["type"] in ("fillet", "chamfer")]:
        dev = dict(verify.compare(m, N, turns, blended(feats), limit=limit), volume=dev["volume"])
    drawn = manner.into_sketch(feats) if dev and N is not None and not teeth else None
    if drawn:                                     # corners of an outline belong into its sketch, not into forty fillets
        old = N, feats, dev, whole
        try:
            rename_blends(drawn)
            g = verify.simulate(drawn, r.bodies)
            whole = g[0]
            for b in g[1:]:
                whole = whole + b
            g = whole.to_mesh64()
            N = Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))
            feats = manner.still_there(drawn, N)
            rename_blends(feats)
            hosts(feats)
            now = dict(verify.compare(m, N, turns, blended(feats), limit=limit), volume=round(whole.volume(), 3))
            if now["within"] < dev["within"] - 0.004 or dev["max"] <= limit < now["max"]:
                N, feats, dev, whole = old
            else:
                log("%d roundings drawn into the sketches" % (sum(len(f.get("edges", [])) for f in old[1]) - sum(len(f.get("edges", [])) for f in feats)))
                dev = now
        except (ValueError, RuntimeError, IndexError, KeyError) as e:
            log("the roundings stay as they are (%s)" % e)
            N, feats, dev, whole = old
    for q in r.unexplained:
        q.pop("V", None)
    ok = bool(dev and dev["max"] <= limit and not r.unexplained)
    recipe = told(feats, dev, ok)
    close = ok or bool(dev and dev["within"] > 0.99)
    other = [q for q in (bites(feats) if ok else None, bumps(feats) if close else None, ledges(feats, m) if close else None) if q]
    extra = recipe["cost"] - float(retell.cost(feats, m.volume))
    if other:
        recipe["alternatives"] = [dict(recipe, features=serialise(q), cost=round(float(retell.cost(q, m.volume)) + extra, 1), remedy=True) for q in other]
    if half and ok:                               # the same part without the mirror, should Fusion object
        flat = [dict(f) for f in plain_feats]
        index = {id(a): b for a, b in zip(plain_feats, flat)}
        for f in flat:
            if "of" in f:
                f["of"] = [index.get(id(q), q) for q in f["of"]]
        rename(flat)
        hosts(flat)
        recipe["alternatives"] = recipe.get("alternatives", []) + [dict(recipe, alternatives=[], features=serialise(flat), cost=round(float(retell.cost(flat, m.volume)) + extra, 1))]
    return recipe, m, feats, r.doubt, r.choices


def describe(rec):
    """Readable feature tree."""
    out = ["%s: %d features, %d bod%s" % (rec["name"], len(rec["features"]), rec["bodies"], "y" if rec["bodies"] == 1 else "ies")]
    for f in rec["features"]:
        k, t = f["type"], ""
        if k == "extrude":
            c = [q["t"] for q in f["sketch"]["curves"] if not q.get("construction")]
            t = "%s, sketch of %s, %g mm" % (f["op"], " + ".join("%d %s%s" % (c.count(x), x, "s" * (c.count(x) > 1))
                                                               for x in dict.fromkeys(c)), round(f["distance"], 3))
            t += ", taper %g deg" % f["taper"] if f.get("taper") else ""
            t = re.sub(r"[\d.e+-]+ mm$", "up to a sloping face", t) if "until" in f else t
        elif k == "hole":
            t = "%d x D%g, %s" % (len(f["points"]), f["diameter"], "through" if f["through"] else "%g deep" % f["depth"])
            if "layout" in f:
                t += ", %s layout" % f["layout"]["kind"]
        elif k in ("fillet", "chamfer"):
            t = "%d edge%s" % (len(f["edges"]), "s" * (len(f["edges"]) > 1))
        elif k == "copy":
            t = "%s body %d%s" % ("mirror image of" if f["mirror"] else "copy of", f["source"] + 1, ", moved" if f["mirror"] and f["move"] else "")
        elif k == "shell":
            t = "%g mm walls" % f["thickness"]
        elif k == "pattern_rect":
            t = " x ".join("%d at %g mm" % (d["count"], d["spacing"]) for d in f["directions"])
        elif k == "pattern_circ":
            t = "%d %s" % (f["count"], "over %g deg" % f["angle"] if "angle" in f else "around")
        elif k == "thread":
            t = "%s, %g long" % ("internal" if f["internal"] else "external", f["length"])
        elif k == "coil":
            t = "D%g, pitch %g, %g turns" % (f["diameter"], f["pitch"], f["turns"])
        elif k == "sweep":
            t = "D%g along %d segments" % (f["diameter"], len(f["path"])) if "diameter" in f else \
                "%s, profile of %d curves along %d" % (f["op"], len(f["sketch"]["curves"]), len((f.get("path_sketch") or {}).get("curves", f.get("path", []))))
        elif k == "mirror":
            t = "the whole body, joined" if f.get("whole") else "%d feature%s" % (len(f["of"]), "s" * (len(f["of"]) > 1))
        elif k == "twist":
            t = "%s, %g mm turning %g deg" % (f["op"], round(f["distance"], 3), f["angle"])
        elif k in ("revolve", "loft"):
            t = "%s, %d curves" % (f["op"], len(f["sketch"]["curves"]))
        out.append("  %2d. %-22s %-13s %s" % (f["id"] + 1, f["name"], k, t))
    d = rec["deviation"]
    if d:
        out.append("  check: max deviation %.3f mm, %.1f%% of samples within %g mm" % (d["max"], 100 * d["within"], d["limit"]))
    for w in rec["warnings"]:
        out.append("  note: " + w)
    for q in rec["unexplained"]:
        out.append("  NOT EXPLAINED: %s area of %.1f mm2 near (%s)" % (q["kind"], q["area"], ", ".join("%.1f" % v for v in q["center"])))
    if d and d["max"] > d["limit"]:
        out += ["  MISMATCH near (%s)" % ", ".join("%g" % v for v in p) for p in d["spots"][:4]]
    return "\n".join(out)


if __name__ == "__main__":                        # used by the command line to convert several files side by side
    import json
    import sys
    path, out, unit_, square, angle, lim = sys.argv[1:7]
    bounded(0.2)
    r = convert(path, unit_, square == "1", float(angle), float(lim), log=lambda s: print(s, flush=True))[0]
    with open(out, "w", encoding="utf8") as fh:
        json.dump(r, fh)
