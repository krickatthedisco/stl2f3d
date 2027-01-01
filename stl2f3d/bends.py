"""A rounded corner is one curve, not a chain of short lines.

Where a sketch looks at a rounding a little from the side, what it sees is no exact arc, and the outline stayed as the triangles
cut it: a dozen lines, and a dozen faces where the part has one. Such a chain becomes an arc if one fits, or else a smooth curve."""
import numpy as np
from . import curves
from .loops import Loop, spline_curve

TURN = np.radians(30)                             # more than that from one line to the next is a corner somebody drew
CLOSE = 0.08                                      # mm: how far the curve may be from the lines it stands for


def chains(E):
    """Runs of at least four lines one after the other that keep bending the same way, none much longer than the others:
    [(first, how many)]"""
    n = len(E)
    if n < 5 or not all("a" in e or "pts" in e for e in E):
        return []
    line = [e["t"] == "line" for e in E]
    D = np.array([np.subtract(e["b"], e["a"]) if "a" in e else np.subtract(e["pts"][-1], e["pts"][0]) for e in E], float)
    size, way = np.hypot(*D.T), np.arctan2(D[:, 1], D[:, 0])
    turn = (np.roll(way, -1) - way + np.pi) % (2 * np.pi) - np.pi             # from each one to the next
    on = lambda i: line[i] and line[(i + 1) % n] and abs(turn[i]) < TURN and max(size[i], size[(i + 1) % n]) < 4 * min(size[i], size[(i + 1) % n])
    links = [on(i) for i in range(n)]
    if all(links):                                # all of it bends: a round thing, and those are found elsewhere
        return []
    out, start = [], next(i for i in range(n) if not links[i]) + 1
    run, sign = [], 0
    for k in range(n):
        i = (start + k) % n                       # line i, and whether it goes on into the next
        run.append(i)
        s = 0 if abs(turn[i]) < np.radians(0.5) else np.sign(turn[i])
        if links[i] and (not s or not sign or s == sign):
            sign = sign or s
            continue
        out.append(run)
        run, sign = ([i], s) if links[i] else ([], 0)      # it bends back: the next one begins with this line
    good = []
    for r in out + [run]:
        while len(r) > 3 and size[r[0]] > 2.5 * np.median(size[r[1:]]):       # a straight stretch that runs into it
            r = r[1:]
        while len(r) > 3 and size[r[-1]] > 2.5 * np.median(size[r[:-1]]):
            r = r[:-1]
        if len(r) > 3 and abs(turn[r[:-1]].sum()) > np.radians(8):
            good.append((r[0], len(r)))
    return good


def one_curve(P, close):
    """The arc or the smooth curve that these points lie on, or None"""
    for err in (0.02, 0.05, close):
        got = curves.smooth_run(P, err)
        if len(got) != 1 or got[0]["t"] == "line":
            continue
        e = dict(got[0])
        if e["t"] == "spline":
            e["pts"] = np.vstack([P[:1], np.asarray(e["pts"], float)[1:-1], P[-1:]])
            C = spline_curve(e["pts"], 16)
        else:
            e["a"], e["b"] = P[0], P[-1]
            C = Loop([e, dict(t="line", a=e["b"], b=e["a"])], None).polygon(0.05)
        fine = np.vstack([P[:-1] + t * np.diff(P, axis=0) for t in (0, 0.25, 0.5, 0.75)])
        if max(curves.outline_distance(fine, C, closed=False), curves.outline_distance(C, P, closed=False)) < close:
            return e
    return None


def curved(P, close, deep=3):
    """A chain of points as few curves. Where one does not do, it is parted where it begins to bend more, or less: there one
    arc runs into the next. Lines that are left over stay lines. -> curves, or None if nothing was won"""
    if len(P) < 5:
        return None
    e = one_curve(P, close)
    if e is not None:
        return [e]
    if not deep or len(P) < 8:
        return None
    D = np.diff(P, axis=0)
    size, way = np.hypot(*D.T), np.arctan2(D[:, 1], D[:, 0])
    bend = np.abs((np.diff(way) + np.pi) % (2 * np.pi) - np.pi) / np.maximum((size[1:] + size[:-1]) / 2, 1e-9)       # at the points 1..n-2
    jump = [abs(np.log(np.median(bend[max(0, k - 3):k]) + 1e-3) - np.log(np.median(bend[k:k + 3]) + 1e-3)) for k in range(2, len(bend) - 1)]
    if not jump:
        return None
    k = int(np.argmax(jump)) + 2
    best = None
    for c in (k, k + 1, k - 1):                   # the point between the two may belong to either
        if not 2 <= c <= len(P) - 3:
            continue
        parts = [P[:c + 1], P[c:]]
        got = [curved(q, close, deep - 1) or [dict(t="line", a=a, b=b) for a, b in zip(q[:-1], q[1:])] for q in parts]
        if best is None or len(got[0]) + len(got[1]) < len(best):
            best = got[0] + got[1]
    return best if best is not None and len(best) < 0.6 * (len(P) - 1) else None


def rounded(q, close=CLOSE):
    """The outline with its chains of lines drawn as curves, or None if there are none"""
    n, new, gone = len(q.ents), {}, set()
    for first, many in chains(q.ents):
        ids = [(first + k) % n for k in range(many)]
        if gone & set(ids):
            continue
        got = curved(np.array([q.ents[i]["a"] for i in ids] + [q.ents[ids[-1]]["b"]], float), close)
        if got:
            new[first] = got
            gone |= set(ids)
    if not new:
        return None
    out = Loop([e for i in range(n) for e in (new[i] if i in new else [] if i in gone else [dict(q.ents[i])])], None)
    out.raw = out.polygon(0.05)
    return out


def smooth(feats):
    """The same steps with every rounding in their sketches drawn as one curve -> (features, how many lines fewer)"""
    out, fewer = [], 0
    for f in feats:
        if f["type"] in ("extrude", "revolve") and not f.get("mark") and f.get("loops") and "loops2" not in f:
            got = [rounded(q) for q in f["loops"]]
            if any(got):
                fewer += sum(len(q.ents) - len(g.ents) for q, g in zip(f["loops"], got) if g)
                f = dict(f, loops=[g or q for q, g in zip(f["loops"], got)])
        out.append(f)
    return out, fewer
