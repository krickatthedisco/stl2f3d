"""Does every step earn the faces it makes? A loft that grazes another one, or a sketch of a hundred lines that mends a film of a few
hundredths, puts next to nothing right and leaves dozens of slivers: then the history is better off without it."""
import time
import numpy as np
from . import faces
from .mesh import Mesh


def points(within, made, films, part, steps):
    """What is wrong with a history that is right on so much of the surface, and has so many faces and films (see convert.absurd and loss)"""
    return 100 * (1 - within) + 100 * max(0.0, 0.9 - within) + faces.amiss(part, made, films) + 0.1 * steps


def earned(feats, m, until, near=0.1, n=900, log=lambda *a: None):
    """The history without the steps that cost more faces than they are worth"""
    from .verify import closest, sample, simulate
    P, _ = sample(m, n, np.random.default_rng(3))
    part, tiny = m.faces if hasattr(m, "faces") else faces.of_part(m), faces.small(m)
    kinds = ("fillet", "chamfer")

    def judge(fs, k=0):
        """With the first k steps as they are: the body they make is known already"""
        try:                                      # (lofts only roughly: as many faces and films, in half the time)
            H = (simulate(fs[k:], 1, start=[before[k]], rough=True) if k and k < len(before) else simulate(fs, 1, rough=True))[0]
        except (ValueError, RuntimeError, IndexError, KeyError):
            return None
        if H.is_empty():
            return None
        g = H.to_mesh64()
        M = Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))
        Q, _ = sample(M, n, np.random.default_rng(3))
        right = 0.5 * float((closest(P, M)[0] < near).mean() + (closest(Q, m)[0] < near).mean())
        made, films = faces.told(faces.areas(M, H), tiny)
        # (holes and roundings are still to come: a step less is no better because what is left in pieces has as many faces as the part)
        return points(right, max(made, part), films, part, len(fs)), made, right, films
    if len(feats) < 3 or any(f["type"] in kinds or "of" in f for f in feats):
        return feats

    def bodies(fs, k):
        """The body after every number of steps; the first k of them have not changed"""
        del before[k + 1:]
        if any(f["type"] == "shell" and "normals" not in f and "general" not in f for f in fs):
            return                                # that one looks at the steps before it
        try:
            for f in fs[len(before) - 1:-1]:
                before.append(simulate([f], 1, start=before[-1:] if before[-1] is not None else None, rough=True)[0])
        except (ValueError, RuntimeError, IndexError, KeyError):
            pass
    before = [None]
    start = time.time()
    now = judge(feats)
    each = time.time() - start
    if now is None or now[1] <= faces.allowed(part) and now[3] < 9 or start + 4 * each > until:
        return feats
    log("  faces %d and %d films, part %d, right %.1f%%" % (now[1], now[3], part, 100 * now[2]))
    # the later ones first: what comes early is what the others were fitted to
    skip = set()
    bodies(feats, 0)
    while time.time() + 2 * each < until:
        best = None
        for k in range(len(feats) - 1, 0, -1):
            if id(feats[k]) in skip or feats[k]["type"] in ("shell", "hole"):
                continue
            if time.time() + each > until:
                break
            got = judge(feats[:k] + feats[k + 1:], k)
            if got is None or got[0] > now[0] + 3:          # not this one, not later either
                skip.add(id(feats[k]))
            elif got[0] < now[0] - 1 and (best is None or got[0] < best[0][0]):
                best = got, k
                if got[0] < now[0] - 8:           # no need to look any further for now
                    break
        if best is None:
            break
        now, k = best
        log("    not worth its faces:", feats[k]["type"], feats[k].get("op"), "-> %d faces, %d films, right %.1f%%" % (now[1], now[3], 100 * now[2]))
        feats = feats[:k] + feats[k + 1:]
        bodies(feats, k)
    return feats


def more(rec, m, tol, pick, patience, pool):
    """One of the best histories so far, just as it is, and then the steps it still lacks. Its roundings are found anew afterwards"""
    from .hand import Hand
    from .verify import simulate
    if patience < 15 or pick >= len(pool):
        return None
    until = time.time() + patience
    copy = {id(f): dict(f) for f in pool[pick] if f["type"] not in ("fillet", "chamfer")}
    feats = list(copy.values())
    for f in feats:
        if "of" in f:                             # a pattern repeats the copies, too
            f["of"] = [copy[id(q)] for q in f["of"] if id(q) in copy]
    if not feats or any(f["type"] in ("thread", "copy") or f.get("body") or not f.get("of", True) for f in feats):
        return None
    H = simulate(feats, 1)[0]
    h = Hand(rec, m, tol, until)
    hit = h.far(h.P, H, 0.08) < 0.08
    got = h.grow(feats, H, hit)[1]
    if len(got) <= len(feats):
        return None
    for f in got:
        f["body"] = 0
    return earned(got, m, until + 0.2 * patience)
