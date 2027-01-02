"""Most things people make are the same on the left and on the right. Nobody draws both sides: one half, and then Fusion's Mirror.

So where a part has a mirror plane, every way of telling a part is tried on one half of it as well (a "|" before its name, see
convert.attempt). That half has half the steps, and its skin is open to lofts that could not get round the ridge in the middle."""
import numpy as np

from . import air
from .mesh import Mesh, frame

ALIKE = 0.9                                       # so much of the surface has to have its like on the other side; what has not is made last
trace = lambda *a: None


def flip(X, n, off):
    """Points on the other side of the plane"""
    X = np.asarray(X, float)
    return X - 2 * ((X @ n) - off)[..., None] * n


def share(X, m, n, off, near=0.1):
    """How much of these points has the surface where it ought to be on the other side"""
    from .verify import closest
    return float((closest(flip(X, n, off), m, 0.5)[0] < near).mean())


def settled(X, m, n, off, rounds=5):
    """The same plane, turned and moved until both sides lie on each other as well as they can"""
    from .verify import closest
    for k in range(rounds):
        R = flip(X, n, off)
        d, t = closest(R, m, 4.0)
        ok = d < (3.0 if k < 2 else 0.5)
        if ok.sum() < 50:
            return n, off
        x, r, N = X[ok], R[ok], m.N[t[ok]]
        gap = ((r - m.V[m.F[t[ok], 0]]) * N).sum(1)
        u, v = frame(n)
        h = (x @ n - off)[:, None]
        J = np.c_[[((-2 * ((x @ e)[:, None] * n + h * e)) * N).sum(1) for e in (u, v)] + [2 * (N @ n)]].T
        step = np.linalg.lstsq(J, -gap, rcond=None)[0]
        n = n + step[0] * u + step[1] * v
        off = (off + step[2]) / np.linalg.norm(n)
        n = n / np.linalg.norm(n)
        if np.abs(step).max() < 1e-7:
            break
    return n, float(off)


def planes(m, many=1500):
    """The mirror planes of a part: [(share of it that is alike, normal, offset)], the best one first"""
    from .verify import sample
    X, _ = sample(m, many, np.random.default_rng(11))
    C, w = m.V[m.F].mean(1), m.area / m.area.sum()
    c = w @ C                                     # a mirror plane goes through the middle of the surface
    ds = list(np.eye(3)) + [(np.eye(3)[i] + s * np.eye(3)[j]) / np.sqrt(2) for i, j in ((0, 1), (1, 2), (0, 2)) for s in (1, -1)]
    ds += [e for e in np.linalg.eigh(((C - c) * w[:, None]).T @ (C - c))[1].T if max(abs(e @ d) for d in ds) < 0.99999]
    found = []
    for d in ds:
        if share(X[:250], m, d, c @ d, 0.5) < 0.35:
            continue
        n, off = settled(X[:800], m, d, float(c @ d))
        k = int(np.abs(n).argmax())
        n, off = (n, off) if n[k] > 0 else (-n, -off)
        v = share(X, m, n, off)
        for e in np.eye(3):                       # exactly upright, if that is just as good
            if 0 < 1 - n @ e < 1e-5:
                _, o = settled(X[:1], m, e, off, 0)
                o = float(off + (n - e) @ -c)
                for z in (round(o, 2), round(o, 3), o):
                    if share(X, m, e, z) >= v - 2e-3:
                        n, off = e.copy(), float(z)
                        break
        v = share(X, m, n, off)
        if v >= ALIKE and not any(n @ q > 0.9999 and abs(off - o) < 0.05 for _, q, o in found):
            found.append((v, n, off))
    return sorted(found, key=lambda x: -x[0])


def plane(m):
    """The plane to mirror one half of this part in: (normal, offset), or None. Of several that are as good the one that cuts through
    the least: both halves hang together there"""
    from . import turned
    from .hand import mesh
    from .shells import lumps
    try:
        if turned.axis(m, 0.6):                   # a Revolve has both sides at once
            return None
        got = planes(m)
        b = air.solid_of(m)
        if not got or lumps(b) != 1:
            return None
        best = None
        for v, n, off in got:
            half = b.trim_by_plane(n.tolist(), float(off))
            if v < got[0][0] - 0.005 or lumps(half) != 1 or not 0.4 < half.volume() / b.volume() < 0.6:
                continue
            M = mesh(half)
            cut = M.area[(M.N @ n < -0.99999) & (np.abs(M.V[M.F].mean(1) @ n - off) < 1e-4)].sum()
            if best is None or cut < best[0]:
                best = float(cut), n, off
    except (ValueError, RuntimeError, IndexError, np.linalg.LinAlgError):
        return None
    return (best[1], best[2]) if best else None


def half(m, n, off):
    """One side of the part, closed with a flat face in the plane, as a mesh of its own"""
    b = air.solid_of(m).trim_by_plane(np.asarray(n, float).tolist(), float(off))
    parts = sorted(b.decompose(), key=lambda q: -q.volume())
    g = air.mesh_of(parts[0], max(1e-3, 2e-5 * m.diag))
    return g if g is not None and len(g.F) > 3 else None


def cut_in_two(feats, n, off):
    """How many round walls of a half end in the plane with their middle in it: holes and posts that anybody would have drawn whole"""
    got = set()
    for f in feats:
        if f["type"] not in ("extrude", "revolve") or "plane" not in f:
            continue
        pl = f["plane"]
        E, o = np.array([pl["u"], pl["v"]], float), np.asarray(pl["o"], float)
        if f["type"] == "extrude" and abs(np.asarray(pl["n"], float) @ n) > 1e-6:
            continue
        for q in f.get("loops", ()):
            for e in q.ents:
                if e["t"] == "arc" and abs((o + np.asarray(e["c"], float) @ E) @ n - off) < 0.02 and min(abs((o + np.asarray(e[k], float) @ E) @ n - off) for k in "ab") < 0.02:
                    got.add((id(f), round(float(e["r"]), 2)))
    return len(got)


def step(feats, n, off):
    """Fusion's Mirror of the body as it is then, joined to it"""
    u, v = frame(np.asarray(n, float))
    t = lambda w: [float(x) for x in w]
    return dict(type="mirror", op="pattern", whole=True, body=0, name="Mirror", of=[f for f in feats if f["type"] not in ("fillet", "chamfer")],
                plane=dict(n=t(n), u=t(u), v=t(v), o=t(np.asarray(n) * off), offset=round(float(off), 7)))


def doubled(feats):
    """Is this the history of one half, mirrored?"""
    return bool(feats) and any(f["type"] == "mirror" and f.get("whole") for f in feats)


def single(feats):
    """Its steps up to the Mirror"""
    k = next(i for i, f in enumerate(feats) if f["type"] == "mirror" and f.get("whole"))
    return feats[:k]


def other_side(f, n, off):
    """A fillet or chamfer as the Mirror copies it: where its edges are on the other side"""
    at = lambda p: flip(np.asarray(p, float), n, off).tolist()
    return dict(f, edges=[dict(e, p=at(e["p"]), **({"along": [at(p) for p in e["along"]]} if e.get("along") else {})) for e in f["edges"]])


def whole(got, m, n, off, limit):
    """The history of a half made into one of the part: the Mirror at its end, and measured against all of it"""
    from . import bores, convert, faces, islands, manner, retell, unrounded, verify
    if got is None or got[0]["bodies"] != 1 or not got[0].get("deviation"):
        return None
    rec, _, feats, *rest = got
    last = step(feats, n, off)
    told = list(feats) + [last]
    # what lies in the plane itself is cut in two in each half, and comes after the Mirror
    more = bores.drill(islands.added(told, getattr(m, "across", ()), m, max(1e-3, 2e-5 * m.diag)), m)[len(told):]
    if more:
        told = manner.as_holes(told + more)
        more = told[-len(more):]
        names = {f.get("name") for f in feats}
        for f in more:
            base = "Hole D%g" % round(f["diameter"], 2) if f["type"] == "hole" else "Extrude Cut" if f["op"] == "cut" else "Extrude Join"
            f["name"] = next(x for x in [base] + ["%s (%d)" % (base, k) for k in range(2, 999)] if x not in names)
            names.add(f["name"])
    B = verify.simulate(told, 1)
    if not B or B[0].is_empty():
        return None
    g = B[0].to_mesh64()
    N = Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))
    cut = unrounded.CutBack(N, told + [other_side(f, n, off) for f in feats if f["type"] in ("fillet", "chamfer")])
    dev = dict(verify.compare(m, N, None, cut, limit=limit), volume=round(B[0].volume(), 3))
    ids = [i for i, f in enumerate(rec["features"]) if f["type"] not in ("fillet", "chamfer")]
    one = convert.plain(dict({k: v for k, v in last.items() if k != "of"}, id=len(rec["features"]), of=ids))
    rec = {k: v for k, v in rec.items() if k != "alternatives"}
    late = [dict(f, id=len(rec["features"]) + 1 + i) for i, f in enumerate(convert.serialise(more))]
    rec.update(features=rec["features"] + [one] + late, complete=bool(dev["max"] <= limit and not rec["unexplained"]),
               cost=round(rec.get("cost", 0) + 0.6 + (float(retell.cost(more, m.volume)) if more else 0), 1),
               way="|" + (rec.get("way") or ""), deviation=dev,
               source=dict(rec["source"], triangles=len(m.F), volume=round(m.volume, 3), area=round(float(m.area.sum()), 3), bbox=[m.V.min(0).tolist(), m.V.max(0).tolist()]))
    rec["halved"] = cut_in_two(feats, np.asarray(n, float), off)
    rec["faces"] = faces.shape(m, N, B[0], told)
    rec["deviation"] = dict(dev, absurd=convert.absurd(rec))
    return (convert.plain(rec), m, told, *rest)
