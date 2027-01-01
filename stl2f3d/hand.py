"""The way a person would model it: the plainest body first, then one step at a time.

Each step is the one that puts most of the surface right for the least to draw: a straight cut or boss along some
face, a hole, or a Shell. When the best one left is not worth its trouble, that is the end. Few plain steps that are
nearly right are worth more than many that chase the last tenth."""
import time
from types import SimpleNamespace

import numpy as np
from . import air, eased, faces, hollow, manner, rods, shells, turned, unrounded
from .loops import Loop
from .mesh import Mesh, area2, frame
from .overshoot import overshoot
from .retell import Teller, cost, parts, shadow, ways

NEAR = 0.08                                       # mm; a point this close to the model counts as right
POINT = 0.3                                       # points for one unit of cost, as in convert.loss
trace = lambda *a: None


def mesh(b):
    g = b.to_mesh64()
    return Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))


def light(b):
    """The same body with fewer triangles, where it has a great many: a difference of 0.004 mm at most. With more than a quarter of a
    million that takes longer than it ever saves"""
    if not 5000 < b.num_tri() < 250000:
        return b
    q = b.simplify(0.004)
    return b if q.is_empty() or abs(q.volume() - b.volume()) > 1e-3 * abs(b.volume()) else q


def flats(m, most=4, least=0.04):
    """Which way the largest flat faces look"""
    key = np.round(m.N * np.sign(m.N[np.arange(len(m.N)), np.abs(m.N).argmax(1)])[:, None], 3)
    U, k = np.unique(key, axis=0, return_inverse=True)
    w = np.bincount(k.reshape(-1), m.area)
    return [U[i] / np.linalg.norm(U[i]) for i in np.argsort(-w)[:most] if w[i] > least * w.sum()]


class Hand:
    def __init__(self, rec, m, tol, until):
        self.m, self.tol, self.until, self.nets, self.rims, self.keep = m, tol, until, {}, None, None
        self.turn = None                          # the axis a turned part was made about
        self.axis = None                          # the axis most of its round faces share; () if there is none
        self.skin = None                          # the part a few hundredths thinner, and thicker
        self.others = []                          # what else the last look at it has found
        self.solid = False                        # no Shell, whatever it looks like
        self.edges = {}                           # what the part has along the edges of the bodies made so far
        self.most = 0.6 * float(np.ptp(m.V, axis=0).min()) + 0.1               # no fillet or chamfer is larger than this
        self.b, self.volume = light(air.solid_of(m)), abs(m.volume)
        self.teller = Teller(rec, m, tol)
        rng = np.random.default_rng(1)
        f = np.sort(rng.choice(len(m.F), 5000, p=m.area / m.area.sum()))
        r = np.sort(rng.random((len(f), 2)), axis=1)
        w = np.c_[r[:, 0], r[:, 1] - r[:, 0], 1 - r[:, 1]]
        self.P, self.Pf = (m.V[m.F[f]] * w[:, :, None]).sum(1), f
        # what a step costs: on a part with hundreds of faces a whole pocket covers next to nothing of the surface
        count = getattr(m, "faces", 0) or faces.of_part(m)
        self.point = POINT * min(1.0, max(0.15, 60 / max(count, 1)))
        self.ds = [d for d in np.eye(3)]
        self.ds += [d for d in ways(m, 9) if not any(abs(d @ q) > 0.9999 for q in self.ds)]

    def won(self, X, b):
        """How many of these points a new piece puts right"""
        lo, hi = np.array(b.bounding_box()).reshape(2, 3)
        return int((self.far(X[((X > lo - NEAR) & (X < hi + NEAR)).all(1)], b) < NEAR).sum())

    def astray(self, H, n=3000):
        """Points on a body where the part has nothing within half a millimetre: a strip that was left standing in the open spoils
        no point of the part's own surface, and would never be seen"""
        from .verify import closest, film, sample
        M = mesh(H)
        X, f = sample(M, n, np.random.default_rng(5))
        off = closest(X, self.m, 1.0)[0] > 0.5
        X, f = X[off], f[off]
        return X[~film(X, M.N[f], M)], n          # where two cuts only just meet, the simulation keeps a wall without any thickness

    def far(self, X, b, cap=None):
        from .verify import closest
        if b.is_empty() or not len(X):
            return np.full(len(X), 9e9)
        k = id(b)
        if k not in self.nets or self.nets[k][0] is not b:
            # what is kept to look distances up quickly takes about 350 bytes a triangle, and a process may have 3 GB
            held = sum(len(q.F) + (len(q._fine[1]) if getattr(q, "_fine", None) else 0) for _, q in self.nets.values())
            if len(self.nets) > 400 or held > 1500000:
                self.nets.clear()
            self.nets[k] = b, mesh(b)
        return closest(X, self.nets[k][1], cap)[0]

    # ------------------------------------------------------------- the first body
    def base_prisms(self, most=32):
        """Actual sections extended only through intervals they occupy."""
        from .puzzle import Puzzle             # by OpenAI's Codex

        candidates = []
        seen = set()

        for d in self.ds[:7]:
            if time.time() >= self.until:
                break

            d = np.asarray(d, float)
            d /= np.linalg.norm(d)

            u, v = frame(d)
            T = self.b.transform(
                np.c_[np.array([u, v, d]), np.zeros(3)]
            )

            z = self.m.V @ d
            flat = np.abs(self.m.N @ d) > 1 - 1e-6
            heights = z[self.m.F].mean(axis=1)

            levels = Puzzle.heights(
                heights[flat],
                self.m.area[flat],
                [float(z.min()), float(z.max())],
                most=24,
            )

            sections = []

            for lo, hi in zip(levels, levels[1:]):
                if hi - lo < 0.02:
                    sections.append(None)
                    continue

                cs = T.slice(float((lo + hi) / 2)).simplify(0.002)
                sections.append(None if cs.is_empty() else cs)

            for i, section in enumerate(sections):
                if section is None or time.time() >= self.until:
                    continue

                common = section

                for j in range(i, min(len(sections), i + 10)):
                    if time.time() >= self.until:
                        break

                    if sections[j] is None:
                        break

                    if j > i:
                        common = common ^ sections[j]

                    if common.is_empty():
                        break

                    lo = float(levels[i])
                    hi = float(levels[j + 1])

                    for cs in common.decompose():
                        if cs.area() < 0.3:
                            continue

                        key = (
                            tuple(np.round(d, 5)),
                            round(lo, 3),
                            round(hi, 3),
                            tuple(np.round(cs.bounds(), 3)),
                            round(cs.area(), 3),
                        )

                        if key in seen:
                            continue

                        seen.add(key)

                        # An intersection of sampled sections is only
                        # a proposal. Check the complete solid as well.
                        H = air.prism(cs, d, lo, hi)

                        if H.is_empty():
                            continue

                        excess = (H - self.b).volume()

                        if excess > max(
                            1e-5 * self.volume,
                            0.002 * H.volume(),
                        ):
                            continue

                        footprint = cs.area()
                        corners = sum(
                            len(shells.straight(np.asarray(p, float), 0.06))
                            for p in cs.to_polygons()
                        )

                        rank = (
                            100 * H.volume() / self.volume
                            + 12 * footprint
                            / max(self.m.area.sum(), 1e-9)
                            - 0.025 * corners
                        )

                        candidates.append((rank, cs, d, lo, hi, H))

        candidates.sort(key=lambda x: -x[0])
        return candidates[:most]

    def base(self, kind):
        """The best body of this kind to start from: (features, solid, points that are right) or None"""
        out = []
        if kind == "outline":                     # its outline from one side, pulled straight
            # what is really there between two heights, not the shadow of all of it: nothing of that has to be trimmed off again
            out = [q[1:5] for q in self.base_prisms()[:10]]
            out += [q for q in ((self.without_lofts(s, d, l0, l1), d, l0, l1) for d in self.ds[:7] for s, l0, l1 in [shadow(self.b, d)])
                    if (air.prism(*q) - self.b).volume() < 0.15 * self.volume]
        elif kind == "stretch":                   # only the part of the length over which its section stays the same
            out = [q for q in map(self.stretch, self.ds[:7]) if q]
        drawn = {}
        if kind in ("outline", "stretch"):
            bars, out = out, []
            # drawing one properly takes long: only those that put the most right (and few corners, where two are equal)
            solids = [air.prism(*q) for q in bars]
            worth = [100 * (self.far(self.P, b, NEAR) < NEAR).mean() - 0.02 * sum(len(shells.straight(np.asarray(p, float), 0.06)) for p in q[0].to_polygons())
                     for q, b in zip(bars, solids)]
            order = np.argsort(worth)[::-1]
            for q in [bars[k] for k in order[:3] if worth[k] > worth[order[0]] - 8]:
                fs = self.teller.draw(*q, "join")
                if fs:
                    out.append((fs, air.prism(*q)))
                    drawn[id(fs)] = q
        elif kind == "rods":
            got = rods.rods(self.teller.rec, self.m, self.tol, 40, True)
            out = [got] if got else []
        elif kind == "turned":                    # one profile, revolved
            got = turned.body(self.m)
            out = [got] if got else []
            self.turn = (np.array(got[0][0]["axis"]), np.array(got[0][0]["point"])) if got else None
            self.solid = bool(got)                # what is hollow in it is in the profile
        elif kind == "loft":                      # through a few outlines
            for a in sorted(self.ds[:7], key=lambda a: shells.change(self.b, a))[:2]:
                for gap in (shells.TAUT, 0.0):
                    q = self.lofted(a, gap) if time.time() < self.until else None
                    out += [q] if q else []
        rows = []
        for fs, H in out:
            hit = self.far(self.P, H, NEAR) < NEAR
            rows.append((100 * hit.mean() - self.point * cost(fs, self.volume), fs, H, hit))
            trace("  base", kind, round(rows[-1][0], 1), "right %.1f%%" % (100 * hit.mean()), [f["type"] for f in fs], "sections", sum(1 + len(f.get("mids", [])) for f in fs))
        if not rows:
            return None
        _, fs, H, hit = max(rows, key=lambda r: r[0])
        return fs, H, hit

    def without_lofts(self, s, d, l0, l1):
        """This outline without the openings that widen or lean on their way through: those are lofts, cut by themselves"""
        import manifold3d as md
        rings = [np.asarray(p, float) for p in s.to_polygons()]
        holes = [p[::-1] for p in rings if area2(p) < -1]
        if not holes or len(holes) > 16:
            return s
        for q in (air.prism([p for p in rings if area2(p) > 0], d, l0, l1) - self.b).decompose():
            mine = [p for p in holes if (air.prism([p], d, l0, l1) ^ q).volume() > 0.5 * area2(p) * (l1 - l0)]
            if len(mine) != 1 or q.volume() < 1.1 * area2(mine[0]) * (l1 - l0) or time.time() > self.until:
                continue
            if any((b ^ q).volume() > 0.9 * q.volume() and (b ^ self.b).volume() < 0.03 * b.volume() for _, b in self.lofts(d, q, True)):
                s = s + md.CrossSection([mine[0]]).offset(1e-3, md.JoinType.Miter, 2.0)
        return s

    def stretch(self, d):
        """The longest run along d with one and the same section, if it is not all of it -> (section, d, from, to)"""
        u, v = frame(d)
        t = self.b.transform(np.c_[np.array([u, v, d]), np.zeros(3)].astype(float))
        box = t.bounding_box()
        lo, hi = box[2], box[5]
        zs = lo + (hi - lo) * (np.arange(60) + 0.5) / 60
        S = [t.slice(float(z)) for z in zs]
        # a hole across it or a bore from one end does not matter: only the outside counts
        outer = lambda c: c if c.is_empty() else type(c)([p for p in c.to_polygons() if area2(np.asarray(p)) > 0])
        S = [outer(c) for c in S]

        def same(a, b):
            if a.is_empty() or b.is_empty():
                return False
            rim = sum(np.hypot(*(np.roll(p, -1, 0) - p).T).sum() for p in map(np.asarray, a.to_polygons()))
            return (a - b).area() + (b - a).area() < 0.012 * a.area() + 0.01 * rim
        best, most, i = (0, 0), 0.0, 0
        while i < len(S):
            j = i
            while j + 1 < len(S) and same(S[(i + j) // 2], S[j + 1]):
                j += 1
            size = (j - i) * S[(i + j) // 2].area()             # the bulk of it: a long bar, or a plate that is not high at all
            if j - i > 1 and size > most:
                best, most = (i, j), size
            i = j + 1
        i, j = best
        if not most or i == 0 and j == len(S) - 1:
            return None
        c = S[(i + j) // 2]
        z = np.array([self.m.V[f[0]] @ d for f in self.m.F[(np.abs(self.m.N @ d) > 0.9999) & (self.m.area > 0)]])
        w = self.m.area[(np.abs(self.m.N @ d) > 0.9999) & (self.m.area > 0)]

        def end(z0, z1):
            """Where it stops, between a height inside and one outside; a flat face close by settles it"""
            for _ in range(12):
                mid = (z0 + z1) / 2
                z0, z1 = (mid, z1) if same(c, outer(t.slice(float(mid)))) else (z0, mid)
            near = (np.abs(z - z0) < max(0.5, 0.06 * (hi - lo))) & (w > 0)
            lv = np.unique(np.round(z[near], 2))
            size = [(w[near & (np.abs(z - q) < 0.02)].sum(), q) for q in lv]
            return max(size)[1] if size and max(size)[0] > 0.04 * c.area() else z0
        a = lo if i == 0 else end(zs[i], zs[i - 1])
        b = hi if j == len(S) - 1 else end(zs[j], zs[j + 1])

        def rim(z0, way, far):
            """A plate that gets smaller only towards its face has a bevelled or rounded rim: it is drawn as thick as it
            is, and the rim cut back afterwards. -> the height of that face, or z0"""
            lv = np.unique(np.round(z[(way * (z - z0) > 0.05) & (np.abs(z - z0) < far)], 2))
            for q in sorted(lv, key=lambda q: -w[np.abs(z - q) < 0.02].sum()):
                if w[np.abs(z - q) < 0.02].sum() < 0.35 * c.area():
                    break
                C = [outer(t.slice(float(z0 + (q - way * 0.01 - z0) * f))) for f in (0.3, 0.6, 1.0)]
                big = [max(x.decompose(), key=lambda y: y.area()) if not x.is_empty() else x for x in C]
                if all(not x.is_empty() and (x - c).area() < 0.02 * c.area() and x.area() > 0.55 * c.area() for x in big) and \
                        big[0].area() >= big[1].area() >= big[2].area():
                    return float(q)
            return z0
        far = 1.5 * (b - a) + 0.5
        a, b = rim(a, -1, far) if i else a, rim(b, 1, far) if j < len(S) - 1 else b
        return (c, d, float(a), float(b)) if (b - a) * c.area() > 0.3 * self.volume else None

    def lofted(self, a, gap, b=None):
        """The outer skin along a (of the part, or of a leftover b) as one loft of few sections"""
        S = shells.Stack(self.b if b is None else b, a, 41 if b is None else 25, gap)
        t = [t for t in S.tracks if area2(t[len(t) // 2][1]) > 0]
        if not t:
            return None
        t = max(t, key=lambda t: len(t) * area2(t[len(t) // 2][1]))
        if len(t) < 0.5 * len(S.zs):
            return None
        return self.along(S, t)

    def lofts(self, a, q, plain):
        """Everything in a leftover that widens, narrows or leans on its way along a: a loft for each. They may well hang
        together, as the holes of a nozzle do where they come out: [([loft], solid)]"""
        S = whole = shells.Stack(q, a, 25, 0.0)
        out = []
        size = lambda t: sum(area2(p) for _, p in t)

        def pieces(t):                            # a crust that goes on from a rim has nothing to do with it
            out = [[]]
            for i, p in t:
                w = area2(p)
                if out[-1] and not 1 / 3 < w / max(area2(out[-1][-1][1]), 1e-9) < 3:
                    out.append([])
                if w > 0.5:
                    out[-1].append((i, p))
            return [q for q in out if len(q) > 1]
        good = lambda S: sorted((q for t in S.tracks for q in pieces(t)), key=size, reverse=True)
        step = (S.hi - S.lo) / len(S.zs)
        for t in good(whole)[:8]:
            if time.time() > self.until or size(t) * step < 0.004 * self.volume:
                break
            S = whole
            if len(t) < 10:                       # a short piece of something long: sliced more finely by itself
                if size(t) * step < 0.008 * self.volume:
                    continue
                z0, z1 = S.zs[t[0][0]] - step, S.zs[t[-1][0]] + step
                S = shells.Stack(q.trim_by_plane(np.asarray(a, float).tolist(), z0).trim_by_plane((-np.asarray(a, float)).tolist(), -z1), a, 25, 0.0)
                near = [w for w in good(S)[:6] if len(w) > 4]
                if not near:
                    continue
                m = np.asarray(t[len(t) // 2][1]).mean(0)
                t = min(near, key=lambda w: np.hypot(*(np.asarray(w[len(w) // 2][1]).mean(0) - m)) - 0.3 * np.sqrt(size(w) / len(w)))
            c = [np.append(np.asarray(p).mean(0), np.sqrt(area2(p))) for _, p in (t[0], t[-1])]
            if np.abs(c[0] - c[1]).max() < 0.05:  # straight: no need for a loft
                continue
            got = self.along(S, t, plain)
            if got:
                out.append(got)
        return out

    def along(self, S, t, plain=False):
        """A loft through one outline and what becomes of it from slice to slice: ([loft], solid) or None. Better still
        some that run straight from one sketch to the next; plain: only those"""
        i0, i1 = t[0][0], t[-1][0]
        z0 = S.lo if i0 == 0 else S.end(S.zs[i0], S.zs[i0 - 1], t[0][1])
        z1 = S.hi if i1 == len(S.zs) - 1 else S.end(S.zs[i1], S.zs[i1 + 1], t[-1][1])
        plane = lambda z: dict(n=S.a.tolist(), u=S.u.tolist(), v=S.v.tolist(), o=(S.a * z).tolist(), offset=float(z))
        fs = [shells.ruled(*run, plane, "join") for run in shells.even(S, t, z0, z1)]
        fs = [f for f in fs if f]
        rings = [q[0].ents[0] for f in fs for q in (f["loops"], f.get("loops2", f["loops"]))]
        if fs and all(e["t"] == "circle" and np.hypot(*(e["c"] - rings[0]["c"])) < 0.03 for e in rings):
            return None                           # that is turned, not lofted: see lathe
        if sum(f["distance"] for f in fs) < (0.4 if plain else 0.8) * (z1 - z0):
            if plain:
                return None
            got = S.stretches(z0, z1, dict(t), 0.08, self.until, False, 0)
            if not got:
                return None
            got = S.united([({}, f, off) for f, off in got], 0.08, self.until)
            f = max((f for _, f, _ in got), key=lambda f: f["distance"])
            f.pop("followed", None)
            for key, z in (("plane", z0), ("plane2", z1)):   # right to the ends, if it nearly gets there
                if abs(f[key]["offset"] - z) < 0.06 * (z1 - z0):
                    S.move(f, key, z)
                else:
                    f = self.tapered(S, f, key, z)
            fs = [f]
        for f in fs:
            f.update(body=0, op="join")
        from .verify import simulate
        try:
            return fs, simulate([dict(f, op="join" if k else "new") for k, f in enumerate(fs)], 1)[0]
        except (ValueError, RuntimeError, IndexError):
            return None

    @staticmethod
    def tapered(S, f, key, z):
        """What a bevel leaves runs out to nothing, and there no slice shows an outline any more. The loft goes on the way
        it went, as far as there is something to take away."""
        from .verify import simulate
        loops = "loops" if key == "plane" else "loops2"
        solid = lambda g: simulate([dict(g, body=0, op="new")], 1)[0]
        try:
            b = solid(f)
            best = (b ^ S.b).volume() - 2 * (b - S.b).volume()
            for part in (0.985, 0.93, 0.8, 0.6):
                g = dict(f, loops=list(f["loops"]), loops2=list(f["loops2"]))
                S.move(g, key, f[key]["offset"] + part * (z - f[key]["offset"]))
                if area2(g[loops][0].raw) < 1e-3:
                    continue
                b = solid(g)
                more = (b ^ S.b).volume() - 2 * (b - S.b).volume()
                if more > 1.02 * best:
                    f, best = dict(g, taper=(key, float(z))), more
                    break
        except (ValueError, RuntimeError, IndexError):
            pass
        return f

    def wider(self, fs, bar, H):
        """The same cut, drawn out into the open where it runs along a wall of the body: right on the wall its outline would
        have to be as thin as a hair where the cut begins, and Fusion would have to split hairs too. -> ([loft], solid)"""
        from .verify import simulate
        if len(fs) != 1 or fs[0]["type"] != "loft" or len(fs[0]["loops"]) != 1:
            return fs, bar
        f = dict(fs[0])
        taper = f.pop("taper", None)
        L = [f["loops"][0], *(k["loops"][0] for k in f.get("mids", [])), f["loops2"][0]]
        kinds = [[e["t"] for e in q.ents] for q in L]
        if any(k != kinds[0] for k in kinds) or not set(kinds[0]) <= {"line", "spline"} or len(kinds[0]) < 3:
            return [f], bar
        pts = lambda e: np.asarray(e["pts"] if e["t"] == "spline" else [e["a"], e["b"]], float)
        z = 0.5 * (f["plane"]["offset"] + f["plane2"]["offset"])
        base = np.array([f["plane"][k] for k in "uvn"], float)

        def out(e, sign):                         # away from the outline, at every point of the curve
            p = pts(e)
            d = np.gradient(p, axis=0)
            return sign * np.c_[d[:, 1], -d[:, 0]] / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
        sign = np.sign(area2(f["loops2"][0].raw) or 1.0) if abs(area2(f["loops2"][0].raw)) > abs(area2(f["loops"][0].raw)) else np.sign(area2(f["loops"][0].raw) or 1.0)
        free = []
        for i, k in enumerate(kinds[0]):
            E = [q.ents[i] for q in L]
            if any(len(pts(e)) != len(pts(E[0])) for e in E) or any(kinds[0][j % len(L[0].ents)] != "line" for j in (i - 1, i + 1)):
                continue
            if max(np.abs(pts(e)[[0, -1]] - pts(E[0])[[0, -1]]).max() for e in E) > 0.1:
                continue
            p = pts(E[-1])
            X = (p + 0.08 * out(E[-1], sign)) @ base[:2] + z * base[2]
            if len(p) > 1 and np.linalg.norm(np.diff(p, axis=0), axis=1).sum() > 1 and not (np.asarray(H.winding_number(np.ascontiguousarray(X))) != 0).any():
                free.append(i)
        if len(free) != 1 or len(kinds[0]) < 3:
            return [f], bar
        i, n = free[0], len(kinds[0])

        def drawn(q):
            E = [dict(e) for e in q.ents]
            e = E[i]
            p = pts(e) + 0.5 * out(e, sign)
            if e["t"] == "spline":
                e["pts"] = p
            e["a"], e["b"] = p[0], p[-1]
            E[i - 1]["b"], E[(i + 1) % n]["a"] = p[0], p[-1]
            q = Loop(E, None)
            q.raw = q.polygon(0.05)
            return q
        try:
            g = dict(f, loops=[drawn(L[0])], loops2=[drawn(L[-1])])
            if f.get("mids"):
                g["mids"] = [dict(k, loops=[drawn(q)]) for k, q in zip(f["mids"], L[1:-1])]
            if taper:                             # now it can go all the way
                key, to = taper
                a, b = ("loops", "loops2") if key == "plane" else ("loops2", "loops")
                m = g["mids"][0 if key == "plane" else -1] if g.get("mids") else dict(plane=g["plane2" if key == "plane" else "plane"], loops=g[b])
                g[a] = [shells.lean(g[a][0], g[key]["offset"], m["loops"][0], m["plane"]["offset"], to)]
                g[key] = dict(g[key], o=(base[2] * to).tolist(), offset=to)
                g["distance"] = g["plane2"]["offset"] - g["plane"]["offset"]
            new = simulate([dict(g, body=0, op="new")], 1)[0]
            off = lambda c: ((H - c) - self.b).volume() + (self.b - (H - c)).volume()
            if off(new) < 1.02 * off(bar) + 1e-3 * bar.volume():
                return [g], new
        except (ValueError, RuntimeError, IndexError, KeyError):
            pass
        return [f], bar

    # ------------------------------------------------------------- steps
    def outlines(self, q, ds, best):
        """Outlines to try as straight bars: (outline, direction, from, to). First what a leftover looks like from each
        side. If none of that is most of it, it hangs together through some thin scrap: then what stays the same over
        a stretch of its slices, which is how the ribs and knuckles on a plate show."""
        for d in ds:
            for w in (q, shells.bulk(q, d)):
                if w is not None:
                    s, l0, l1 = shadow(w, d)
                    yield s, d, l0, l1
        if best() > 0.6 or q.volume() < 0.01 * self.volume:
            return
        rows, plain = [], q.simplify(0.01)
        for d in ds[:16]:
            if time.time() > self.until:
                return
            u, v = frame(d)
            t = plain.transform(np.c_[np.array([u, v, d]), np.zeros(3)].astype(float))
            lo, hi = t.bounding_box()[2], t.bounding_box()[5]
            zs = self.heights(t, lo, hi)
            live = []                             # [outline, first slice, last slice]
            for i, z in enumerate(zs):
                for c in parts(t.slice(float(z)), 0.08):
                    if c.area() < 0.3:
                        continue
                    rim = sum(np.hypot(*(np.roll(p, -1, 0) - p).T).sum() for p in map(np.asarray, c.to_polygons()))
                    k = next((k for k in live if k[2] == i - 1 and (k[0] - c).area() + (c - k[0]).area() < 0.03 * c.area() + 0.03 * rim), None)
                    if k:
                        k[2] = i
                    else:
                        live.append([c, i, i])
            for c, i, j in live:
                if j - i < 2 and not (i == 0 and j == len(zs) - 1):
                    continue

                def end(a, b):
                    for _ in range(7):
                        z = (a + b) / 2
                        a, b = (z, b) if (t.slice(float(z)) ^ c).area() > 0.93 * c.area() else (a, z)
                    return a
                l0 = lo if i == 0 else end(zs[i], zs[i - 1])
                l1 = hi if j == len(zs) - 1 else end(zs[j], zs[j + 1])
                rows.append((c.area() * (l1 - l0), len(rows), (c, d, l0, l1)))
        rows.sort(key=lambda r: (-r[0], r[1]))
        most, said = 20 if q.volume() > 0.05 * self.volume else 12, {}
        for _, _, r in rows:                      # the biggest ones, but not all of them in one direction
            k = tuple(r[1])
            said[k] = said.get(k, 0) + 1
            if said[k] < 7:
                most -= 1
                yield r
            if most <= 0:
                break

    @staticmethod
    def heights(t, lo, hi, n=26):
        """Where to slice something: evenly, and more closely between two flats, so that no thin plate lies between two slices"""
        zs, m = lo + (hi - lo) * (np.arange(n) + 0.5) / n, mesh(t)
        flat = np.abs(m.N[:, 2]) > 0.9999
        z, k = np.unique(np.round(m.V[m.F[flat]].mean(1)[:, 2], 2), return_inverse=True)
        area = np.bincount(k.reshape(-1), m.area[flat]) if len(z) else np.zeros(0)
        big = np.sort(np.argsort(-area)[:24])
        z = z[big][area[big] > 0.01 * m.area.sum()]
        more = [a + (b - a) * np.array([0.2, 0.5, 0.8]) for a, b in zip(z, z[1:]) if 0.15 < b - a < 3 * (hi - lo) / n]
        return np.sort(np.concatenate([zs, *more]))

    def bars(self, q, op):
        """Straight bars that mend this leftover: [(outline, direction, from, to, bar)]"""
        ds = list(self.ds)
        try:
            w = mesh(q)
            ds += [d for d in ways(w, 6, 0.05) if not any(abs(d @ e) > 0.9999 for e in ds)]
            for d in flats(w):                    # a thin plate has next to no walls that would tell which way it was drawn
                if not any(abs(d @ e) > 0.9999 for e in ds):
                    ds.insert(3, d)
        except (ValueError, FloatingPointError):
            pass
        import manifold3d as md
        box = np.array(q.bounding_box()).reshape(2, 3)          # only the part round about matters here
        size = box[1] - box[0]
        reach = float(np.linalg.norm(size)) - size + 2
        round_about = lambda more: self.b ^ md.Manifold.cube((size + more).tolist()).translate((box[0] - more / 2).tolist())
        wide, tight = None, None                  # a bar along one of the axes of the world stays in the box of what it is made from
        best = 0.0
        for s, d, l0, l1 in self.outlines(q, ds, lambda: best):
            if time.time() > self.until:
                return
            e = min(0.08, 0.1 * (l1 - l0))
            if l1 - l0 < 0.02 or s.is_empty():
                continue
            s = s.simplify(4e-3)
            bar = air.prism(s, d, l0 + e, l1 - e)
            if np.abs(d).max() > 0.999999:
                near = tight = round_about(np.full(3, 2.0)) if tight is None else tight
            else:
                near = wide = round_about(reach) if wide is None else wide
            wrong = (bar ^ near) if op == "cut" else (bar - near)
            if not wrong.is_empty():
                for c, a, b in self.shorter(s, d, l0, l1, wrong, 0.05 * q.volume()):
                    bar = air.prism(c, d, a, b)
                    best = max(best, (bar ^ q).volume() / q.volume())
                    yield c, d, a, b, bar
                s = s - shadow(wrong, d)[0].simplify(1e-3)
            for c in parts(s, 0.05) + (self.whole(s, d, l0, l1, e, near) if op == "join" else []):
                bar = air.prism(c, d, l0, l1)
                best = max(best, (bar ^ q).volume() / q.volume())
                yield c, d, l0, l1, bar

    @staticmethod
    def whole(s, d, l0, l1, e, near):
        """A plate that bars run through lacks their width wherever they do: its outline goes on through them, as far as the part is
        solid there from one side of the plate to the other"""
        out = []
        if s.is_empty() or s.area() < 1:
            return out
        full = s.hull()
        if full.area() < 1.002 * s.area() or full.area() > 20 * s.area():
            return out
        wrong = air.prism(full, d, l0 + e, l1 - e) - near
        if not wrong.is_empty():
            full = full - shadow(wrong, d)[0].simplify(1e-3)
        for c in parts(full, 0.05):
            own = (c ^ s).area()
            if own > 0.55 * c.area() and c.area() > 1.001 * own and own > 1:
                out.append(c.simplify(4e-3))
        return out

    @staticmethod
    def shorter(s, d, l0, l1, wrong, least):
        """Bars that are wrong at their ends only, ended there: a round post that comes out through a slanted roof is one circle
        as far as it goes, not one half of it up to the roof and the other half to the top"""
        import manifold3d as md
        d = np.asarray(d, float)
        a, b = l0 + 0.3 * (l1 - l0), l1 - 0.3 * (l1 - l0)
        middle = wrong.trim_by_plane(d.tolist(), a).trim_by_plane((-d).tolist(), -b)
        if not middle.is_empty():
            s = s - shadow(middle, d)[0].simplify(1e-3)
        for c in parts(s, 0.05)[:6]:
            if c.area() * (b - a) < least:
                continue
            col, x, y = wrong ^ air.prism(c.offset(-0.03, md.JoinType.Miter, 2.0), d, l0, l1), l0, l1
            for w in col.decompose() if not col.is_empty() else []:
                t = np.asarray(w.to_mesh64().vert_properties)[:, :3] @ d
                if np.ptp(t) < 0.02:
                    continue
                if t.mean() < (a + b) / 2:
                    x = max(x, float(t.max()))
                else:
                    y = min(y, float(t.min()))
            if (x > l0 or y < l1) and y - x > 0.02:
                yield c, x, y

    def outside(self, H, opens):
        """What is to be cut away from the outside of a body, not out of its hollow"""
        out = []
        for q in (H - self.b).decompose():
            if q.volume() < 2e-3 * self.volume:
                continue
            m = mesh(q)
            X = m.V[m.F].mean(1)
            ends = np.zeros(len(X), bool)
            for p, n in opens:
                ends |= np.abs((X - p) @ n) < 0.05
            on = (self.far(X, H) < 0.05) & ~ends
            if m.area[on].sum() > 0.1 * m.area.sum():
                out.append(q)
        return out

    def bevels(self, H):
        """Edges of this body that the part has rounded or bevelled: [(points along it, how far it reaches)]. They
        become fillets and chamfers at the end, so no step has to cut them away."""
        import manifold3d as md
        if self.rims is None or self.rims[0] is not H and (self.rims[0] - H).volume() + (H - self.rims[0]).volume() > 1e-9:
            found, waste = [], {1: [], -1: []}
            N = mesh(H.simplify(0.004))
            if len(N.F) < 60000:
                for run, got in self.measured(unrounded.unbroken(unrounded.chains(N))):
                    if unrounded.fits(got, run, 0.1) and np.max(got[3]) < self.most:
                        found.append((run[0], 1.15 * float(np.max(got[3])) + 0.05))
                        self.wedges(run, got[2], got[3], waste)
            join = lambda q: md.Manifold.batch_boolean(q, md.OpType.Add) if q else None
            self.rims = H, found, join(waste[1]), join(waste[-1])
        return self.rims[1]

    def measured(self, runs):
        """[(edge, what the part has along it)]. From one step to the next most edges stay as they are, so what has been
        measured is kept, and there is a limit to the time this may take."""
        runs = [x for x in runs if unrounded.length(x) >= unrounded.SHORT]
        return list(zip(runs, unrounded.measured(runs, self.m, self.tol, self.edges, max(3.0, 0.06 * (self.until - time.time())))))

    @staticmethod
    def wedges(run, kind, z, waste):
        """What a fillet or chamfer takes off an edge (or fills into a hollow one), step by step along it"""
        import manifold3d as md
        P, n1, n2, _ = run
        for p, q, a, b in zip(P, P[1:], n1, n2):
            e = q - p
            if np.linalg.norm(e) < 1e-6:
                continue
            e = e / np.linalg.norm(e)
            out = float(np.cross(a, b) @ e)
            convex = 1 if out > 0 else -1
            half = np.arccos(np.clip(a @ b, -1, 1)) / 2
            legs = tuple(z) if np.ndim(z) else (float(z) * (np.tan(half) if kind == "fillet" else 1),) * 2
            pts = [p, q]
            for n, o, leg in ((a, b, legs[0]), (b, a, legs[1])):
                w = np.cross(e, n)
                w = w * np.sign(-(w @ o) * convex)
                pts += [p + w * leg * 1.02, q + w * leg * 1.02]
            pts = np.array(pts)
            off = (a + b) / max(np.linalg.norm(a + b), 1e-9) * convex
            solid = md.Manifold.hull_points(np.vstack([pts - 0.03 * e, pts + 0.03 * e, pts[:2] + 0.03 * off, pts - 0.02 * off]))
            if solid.status() == md.Error.NoError and not solid.is_empty():
                waste[convex].append(solid)

    def is_rim(self, q, rims):
        """Is this leftover nothing but what a bevel or rounding takes off?"""
        if not rims:
            return False
        X = mesh(q).V
        ok = np.zeros(len(X), bool)
        for P, reach in rims:
            j = np.nonzero(~ok & ((X > P.min(0) - reach) & (X < P.max(0) + reach)).all(1))[0]
            if len(j):
                A, d = P[:-1], np.diff(P, axis=0)
                w = X[j][:, None] - A[None]
                t = np.clip((w * d[None]).sum(2) / np.maximum((d * d).sum(1), 1e-18), 0, 1)
                ok[j] = np.linalg.norm(w - t[..., None] * d[None], axis=2).min(1) < reach
        return ok.mean() > 0.97

    def lathe(self, q, key, hit):
        """This leftover as something turned: [([revolve], solid, which points are deep in it)]"""
        if (key, "turned") not in self.seen:
            self.seen[key, "turned"] = out = []
            if self.axis is None:
                self.axis = turned.axis(self.m, 0.2) or ()
            from .verify import simulate
            try:
                m = mesh(q.simplify(0.004))
                # what is wrong here on the part itself: a leftover may have thin crusts hanging on it that hide its axis
                lo, hi = m.V.min(0) - NEAR, m.V.max(0) + NEAR
                off, n = np.unique(self.Pf[~hit & ((self.P > lo) & (self.P < hi)).all(1)], return_counts=True)
                there = SimpleNamespace(V=self.m.V, F=self.m.F[off], N=self.m.N[off], area=n.astype(float))
                done = []
                for find in (lambda: turned.axis(m, 0.3), lambda: turned.axis(there, 0.25) if len(off) > 60 else None, lambda: self.axis):
                    got = find()
                    if not got or any(np.abs(np.cross(got[0], a)).max() < 1e-3 and np.linalg.norm(np.cross(c - got[1], a)) < 0.05 for a, c in done):
                        continue
                    done.append(got[:2])
                    for P in turned.profile(m, got[0], got[1], thin=NEAR)[:3]:
                        f = turned.ring(P, got[0], got[1]) if time.time() < self.until else None
                        if f:
                            w = self.P - got[1]
                            at = np.c_[np.linalg.norm(np.cross(w, got[0]), axis=1), self.P @ got[0]]
                            out.append(([f], simulate([dict(f, op="new")], 1)[0], turned.within(at, P, NEAR)))
            except (ValueError, RuntimeError, IndexError, np.linalg.LinAlgError):
                pass
        return self.seen[key, "turned"]

    @staticmethod
    def grown(c, q):
        """A piece of q as large again as it was before its skin was taken off. A crumpled crust would cut through itself everywhere
        and become millions of triangles: that stays as it is"""
        c = c.simplify(0.01) if c.num_tri() > 1000 else c
        return q ^ air.thicker(c, 0.052) if c.num_tri() < 5000 else c

    def freed(self, op, q):
        """What a leftover consists of once the skin is gone that a wall a few hundredths off leaves all along it: a bracket at one
        end of a tube and a plate at the other hang together by it, and seen as one thing nothing fits"""
        if 2 * q.volume() > 1.2 * q.surface_area() or q.num_tri() < 20:
            return [q]
        key = (op, "freed", *np.round(q.bounding_box(), 2), round(q.volume(), 1))
        if key not in self.seen:
            self.seen[key] = [q]
            try:
                if self.skin is None:
                    self.skin = air.thicker(self.b, -0.05), air.thicker(self.b, 0.05)
                w = q ^ self.skin[0] if op == "join" else q - self.skin[1]
                got = [c for c in w.decompose() if c.volume() > 1e-5 * self.volume] if not w.is_empty() else []
                if got and (len(got) > 1 or got[0].surface_area() < 0.75 * q.surface_area()):
                    got = [self.grown(c, q) for c in sorted(got, key=lambda c: -c.volume())[:64]]
                    self.seen[key] = [c for c in got if not c.is_empty()] or [q]
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                pass
        return self.seen[key]

    def steps(self, H, hit, only=None):
        """The best next step: (points, features, how, bar) or None. The bigger leftovers come first. None of them may be good
        for anything, say where a skin is a little off all over; then the smaller ones are looked at"""
        H = light(H).as_original()
        rims = self.bevels(H)
        less = lambda q, waste: q if waste is None else q - waste            # bevels and roundings are made at the end
        todo = [("cut", less(q, self.rims[2])) for q in only] if only is not None else \
            [("cut", q) for q in less(H - self.b, self.rims[2]).decompose()] + [("join", q) for q in less(self.b - H, self.rims[3]).decompose()]
        todo = [(op, w) for op, q in todo if q.volume() > 1e-5 * self.volume and 2 * q.volume() > 0.06 * q.surface_area() for w in self.freed(op, q)]
        todo = [(op, q) for op, q in todo if not self.is_rim(q, rims)]
        todo.sort(key=lambda x: -x[1].volume())
        todo = [(op, q.simplify(0.01) if q.num_tri() > 20000 else q) for op, q in todo]       # those of a loft are far finer than needed
        self.stray = self.astray(H) if todo else (self.P[:0], 1)
        for k in range(0, min(len(todo), 64), 8):
            best = self.step(H, hit, todo[k:k + 8])
            if best or time.time() > self.until:
                return best
        return None

    def step(self, H, hit, todo):
        """The best step that mends one of these leftovers"""
        X, n, rows = self.P[~hit], len(self.P), []
        Y, many = self.stray
        puts = lambda b: 100 * self.won(X, b) / n + 50 * self.won(Y, b) / many        # what it may put right at best
        for op, q in todo:
            key = (op, *np.round(q.bounding_box(), 2), round(q.volume(), 1))
            if key not in self.seen:
                got = list(self.bars(q, op))      # the bigger ones; the rest may come up once those are done
                size = [min((x[4] ^ q).volume() / max(q.volume(), 1e-9), 1) for x in got]
                big = [i for i in np.argsort([-s for s in size])[:14] if size[i] > 0.02]
                # of a leftover that is half the part, a plate or a boss is next to nothing, and still the best there is to do
                wins = [puts(x[4]) for x in got]
                big += [i for i in np.argsort([-w for w in wins])[:14] if wins[i] > self.point and i not in big]
                self.seen[key] = [got[i] for i in big]
            for c, d, l0, l1, bar in self.seen[key]:
                corners = sum(len(shells.straight(np.asarray(p, float), 0.06)) for p in c.to_polygons())
                gain = puts(bar)
                rows.append((gain - self.point * (1 + 0.08 * min(corners, 30)), gain, op, c, d, l0, l1, bar))
            # a straight bar may be nearly all of it: then there is no need to look for anything fancier
            if any(b[4].volume() < 1.03 * q.volume() and (b[4] ^ q).volume() > 0.97 * q.volume() for b in self.seen[key]):
                continue
            if q.volume() > 0.004 * self.volume:  # one that widens or leans on its way: a loft
                if (key, "loft") not in self.seen:
                    way = min(self.ds[:7], key=lambda a: shells.change(q, a)) if op == "cut" else None
                    self.seen[key, "loft"] = self.lofts(way, q, False) if way is not None else []
                    for a in self.ds[:3]:         # those between two sketches are cheap to look for, and to draw
                        if a is not way:
                            self.seen[key, "loft"] += self.lofts(a, q, True)
                    if op == "cut":
                        self.seen[key, "loft"] = [self.wider(fs, bar, H) for fs, bar in self.seen[key, "loft"]]
                for fs, bar in self.seen[key, "loft"]:
                    # one between two sketches may be simplified a little: a socket in a flared foot is cut afterwards
                    if ((bar ^ self.b) if op == "cut" else (bar - self.b)).volume() < (0.03 if fs[0].get("mids") else 0.1) * bar.volume():
                        fs = [dict(f, op=op) for f in fs]
                        gain = puts(bar)
                        rows.append((gain - self.point * cost(fs, self.volume), gain, op, fs, "ready", 0, 0, bar))
            if q.volume() > 0.004 * self.volume:  # a bore with steps and cones in it, or a turned boss
                for fs, bar, deep in self.lathe(q, key, hit):
                    fs = [dict(f, op=op) for f in fs]
                    gain = puts(bar) - 100 * int((hit & deep).sum()) / n      # less what it spoils
                    rows.append((gain - self.point * cost(fs, self.volume), gain, op, fs, "ready", 0, 0, bar))
            # perhaps the leftover is a shape of its own, a drilled hole say
            if (key, "own") not in self.seen:
                whole = air.mesh_of(q, self.tol) if q.num_tri() < 2500 else None
                self.seen[key, "own"] = whole if whole is not None and len(whole.F) < 400 else None
            if self.seen[key, "own"] is not None:
                rows.append((puts(q) - self.point, None, op, key, None, 0, 0, q))
        rows.sort(key=lambda r: -r[0])
        best = None
        for v, gain, op, c, d, l0, l1, bar in rows[:7]:
            if best and best[0] >= v or v < 0.27 * self.point or time.time() > self.until:
                break
            if d is None:                         # looked at once: it stays the same until something cuts into it
                own = self.seen[c, "own"]
                fs = own if isinstance(own, list) else self.teller.solve(own, op) or []
                if any(f["type"] == "sweep" and "path_loops" in f for f in fs):       # a profile led round a rim: that is a fillet at best
                    fs = []
                self.seen[c, "own"] = fs
            elif isinstance(d, str):
                fs = c
            else:
                (c, d, l0, l1), bar = self.eased(op, c, d, l0, l1, H, bar)
                fs = self.teller.draw(c, d, l0, l1, op)
            if fs:                                # what it really changes: it may put one place right and spoil another
                G = H - bar if op == "cut" else H + bar
                now = self.far(self.P, G, NEAR) < NEAR
                # what it really does: a wrong face has to be gone afterwards, cut away or covered, not just touched
                gone = int((self.far(Y, G, 2 * NEAR) > NEAR).sum()) if self.won(Y, bar) else 0
                v = 100 * float(now.mean() - hit.mean()) + 50 * gone / many - self.point * cost(fs, self.volume)
                if v > 0.17 * self.point and (best is None or v > best[0]):
                    best = v, fs, op, bar
        self.others = self.apart(best, rows, H) if best else []
        return best

    def eased(self, op, c, d, l0, l1, H, bar):
        """A bar the way somebody would draw it: on into what is there already, and out into the open"""
        key = "eased", op, *np.round(bar.bounding_box(), 3), round(bar.volume(), 2), round(H.volume(), 2)
        if key not in self.seen:
            got = eased.eased(op, c, d, l0, l1, H, self.b)
            self.seen[key] = (got, air.prism(*got)) if got else ((c, d, l0, l1), bar)
        return self.seen[key]

    def apart(self, best, rows, H):
        """More steps out of the same look at the part: nearly as good as the best one, and nowhere near it or each other"""
        out, taken = [], [best[3]]
        fine = self.point < POINT                 # a part with many faces: no time for a look of its own for each of them
        least = max(0.5 * self.point, 0.1 * best[0]) if fine else max(0.5, 0.4 * best[0])
        for v, gain, op, c, d, l0, l1, bar in rows[:60 if fine else 14]:
            if v < least or len(out) > (15 if fine else 5) or time.time() > self.until:
                break
            if d is None or any((bar ^ t).volume() > 1e-3 * min(bar.volume(), t.volume()) for t in taken):
                continue
            if isinstance(d, str):
                fs = c
            else:
                (c, d, l0, l1), bar = self.eased(op, c, d, l0, l1, H, bar)
                fs = self.teller.draw(c, d, l0, l1, op)
            if fs and gain - self.point * cost(fs, self.volume) > least:
                out.append((gain - self.point * cost(fs, self.volume), fs, op, bar))
                taken.append(bar)
        return out

    def shell(self, H, hit, base):
        """A Shell, if what is not right yet lies at one depth under the surface -> (points, feature, solid, hits)"""
        X = self.P[~hit]
        if len(X) < 0.08 * len(self.P):
            return None
        g = self.far(X, H)
        g = g[(g > 0.35) & (g < 0.2 * self.m.diag)]
        h, e = np.histogram(g, np.arange(0.35, max(1.0, g.max() + 0.1) if len(g) else 1, 0.04))
        k = int(np.argmax(h)) if len(h) else 0
        if not len(h) or h[k] < 0.05 * len(self.P):
            return None
        t = float(np.median(g[np.abs(g - e[k] - 0.02) < 0.05]))
        t = next((round(t, d) for d, w in ((1, 0.03), (2, 0.006)) if abs(round(t, d) - t) < w), t)
        opens, best = self.open_ends(H, base, t), None
        try:
            hole = hollow.within(H, t, opens)
        except RuntimeError:
            return None
        G = H - hole
        now = self.far(self.P, G, NEAR) < NEAR
        v = 100 * (now.mean() - hit.mean()) - self.point
        trace("   shell", t, "open", len(opens), "worth", round(v, 1))
        if v > 1 and opens:
            n = np.asarray(opens[0][1], float)
            if all(abs(abs(q @ n) - 1) < 1e-9 for _, q in opens):
                best = v, dict(type="shell", op="shell", thickness=round(t, 4), open_faces=[p.tolist() for p, _ in opens], normal=n.tolist(),
                               general=[int(round(q @ n)) for _, q in opens], body=0), G, now
        return best

    def open_ends(self, H, base, t):
        """Flat ends of the first body where the part shows its hollow: [(a point on the rim, outward normal)]"""
        out = []
        f = base[0]
        if "plane" not in f or "plane2" not in f and "dir" not in f:      # a sweep or a revolve has no flat ends of this kind
            return out
        n = np.asarray(f["plane"]["n"], float)
        z = [f["plane"]["offset"], f["plane2"]["offset"] if "plane2" in f else f["plane"]["offset"] + f["dir"] * f["distance"]]
        u, v = frame(n)
        turn = np.c_[np.array([u, v, n]), np.zeros(3)].astype(float)
        T, B = H.transform(turn), self.b.transform(turn)
        for o, s in ((min(z), -1), (max(z), 1)):
            face = T.slice(float(o - s * 1e-3))
            inner = face.offset(-1.5 * t)
            if inner.is_empty():
                continue
            seen = B.slice(float(o - s * 0.02)) ^ inner
            if seen.area() < 0.5 * inner.area():
                rim = max((np.asarray(p, float) for p in face.to_polygons()), key=area2)
                a, b = rim[0], rim[1]
                w = (a + b) / 2 + 0.3 * t * np.array([-(b - a)[1], (b - a)[0]]) / np.hypot(*(b - a))
                out.append((w[0] * u + w[1] * v + o * n, s * n))
        return out

    def grow(self, fs, H, hit):
        """Step after step -> (points lost, features, share that is right)"""
        self.seen, line, first = {}, [("base", fs, H)], fs
        total = lambda: 100 * (1 - hit.mean()) + self.point * sum(cost(x[1], self.volume) for x in line)
        # On a swept bar, cuts at opposite ends can share a useful cutting
        # plane. Recompute the residual after each one before choosing another.
        swept = any(f["type"] == "sweep" and "diameter" in f for f in fs)
        shelled, start, end = False, H, self.until
        self.until = end - 0.15 * max(0.0, end - time.time())       # some time to go over it all again at the end
        while time.time() < self.until and len(line) < 45 * POINT / self.point:
            sh = None if shelled or self.solid else self.shell(H, hit, first)
            if sh:                                # a bore in a round bar leaves an even wall as well: a hole is plainer
                one = self.steps(H, hit, list((H - self.b).decompose()))
                if one and one[0] > 0.6 * sh[0] and all(
                        f["type"] == "hole" or f["type"] == "extrude" and f["loops"][0].ents[0]["t"] == "circle" for f in one[1]):
                    sh = None
            if sh and sh[0] > 6:                  # openings in the skin first: the wall of a Shell then follows them
                f = sh[1]
                ends = [(np.array(p), np.array(f["normal"]) * s) for p, s in zip(f["open_faces"], f["general"])]
                for _ in range(3):
                    best = self.steps(H, hit, self.outside(H, ends))
                    if best is None or best[0] < 0.3 and best[3].volume() < 0.01 * self.volume:
                        break
                    v, fs, op, bar = best
                    trace("    opening", [f["type"] for f in fs], "worth", round(v, 2))
                    line.append((op, fs, bar))
                    H = H - bar
                    hit = self.far(self.P, H, NEAR) < NEAR
                sh = self.shell(H, hit, first) or sh
            best = self.steps(H, hit) if not sh or sh[0] < 6 else None     # hollow, no doubt: that comes before all details
            if sh and (best is None or sh[0] > best[0]):
                _, f, H, hit = sh
                line.append(("shell", [f], None))
                shelled = True
                self.seen = {}
                continue
            if best is None:
                break
            v, fs, op, bar = best
            trace("   ", op, [f["type"] for f in fs], "worth", round(v, 2))
            if self.turn is not None and v > 0.05:
                repeated, ring = self.all_round(fs, bar, hit)
                if ring is not bar:               # repeating it has to earn its keep, and must not spoil what was right
                    alone, group = ((H - b if op == "cut" else H + b) for b in (bar, ring))
                    alone, group = (self.far(self.P, b, NEAR) < NEAR for b in (alone, group))
                    extra = int(group.sum() - alone.sum())
                    if extra >= 2 and (hit & ~group).sum() <= (hit & ~alone).sum() + max(1, extra // 10):
                        fs, bar = repeated, ring
            new = (op, fs, bar)
            G = H - bar if op == "cut" else H + bar
            now = self.far(self.P, G, NEAR) < NEAR      # what was right before may not be any more
            if shelled and v > 0.6:               # would it be better done before the Shell?
                k = next(i for i, x in enumerate(line) if x[0] == "shell")
                other = self.play(line[:k] + [new] + line[k:])
                if other and other[1].mean() > now.mean() + 0.002:
                    trace("     before the shell: %.1f%% instead of %.1f%%" % (100 * other[1].mean(), 100 * now.mean()))
                    line, (G, now) = line[:k] + [new] + line[k:], other
                    self.seen = {}
                    H, hit = G, now
                    continue
            line.append(new)
            H, hit = G, now
            for v, fs, op, bar in self.others if not shelled and self.turn is None else ():
                if swept and op == "cut":
                    continue
                G = H - bar if op == "cut" else H + bar
                now = self.far(self.P, G, NEAR) < NEAR
                if 100 * (now.mean() - hit.mean()) > 0.6 * v:
                    trace("     and", op, [f["type"] for f in fs], "worth", round(v, 2))
                    line.append((op, fs, bar))
                    H, hit = G, now
            if self.keep:                         # should the time run out, this much is safe
                self.keep([f for x in line for f in x[1]])
        self.until = end
        line, hit = self.pruned(line, hit)
        return total(), [f for x in line for f in x[1]], float(hit.mean())

    def all_round(self, fs, bar, hit):
        """A step on a turned part that is needed several times, evenly spaced about its axis: once, and a pattern"""
        import manifold3d as md
        if any(f["type"] not in ("extrude", "hole") or f["type"] == "hole" and len(f["points"]) > 1 for f in fs):
            return fs, bar
        if len({f.get("op", "cut") for f in fs}) != 1:        # an outer cut with an island put back: not to be taken apart
            return fs, bar
        a, c = self.turn
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])

        def turned(t):
            R = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
            return bar.transform(np.c_[R, c - R @ c])
        X = self.P[~hit]
        gain = self.won(X, bar)
        if gain < 2 or (bar - turned(1.0)).volume() < 0.02 * bar.volume():      # round about the axis itself
            return fs, bar
        for n in range(48, 1, -1):
            if time.time() > self.until:
                break
            step, copies = 2 * np.pi / n, []
            for k in sorted(range(1, n), key=lambda k: min(k, n - k)):
                b = turned(k * step)
                if self.won(X, b) < 0.6 * gain - 1 or not copies and (b ^ bar).volume() > 0.05 * bar.volume():
                    break
                copies.append(b)
            if len(copies) == n - 1:
                trace("     and", n, "times round the axis")
                ring = dict(type="pattern_circ", axis=np.round(a, 7).tolist(), point=np.round(c, 6).tolist(), count=n, op="pattern", of=list(fs))
                return fs + [ring], md.Manifold.batch_boolean([bar, *copies], md.OpType.Add)
        return fs, bar

    def pruned(self, line, hit):
        """The history without the steps it can do without, and with the ends of the others where the part has a face.
        A step that looked good early on is often covered by later ones. (Going backwards like this is described for CADFit
        by Nehme et al. and, with adjusting the dimensions, for ICAD; see the README.)"""
        lost = lambda line, hit: 100 * (1 - hit.mean()) + self.point * sum(cost(x[1], self.volume) for x in line)
        now = lost(line, hit)
        loose = lambda H: (lambda s: 100 * len(s[0]) / s[1])(self.astray(H))
        got = self.play(line)
        most = loose(got[0]) + 0.05 if got else 0.0
        for x in sorted(line[1:], key=lambda x: x[2].volume() if x[2] is not None else 9e9):
            if time.time() > self.until:
                return line, hit
            if x[2] is None:                      # the Shell stays
                continue
            rest = [y for y in line if y is not x]
            got = self.play(rest)
            # only what adds nothing at all: a small hole is next to nothing of the surface, but no less part of the design
            if got and got[1].mean() >= hit.mean() - 2e-4 and lost(rest, got[1]) < now - 0.01 and loose(got[0]) <= most:
                trace("    not needed:", x[0], [f["type"] for f in x[1]], "gain", round(now - lost(rest, got[1]), 2))
                line, hit = rest, got[1]
                now = lost(line, hit)
        N, C = self.m.N, self.m.V[self.m.F].mean(1)
        for k in range(len(line)):                # does an end lie a little beside a flat face of the part?
            kind, fs, bar = line[k]
            if bar is None or len(fs) != 1 or fs[0]["type"] != "extrude" or "taper" in fs[0]:
                continue
            for which in (0, 1):
                if time.time() > self.until:
                    return line, hit
                f = line[k][1][0]
                n = np.asarray(f["plane"]["n"], float)
                a = f["plane"]["offset"]
                ends = [a, a + f["dir"] * f["distance"]]
                flat = np.abs(N @ n) > 0.9999
                z = C[flat] @ n
                near = (np.abs(z - ends[which]) < 0.8) & (np.abs(z - ends[which]) > 0.004)
                if not near.any():
                    continue
                lv = np.round(z[near], 3)
                q = max(np.unique(lv), key=lambda v: self.m.area[flat][near][np.abs(lv - v) < 0.002].sum())
                if self.m.area[flat][near][np.abs(lv - q) < 0.002].sum() < 0.05 * abs(f["loops"][0].area):
                    continue
                new = list(ends)
                new[which] = float(q)
                if (new[1] - new[0]) * f["dir"] < 0.02:
                    continue
                g = dict(f, plane=dict(f["plane"], o=(np.asarray(f["plane"]["o"], float) + (new[0] - a) * n).tolist(), offset=round(new[0], 10)),
                         distance=float(abs(new[1] - new[0])))
                from .verify import simulate
                try:
                    b = simulate([dict(g, op="new", body=0)], 1)[0]
                except (ValueError, RuntimeError, IndexError):
                    continue
                other = line[:k] + [(kind, [g], b)] + line[k + 1:]
                got = self.play(other)
                if got and lost(other, got[1]) < now - 0.02:
                    trace("    end moved from", round(ends[which], 3), "to", q, "gain", round(now - lost(other, got[1]), 2))
                    line, hit = other, got[1]
                    now = lost(line, hit)
        return line, hit

    def play(self, line):
        """The solid a line of steps leads to, and which points are right on it"""
        H = line[0][2]
        for kind, fs, bar in line[1:]:
            if kind == "shell":
                f = fs[0]
                try:
                    H = H - hollow.within(H, f["thickness"], [(np.array(p), np.array(f["normal"]) * s) for p, s in zip(f["open_faces"], f["general"])])
                except RuntimeError:
                    return None
            else:
                H = H - bar if kind == "cut" else H + bar
        return H, self.far(self.P, H, NEAR) < NEAR


KINDS = "outline", "loft", "stretch", "rods", "turned"


def model(rec, m, tol, pick=0, patience=120):
    """A complete history, or None. pick: the kind of body to start from."""
    if pick >= len(KINDS):
        return None
    h = Hand(rec, m, tol, time.time() + patience)
    h.teller.rough = 0.02
    got = h.base(KINDS[pick])
    if got is None:
        return None
    lost, feats, right = h.grow(*got)
    trace("  from", KINDS[pick], "lost", round(lost, 1), "right %.1f%%" % (100 * right), "steps", len(feats))
    if right < 0.4:
        return None
    feats[0]["op"] = "new"
    overshoot([f for f in feats[1:] if f["type"] == "extrude"], m)
    for f in feats:
        f["body"] = 0
        f.setdefault("piece", 0)
    from .worth import earned
    return earned(feats, m, h.until + 0.2 * patience, log=trace)
