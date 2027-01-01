"""The whole history at once, as a puzzle.

Thousands of points are placed a hair inside and a hair outside the surface of the part, and some anywhere in and
around it. For each of them only one question counts: is it in the part or not? Everything a designer could have drawn
(every outline seen at any height in any direction, every round shape completed, every step any other way of looking
at the part came up with) covers some of these points and not others. A history is then a short list of such tools, each
one filling or clearing the points it covers, and the last one that touches a point decides.

That makes histories cheap to try. For any place in the list the best tool, with its best start and end, follows from
one sum over the points: those a later step covers anyway do not count, which is what makes it possible to put a boss
in after the hole that runs through it. So steps are put in, taken out and stretched until nothing helps any more, again
from several starts, and only the winner is drawn.

The idea of searching backwards, over what still has to be explained, is Codex's; testing tools on points rather
than on solids follows ABRA-CAD (arXiv 2611.37420). The code is our own."""
import time

import numpy as np
from . import air, shells
from .mesh import area2, frame
from .faces import allowed, of_part as count_faces, sides
from .retell import cost, drilled, loops_of, shadow, ways
from .tiles import Tiles

# points for a step, and for each corner of its sketch. Every corner is a face of the part: up to the number of faces the part has
# they cost little, or small features are left out; each one more costs what it does in convert.absurd, or the search would
# follow every unevenness with a cut of its own
PRICES = (0.15, 0.012), (0.4, 0.05), (0.25, 0.025)
STEP, LINE = PRICES[0]
trace = lambda *a: None


class Side:
    """What can be drawn in one direction: heights where something ends, and outlines."""

    def __init__(self, d, levels, P):
        self.d, self.levels = np.asarray(d, float), np.asarray(levels, float)
        self.u, self.v = frame(self.d)
        self.z = P @ self.d
        self.Q = np.ascontiguousarray(np.c_[P @ self.u, P @ self.v])
        self.slab = np.searchsorted(self.levels, self.z)            # 0: below everything, k: between levels k-1 and k
        self.cs, self.price, self.n, self.m, self.A = [], [], [], [], None          # n, m: faces it makes as something added, and as a cut

    def pack(self, one):
        """Only one point of each kind, those of one slab next to each other"""
        k = self.slab[one]
        self.order = np.argsort(k, kind="stable")
        self.first = np.searchsorted(k[self.order], np.arange(len(self.levels) + 1))
        self.now = self.A[:, one][:, self.order].astype(np.float32)


def along_walls(m, least=0.35):
    """Directions most of the walls run in, whatever the ends are like: a tilted bar has no flat face that would tell"""
    X = m.V[m.F].mean(1)
    X = X - np.average(X, axis=0, weights=m.area)
    _, axes = np.linalg.eigh((X * m.area[:, None]).T @ X)
    out = []
    for d in axes.T[::-1]:
        near = 0.35
        for _ in range(40):                       # the direction as square as can be to as many normals as can be
            c = np.abs(m.N @ d)
            w = m.area * (c < near) / np.maximum(c, 1e-4)
            if w.sum() <= 0:
                break
            new = np.linalg.eigh((m.N * w[:, None]).T @ m.N)[1][:, 0]
            new = new * np.sign(new @ d or 1)
            still, d, near = np.abs(new - d).max() < 1e-9, new, max(0.03, 0.8 * near)
            if still and near <= 0.03:
                break
        share = m.area[np.abs(m.N @ d) < 0.004].sum() / m.area.sum()
        if share > least and not any(abs(d @ q) > 1 - 1e-7 for q in out):
            out.append(d * np.sign(d[np.abs(d).argmax()]))
    return out


class Puzzle(Tiles):
    def __init__(self, m, until, tol, seed=0, count=9000):
        from .verify import chord_error
        self.m, self.tol, self.until, self.rng = m, tol, until, np.random.default_rng(3 + seed)
        self.b = air.solid_of(m)
        if self.b.num_tri() > 30000:
            q = self.b.simplify(0.004)
            self.b = q if not q.is_empty() else self.b
        self.many, self.solids = count, {}
        X, f = self.scatter(count)
        self.place(X, f, np.full(count, 50.0 / count))
        lo, hi = m.V.min(0), m.V.max(0)
        self.lo, self.hi = lo, hi
        self.sides, self.ready, self.known, self.shades, self.failed = [], [], [], {}, set()
        n = getattr(m, "faces", 0) or count_faces(m)
        self.most = allowed(n)
        # with all that the rating allows for every third start: better on average, while the
        self.budget = max(6, n) if seed % 3 else allowed(n)              # best results come from the tighter ones
        self.over, self.room, self.count = 30 / np.log(2) / self.budget, self.budget, {}

    def scatter(self, count):
        """Points spread evenly over the surface, and the triangles they are on"""
        m, rng = self.m, self.rng
        f = np.sort(rng.choice(len(m.F), count, p=m.area / m.area.sum()))
        r = np.sort(rng.random((count, 2)), axis=1)
        w = np.c_[r[:, 0], r[:, 1] - r[:, 0], 1 - r[:, 1]]
        return (m.V[m.F[f]] * w[:, :, None]).sum(1), f

    def place(self, X, f, weight):
        """A pair of points for each of these, a hair inside and a hair outside, and some anywhere"""
        from .verify import chord_error
        m, count, rng = self.m, len(X), self.rng
        off = (0.08 + np.minimum(chord_error(m)[f], 0.1))[:, None] * m.N[f]
        lo, hi = m.V.min(0), m.V.max(0)
        more = 0.04 * (hi - lo) + 1
        loose = rng.uniform(lo - more, hi + more, (count * 2 // 3, 3))
        self.P = np.ascontiguousarray(np.vstack([X - off, X + off, loose]))
        self.T = self.inside(self.b)
        thin = np.r_[~self.T[:count], self.T[count:2 * count], np.zeros(len(loose), bool)]      # out on the other side of a wall or a gap
        if thin.any():
            self.P[:2 * count][thin[:2 * count]] = (0.75 * np.r_[X, X] + 0.25 * self.P[:2 * count])[thin[:2 * count]]
            self.T = self.inside(self.b)
        self.w = np.r_[weight, weight, np.full(len(loose), 40.0 / len(loose))]

    def refocus(self, H, boost=4.0, until=9e99):
        """Look closer where the body H is still wrong: half of the points go there, and count for more. A small hole covers next to
        nothing of the surface, so among points spread evenly it is not worth a step"""
        from .air import mesh_of
        from .verify import closest
        N = mesh_of(H, self.tol)
        if N is None or not len(N.F):
            return False
        X, f = self.scatter(4 * self.many)
        wrong = closest(X, N)[0] > 0.08
        n = min(int(wrong.sum()), self.many // 2)
        if n < 40:
            return False
        a, b = np.flatnonzero(wrong), np.flatnonzero(~wrong)
        a, b = self.rng.choice(a, n, replace=False), self.rng.choice(b, min(len(b), self.many - n), replace=False)
        share = float(wrong.mean())
        self.place(np.vstack([X[a], X[b]]), np.r_[f[a], f[b]], np.r_[np.full(n, 50 * boost * share / n), np.full(len(b), 50 * (1 - share) / max(1, len(b)))])
        for s in self.sides:
            s.z = self.P @ s.d
            s.Q = np.ascontiguousarray(np.c_[self.P @ s.u, self.P @ s.v])
            s.slab = np.searchsorted(s.levels, s.z)
            s.A = np.array([np.asarray(c.winding_number(s.Q)) != 0 for c in s.cs], bool).reshape(-1, len(self.P))
        for i, q in enumerate(self.ready):
            solid = self.solids.get(id(q[3]))
            if solid is None or time.time() > until:
                self.ready[i] = (q[0], np.zeros(len(self.P), bool), 1e3, q[3])
                continue
            k = self.inside(solid)
            self.ready[i] = (np.packbits(k), k, q[2], q[3])
        return True

    def block(self):
        """Something to drill in: it holds every point there is, also those where nothing is left of the part"""
        import manifold3d as md
        lo, hi = self.P.min(0) - 1, self.P.max(0) + 1
        return md.Manifold.cube(tuple(hi - lo)).translate(tuple(lo))

    def inside(self, b):
        return np.asarray(b.winding_number(self.P)) != 0

    # ------------------------------------------------------------- what there is to draw with
    def library(self, most=260):
        """Outlines at every height, whole and without their openings, from every direction that has flat ends"""
        import manifold3d as md
        m = self.m
        ds = [d for d in np.eye(3)]
        for d in along_walls(m) + ways(m, 9) + self.leaning():
            if not any(abs(d @ q) > 1 - 1e-7 for q in ds):
                ds.append(d)
        for d in ds:
            flat = np.abs(m.N @ d) > 1 - 1e-6
            z = (m.V[m.F] @ d).mean(1)
            ends = [float((m.V @ d).min()), float((m.V @ d).max())]
            wall = np.abs(m.N @ d) < 0.02         # a plate whose ends are both cut at a slant is still one extrusion along its walls
            if m.area[flat].sum() < 0.004 * m.area.sum() and np.abs(d).max() < 1 - 1e-9 and m.area[wall].sum() < 0.25 * m.area.sum():
                continue
            levels = self.heights(z[flat], m.area[flat], ends)
            s = Side(d, levels, self.P)
            t = self.b.transform(np.c_[np.array([s.u, s.v, s.d]), np.zeros(3)].astype(float))
            seen, small, late, begun = {}, max(0.3, 2e-5 * m.area.sum()), [], time.time()
            mid = []

            def keep(cs):
                a = cs.area()
                if a < small or len(s.cs) >= most:
                    return
                x0, y0, x1, y1 = cs.bounds()
                middle = max((np.asarray(p, float) for p in cs.to_polygons()), key=lambda p: abs(area2(p))).mean(0)
                size = lambda v: round(v / max(0.02 * a ** 0.5, 0.02))
                key = (size(a), *(round(float(v), 1) for v in (x0, y0, x1, y1, *middle)))
                if key in seen:
                    return
                seen[key] = True
                s.cs.append(cs)
            outline = shadow(self.b, d)[0]
            keep(outline)
            J, last = md.JoinType.Miter, None

            def pieces(cs, most=14):
                """What a difference between two outlines consists of, without the hairs along their common edges"""
                if cs.is_empty():
                    return
                core = cs.offset(-0.04, J, 2.0)
                for q in sorted(core.decompose() if not core.is_empty() else [], key=lambda q: -q.area())[:most]:
                    q = q.offset(0.06, J, 2.0) ^ cs
                    if not q.is_empty() and q.area() > small:
                        keep(max(q.decompose(), key=lambda w: w.area()))

            # whatever lies outside the outline: one cut gives a profile its shape from another side
            x0, y0, x1, y1 = outline.bounds()
            keep(md.CrossSection.square((x1 - x0 + 2, y1 - y0 + 2)).translate((x0 - 1, y0 - 1)) - outline)
            pieces(md.CrossSection.square((x1 - x0, y1 - y0)).translate((x0, y0)) - outline, 6)

            def apart(cs, r):
                """A section taken to pieces: the blocks thicker than 2r, and the webs between them, led on into the blocks"""
                core = cs.offset(-r, md.JoinType.Round, 2.0, 96)
                if core.is_empty():
                    return
                core = core.offset(r, md.JoinType.Round, 2.0, 96)
                rest = cs - core
                if rest.is_empty() or rest.area() < 0.02 * cs.area():
                    return
                pieces(core)
                for w in sorted(rest.offset(-0.05, J, 2.0).decompose(), key=lambda w: -w.area())[:10]:
                    if w.area() < max(small, r * r):
                        continue
                    q = w.offset(0.05 + 0.5 * r, J, 2.0).hull()       # straight on into what it holds together
                    if (q - cs).area() < 0.02 * q.area():
                        keep(q)
                    elif not (q ^ cs).is_empty():
                        keep(max((q ^ cs).decompose(), key=lambda t: t.area()))
            cuts = [(a + b) / 2 for a, b in zip(s.levels[:-1], s.levels[1:]) if b - a > 0.02]
            middles = len(cuts)
            for a, b in zip(s.levels[:-1], s.levels[1:]):             # where it changes on the way: also near the ends
                if b - a > 2:
                    cuts += [a + 0.05, b - 0.05]
            for nth, h in enumerate(cuts):
                sec = t.slice(float(h)).simplify(3e-4)        # no more: an ellipse is known by its evenly spaced points
                if sec.is_empty():
                    continue
                late.append((lambda sec=sec, last=last: (pieces(outline - sec), pieces(sec - last) if last else None, pieces(last - sec) if last else None,
                                                         [apart(sec, r) for r in (1.0, 2.0, 4.0, 8.0)])))
                last = sec
                if nth < middles:
                    mid.append(sec)
                for c in sec.decompose():
                    rings = [np.asarray(p, float) for p in c.to_polygons()]
                    rings = [p for p in rings if abs(area2(p)) > small]
                    if not rings:
                        continue
                    if len(rings) > 1:
                        keep(c)
                    for p in rings:
                        whole = md.CrossSection([p if area2(p) > 0 else p[::-1]])
                        keep(whole)
                        for q in self.completed(p):
                            keep(q)
                if time.time() > self.until:
                    break
            for a, c in enumerate(mid):           # what several of them have in common goes through all of them (Codex's idea)
                for b in mid[a + 1:a + 7]:
                    c = c ^ b
                    if c.is_empty() or c.area() < small:
                        break
                    if c.area() < 0.98 * b.area():
                        late.append(lambda c=c: pieces(c))
            for more in late:                     # what lies between two sections, notches, webs and what they join: if there is room
                if time.time() < begun + 6 and len(s.cs) < most:
                    more()
            if s.cs:
                self.finish(s)
                self.sides.append(s)
        trace("  library", [(np.round(s.d, 2).tolist(), len(s.levels), len(s.cs)) for s in self.sides])

    def leaning(self, most=8):
        """What the largest flat faces look at: a wall that leans is a plate drawn on itself"""
        m = self.m
        key = np.round(m.N * np.sign(m.N[np.arange(len(m.N)), np.abs(m.N).argmax(1)])[:, None], 4)
        U, inv = np.unique(key, axis=0, return_inverse=True)
        w = np.bincount(inv.reshape(-1), m.area) / m.area.sum()
        return [U[k] / np.linalg.norm(U[k]) for k in np.argsort(-w)[:most] if w[k] > 0.015]

    @staticmethod
    def heights(z, a, ends, most=60):
        """Heights at which flat faces lie, the smallest ones left out where there are too many"""
        o = np.argsort(z)
        z, a = z[o], a[o]
        group = np.r_[0, np.cumsum(np.diff(z) > 0.004)] if len(z) else np.zeros(0, int)
        n = group[-1] + 1 if len(z) else 0
        size = np.bincount(group, a, n)
        mid = np.bincount(group, a * z, n) / np.maximum(size, 1e-30)
        keep = np.argsort(-size)[:most]
        out = sorted(ends + [float(mid[k]) for k in keep if size[k] > 0.02])
        flat = [out[0]]
        for q in out[1:]:
            if q - flat[-1] > 0.01:
                flat.append(q)
        return flat

    def completed(self, P):
        """Round shapes that only show in part: a boss that a web runs into, a slot's end"""
        import manifold3d as md
        if not 8 <= len(P) <= 700:
            return []
        P = np.asarray(P, float)
        d = np.roll(P, -1, 0) - P
        n = np.hypot(*d.T)
        turn = np.arctan2(d[:, 0] * np.roll(d[:, 1], -1) - d[:, 1] * np.roll(d[:, 0], -1), (d * np.roll(d, -1, 0)).sum(1))
        out, k = [], 0
        start = int(np.argmax(np.abs(turn)))                          # begin at a corner
        idx = np.roll(np.arange(len(P)), -start - 1)
        while k < len(P) - 3:
            i = idx[k]
            j, tw = k, turn[i]
            if abs(tw) < 0.01 or abs(tw) > 0.7:
                k += 1
                continue
            while j + 1 < len(P) and abs(turn[idx[j + 1]] - tw) < 0.15 * abs(tw) + 0.004 and abs(n[idx[j + 1]] - n[i]) < 0.12 * n[i] + 0.004:
                j += 1
            if j - k >= 2 and abs(tw) * (j - k + 1) > 0.9:            # some fifty degrees of it
                from .segment import fit_circle
                R = P[[idx[q] for q in range(k, min(j + 2, len(P)))]]
                f = fit_circle(R)
                if f is not None and f[2] < 0.03 and f[1] < 0.6 * np.ptp(self.m.V, axis=0).max():
                    a = np.arange(96) * 2 * np.pi / 96
                    out.append(md.CrossSection([np.asarray(f[0]) + f[1] * np.c_[np.cos(a), np.sin(a)]]))
            k = max(j, k + 1)
        return out

    def finish(self, s, old=0):
        """Which points each outline covers, whatever its height"""
        A = np.array([np.asarray(c.winding_number(s.Q)) != 0 for c in s.cs[old:]], bool).reshape(-1, len(self.P))
        n = [sum(sides(p) for p in c.to_polygons()) for c in s.cs[old:]]
        s.price += [STEP + LINE * min(200, k) for k in n]
        s.n += [k + 1 for k in n]                 # one face for each side, and one at the end
        over = self.shade(s.d)
        for c in s.cs[old:]:                      # a round hole leaves its wall and nothing else
            k = [sides(p, over) for p in c.to_polygons()]
            s.m.append(sum(k) + (max(k, default=0) > 1))
        s.A = A if s.A is None else np.vstack([s.A, A])

    def shade(self, d):
        """The part seen along d, a hair larger, in the directions of frame(d)"""
        import manifold3d as md
        key = tuple(np.round(d, 5))
        if key not in self.shades:
            self.shades[key] = shadow(self.b, np.asarray(d, float))[0].simplify(0.01).offset(0.03, md.JoinType.Miter, 2.0)
        return self.shades[key]

    def cut_faces(self, group):
        """Faces that ready steps leave where they are cut out"""
        n = max((len(q.ents) for f in group for q in loops_of(f)), default=0) > 1
        for f in group:
            if f["type"] == "hole":
                n += len(f["points"]) * (1 + (f["kind"] != "simple") + (not f.get("through")))
            for q in loops_of(f):
                P = q.polygon(0.02)
                if f["type"] == "extrude":        # from the plane of its sketch into the directions of frame()
                    pl = f["plane"]
                    d = np.asarray(pl["n"], float)
                    u, v = frame(d)
                    X = P[:, :1] * np.asarray(pl["u"], float) + P[:, 1:] * np.asarray(pl["v"], float) + np.asarray(pl["o"], float)
                    n += sides(np.c_[X @ u, X @ v], self.shade(d))
                else:
                    n += sides(P)
        return n

    @staticmethod
    def corners(p):
        p = np.asarray(p, float)
        a, rim = abs(area2(p)), np.hypot(*(np.roll(p, -1, 0) - p).T).sum()
        if len(p) > 10 and 4 * np.pi * a > 0.985 * rim * rim:
            return 1                              # a circle
        return len(shells.straight(p, 0.06))

    def offer(self, feats, whole=False):
        """Steps that another way of looking at the part came up with, each as a tool of its own. A pattern or a mirror goes
        with what it repeats. whole: they are a complete history, and that is a line to start from"""
        from . import verify
        have = {q[0].tobytes(): i for i, q in enumerate(self.ready)}
        line, repeated = [], {id(q) for f in feats if f.get("of") for q in f["of"]}
        for f in feats:
            if time.time() > self.until:
                return
            k = f["type"]
            if k in ("fillet", "chamfer", "thread") or id(f) in repeated:
                continue                          # roundings are found again at the end
            if k == "shell" or "until" in f:
                whole = False
                continue
            group = [f] if not f.get("of") else [*f["of"], f]
            kinds = {q.get("op", "cut") if q["type"] != "hole" else "cut" for q in group if not q.get("of")}
            if len(kinds) != 1 or any("until" in q or q["type"] in ("shell", "thread") for q in group):
                whole = False
                continue
            add = kinds != {"cut"}
            copy = {id(q): dict(q, body=0) for q in group}
            for q in copy.values():
                if q.get("of"):
                    q["of"] = [copy.get(id(x), x) for x in q["of"]]
            group = list(copy.values())
            try:
                if any(q["type"] == "hole" for q in group):
                    block = self.block()
                    b = block - verify.simulate(group, 1, start=[block])[0]
                else:
                    alike = {id(q): dict(q, op="new" if n == 0 else "pattern" if q.get("of") else "join") for n, q in enumerate(group)}
                    for q in alike.values():
                        if q.get("of"):
                            q["of"] = [alike.get(id(x), x) for x in q["of"]]
                    b = verify.simulate(list(alike.values()), 1)[0]
                k = self.inside(b)
            except (ValueError, RuntimeError, KeyError, IndexError, TypeError):
                whole = False
                continue
            if not k.any():
                continue
            key, new = np.packbits(k).tobytes(), (np.packbits(k), k, float(STEP * cost(group, abs(self.m.volume))), group)
            self.solids[id(group)] = b
            if key not in have:
                have[key] = len(self.ready)
                self.ready.append(new)
            elif new[2] < self.ready[have[key]][2] - 1e-9 and (add or any(f["type"] == "hole" for f in self.ready[have[key]][3])):
                self.ready[have[key]] = new       # the same, but simpler to draw
            line.append((("ready", have[key]), add))
        if whole and line and line[0][1]:
            self.known.append(line)

    # ------------------------------------------------------------- playing
    def pack(self, share=1.0):
        """Points that no step can tell apart count as one, with the weight of them all: fewer to add up. share: look at
        some of the points only"""
        N = len(self.P)
        use = np.arange(N) if share >= 1 else np.sort(self.rng.choice(N, int(share * N), replace=False))
        r = lambda n: self.rng.integers(1 << 63, size=n, dtype=np.uint64)
        h = r(2)[self.T[use].astype(int)]
        for s in self.sides:
            h = h + r(len(s.levels) + 1)[s.slab[use]]
            for q, x in zip(s.A[:, use], r(len(s.A))):
                h[q] += x
        for q, x in zip(self.ready, r(len(self.ready))):
            h[q[1][use]] += x
        _, one, which = np.unique(h, return_index=True, return_inverse=True)
        self.v = np.bincount(which.reshape(-1), self.w[use]) * (N / len(use))
        one = use[one]
        self.t, self.sizes = self.T[one], {}
        for s in self.sides:
            s.pack(one)
        self.R = np.array([q[1][one] for q in self.ready], np.float32).reshape(-1, len(one))
        self.p = np.array([q[2] for q in self.ready])
        for q in self.ready:                      # one may have been replaced by a simpler one
            if id(q[3]) not in self.count:
                self.count[id(q[3])] = sum(sides(e.polygon(0.02)) for f in q[3] for e in loops_of(f)) + 1, self.cut_faces(q[3]), q[3]
        self.n = np.array([self.count[id(q[3])][:2] for q in self.ready], float).reshape(-1, 2).T
        self.holes = np.array([any(f["type"] == "hole" for f in q[3]) for q in self.ready], bool)      # those only cut

    def bits(self, t):
        """The points a step fills or clears"""
        if t[0] == "ready":
            return self.R[t[1]] > 0
        s = self.sides[t[0]]
        k = np.zeros(len(self.t), bool)
        a, b = s.first[t[2] + 1], s.first[t[3] + 1]
        k[s.order[a:b]] = s.now[t[1], a:b] > 0
        return k

    @staticmethod
    def done(S, step):
        """The body after this step"""
        return S | step[2] if step[1] else S & ~step[2]

    def price(self, t):
        return self.ready[t[1]][2] if t[0] == "ready" else self.sides[t[0]].price[t[1]]

    def faces(self, line):
        """About as many faces this line makes"""
        return float(sum(self.n[0 if q[1] else 1][q[0][1]] if q[0][0] == "ready" else
                         (self.sides[q[0][0]].n if q[1] else self.sides[q[0][0]].m)[q[0][1]] for q in line))

    def scrap(self, line):
        """Points for a history that cannot begin with its biggest shape, because something is cut before that would harm it"""
        adds = [(self.size(q), i) for i, q in enumerate(line) if q[1]]
        if len(adds) < 2:
            return 0.0
        big, at = max(adds, key=lambda q: (q[0], -q[1]))
        first = adds[0][0]
        if not at or big < 1.15 * first:
            return 0.0
        harm = any(not q[1] and float(self.v[q[2] & line[at][2] & self.t].sum()) > 0.15 for q in line[:at])
        return 1.5 + 4.0 * (big - first) / max(big, 1e-9) if harm else 0.0

    def size(self, q):
        """How much of the part a step fills"""
        if q[0] not in self.sizes:
            self.sizes[q[0]] = float(self.v[q[2] & self.t].sum())
        return self.sizes[q[0]]

    def lost(self, line):
        S, seen, c, last = np.zeros(len(self.t), bool), set(), 0.0, None
        c += self.over * max(0.0, self.faces(line) - self.budget) + max(0, sum(bool(q[1]) for q in line) - 5) + self.scrap(line)
        for q in line:
            S, t = self.done(S, q), q[0]
            c += self.price(t)
            if last is not q[1]:                  # a cut in between: joining the two sketches would fill it
                seen, last = set(), q[1]
            if t[0] != "ready":                   # several outlines between the same heights share a sketch
                key = (t[0], t[2], t[3], q[1])
                c -= STEP if key in seen else 0.0
                seen.add(key)
        return float(self.v[S != self.t].sum()) + c

    def off(self, line):
        """How much of the part this line gets wrong, in points"""
        S = np.zeros(len(self.t), bool)
        for q in line:
            S = self.done(S, q)
        return float(self.v[S != self.t].sum())

    def best_new(self, S, C, add, wild=0.0, there=(), harm=1.0):
        """The best tool to put in where the body is S and only the points C still count: (gain, tool). there: the sketches
        that are in the history already; one more outline in those is no step of its own. harm: how much it counts what the
        step does wrong, where another one is to mend that"""
        g = np.where(C & (~S if add else S), np.where(self.t == add, self.v, -harm * self.v), 0.0)
        g = g.astype(np.float32)
        top = (0.0, None)
        noise = lambda n: 1 + wild * self.rng.random(n)
        for i, s in enumerate(self.sides):
            K = len(s.levels)
            h = g[s.order]
            sums = np.stack([s.now[:, a:b] @ h[a:b] for a, b in zip(s.first[1:K], s.first[2:K + 1])], 1)
            c = np.cumsum(np.c_[np.zeros(len(s.cs)), sums], 1)       # c[k]: everything below level k
            low = np.minimum.accumulate(c, 1)
            v = c - low
            j = v.argmax(1)
            r = np.arange(len(s.cs))
            price = np.asarray(s.price) + self.over * np.maximum(0.0, np.asarray(s.n if add else s.m) - max(0.0, self.room))
            for a, b in there.get((i, add), ()) if there else ():
                gain = c[:, b] - c[:, a] - price + STEP
                q = int(gain.argmax())
                if gain[q] > top[0]:
                    top = float(gain[q]), (i, q, a, b)
            gain = (v[r, j] - price) * noise(len(s.cs))
            q = int(gain.argmax())
            if gain[q] > top[0]:
                hi = int(j[q])
                lo = int(np.nonzero(c[q, :hi + 1] <= low[q, hi] + 2e-5)[0][-1])
                if hi > lo:
                    top = float(gain[q]), (i, q, lo, hi)
        if self.ready:
            gain = (self.R @ g - self.p - self.over * np.maximum(0.0, self.n[0 if add else 1] - max(0.0, self.room))) * noise(len(self.ready))
            gain = np.where(self.holes, -1.0, gain) if add else gain
            q = int(gain.argmax())
            if gain[q] > top[0]:
                top = float(gain[q]), ("ready", q)
        return top

    def settle(self, line, wild=0.0, deep=False, end=9e99):
        """Put steps in, take them out and stretch them until nothing helps any more. deep: look twice before giving up"""
        N, stuck, end = len(self.t), False, min(end, self.until)
        now = self.lost(line)
        for turn in range(80):
            if time.time() > end:
                break
            n = len(line)
            self.room = self.budget - self.faces(line)
            S = [np.zeros(N, bool)]
            for q in line:
                S.append(self.done(S[-1], q))
            C = [np.ones(N, bool)]
            for q in line[::-1]:
                C.append(C[-1] & ~q[2])
            C = C[::-1]
            there = {}
            for q in line:
                if q[0][0] != "ready":
                    there.setdefault((q[0][0], q[1]), set()).add(q[0][2:])
            cuts = [i for i, q in enumerate(line) if not q[1]]
            spots = {(0, True), (n, True), (n, False)} | ({(cuts[0], True), (cuts[0], False)} if cuts else set())
            spots |= {(int(self.rng.integers(n + 1)), bool(self.rng.random() < 0.5))} if n > 2 else set()
            if stuck:                             # everywhere, before giving up
                spots |= {(i, add) for i in range(n + 1) for add in (True, False)}
            ideas = []
            for i, add in spots:
                if not add and i == 0:
                    continue
                v, t = self.best_new(S[i], C[i], add, wild if turn < 3 else 0, there)
                if t is not None:
                    ideas.append((v, line[:i] + [(t, add, self.bits(t))] + line[i:]))
            tries = [q for v, q in sorted(ideas, key=lambda x: -x[0])[:3]]
            tries += [line[:i] + line[i + 1:] for i in range(n)]
            if stuck:                             # two that change places, or one instead of two
                tries += [line[:i] + [line[i + 1], line[i]] + line[i + 2:] for i in range(n - 1) if line[i][1] != line[i + 1][1] and (i or line[1][1])]
                for i in range(n - 1):
                    t = self.best_new(S[i], C[i + 2], line[i][1], 0.0, there)[1] if line[i][1] == line[i + 1][1] else None
                    if t is not None:
                        tries.append(line[:i] + [(t, line[i][1], self.bits(t))] + line[i + 2:])
                # the whole boss first, then what is bored out of it: either alone looks wrong (Codex's idea)
                for i, add in [(i, add) for i in range(n + 1) for add in (True, False) if add or i]:
                    if time.time() > end:
                        break
                    t = self.best_new(S[i], C[i], add, 0.15, there, 0.18)[1]
                    if t is not None:
                        q = (t, add, self.bits(t))
                        t = self.best_new(self.done(S[i], q), C[i], not add, 0.0, there)[1]
                        if t is not None:
                            tries.append(line[:i] + [q, (t, not add, self.bits(t))] + line[i:])
            score = [self.lost(q) for q in tries]
            if not score or min(score) > now - 0.02:
                # nothing to put in or take out: a step with another outline or other ends in the place of an old one?
                better = None
                for i in range(n):
                    t = self.best_new(S[i], C[i + 1], line[i][1], 0.0, there)[1]
                    if t is not None and t != line[i][0]:
                        q = line[:i] + [(t, line[i][1], self.bits(t))] + line[i + 1:]
                        v = self.lost(q)
                        if v < now - 0.02:
                            better, now = q, v
                if better is None and (stuck or not deep):
                    break
                stuck, line = better is None, better or line
                continue
            line, now, stuck = tries[int(np.argmin(score))], min(score), False
        return now, line

    def solve(self, patience):
        """The best line found in this time: many starts on a quarter of the points, the best of them on all"""
        begun, seen = time.time(), []
        end = min(self.until, begun + patience)
        again = lambda line: [(t, add, self.bits(t)) for t, add, *_ in line]
        if patience > 3:
            self.pack(0.25)
            known = sorted(((self.lost(q), q) for q in map(again, self.known)), key=lambda q: q[0])[:4]
            seen = [self.settle([], end=end)] + [self.settle(q, end=end) for _, q in known]     # answers from before, now that there is more to draw with
            seen.sort(key=lambda q: q[0])
            trace("  %d kinds of points; first" % len(self.t), round(seen[0][0], 2), len(seen[0][1]), "known", [round(v, 1) for v, _ in known])
            stale = tries = 0
            while time.time() < begun + 0.7 * (end - begun) and stale < 200:
                v, line = seen[0] if self.rng.random() < 0.6 else seen[int(self.rng.integers(len(seen)))]
                n = len(line)
                if n and self.rng.random() < 0.85:                # forget some of it, and look again
                    k = self.rng.random(n) > (0.15 + 0.5 * self.rng.random())
                    if self.rng.random() < 0.3:
                        k[0] = False
                    got = self.settle([q for q, on in zip(line, k) if on], 0.3, end=end)
                else:
                    got = self.settle([], 0.5, end=end)
                stale, tries = stale + 1, tries + 1
                if got[0] < seen[0][0] - 0.02:
                    stale = 0
                    trace("  better", round(got[0], 2), len(got[1]))
                if not any(abs(got[0] - v) < 1e-6 for v, _ in seen):
                    seen = sorted(seen + [got], key=lambda q: q[0])
                    # the best ones, and the best of every length: a short one may only lack one good step
                    short = {len(line): (v, line) for v, line in seen[::-1]}
                    seen = seen[:6] + [q for q in sorted(short.values(), key=lambda q: q[0]) if not any(q[1] is w[1] for w in seen[:6])][:5]
            trace("  %d starts" % tries)
        lines = [q for _, q in seen[:5]]
        self.pack()
        seen = [self.settle(again(q), deep=True, end=end + 0.1 * patience) for q in lines or [[]]]
        for _ in range(30):                       # and once more with all of them
            if time.time() > end:
                break
            v, line = min(seen, key=lambda q: q[0])
            k = self.rng.random(len(line)) > 0.3
            seen.append(self.settle([q for q, on in zip(line, k) if on], 0.2, end=end))
        seen.sort(key=lambda q: q[0])
        self.known = [[q[:2] for q in line] for _, line in seen[:4]]
        self.others = [line for _, line in seen[1:4]]
        return seen[0]

    def give_up(self):
        """Steps that turned out not to be drawable are not offered again"""
        for t in self.failed:
            if t[0] != "ready":
                self.sides[t[0]].price[t[1]] = 1e3
        n, self.failed = len(self.failed), set()
        return n

    # ------------------------------------------------------------- drawing
    def drawn(self, line, teller):
        """Features for this line, or None"""
        rows = [("ready", self.ready[t[1]][3], add, t) if t[0] == "ready" else ((t[0], t[2], t[3]), self.sides[t[0]].cs[t[1]], add, t) for t, add, *_ in line]
        out = []
        for key, c, add, t in rows:
            op = "join" if add else "cut"
            if not out and not add:               # the body this was to be cut from could not be drawn
                return None
            if key == "ready":
                new = {id(q): dict(q, body=0) for q in c}
                for f in new.values():
                    if f.get("of"):
                        f["of"] = [new.get(id(q), q) for q in f["of"]]
                    elif f["type"] != "hole":
                        f["op"] = op
                    elif add:
                        return None
                    f["piece"], f["residual"] = teller.no + 5000 + len(out), True
                out += new.values()
                continue
            s = self.sides[key[0]]
            fs = self.sketch(teller, c, s.d, float(s.levels[key[1]]), float(s.levels[key[2]]), op)
            if fs is None:                        # without it the rest means something else
                trace("  could not draw", key, round(c.area(), 1))
                self.failed.add(t)
                return None
            out += self.nested(fs) if out else fs     # the first one has nothing about it that its cuts could spoil
        return out

    @staticmethod
    def nested(fs):
        """An outline and the openings in it as one sketch: cuts of their own would go through whatever is there already"""
        blends = [f for f in fs if f["type"] in ("fillet", "chamfer")]
        fs = [f for f in fs if f["type"] not in ("fillet", "chamfer")]
        a = fs[0]
        if len(fs) < 2 or any(f["type"] != "extrude" or "taper" in f or "until" in f or len(f["loops"]) != 1 or abs(f["distance"] - a["distance"]) > 1e-6 or
                              f["dir"] != a["dir"] or np.abs(np.asarray(f["plane"]["o"], float) - np.asarray(a["plane"]["o"], float)).max() > 1e-6 or
                              np.abs(np.asarray(f["plane"]["u"], float) - np.asarray(a["plane"]["u"], float)).max() > 1e-9 for f in fs):
            return fs + blends
        return [dict(a, loops=[q for f in fs for q in f["loops"]])] + blends

    def sketch(self, teller, c, d, lo, hi, op):
        """A straight step with this outline, drawn as plainly as it can be without covering other points than it should"""
        from . import verify
        want = self.inside(air.prism(c, d, lo, hi))
        best = None
        if op == "cut" and drilled(c):            # what can be drilled is a Hole
            m = air.mesh_of(air.prism(c, d, lo, hi), self.tol)
            fs = teller.solve(m, "cut") if m is not None else None
            if fs and all(f["type"] == "hole" for f in fs):
                block = self.block()
                try:
                    if float(self.w[self.inside(block - verify.simulate([dict(f, body=0) for f in fs], 1, start=[block])[0]) != (want & self.inside(block))].sum()) < 0.25:
                        return fs
                except (ValueError, RuntimeError, KeyError, IndexError):
                    pass
        for k in range(4):
            if k == 0:
                fs = teller.draw(c, d, lo, hi, op)
            else:                                 # taken more roughly each time; at last just from corner to corner
                q = air.plain(c, (0, 0.01, 0.02, 0.03)[k], (0, 0.03, 0.06, 0.1)[k])
                fs = None
                if q is not None and k < 3:
                    fs = teller.traced(q, d, lo, hi, op, (0, 0.006, 0.012)[k])
                elif q is not None and sum(len(p) for p in q.to_polygons()) < 400:
                    fs = self.straight(teller, q, d, lo, hi, op)
            if not fs or any(f["type"] in ("fillet", "chamfer") and k for f in fs):
                continue
            try:
                got = self.inside(verify.simulate([dict(f, body=0, op="new" if i == 0 else f.get("op")) if f["type"] not in ("fillet", "chamfer") else dict(f, body=0)
                                                   for i, f in enumerate(fs if fs[0].get("op") == op else sorted(fs, key=lambda f: f.get("op") != op))
                                                   ] if op == "join" else self.turned_over(fs), 1)[0])
            except (ValueError, RuntimeError, KeyError, IndexError):
                continue
            off = float(self.w[got != want].sum())
            if best is None or off < best[0] - 0.05:
                best = off, fs
            if off < 0.25:
                break
        if best and best[0] > 0.25:
            trace("  drawn with", round(best[0], 2), "points off", len(best[1]), "steps")
        return best[1] if best else None

    @staticmethod
    def turned_over(fs):
        """A cut, looked at as if it were a body"""
        flip = {"join": "cut", "cut": "join"}
        out = [dict(f, body=0, op=flip.get(f.get("op"), f.get("op"))) for f in fs if f["type"] not in ("fillet", "chamfer")]
        out.sort(key=lambda f: f["op"] != "join")
        out[0]["op"] = "new"
        return out

    @staticmethod
    def straight(teller, q, d, lo, hi, op):
        """The same from corner to corner"""
        from .loops import Loop
        u, v = frame(d)
        t = lambda x: [float(y) for y in x]
        flip = {"join": "cut", "cut": "join"}
        teller.no += 1
        rings = sorted((np.asarray(p, float) for p in q.to_polygons()), key=lambda p: -area2(p))
        return [dict(type="extrude", op=op if area2(p) > 0 else flip[op], loops=[Loop([dict(t="line", a=p[i], b=p[(i + 1) % len(p)]) for i in range(len(p))], p)], dir=1,
                     distance=hi - lo, on_face=True, plane=dict(n=t(d), u=t(u), v=t(v), o=t(np.asarray(d) * lo), offset=round(lo, 10)), piece=teller.no, residual=True) for p in rings]


def finish_off(z, teller, feats, until):
    """The small things: a hole or a lug gains next to nothing in the search, so it stops before them. What is too much and what
    is missing is looked at piece by piece here, and each piece gets the step that mends it, as long as the part has faces left"""
    from .faces import of_solid
    from .verify import simulate
    try:
        H = simulate([dict(f, body=0) for f in feats], 1)[0]
        ds = [s.d for s in z.sides[:8]]
        room, out = z.most - of_solid(H), list(feats)
        for op in ("cut", "join"):
            left = H - z.b if op == "cut" else z.b - H
            if room < 2 or left.is_empty() or time.time() > until:
                continue
            for f in shells.details(teller, left, op, ds, time.time() + 0.6 * (until - time.time()), 24):
                f = dict(f, body=0)
                G = simulate([f], 1, start=[H])[0]
                if G.is_empty() or f["type"] in ("fillet", "chamfer"):
                    continue
                before, after = (H - z.b).volume() + (z.b - H).volume(), (G - z.b).volume() + (z.b - G).volume()
                if before - after < 0.5 * abs(H.volume() - G.volume()) or before - after < 2e-5 * z.b.volume():
                    continue                      # it does as much harm as good
                n = 2 + sum(sides(q.polygon(0.02)) for q in loops_of(f)) if f["type"] != "hole" else len(f["points"])
                if n > room:
                    continue
                out.append(f)
                room, H = room - n, G
        trace("  finished off with %d more steps" % (len(out) - len(feats)))
        return out
    except (ValueError, RuntimeError, KeyError, IndexError, TypeError) as e:
        trace("  not finished off:", type(e).__name__, e)
        return feats


def model(rec, m, tol, pick=0, patience=120, pool=()):
    """A complete history, or None. pool: steps that others have found."""
    from . import verify
    from .hand import Hand
    from .overshoot import overshoot
    global STEP, LINE
    STEP, LINE = PRICES[pick % 3]
    t0 = time.time()
    patience *= 0.75                              # what is found still has to be rounded, checked and told, and that takes its time too
    end = t0 + patience
    h = Hand(rec, m, tol, end)
    h.teller.rough = 0.02
    z = Puzzle(m, end, tol, pick)
    z.library()
    for feats in pool:
        z.offer(feats, True)
    if patience > 25:
        z.enrich(min(15.0, 0.16 * patience))
    trace("  %d ready steps, %.1f s" % (len(z.ready), time.time() - t0))
    if not z.sides and not z.ready:
        return None
    best = None
    for turn in range(3):
        left = end - time.time()
        if turn and left < 0.2 * patience:
            break
        v, line = z.solve(0.3 * left)
        trace("  puzzle", round(v, 2), "steps", len(line), "wrong %.2f" % z.off(line), "%.1f s" % (time.time() - t0))
        feats = z.drawn(line, h.teller) if line else None
        for other in z.others if not feats else ():
            feats = feats or z.drawn(other, h.teller)
        if not feats and z.give_up() and turn < 2:
            continue
        if not feats or not any(f.get("op") == "join" for f in feats):
            break
        try:
            H = verify.simulate([dict(f, body=0, **({"op": "new"} if i == 0 else {})) for i, f in enumerate(feats)], 1)[0]
        except (ValueError, RuntimeError, KeyError, IndexError) as e:
            trace("  not simulated:", e)
            break
        hit = h.far(h.P, H, 0.08) < 0.08
        trace("  drawn", len(feats), "right %.1f%%" % (100 * hit.mean()), "points off %.2f" % z.w[z.inside(H) != z.T].sum(), "%.1f s" % (time.time() - t0))
        h.until = time.time() + (0.45 if turn < 2 else 0.9) * (end - time.time())
        old = {id(f) for f in feats}
        got = h.grow(feats, H, hit)               # what no outline explains: lofts, turned parts, slanted cuts
        trace("  from puzzle", "lost", round(got[0], 1), "right %.1f%%" % (100 * got[2]), "steps", len(got[1]), "%.1f s" % (time.time() - t0))
        if best is None or got[0] < best[0]:
            best = got
        elif turn:
            break
        new = [f for f in got[1] if id(f) not in old]
        if new:
            z.offer(new)                          # and with those the puzzle is another one
        if got[2] < 0.88:                         # still far off: there is nothing to refine yet, the same points once more
            if not new:
                break
            continue
        try:
            H = verify.simulate([dict(f, body=0, **({"op": "new"} if i == 0 else {})) for i, f in enumerate(got[1])], 1)[0]
        except (ValueError, RuntimeError, KeyError, IndexError):
            break
        if not z.refocus(H, until=time.time() + 0.25 * max(0.0, end - time.time())) and not new:
            break
    if best is None or best[2] < 0.2:             # the body of a sculpted part is a start, and better than nothing
        return None
    lost, feats, right = best
    feats[0]["op"] = "new"
    feats = finish_off(z, h.teller, feats, max(end, time.time() + 0.05 * patience))
    overshoot([f for f in feats[1:] if f["type"] == "extrude"], m)
    for f in feats:
        f["body"] = 0
        f.setdefault("piece", 0)
    return feats
