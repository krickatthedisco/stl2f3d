"""The same solid, told the way a designer would draw it.

A history can be exact and still be poor: slabs stacked up to follow a slope, forty-eight teeth drawn in
one outline, steps of a few hundredths. Starting from the finished solid (before edges are rounded), this
draws the outline from one side, cuts away whatever can be seen past from the other sides, turns repeated
shapes in an outline into one cut or boss plus a pattern, and leaves pockets for the end."""
import time
import numpy as np
from . import air, semantics
from . import loops as L2
from .loops import Loop
from .mesh import Mesh, area2, frame
from .overshoot import STEPS, overshoot, push

BLENDS = ("fillet", "chamfer")
CURVES = dict(line=1, circle=1, arc=1.2, ellipse=1.5, spline=3)


trace = lambda *a: None                           # set this to print() to see why a story was dropped


def loops_of(f):
    return f.get("loops", []) + f.get("loops2", []) + [q for k in f.get("mids", []) for q in k["loops"]]


def sliver(f, volume):
    """A step, wall or scrap so thin that nobody draws it."""
    if f["type"] not in ("extrude", "loft") or not f.get("loops") or "until" in f:
        return False
    P = f["loops"][0].polygon(0.1)
    a, rim = abs(area2(P)), np.hypot(*(np.roll(P, -1, 0) - P).T).sum()
    return min(f.get("distance", 9), 2 * a / max(rim, 1e-9)) < 0.18 or a * f.get("distance", 9) < 1e-4 * volume


def cost(feats, volume):
    """What a history costs to read: its steps, its curves, and a fine for slivers."""
    c = 0.0
    for f in feats:
        k = f["type"]
        # roundings are part of the design: a part has as many as it needs, and they are easy to read
        c += 0.3 if k in ("fillet", "chamfer") else 0.6 if k in ("mirror", "pattern_rect", "pattern_circ", "copy") else 1.0
        n = sum(CURVES.get(e["t"], 2) for q in loops_of(f) for e in q.ents)
        c += 0.06 * n + 0.1 * max(0, n - 12)      # a sketch with many curves is hard to work with
        c += 1.0 * len(f.get("mids", []))         # every section of a loft is a step of its own
        c += 3.0 * sliver(f, volume)
    return c


# ------------------------------------------------------------------ shadows

def shadow(b, a):
    """Outline of a solid seen along a, in the directions of frame(a) -> (cross-section, lowest, highest)."""
    u, v = frame(a)
    t = b.transform(np.c_[np.array([u, v, a]), np.zeros(3)].astype(float))
    box = t.bounding_box()
    return t.project(), box[2], box[5]


def ways(N, most=9, least=0.03):
    """Directions many walls run along, best first."""
    key = np.round(N.N * np.sign(N.N[np.arange(len(N.N)), np.abs(N.N).argmax(1)])[:, None], 4)
    U, inv = np.unique(key, axis=0, return_inverse=True)
    w = np.bincount(inv.reshape(-1), N.area)
    U = U / np.linalg.norm(U, axis=1)[:, None]
    top = np.argsort(-w)[:16]
    cand = [U[k] for k in top]
    for i in range(min(10, len(top))):
        for j in range(i):
            d = np.cross(U[top[i]], U[top[j]])
            if np.linalg.norm(d) > 0.08:
                cand.append(d / np.linalg.norm(d))
    out = []
    for d in cand:
        k = int(np.argmax(np.abs(d)))
        d = d * np.sign(d[k])
        d = np.eye(3)[k] if d[k] > np.cos(np.radians(0.02)) else d
        if any(abs(d @ q) > 1 - 1e-6 for _, q in out):
            continue
        along = N.area[np.abs(N.N @ d) < 3e-4].sum() / N.area.sum()
        out.append((float(along), d))
    out.sort(key=lambda x: -x[0])
    return [d for s, d in out[:most] if s > least]


def parts(cs, thin=0.012):
    """The separate pieces of a cross-section that have some width."""
    import manifold3d as md
    core = cs.offset(-thin, md.JoinType.Miter, 2.0)
    out = []
    for c in core.decompose() if not core.is_empty() else ():
        q = c.offset(2 * thin, md.JoinType.Miter, 2.0) ^ cs
        if not q.is_empty() and q.area() > 1e-3:
            out.append(q)
    return out


def drilled(cs):
    """A plain round opening: left for the end, so that it becomes a hole with its countersink."""
    from .segment import fit_circle
    P = cs.to_polygons()
    f = fit_circle(np.asarray(P[0], float)) if len(P) == 1 and len(P[0]) >= 10 else None
    return f is not None and f[2] < 0.03


def rings(cs):
    """Outer outlines only."""
    import manifold3d as md
    P = [np.asarray(p, float) for p in cs.to_polygons()]
    P = [p for p in P if area2(p) > 0]
    return md.CrossSection(P) if P else None


def loops_all(fs):
    return [q for f in fs for q in f["loops"]]


class Teller:
    def __init__(self, rec, N, tol):
        self.rec, self.N, self.tol, self.no = rec, N, tol, 1000
        self.rounds = False                       # may the base outline bring fillets of its own?
        self.rough = 0.0                          # mm; how freely an outline may be drawn, if that makes it plainer
        self.solid, self.volume = air.solid_of(N), N.volume
        rec.full, rec.windows, rec.started, rec.solids = N, [], time.time(), 0

    def draw(self, cs, a, lo, hi, op, rounds=False):
        """Features for a straight bar with this outline, drawn along a, or None. rounds: its corners may be
        fillets of their own; "all": find those."""
        from .skins import gap
        cs = air.plain(cs)
        if cs is None:
            return None
        cs = air.sharpened(cs, self.N, a, *frame(a), lo, hi)
        fs = None if rounds == "all" else self.traced(cs, a, lo, hi, op)
        if self.rough and (fs or rounds == "all"):
            plain = air.plain(cs, self.rough, 4 * self.rough)
            got = self.traced(plain, a, lo, hi, op, 0.4 * self.rough) if plain is not None else None
            if got and (not fs or len(got) <= len(fs) and sum(len(q.ents) for q in loops_all(got)) < sum(len(q.ents) for q in loops_all(fs))):
                P = [q.polygon(0.05) for q in loops_all(got)]
                X = np.vstack([np.asarray(p, float) for p in cs.to_polygons()])       # its corners, as they are
                if np.min([gap(X, p) for p in P], axis=0).max() < 1.5 * self.rough:
                    fs = got
        if fs:
            return fs
        m = air.mesh_of(air.prism(cs, a, lo, hi), self.tol)
        return self.solve(m, op, a, rounds) if m is not None else None

    def traced(self, cs, a, lo, hi, op, tol=None):
        """The same straight from the outline. What it is made of shows there already, and that is a hundred times
        faster than looking for surfaces. None if that goes wrong."""
        u, v = frame(a)
        t = lambda x: [float(q) for q in x]
        out, tol = [], tol or self.tol
        for P in cs.to_polygons():
            P = np.asarray(P, float)
            d = np.hypot(*(np.roll(P, -1, 0) - P).T)
            # a flat on a round bar has its two ends on the circle as well, but it is longer than the other facets
            f = L2.fit_ellipse(P, max(6 * tol, 0.012)) if len(P) >= 10 and d.max() < 1.7 * np.median(d) else None
            if f:
                ents = [f]
            else:
                d = np.roll(P, -1, 0) - P         # begin at the sharpest corner
                w = np.arctan2(d[:, 1], d[:, 0])
                k = int(np.argmax(np.abs((w - np.roll(w, 1) + np.pi) % (2 * np.pi) - np.pi)))
                Q = np.roll(P, -k, 0)
                ents = L2.plainest(P, max(4 * tol, 0.006)) if len(P) <= 150 else L2.free_ents(np.vstack([Q, Q[:1]]), tol, True)
                if len(ents) > 1:
                    ents = L2.tidy_ents(ents, tol)
                    L2.trim_corners(ents)
            q = L2.Loop(ents, P).tidy()
            if len(ents) < 2 and ents[0]["t"] == "line" or not L2.faithful(q, P, tol):
                return None
            out.append(q)
        if not out or not any(area2(q.raw) > 0 for q in out):
            return None
        out.sort(key=lambda q: -area2(q.raw))
        flip = {"join": "cut", "cut": "join"}
        self.no += 1
        return [dict(type="extrude", op=op if area2(q.raw) > 0 else flip[op], loops=[q], dir=1, distance=float(hi - lo), on_face=True,
                     plane=dict(n=t(a), u=t(u), v=t(v), o=t(np.asarray(a) * lo), offset=round(float(lo), 10)), piece=self.no, residual=True) for q in out]

    def solve(self, m, op, only=None, rounds=False):
        rec = self.rec
        keep, rec.unexplained, blends = rec.unexplained, [], rec.blend_surfs
        rec.blend_surfs, rec.only = list(blends), only
        try:
            fs = rec.solid(m, op, 1)
            if not fs or rec.unexplained or only is not None and not rounds and any(f["type"] in BLENDS for f in fs):
                return None
            if rounds:
                blends = rec.blend_surfs
        except (ValueError, IndexError, RuntimeError, np.linalg.LinAlgError):
            return None
        finally:
            rec.unexplained, rec.blend_surfs, rec.only = keep, blends, None
        self.no += 1
        for f in fs:
            f["piece"], f["residual"] = self.no, True
        return fs

    def drilled_out(self, q):
        """A leftover with a round bore in it: the bore first, as wide at every depth as the part leaves room
        for, then what remains. It may break out through a slope, where only a piece of it is seen.
        -> features or None"""
        import manifold3d as md
        from . import blades, shells
        got = blades.spin_axis(q, self.N.diag)
        if got is None:
            return None
        a, c = got
        M = np.array([*frame(a), a])
        Z = np.c_[M, -M @ c].astype(float)
        t, body = q.transform(Z), self.solid.transform(Z)
        lo, hi = t.bounding_box()[2], t.bounding_box()[5]

        def room(z):
            """(radius that fits round the axis, share of the way round where the wall is that close)"""
            P = [np.asarray(p, float) for p in body.slice(float(z)).to_polygons()]
            if sum(shells.inside(p, np.zeros(2)) for p in P) % 2:
                return 0.0, 1.0
            X = [p[k] + (np.roll(p, -1, 0) - p)[k] * w for p in P for w in (0, 0.5) for k in [slice(None)]]
            X = np.vstack(X) if X else np.array([[99.0, 0]])
            r = np.hypot(*X.T)
            if not len(P):
                return 99.0, 0.0
            r0 = min(shells.skins.gap(np.zeros((1, 2)), p)[0] for p in P)
            near = X[r < r0 * 1.02 + 0.03]
            return float(r0), len(np.unique((np.degrees(np.arctan2(near[:, 1], near[:, 0])) // 12))) / 30
        zs = np.linspace(lo + 1e-3, hi - 1e-3, 90)
        R = [room(z) for z in zs]
        sure = [k for k, (r, w) in enumerate(R) if r > 0.3 and w > 0.35]
        if len(sure) < 4:
            return None
        rows = [(zs[k], R[k][0]) for k in range(sure[0], sure[-1] + 1)]
        # open below or above: the drill comes from there, as wide as where it enters the wall
        P = [(lo - 0.5, rows[0][1])] if sure[0] > 0 and R[0][0] > rows[0][1] else []
        P = P + rows + ([(hi + 0.5, rows[-1][1])] if sure[-1] < len(zs) - 1 and R[-1][0] > rows[-1][1] else [])
        if not P or min(r for _, r in P) <= 0:
            P = [p for p in P if p[1] > 0]
        Q = np.array([(r, z) for z, r in P])
        Q[0, 1], Q[-1, 1] = min(Q[0, 1], lo if sure[0] == 0 else Q[0, 1]), max(Q[-1, 1], hi if sure[-1] == len(zs) - 1 else Q[-1, 1])
        ring = np.vstack([[[0, Q[0, 1]]], Q, [[0, Q[-1, 1]]]])
        ring = ring[shells.straight(ring, 0.04)]
        for i in range(1, len(ring) - 2):         # a wall that leans by a hair is upright
            if abs(ring[i, 0] - ring[i + 1, 0]) < 0.05 and abs(ring[i, 1] - ring[i + 1, 1]) > 4 * abs(ring[i, 0] - ring[i + 1, 0]):
                ring[i:i + 2, 0] = ring[i:i + 2, 0].mean()
        for i in range(len(ring) - 1):            # and a floor that does is level
            if abs(ring[i, 1] - ring[i + 1, 1]) < 0.05 and abs(ring[i, 0] - ring[i + 1, 0]) > 10 * abs(ring[i, 1] - ring[i + 1, 1]):
                ring[i:i + 2, 1] = ring[i:i + 2, 1].mean()
        bore = blades.turned_solid(ring, 96)
        if (bore ^ body).volume() > 0.02 * bore.volume():
            return None
        back = np.linalg.inv(np.vstack([Z, [0, 0, 0, 1]]))[:3]
        ring = ring if area2(ring) > 0 else ring[::-1]
        fat = max(md.CrossSection([ring]).offset(0.05, md.JoinType.Miter, 2.0).to_polygons(), key=len)
        fat = blades.turned_solid(np.asarray(fat, float), 192).transform(back)
        bore = bore.transform(back)
        m = air.mesh_of(bore, self.tol)
        out = self.solve(m, "cut") if m is not None else None
        if out is None:
            return None
        for w in (q - fat).decompose():
            if w.volume() < 2e-5 * self.volume or 2 * w.volume() < 0.05 * w.surface_area():
                continue
            r = air.mesh_of(w, self.tol)
            fs = self.solve(r, "cut") if r is not None else None
            fs = fs or self.barred(w)
            if fs is None:
                trace("    beside the bore:", round(w.volume(), 2), np.round(w.bounding_box(), 1).tolist())
                return None
            out = out + fs
        return out

    def barred(self, q):
        """Straight cuts that pass through a leftover and otherwise only through air -> features or None"""
        from . import shells
        g = q.to_mesh64()
        V, F = np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int)
        self.missed = 0.0
        ds = list(np.eye(3)) + [d for d in ways(Mesh(V, F), 12, 0.02) if np.abs(d).max() < 1 - 1e-9]
        fs = shells.details(self, q, "cut", ds, time.time() + 20)
        return fs if fs and self.missed < 0.1 * q.volume() else None

    def led_on(self, f):
        """A notch or tooth that sits on a round edge: led through the edge, into the air or the solid."""
        import manifold3d as md
        if f["type"] != "extrude" or len(f["loops"]) != 1 or "taper" in f or "until" in f:
            return
        pl = f["plane"]
        M = np.c_[pl["u"], pl["v"], pl["n"], pl["o"]].astype(float)
        lo, h = min(0.0, f["dir"] * f["distance"]), f["distance"]
        def shape(q):
            P = q.polygon(0.05)
            return md.CrossSection([P if area2(P) > 0 else P[::-1]])
        for i in reversed([i for i, e in enumerate(f["loops"][0].ents) if e["t"] == "arc"]):
            old = f["loops"][0]
            if len(old.ents) < 3:
                return
            e = old.ents[i]
            mid = e["c"] + e["r"] * (lambda q: q / np.hypot(*q))((np.asarray(e["a"]) + e["b"]) / 2 - e["c"])
            sag = float(np.hypot(*(mid - (np.asarray(e["a"]) + e["b"]) / 2)))
            if sag > 0.35 * np.hypot(*(np.asarray(e["b"]) - e["a"])):
                continue
            flat = Loop(old.ents[:i] + [dict(t="line", a=np.asarray(e["a"]), b=np.asarray(e["b"]))] + old.ents[i + 1:], None)
            for step, far in [(False, x) for x in STEPS] + [(True, x) for x in STEPS]:
                try:
                    new = push(flat, i, sag + far, step)
                except (KeyError, FloatingPointError):
                    new = None
                if new is None:
                    continue
                A, B = shape(old), shape(new)
                extra = (B - A).offset(-0.03, md.JoinType.Miter, 2.0)
                if (A - B).area() > 2e-3 or extra.is_empty():
                    continue
                bar = md.Manifold.extrude(extra, h - 0.02).translate([0, 0, lo + 0.01]).transform(M)
                wrong = (bar ^ self.solid) if f["op"] == "cut" else (bar - self.solid)
                if wrong.volume() < 1e-3 * bar.volume():
                    f["loops"] = [new]
                    break

    def repeat(self, bars, ways, solve):
        """Features for these solids: one of each kind drawn, the others as patterns of it. None if one fails."""
        out = []
        for idx, pat in layouts(bars, ways, self.solid):
            for k in idx if pat is None else [pat.pop("seed")]:
                fs = solve(k)
                if fs is None:
                    return None
                out += fs
            if pat is not None and fs:
                pat.update(op="pattern", of=[f for f in fs], piece=None)
                out.append(pat)
        return out

    def unfilleted(self, f):
        """An outline with its inside rounds drawn as sharp corners: they are fillets, which may fade out on the way.
        -> how many"""
        if f["type"] != "extrude" or len(f["loops"]) != 1:
            return 0
        E = [dict(e) for e in f["loops"][0].ents]
        way = 1 if f["loops"][0].area > 0 else -1
        n, i = 0, 0
        short = lambda e: e["t"] == "line" and np.hypot(*(e["b"] - e["a"])) < 0.15
        while i < len(E):
            e = E[i]
            if e["t"] != "arc" or bool(e["ccw"]) == (way > 0) or len(E) < 5:
                i += 1
                continue
            R = E[i + 1:] + E[:i]                 # everything after it, in order
            a = 1 if short(R[0]) else 0           # a scrap of a facet between the round and the wall
            b = 2 if short(R[-1]) else 1
            q, p = R[a], R[-b]
            u, v = (p["b"] - p["a"], q["b"] - q["a"]) if p["t"] == q["t"] == "line" else (np.ones(2), np.ones(2))
            u, v = u / np.hypot(*u), v / np.hypot(*v)
            r = lambda x, d: abs((x - e["c"]) @ d) / e["r"]
            det = u[0] * v[1] - u[1] * v[0]
            if max(r(e["a"], u) - 0.12 * (b > 1), r(e["b"], v) - 0.12 * (a > 0)) > 0.1 or abs(det) < 0.2:       # not tangent to both, or nearly straight
                i += 1
                continue
            w = q["a"] - p["b"]
            X = p["b"] + u * ((w[0] * v[1] - w[1] * v[0]) / det)
            p["b"], q["a"] = X, X.copy()
            E = R[a:len(R) - b + 1]
            n, i = n + 1, 0
        if n:
            w = Loop([{k: x for k, x in e.items() if k not in ("_line", "_next")} for e in E], None)
            w.raw = w.polygon(0.05)
            f["loops"] = [w]
        return n

    def story(self, a, ds, sharp=False):
        """Outline along a, cuts right through from the sides, then whatever is left -> features or None.
        sharp: leave inside rounds out, to be found as fillets later."""
        S, lo, hi = shadow(self.solid, a)
        bare = getattr(self.rec, "bare", False)              # a mesh whose roundings were taken off: some hairs remain
        outer = rings(S)
        if outer is None:
            return None
        base = self.draw(outer, a, lo, hi, "join", self.rounds and "all")
        if base is None:
            trace("  no outline along", a.round(3))
            return None
        late = [f for f in base if f["type"] in BLENDS]
        base = [f for f in base if f["type"] not in BLENDS]
        for f in late:
            f.pop("residual", None)
        for f in base:
            f.pop("residual", None)
        if sharp:
            if not sum(self.unfilleted(f) for f in base):
                return None
            from .verify import simulate
            H = simulate([dict(f, body=0, op="new" if i == 0 else f["op"]) for i, f in enumerate(base)], 1)
            if not H:
                return None
            H = H[0]
        block = H = H if sharp else air.prism(outer, a, lo, hi)
        rest = [d for d in ds if abs(d @ a) < 1 - 1e-6]
        side = []
        for _ in range(8):                        # the side that shows most of what is not there goes first
            best = None
            for d in rest:
                s, l0, l1 = shadow(self.solid, d)
                h, h0, h1 = shadow(H, d)
                bars = [(c, air.prism(c, d, h0 - 1, h1 + 1)) for c in parts(h - s) if not drilled(c)]
                bars = [(c, b, (b ^ H).volume()) for c, b in bars]
                bars = [x for x in bars if x[2] > 2e-4 * self.volume]
                v = sum(x[2] for x in bars)
                if bars and (best is None or v > best[0]):
                    best = (v, d, bars, h0 - 1, h1 + 1)
            if best is None:
                break
            _, d, bars, h0, h1 = best
            trace("  past the side", d.round(3), "volume", round(best[0], 2), [round(c.area(), 3) for c, _, _ in bars][:12])
            side += [(c, b, d, h0, h1) for c, b, _ in bars]
            for _, b, _ in bars:
                H = H - b
            rest = [q for q in rest if q is not d]
        axes = [a] + rest_of(ds, a)
        def bar(k):
            c, _, d, h0, h1 = side[k]
            fs = self.draw(c, d, h0, h1, "cut")
            if fs is None:
                trace("  side cut not drawn along", d.round(3), "area", round(c.area(), 3), c.bounds())
            return fs
        cuts = self.repeat([b ^ block for _, b, *_ in side], axes, bar)
        if cuts is None:
            return None
        left = H - self.solid
        if (self.solid - H).volume() > (0.05 * self.volume if sharp else 2e-3 * self.solid.surface_area()):
            return None
        if left.is_empty():
            return base + cuts + late
        m = Mesh(self.N.V, self.N.F, np.zeros(len(self.N.F), int))
        todo = [q for q in sorted(air.apart(left, *self.faces(m)), key=lambda q: -q.volume())
                if q.volume() >= 2e-5 * self.volume and 2 * q.volume() >= (0.1 if bare else 0.04) * q.surface_area()]
        left_out = 0.0
        def pocket(k):
            nonlocal left_out
            if time.time() - self.rec.started > 60:
                return None
            r = air.mesh_of(todo[k], self.tol)
            fs = self.solve(r, "cut") if r is not None else None
            if fs is None or len(fs) > 3 or any(f["type"] in BLENDS for f in fs):      # a box with round corners may be a bore
                fs = self.drilled_out(todo[k]) or fs or self.barred(todo[k])
            if fs is None and 2 * todo[k].volume() < 0.05 * todo[k].surface_area():
                return []                         # a hair where two cuts miss each other
            if fs is None:
                left_out += todo[k].volume()
                if left_out < (0.03 if bare else 0.015) * self.volume:           # a story with a small gap is better than none; it is measured anyway
                    fs = []
                trace("  leftover not explained:", round(todo[k].volume(), 3), np.round(todo[k].bounding_box(), 2).tolist(), "mesh", r is not None)
            return fs
        trace("  leftovers", len(todo))
        if len(todo) > (300 if bare else 150):
            return None
        cuts2 = self.repeat(todo, axes, pocket)
        return None if cuts2 is None else base + cuts + cuts2 + late

    def faces(self, m):
        """The big flat faces of the solid as surfaces, for air.apart."""
        from .segment import Region, Surf
        key = np.round(np.c_[self.N.N, (self.N.N * self.N.V[self.N.F[:, 0]]).sum(1) / max(self.N.diag, 1)], 4)
        U, lab = np.unique(key, axis=0, return_inverse=True)
        lab = lab.reshape(-1)
        regs = []
        for k, q in enumerate(U):
            n = q[:3] / np.linalg.norm(q[:3])
            regs.append(Region(Surf("plane", n=n, d=float((self.N.V[self.N.F[lab == k][0]] @ n).mean())), []))
        return Mesh(self.N.V, self.N.F, lab), regs


# ------------------------------------------------------------------ solids that repeat

def rest_of(ds, a):
    return [d for d in ds if abs(d @ a) < 1 - 1e-6]


def middle(b):
    """Centre of gravity of a solid."""
    g = b.to_mesh64()
    T = np.asarray(g.vert_properties)[:, :3][np.asarray(g.tri_verts).astype(int)]
    w = np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2]))
    return (T.sum(1) / 4 * w[:, None]).sum(0) / w.sum()


def turn(n, c, ang):
    """Rotation about an axis as a 3x4 matrix."""
    n = np.asarray(n, float)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    R = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
    return np.c_[R, c - R @ c]


def layouts(bars, axes, solid):
    """Which of these solids are copies of one another, in rows, grids or round an axis
    -> [([indices], pattern with "seed", or None for the odd ones)]"""
    if not bars:
        return []
    vol, rim, C = [b.volume() for b in bars], [b.surface_area() for b in bars], np.array([middle(b) for b in bars])
    # points rounded to 0.01 mm shift every wall by a few thousandths
    alike = lambda i, j: abs(vol[i] - vol[j]) < 0.01 * vol[i] + 4e-3 * rim[i] and abs(rim[i] - rim[j]) < 0.015 * rim[i] + 1e-3
    fits = lambda i, j, M: (lambda q: (q - bars[j]).volume() + (bars[j] - q).volume() < 0.012 * vol[i] + 6e-3 * rim[i])(bars[i].transform(M))
    shift = lambda i, j: np.c_[np.eye(3), C[j] - C[i]]

    def whole(idx):
        X = C[idx]
        g = semantics.grid(X)
        if g and all(fits(idx[g[1]], j, shift(idx[g[1]], j)) for j in idx):
            return dict(type="pattern_rect", directions=g[0], seed=idx[g[1]])
        for n in axes:
            c = semantics.ring(X, n)
            if c is not None and all(any(fits(idx[0], j, turn(n, c, 2 * np.pi * k / len(idx))) for k in near(X[0], C[j], c, n, len(idx))) for j in idx):
                return dict(type="pattern_circ", axis=np.round(n, 7).tolist(), point=np.round(c, 6).tolist(), count=len(idx), seed=idx[0])
        return None

    def near(p, q, c, n, count):
        """The step that brings p to q."""
        u, w = p - c, q - c
        t = np.arctan2(np.cross(u, w) @ n, u @ w - (u @ n) * (w @ n)) % (2 * np.pi)
        return [int(round(t * count / (2 * np.pi))) % count]

    out, left = [], list(range(len(bars)))
    while left:
        g = [j for j in left if alike(left[0], j)]
        left = [j for j in left if j not in g]
        odd = g
        if len(g) >= 3:
            p = whole(g)
            if p:
                out.append((g, p))
                continue
            for n in axes[:4]:                    # several rounds about one axis
                c = middle(solid) if len(g) < 6 else C[g].mean(0)
                r = np.linalg.norm(np.cross(C[odd] - c, n), axis=1)
                h = C[odd] @ n
                for q in sorted({(round(float(x), 1), round(float(y), 1)) for x, y in zip(r, h)}):
                    on = [i for i, x, y in zip(odd, r, h) if abs(x - q[0]) < 0.08 and abs(y - q[1]) < 0.08 and i in odd]
                    if len(on) < 3 or q[0] < 0.2:
                        continue
                    u = (C[on[0]] - c) - n * ((C[on[0]] - c) @ n)
                    t = np.arctan2((C[on] - c) @ np.cross(n, u / np.linalg.norm(u)), (C[on] - c) @ u / np.linalg.norm(u)) % (2 * np.pi - 1e-6)
                    on = [on[i] for i in np.argsort(t)]
                    for d in range(1, 7):
                        if len(on) % d or len(on) // d < 3:
                            continue
                        got = [whole(on[k::d]) for k in range(d)]
                        if all(got):
                            out += [(on[k::d], p) for k, p in enumerate(got)]
                            odd = [i for i in odd if i not in on]
                            r, h = np.linalg.norm(np.cross(C[odd] - c, n), axis=1) if odd else np.zeros(0), C[odd] @ n if odd else np.zeros(0)
                            break
            while len(odd) >= 3:                  # rows, the longest first
                best = []
                for i in odd:
                    for j in odd:
                        step = C[j] - C[i]
                        if i == j or np.linalg.norm(step) < 1e-3:
                            continue
                        run = [i]
                        while True:
                            q = next((k for k in odd if np.abs(C[k] - C[i] - len(run) * step).max() < 0.02), None)
                            if q is None:
                                break
                            run.append(q)
                        if len(run) > len(best) and len(run) >= 3 and all(fits(i, k, shift(i, k)) for k in run[1:]):
                            best = run
                if len(best) < 3:
                    break
                p = whole(best)
                if not p:
                    break
                out.append((best, p))
                odd = [i for i in odd if i not in best]
        if odd:
            out.append((odd, None))
    return out


# ------------------------------------------------------------------ repeated shapes in an outline

def groups(cs):
    """Pieces of the same size and shape, at least three of a kind -> [[piece]] and the odd ones."""
    P = parts(cs, 0.025)                          # not the hair between two polygons of one arc
    size = [(c.area(), sum(np.hypot(*(np.roll(np.asarray(p), -1, 0) - p).T).sum() for p in c.to_polygons())) for c in P]
    out, used = [], set()
    for i in range(len(P)):
        if i in used:
            continue
        same = [j for j in range(len(P)) if j not in used and abs(size[j][0] - size[i][0]) < 0.01 * size[i][0] + 1e-3 and
                abs(size[j][1] - size[i][1]) < 0.01 * size[i][1]]
        used |= set(same)
        if len(same) >= 3 and size[i][0] > 0.02:
            out.append([P[j] for j in same])
        else:
            out.append(None)
            out[-1] = [P[j] for j in same]
    return [g for g in out if len(g) >= 3], [c for g in out if len(g) < 3 for c in g]


def plainer(cs, loop):
    """Simpler outlines this one can be made from -> [(outline, [pieces to cut], [pieces to add])]"""
    import manifold3d as md
    out = []
    arcs = [e for e in loop.ents if e["t"] in ("arc", "circle")]
    box = cs.bounds()
    size = max(box[2] - box[0], box[3] - box[1])
    done = []
    for e in sorted(arcs, key=lambda e: -e["r"]):             # a disc, with notches or teeth
        k = (*np.round(e["c"], 1), round(float(e["r"]), 1))
        near = [x for x in arcs if np.hypot(*(x["c"] - e["c"])) < 0.05 and abs(x["r"] - e["r"]) < 0.02]
        if k in done or len(near) < 3:
            continue
        done.append(k)
        n = max(96, int(2 * np.pi / np.sqrt(0.016 / e["r"])))
        t = np.arange(n) * 2 * np.pi / n
        out.append(md.CrossSection([np.asarray(e["c"]) + e["r"] * np.c_[np.cos(t), np.sin(t)]]))
        if len(done) > 3:
            break
    out.append(cs.hull())
    lengths = sorted({round(float(np.hypot(*(np.asarray(e["b"]) - e["a"]))), 1) for e in loop.ents if "a" in e and "b" in e})
    for w in sorted({x for x in lengths if 0.3 < x < 0.3 * size})[:8]:
        grown = cs.offset(0.52 * w, md.JoinType.Miter, 4.0).offset(-0.52 * w, md.JoinType.Miter, 4.0)     # notches closed
        out.append(grown + cs)
        shrunk = cs.offset(-0.52 * w, md.JoinType.Miter, 4.0).offset(0.52 * w, md.JoinType.Miter, 4.0)    # teeth gone
        if not shrunk.is_empty() and shrunk.area() > 0.3 * cs.area():
            out.append(shrunk ^ cs)
    res = []
    for q in out:
        cut, odd1 = groups(q - cs)
        add, odd2 = groups(cs - q)
        if not cut and not add:
            continue
        base = q                                   # what does not repeat stays in the outline
        for c in odd1:
            base = base - c
        for c in odd2:
            base = base + c
        whole = base                              # put together again it must be the same outline
        for g in cut:
            for c in g:
                whole = whole - c
        for g in add:
            for c in g:
                whole = whole + c
        rim = sum(np.hypot(*(np.roll(np.asarray(p), -1, 0) - p).T).sum() for p in cs.to_polygons())
        if (whole - cs).area() + (cs - whole).area() < 0.003 * rim:
            res.append((base, cut, add))
    return res


def identical(a, b, bodies):
    """The same solid but for films thinner than the simulation's own play."""
    from .verify import simulate
    A, B = simulate(a, bodies), simulate(b, bodies)
    if len(A) != len(B):
        return False
    for x, y in zip(A, B):
        for d in (x - y, y - x):
            if not d.is_empty() and any(q.volume() > 0.01 and 2 * q.volume() > 0.06 * q.surface_area() for q in d.decompose()):
                return False
    return True


def motifs(teller, feats):
    """Outlines with many curves: draw what repeats in them once, and pattern it."""
    import manifold3d as md
    out = []
    for f in feats:
        if f["type"] != "extrude" or "taper" in f or "until" in f or len(f["loops"]) != 1 or len(f["loops"][0].ents) < 14:
            out.append(f)
            continue
        q, pl = f["loops"][0], f["plane"]
        a = np.asarray(pl["n"], float)
        own = np.array([pl["u"], pl["v"]], float) @ np.array(frame(a)).T          # its own axes -> frame(a)
        P = q.polygon(0.02)
        P = (P if area2(P) > 0 else P[::-1]) @ own
        cs = md.CrossSection([P if area2(P) > 0 else P[::-1]])
        turned = [{**e, **{k: np.asarray(e[k]) @ own for k in ("a", "b", "c") if k in e}} for e in q.ents]
        lo, hi = sorted((pl["offset"], pl["offset"] + f["dir"] * f["distance"]))
        best = (cost([f], teller.volume), [f])
        flip = {"cut": "join", "join": "cut", "new": "cut"}[f["op"]]
        for base, cut, add in plainer(cs, type("L", (), dict(ents=turned))()):
            if sum(map(len, cut + add)) > 80:
                continue
            fs = teller.draw(base, a, lo, hi, "cut" if f["op"] == "cut" else "join")
            if fs is None or cost(fs, teller.volume) + 1.5 > best[0]:
                continue
            for g, op in [(g, flip) for g in cut] + [(g, "cut" if f["op"] == "cut" else "join") for g in add]:
                def one(k):
                    got = teller.draw(g[k], a, lo, hi, op)
                    for x in got or []:
                        teller.led_on(x)
                    overshoot([x for x in got or [] if x.get("op") == "cut"], teller.N)
                    return got
                got = teller.repeat([air.prism(c, a, lo, hi) for c in g], [a], one)
                if got is None:
                    fs = None
                    break
                fs = fs + got
            if fs is None:
                continue
            if f["op"] == "new":
                fs[0]["op"] = "new"
            told = fs
            c = cost(told, teller.volume)
            if c < best[0] - 0.5:
                best = (c, told)
        for g in best[1]:
            if g is not f and f.get("residual") is None and g is best[1][0]:
                g.pop("residual", None)
        out += best[1]
    return out


def plated(teller, feats):
    """Two layers of which the thin one spans the openings of the other: a plate with pockets in it."""
    import manifold3d as md
    solid = lambda f: f["type"] == "extrude" and f["op"] in ("new", "join") and "taper" not in f and "until" not in f
    ends = lambda f: sorted((f["plane"]["offset"], f["plane"]["offset"] + f["dir"] * f["distance"]))
    def shape(f, a):
        own = np.array([f["plane"]["u"], f["plane"]["v"]], float) @ np.array(frame(a)).T
        o = np.array([np.asarray(f["plane"]["o"], float) @ w for w in frame(a)])
        out = md.CrossSection()
        for q in f["loops"]:
            P = q.polygon(0.02) @ own + o
            out = out + md.CrossSection([P if area2(P) > 0 else P[::-1]])
        return out
    for j, g in enumerate(feats):
        if not solid(g) or g["distance"] > 0.35:
            continue
        a = np.asarray(g["plane"]["n"], float)
        for i, f in enumerate(feats):
            if i == j or not solid(f) or np.dot(f["plane"]["n"], a) < 1 - 1e-9 or f["distance"] < g["distance"]:
                continue
            (l0, h0), (l1, h1) = ends(f), ends(g)
            if min(abs(h0 - l1), abs(h1 - l0)) > 2e-3:
                continue
            A, B = shape(f, a), shape(g, a)
            if (A - B).area() > 2e-3 * A.area() or (B - A).area() < 0.02 * B.area():
                continue
            lo, hi = min(l0, l1), max(h0, h1)
            base = teller.draw(B, a, lo, hi, "join")
            holes = parts(B - A, 0.025)
            z0, z1 = (l0 - 1, l1) if abs(h0 - l1) < 2e-3 else (h1, h0 + 1)
            def one(k):
                return teller.draw(holes[k], a, z0, z1, "cut")
            cuts = teller.repeat([air.prism(c, a, z0, z1) for c in holes], [a], one) if base else None
            if cuts is None:
                continue
            for q in base:
                q.pop("residual", None)
            base[0]["op"] = f["op"] if i < j else g["op"]
            k = min(i, j)
            out = [q for n, q in enumerate(feats) if n not in (i, j)]
            return out[:k] + base + cuts + out[k:]
    return None


def one_sketch(feats):
    """Cuts (or bosses) that start on the same plane and go equally deep belong in one sketch."""
    import manifold3d as md
    seeds = {id(q) for f in feats for q in f.get("of", ())}
    fit = lambda f: f["type"] == "extrude" and f["op"] in ("cut", "join") and "taper" not in f and "until" not in f and id(f) not in seeds
    out = []
    for f in feats:
        hit = None
        for g in reversed(out) if fit(f) else ():
            if fit(g) and g["op"] == f["op"] and g["dir"] == f["dir"] and abs(g["distance"] - f["distance"]) < 2e-3 and \
                    np.dot(g["plane"]["n"], f["plane"]["n"]) > 1 - 1e-9 and abs(g["plane"]["offset"] - f["plane"]["offset"]) < 1e-3:
                hit = g
                break
            if g.get("op") not in (f["op"], "pattern") or any(q.get("op") != f["op"] for q in g.get("of", ())):
                break                             # the order matters here
        if hit is not None:
            pl, pk = hit["plane"], f["plane"]
            E = np.array([pk["u"], pk["v"]], float) @ np.array([pl["u"], pl["v"]], float).T
            o = np.array([pl["u"], pl["v"]], float) @ (np.asarray(pk["o"], float) - pl["o"])
            new = []
            for q in f["loops"]:
                w = Loop([{k: np.asarray(v, float) @ E + o if k in ("a", "b", "c", "pts") else np.asarray(v, float) @ E if k == "d" else v
                           for k, v in e.items() if k not in ("_line", "_next", "was")} for e in q.ents], None)
                w.raw = w.polygon(0.05)
                new.append(w)
            shape = lambda qs: sum((md.CrossSection([p if area2(p) > 0 else p[::-1]]) for p in (q.polygon(0.05) for q in qs)), md.CrossSection())
            if (shape(hit["loops"]).offset(0.1, md.JoinType.Miter, 2.0) ^ shape(new)).is_empty():
                hit["loops"] = hit["loops"] + new
                continue
        out.append(dict(f) if fit(f) else f)
    return out


# ------------------------------------------------------------------ all together

def retell(rec, m, feats, tol, pick=0):
    """A better history of the same solid, or None."""
    from .verify import compare, simulate
    out, better = [], False
    for b in sorted({f["body"] for f in feats}):
        fs = [f for f in feats if f["body"] == b]
        holes = {id(f) for f in fs if f["type"] in ("hole", "thread") or f["type"] in BLENDS}
        holes |= {id(f) for f in fs if f.get("of") and all(id(q) in holes for q in f["of"])}
        rest, tail = [f for f in fs if id(f) not in holes], [f for f in fs if id(f) in holes]
        if not rest or any(f["type"] in ("coil", "shell") for f in rest):
            out += fs
            continue
        B = simulate([dict(f, body=0) for f in rest], 1)
        N = air.mesh_of(B[0], tol) if B else None
        if N is None:
            out += fs
            continue
        teller = Teller(rec, N, tol)
        old = cost(rest, N.volume)
        found = [(old, rest)]
        if len(rest) > 1:
            ds = ways(N)
            size = lambda a: (lambda s: (rings(s[0]).area() * (s[2] - s[1])) if rings(s[0]) else 9e99)(shadow(teller.solid, a))
            for a in sorted(ds, key=size)[pick:pick + 1]:
                got = teller.story(a, ds)
                if got:
                    overshoot(got[1:], N)
                    got[0]["op"] = "new"
                    found.append((0, got))
        flat = plated(teller, rest)
        if flat:
            found.append((0, flat))
        for c, story in list(found):
            told = motifs(teller, story)
            if len(told) != len(story) or c == 0:
                told = one_sketch(semantics.patterns(semantics.ribs(told)))
                found.append((cost(told, N.volume), told))
        best = rest
        for c, told in sorted((x for x in found if x[0] and x[0] <= 0.93 * old), key=lambda x: x[0]):
            got = air.mesh_of(simulate([dict(f, body=0, op="new" if i == 0 else f.get("op")) for i, f in enumerate(told)], 1)[0], tol)
            off = compare(N, got)["max"] if got is not None else 9
            trace("  cost", round(c, 1), "off by", off)
            if off < 0.08:
                best = told
                break
        trace("  costs", round(old, 1), "->", [round(x[0], 1) for x in found if x[0]], "ways", len(ways(N)))
        if best is rest:
            out += fs
            continue
        for f in best:
            f["body"] = b
            f.pop("repair", None)
        best[0]["op"] = "new"
        better = True
        out += best + tail
    return out if better else None


def outright(rec, m, tol, pick=0):
    """A history told straight from the mesh: its outline from one side, cut to its outlines from the others.
    For shapes that are the meeting of two or three outlines, and that no build direction explains by itself."""
    teller = Teller(rec, m, tol)
    teller.rounds = True
    face = lambda d: m.area[np.abs(m.N @ d) > 1 - 1e-6].sum() / m.area.sum()
    ds = [d for d in ways(m, 12, 0.05) if np.abs(d).max() > 1 - 1e-9 or face(d) > 0.08]

    def size(a):
        s = shadow(teller.solid, a)
        r = rings(s[0])
        return r.area() * (s[2] - s[1]) if r else 9e99
    for a in sorted(ds, key=size)[pick:pick + 1]:
        both = [g for g in (teller.story(a, ds), teller.story(a, ds, True)) if g]
        if not both:
            return None
        got = min(both, key=lambda g: cost(g, teller.volume))
        overshoot(got[1:], m)
        got[0]["op"] = "new"
        told = one_sketch(semantics.patterns(semantics.ribs(motifs(teller, got))))
        for f in told:
            f["body"] = 0
            f.pop("repair", None)
        return told
    return None
