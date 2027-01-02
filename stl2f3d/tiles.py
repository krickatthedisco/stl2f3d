"""More to draw with for puzzle.py: what an outline seen at some height does not show by itself.

Slanted cuts along the sloping faces of the part, steps with a constant draft, shapes turned about axes found on it, lofts
between what one section and another have in common, and webs led on into the bosses they hold together. Each becomes one
native step that the puzzle may use or not. Written by OpenAI's Codex."""
import time

import numpy as np
from scipy.spatial import cKDTree
from .loops import arc_angles
from .mesh import area2, frame
from .retell import cost

STEP = 0.3                                        # points for a step: a shape made up here has to earn more than one that was seen
trace = lambda *a: None


def slot_of(q):
    """(centre, centre, radius) if the outline is a slot: two half circles of one size and two parallel sides; else None"""
    arcs = [e for e in q.ents if e["t"] == "arc"]
    if len(q.ents) != 4 or len(arcs) != 2 or sum(e["t"] == "line" for e in q.ents) != 2 or abs(arcs[0]["r"] - arcs[1]["r"]) > 0.02 * arcs[0]["r"]:
        return None
    c1, c2 = (np.asarray(e["c"], float) for e in arcs)
    long, r = np.linalg.norm(c2 - c1), (arcs[0]["r"] + arcs[1]["r"]) / 2
    if long < 1e-3 or abs(abs(q.area) - np.pi * r * r - 2 * r * long) > 0.02 * abs(q.area):
        return None
    return c1, c2, float(r)


def slot(c1, c2, r, like):
    """An exact slot: the sides are as long as the centres are apart, and touch both arcs. It runs the way the outline `like` does"""
    d = (c2 - c1) / np.linalg.norm(c2 - c1)
    n = np.array([d[1], -d[0]])                   # to the right of the way from one centre to the other
    p = [c1 + r * n, c2 + r * n, c2 - r * n, c1 - r * n]
    E = [dict(t="line", a=p[0], b=p[1]), dict(t="arc", a=p[1], b=p[2], c=c2, r=r, ccw=True),
         dict(t="line", a=p[2], b=p[3]), dict(t="arc", a=p[3], b=p[0], c=c1, r=r, ccw=True)]
    if like.area < 0:
        E = [dict(e, a=e["b"], b=e["a"], **({"ccw": False} if e["t"] == "arc" else {})) for e in E[::-1]]
    return type(like)([{k: np.array(v, float) if k in ("a", "b", "c") else v for k, v in e.items()} for e in E], like.raw)


def slots(q, other, hair=0.02):
    """Both ends of a loft between a circle and a slot, or between two slots, drawn alike. The circle becomes two half circles with
    a hair of straight line in between: a loft joins curve to curve, and from one circle to four curves Fusion has to guess; the
    walls come out bowed by a fifth of a millimetre (measured in Fusion; half circles alone do not help). Others stay as they are."""
    A, B = slot_of(q), slot_of(other)
    if A is None and B is None:
        return q, other
    if A is not None and B is not None:
        d = B[1] - B[0]
        if (A[1] - A[0]) @ d < 0:
            A = A[1], A[0], A[2]
        return slot(*A, q), slot(*B, other)
    ring, S, full = (q, B, other) if A is None else (other, A, q)
    if [e["t"] for e in ring.ents] != ["circle"]:
        return q, other
    c, r = np.asarray(ring.ents[0]["c"], float), float(ring.ents[0]["r"])
    if abs(r - S[2]) > 0.05 * r + 0.05:
        return q, other
    d = (S[1] - S[0]) / np.linalg.norm(S[1] - S[0]) * hair / 2
    thin, whole = slot(c - d, c + d, S[2] if abs(r - S[2]) < 0.02 else r, ring), slot(*S, full)
    return (thin, whole) if A is None else (whole, thin)


def arc_in(X, rng, size, tries=400):
    """The large circle that most of an evenly sampled outline lies on -> (centre, radius) or None"""
    n, best = len(X), (0.12 * len(X), None)
    for _ in range(tries):
        w = int(rng.integers(max(6, n // 12), max(8, n // 4)))
        p = X[(int(rng.integers(n)) + np.array([0, w // 2, w])) % n]
        A = np.c_[2 * p, np.ones(3)]
        if abs(np.linalg.det(A)) < 1e-6 * size ** 2:
            continue
        s = np.linalg.solve(A, (p ** 2).sum(1))
        r = float(np.sqrt(max(s[2] + s[:2] @ s[:2], 0)))
        if not 0.3 * size < r < 30 * size:
            continue
        on = np.abs(np.hypot(*(X - s[:2]).T) - r) < 0.03
        if on.sum() > best[0]:
            best = on.sum(), on
    if best[1] is None:
        return None
    p = X[best[1]]
    s = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p ** 2).sum(1), rcond=None)[0]
    return s[:2], float(np.sqrt(s[2] + s[:2] @ s[:2]))


def arc_bar(b, V, d, u, v, c, r, outline):
    """The sweep of a section that is the same at most places round the axis d through c, or None"""
    import manifold3d as md
    x = np.c_[V @ u, V @ v] - c
    mid = np.arctan2(*x.mean(0)[::-1])
    w = (np.arctan2(x[:, 1], x[:, 0]) - mid + np.pi) % (2 * np.pi) - np.pi
    if np.ptp(w) > 5.5 or np.ptp(w) * r < 3 * np.ptp(np.hypot(*x.T)):       # all the way round is a revolve, a stub no bar
        return None
    far = np.hypot(*x.T)
    point = c[0] * u + c[1] * v
    radial = lambda a: np.cos(a) * u + np.sin(a) * v
    cuts = []
    for a in mid + w.min() + np.ptp(w) * np.linspace(0.07, 0.93, 9):
        e = radial(a)
        n = np.cross(e, d)
        s = b.transform(np.c_[np.array([e, d, n]), np.array([-point @ e, 0.0, -point @ n])].astype(float)).slice(0.0)
        s = s ^ md.CrossSection.square((far.max() - far.min() + 2, 1e4)).translate((far.min() - 1, -5e3))
        cuts.append(max(s.decompose(), key=lambda q: q.area()) if not s.is_empty() else None)
    cuts = [q for q in cuts if q is not None]
    alike = lambda p, q: (p ^ q).area() > 0.97 * max(p.area(), q.area())
    votes = [sum(alike(p, q) for q in cuts) for p in cuts]
    if not votes or max(votes) < 5:
        return None
    rings = [np.asarray(p, float) for p in cuts[int(np.argmax(votes))].simplify(0.004).to_polygons()]
    if len(rings) != 1 or len(rings[0]) > 200:
        return None
    a, z = mid + w.max(), mid + w.min()           # the section stands at one end and is led to the other
    e, n = radial(a), np.cross(radial(a), d)
    at = lambda q: (point + r * radial(q) + d * h).tolist()
    h = float(rings[0][:, 1].mean())
    g = outline(rings[0], [float(point @ e), 0.0])
    if g is None or len(g.ents) > 40:
        return None
    off = float(point @ n)
    return dict(type="sweep", op="join", body=0, loops=[g], plane=dict(n=n.tolist(), u=e.tolist(), v=np.asarray(d, float).tolist(), o=(n * off).tolist(), offset=off),
                path=[dict(t="arc", a=at(a), b=at(z), mid=at((a + z) / 2), c=(point + d * h).tolist(), r=r)])


def mended(P, turn=40.0, off=9.0):
    """An outline without the slots and notches that were cut into it: where a side stops at a corner and goes on behind it in the same
    direction, as if nothing had been there. Those are steps of their own, and at another height they look different"""
    P = np.asarray(P, float)
    lean = lambda a, v: np.abs(np.degrees((a - v + np.pi) % (2 * np.pi) - np.pi))
    for _ in range(12):
        n = len(P)
        d = np.roll(P, -1, 0) - P
        long = np.hypot(*d.T)
        if n < 6 or long.min() < 1e-9:
            return P
        w = np.arctan2(d[:, 1], d[:, 0])
        bend = np.degrees((w - np.roll(w, 1) + np.pi) % (2 * np.pi) - np.pi)
        I = np.flatnonzero(bend > 8)              # the corners of its mouth stick out, and may be rounded a little
        if len(I) < 2 or len(I) > 400:
            return P
        i, j = (q.ravel() for q in np.meshgrid(I, I, indexing="ij"))
        c = P[j] - P[i]
        far, v = np.hypot(*c.T), np.arctan2(c[:, 1], c[:, 0])
        s = np.r_[0, np.cumsum(long)]
        way = (s[j] - s[i]) % s[-1]               # round the notch
        ok = (i != j) & (far > 1e-6) & (lean(w[i - 1], v) < off) & (lean(w[j], v) < off) & (far < 0.6 * (s[-1] - way)) & (way > 1.05 * far) & (way < 0.5 * s[-1])
        for k in np.flatnonzero(ok)[np.argsort(-far[ok])]:
            at = np.arange(i[k], i[k] + (j[k] - i[k]) % n) % n          # the sides of the notch, and how far along each one begins and ends
            run = np.r_[0, np.cumsum(long[at])]
            steep, near = lean(w[at], v[k]) > turn, min(0.25 * far[k], 2.5)
            side = (c[k, 0] * (P[at, 1] - P[i[k], 1]) - c[k, 1] * (P[at, 0] - P[i[k], 0])) / far[k]
            if (steep & (run[:-1] < near)).any() and (steep & (run[-1] - run[1:] < near)).any() and side.min() > -0.02 and side.max() > 0.1:
                P = P[np.arange(j[k], j[k] + (i[k] - j[k]) % n + 1) % n]
                break
        else:
            return P
    return P


class Tiles:
    def tool_plane(self, s, z):
        """Recipe plane in the exact coordinate system of a Side."""
        return dict(
            n=s.d.tolist(),
            u=s.u.tolist(),
            v=s.v.tolist(),
            o=(s.d * float(z)).tolist(),
            offset=float(z)
        )

    def tool_loop(self, P, error=0.015):
        """Represent a section by a circle or a compact collection of curves."""
        from .loops import Loop, plainest
        from .segment import fit_circle

        P = np.asarray(P, float)

        if len(P) < 3:
            return None

        length = np.linalg.norm(
            np.roll(P, -1, axis=0) - P,
            axis=1
        )

        P = P[length > 1e-7]

        if len(P) < 3 or abs(area2(P)) < 0.01:
            return None

        if area2(P) < 0:
            P = P[::-1].copy()

        if len(P) >= 10:
            fitted = fit_circle(P)

            if fitted is not None:
                c, r, err = fitted

                if err < error and r > 0.05:
                    return Loop([
                        dict(t="circle", c=c, r=float(r), ccw=True)
                    ], P)

        if len(P) > 160:
            from .loops import simplify

            P = simplify(P, error * 0.5)

        if len(P) > 160 or len(P) < 3:
            return None

        if len(P) <= 8:
            entities = [
                dict(t="line", a=P[i], b=P[(i + 1) % len(P)])
                for i in range(len(P))
            ]
        else:
            entities = plainest(P, error)

        if not entities or len(entities) > 32:
            return None

        q = Loop(entities, P)

        if q.area <= 0.01:
            return None

        return q

    def register_tool(self, f, deadline, minimum=0.12):
        """Register a reversible native feature using its simulated coverage."""
        from . import verify

        if time.time() >= deadline:
            return False

        try:
            f = dict(f, body=0, op="join", residual=True)

            bodies = verify.simulate(
                [dict(f, op="new")], 1
            )

            if len(bodies) != 1 or bodies[0].is_empty():
                return False

            b = bodies[0]

            if b.num_tri() > 100000:
                return False

            k = self.inside(b)

            if not k.any():
                return False

            positive = float(self.w[k & self.T].sum())
            negative = float(self.w[k & ~self.T].sum())

            if max(positive, negative) < minimum:
                return False

            bits = np.packbits(k)
            key = bits.tobytes()

            price = float(
                STEP * cost([f], abs(self.m.volume))
            )

            index = getattr(self, "_native_index", None)

            if index is None or getattr(
                self, "_native_count", -1
            ) != len(self.ready):
                index = {
                    q[0].tobytes(): j
                    for j, q in enumerate(self.ready)
                    if not any(g["type"] == "hole" for g in q[3])
                }
                self._native_index = index

            item = (bits, k, price, [f])
            self.solids[id(item[3])] = b

            if key in index:
                j = index[key]

                if price < self.ready[j][2] - 1e-9:
                    self.ready[j] = item
                    return True

                return False

            index[key] = len(self.ready)
            self.ready.append(item)
            self._native_count = len(self.ready)
            return True

        except (
            ValueError, RuntimeError, IndexError, KeyError,
            TypeError, np.linalg.LinAlgError
        ):
            return False

    def local_solid(self, s):
        """The source solid in Side coordinates, cached during generation."""
        cache = getattr(self, "_local_solids", None)

        if cache is None:
            cache = self._local_solids = {}

        key = id(s)

        if key not in cache:
            matrix = np.c_[
                np.array([s.u, s.v, s.d]),
                np.zeros(3)
            ].astype(float)

            cache[key] = self.b.transform(matrix)

        return cache[key]

    def tool_sections(self, s, stations, deadline, maximum=4):
        """Significant individual outer sections at specified stations."""
        b = self.local_solid(s)
        out = []

        for z in stations:
            if time.time() >= deadline:
                break

            try:
                section = b.slice(float(z)).simplify(0.003)
                pieces = []

                for part in section.decompose():
                    rings = [
                        np.asarray(p, float)
                        for p in part.to_polygons()
                    ]

                    if not rings:
                        continue

                    P = max(rings, key=lambda p: abs(area2(p)))

                    if area2(P) < 0:
                        P = P[::-1].copy()

                    a = abs(area2(P))

                    if a < 0.3:
                        continue

                    pieces.append((a, P))

                pieces.sort(key=lambda q: -q[0])

                out.append((
                    float(z),
                    [p for _, p in pieces[:maximum]]
                ))

            except (ValueError, RuntimeError, IndexError):
                continue

        return out

    def flat_faces(self, share=0.05):
        """[(normal, offset, area)] of the large flat faces, the largest first"""
        m = self.m
        d = np.einsum("ij,ij->i", m.V[m.F].mean(1), m.N)
        key, at = np.unique(np.c_[np.round(m.N, 2), np.round(d / 0.05)], axis=0, return_inverse=True)
        area = np.bincount(at.reshape(-1), weights=m.area)
        out = []
        for k in np.argsort(-area)[:40]:
            on = np.abs(m.N @ key[k][:3]) > 0
            on = (at.reshape(-1) == k) & on
            n = (m.N[on] * m.area[on][:, None]).sum(0)
            n = n / np.linalg.norm(n)
            off = float(np.average(m.V[m.F[on]].mean(1) @ n, weights=m.area[on]))
            if any(n @ q > 0.9998 and abs(off - o) < 0.08 for q, o, _ in out):
                continue
            same = (m.N @ n > 0.9998) & (np.abs(d - off) < 0.08)
            if m.area[same].sum() > share * m.area.sum():
                out.append((n, off, float(m.area[same].sum())))
        return sorted(out, key=lambda q: -q[2])

    def trim(self, n, off, d):
        """What lies beyond a face, as one straight cut that is drawn square to the walls along d"""
        from .loops import Loop
        e = np.cross(n, d)
        e = e / np.linalg.norm(e)
        w = np.cross(e, n)
        X, far = self.m.V, round(0.3 * self.m.diag + 1)     # the outline goes on past the part, where the end is steep
        up, a, b = float((X @ n).max()) + far, float((X @ w).min()) - far, float((X @ w).max()) + far
        lo, hi = float((X @ e).min()) - 1, float((X @ e).max()) + 1
        u, v = frame(e)
        P = np.array([[q @ u, q @ v] for q in (w * a + n * off, w * b + n * off, w * b + n * up, w * a + n * up)])
        P = P if area2(P) > 0 else P[::-1].copy()
        t = lambda x: [float(y) for y in x]
        return dict(type="extrude", op="join", body=0, dir=1, distance=round(hi - lo, 2), on_face=False,
                    plane=dict(n=t(e), u=t(u), v=t(v), o=t(e * lo), offset=lo),
                    loops=[Loop([dict(t="line", a=P[i], b=P[(i + 1) % 4]) for i in range(4)], P)])

    def numbered(self, f, deadline):
        """The number of a step among the ready ones, whether it is new or was there already"""
        from . import verify
        old = len(self.ready)
        self.register_tool(f, deadline + 2, 0.0)
        if len(self.ready) > old:
            return len(self.ready) - 1
        bits = np.packbits(self.inside(verify.simulate([dict(f, op="new")], 1)[0])).tobytes()
        return next((k for k, q in enumerate(self.ready) if q[0].tobytes() == bits), None)

    def add_facets(self, deadline, most=10):
        """A body with flat faces at a slant: its shadow extruded once, and one cut along each face that nothing stands on"""
        from . import curves
        from .retell import shadow
        m, made, volume = self.m, 0, max(self.b.volume(), 1e-9)
        flats = [q for q in self.flat_faces(0.012) if self.b.trim_by_plane(q[0].tolist(), q[1] + 0.03).volume() < 0.01 * volume]
        if len(flats) < 3:
            return 0
        for s in sorted(self.sides, key=lambda s: -m.area[(np.abs(m.N @ s.d) < 0.02) | (np.abs(m.N @ s.d) > 0.9998)].sum())[:5]:
            slant = [q for q in flats if 0.02 < abs(q[0] @ s.d) < 0.9998][:most]
            if not slant or time.time() > deadline:
                continue
            rings = [np.asarray(p, float) for p in shadow(self.b, s.d)[0].simplify(0.01).to_polygons()]
            q = curves.drawn(max(rings, key=area2), 1e-3, 0.06)
            if q is None or q.area <= 0 or len(q.ents) > 60:
                continue
            lo, hi = float((m.V @ s.d).min()), float((m.V @ s.d).max())
            base = self.numbered(dict(type="extrude", op="join", body=0, plane=self.tool_plane(s, lo), loops=[q], dir=1, distance=hi - lo, on_face=False), deadline)
            cuts = [self.numbered(self.trim(n, off, s.d), deadline) for n, off, _ in slant]
            if base is not None:
                made += 1
                self.known.append([(("ready", base), True)] + [(("ready", k), False) for k in dict.fromkeys(cuts) if k is not None])
        return made

    def add_slanted_slabs(self, deadline):
        """A plate whose ends are not square to its walls: its outline, extruded once along the walls, and a cut along each end.
        The outline is that of the part between the two faces, without what stands on them."""
        from . import curves
        from .retell import shadow
        m, made, total = self.m, 0, self.m.area.sum()
        flats = self.flat_faces()

        put = lambda f: self.numbered(f, deadline)
        for s in sorted(self.sides, key=lambda s: -m.area[np.abs(m.N @ s.d) < 0.02].sum())[:12]:
            if m.area[np.abs(m.N @ s.d) < 0.02].sum() < 0.25 * total:
                break
            up = [q for q in flats if 0.3 < q[0] @ s.d][:2]
            down = [q for q in flats if 0.3 < -q[0] @ s.d][:2]
            if not up or not down:                # the walls of something else
                continue
            for t in up:
                for b in down:
                    ends = [q for q in (t, b) if abs(q[0] @ s.d) < 0.9998]
                    if not ends or time.time() > deadline:
                        continue
                    body = self.b
                    for n, off, _ in (t, b):
                        body = body.trim_by_plane((-n).tolist(), -off + 0.02)
                    if body.is_empty():
                        continue
                    rings = [np.asarray(p, float) for p in shadow(body, s.d)[0].simplify(0.01).to_polygons()]
                    q = curves.drawn(max(rings, key=area2), 1e-3, 0.06)
                    if q is None or q.area <= 0 or len(q.ents) > 60:
                        continue
                    X = np.asarray(body.to_mesh64().vert_properties)[:, :3] @ s.d
                    lo, hi = np.floor(X.min() * 2 - 0.2) / 2, np.ceil(X.max() * 2 + 0.2) / 2
                    base = put(dict(type="extrude", op="join", body=0, plane=self.tool_plane(s, lo), loops=[q], dir=1, distance=float(hi - lo), on_face=False))
                    cuts = [put(self.trim(n, off, s.d)) for n, off, _ in ends]
                    if base is not None:
                        made += 1
                        self.known.append([(("ready", base), True)] + [(("ready", k), False) for k in cuts if k is not None])
        return made

    def add_drafts(self, deadline, most=36):
        """Walls that lean at one angle all round, as on moulded parts and plates with a sloping rim: an outline of any shape pulled with
        a taper, and openings that widen in the same way"""
        import manifold3d as md
        made, miter = 0, md.JoinType.Miter
        around = lambda P: float(np.hypot(*(np.roll(P, -1, 0) - P).T).sum())
        for s in self.sides:
            z = np.asarray(s.levels, float)
            spans = sorted({(float(a), float(b)) for i, a in enumerate(z) for b in z[i + 1:i + 5] if b - a > 0.6}, key=lambda q: q[0] - q[1])
            b, rings = self.local_solid(s), {}

            def cut(h):
                """The outlines at this height, the openings as well: (area, length, points), large ones first"""
                if h not in rings:
                    try:
                        P = [np.asarray(p, float) for p in b.slice(h).simplify(0.003).to_polygons()]
                    except (ValueError, RuntimeError):
                        P = []
                    rings[h] = sorted(((area2(p), around(p), p) for p in P if abs(area2(p)) > 0.3), key=lambda q: -abs(q[0]))[:10]
                return rings[h]
            done = []                             # (the lower end of a wall that was found, its upper end, where it stands)
            for lo, hi in spans[:24]:
                eps = min(0.04, 0.03 * (hi - lo))
                up = hi - lo - 2 * eps
                for A, long, P in cut(lo + eps):
                    if time.time() >= deadline or made >= most:
                        return made
                    c = P.mean(0)
                    if any(x <= lo + 1e-6 and y >= hi - 1e-6 and abs(np.sign(A) - g) < 1 and np.hypot(*(c - o)) < 0.5 for x, y, g, o in done):
                        continue                  # part of a taller one
                    for B, far, Q in cut(hi - eps):
                        if A * B <= 0 or not 0.1 < B / A < 10 or (P.min(0) > Q.max(0)).any() or (Q.min(0) > P.max(0)).any():
                            continue
                        by = 2 * (abs(A) - abs(B)) / (long + far)       # every side moved in by this much
                        if not 0.0035 * up < abs(by) < up:
                            continue
                        way = 1 if A > 0 else -1
                        one, two = md.CrossSection([P[::way]]), md.CrossSection([Q[::way]])
                        for _ in range(2):
                            got = one.offset(-by, miter, 10.0)
                            by += (got.area() - abs(B)) / max(around(Q), 1e-9)
                        got = one.offset(-by, miter, 10.0)
                        if (got - two).area() + (two - got).area() > max(0.01, 0.06 * abs(by)) * far:
                            continue
                        angle = float(np.degrees(np.arctan2(by, up)))
                        foot = one.offset(eps * np.tan(np.radians(angle)), miter, 10.0).to_polygons()
                        loop = self.tool_loop(np.asarray(foot[0], float)) if len(foot) == 1 else None
                        if loop is None or abs(angle) < 0.2:
                            continue
                        done.append((lo, hi, np.sign(A), c))
                        near = round(angle * 2) / 2
                        for draft in dict.fromkeys(([near] if abs(near - angle) < 0.12 else []) + [angle]):
                            made += int(self.register_tool(dict(type="extrude", plane=self.tool_plane(s, lo), loops=[loop], dir=1, distance=hi - lo,
                                                                taper=float(draft), on_face=False), deadline))
        return made

    def add_local_revolves(self, deadline, most=40):
        """Revolve local meridional profiles around measured circular axes."""
        import manifold3d as md
        from .segment import fit_circle
        from .turned import ring

        axes = {}

        for s in self.sides:
            if time.time() >= deadline:
                break

            for c in s.cs:
                if time.time() >= deadline:
                    break

                for raw in c.to_polygons():
                    P = np.asarray(raw, float)

                    if len(P) < 10:
                        continue

                    fit = fit_circle(P)

                    if fit is None:
                        continue

                    xy, radius, error = fit

                    if radius < 0.3 or error > max(0.02, 0.003 * radius):
                        continue

                    point = xy[0] * s.u + xy[1] * s.v

                    key = (
                        *np.round(s.d, 4),
                        *np.round(point, 2)
                    )

                    if key not in axes:
                        axes[key] = [s.d, point, []]

                    axes[key][2].append(float(radius))

        ordered = sorted(
            axes.values(),
            key=lambda q: (-len(q[2]), -max(q[2]))
        )

        made = 0

        for axis, point, radii in ordered[:18]:
            if time.time() >= deadline or made >= most:
                break

            u, v = frame(axis)
            z = self.m.V @ axis
            zlo, zhi = float(z.min()), float(z.max())

            radius = max(radii)

            for angle in (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
                if time.time() >= deadline or made >= most:
                    break

                e = np.cos(angle) * u + np.sin(angle) * v
                normal = np.cross(e, axis)

                # Coordinates are radius, axial station, meridian offset.
                # The profile's axial station stays in world coordinates,
                # as required by turned.ring().
                matrix = np.c_[
                    np.array([e, axis, normal]),
                    np.array([-point @ e, 0.0, -point @ normal])
                ]

                try:
                    local = self.b.transform(matrix.astype(float))
                    section = local.slice(0.0).simplify(0.006)
                except (ValueError, RuntimeError):
                    continue

                if section.is_empty():
                    continue

                for extent in (1.15 * radius, 1.8 * radius):
                    if time.time() >= deadline or made >= most:
                        break

                    window = md.CrossSection([np.array([
                        [0.0, zlo - 0.1],
                        [extent, zlo - 0.1],
                        [extent, zhi + 0.1],
                        [0.0, zhi + 0.1]
                    ])])

                    try:
                        cropped = (section ^ window).simplify(0.01)
                    except (ValueError, RuntimeError):
                        continue

                    for part in cropped.decompose():
                        if time.time() >= deadline or made >= most:
                            break

                        polygons = part.to_polygons()

                        if len(polygons) != 1:
                            continue

                        P = np.asarray(polygons[0], float)

                        if not 3 <= len(P) <= 120:
                            continue

                        if abs(area2(P)) < 0.2:
                            continue

                        if area2(P) < 0:
                            P = P[::-1].copy()

                        # A profile clipped along an artificial outer
                        # boundary is rarely convincing as a native boss.
                        at_limit = np.abs(P[:, 0] - extent) < 1e-4

                        if at_limit.sum() > max(2, len(P) // 3):
                            continue

                        try:
                            f = ring(P, axis, point)

                            if f is None:
                                continue

                            if len(f["loops"][0].ents) > 20:
                                continue

                            made += int(
                                self.register_tool(f, deadline)
                            )

                        except (
                            ValueError, RuntimeError, IndexError,
                            np.linalg.LinAlgError
                        ):
                            continue

        return made

    def add_rods(self, deadline):
        """Round bars and tubes that run through the part, bends and all: one sweep each"""
        from . import rods
        if not rods.some(self.m):
            return 0
        found = [f for f in rods.loose(self.m, deadline) if self.register_tool(f, deadline + 2)]
        return len(found)

    def add_led_bars(self, deadline):
        """A bar of any profile led along a path with bent ends, and what is cut off its ends again"""
        from . import along, curves, verify
        from .puzzle import along_walls
        from .retell import shadow
        made = 0
        for d in along_walls(self.m, 0.4)[:2]:
            if time.time() > deadline:
                break
            for f in along.sweeps(self.b, self.m.V, d):
                base = self.numbered(f, deadline)
                if base is None:
                    continue
                made += 1
                line = [(("ready", base), True)]
                over = (verify.simulate([dict(f, op="new")], 1)[0] - self.b).decompose()
                w = np.asarray(f["plane"]["v"], float)          # seen from the side the ends are cut in one go
                for q in sorted(over, key=lambda q: -q.volume())[:6]:
                    if q.volume() < 1e-4 * self.b.volume() or time.time() > deadline + 4:
                        break
                    c, lo, hi = shadow(q, w)
                    u, v = frame(w)
                    for p in c.offset(0.02).simplify(0.01).to_polygons():
                        p = np.asarray(p, float)
                        g = curves.drawn(p, 1e-3, 0.06) if area2(p) > 0.05 else None
                        if g is None or len(g.ents) > 40:
                            continue
                        k = self.numbered(dict(type="extrude", op="join", body=0, dir=1, distance=float(hi - lo) + 1, on_face=False, loops=[g],
                                               plane=dict(n=w.tolist(), u=u.tolist(), v=v.tolist(), o=(w * (lo - 0.5)).tolist(), offset=float(lo - 0.5))), deadline + 4)
                        if k is not None:
                            line.append((("ready", k), False))
                self.known += [line[:1], line]
        return made

    def add_arc_bars(self, deadline):
        """A bar that keeps its section all along an arc: one outline and one sweep, instead of a slab for every change of it"""
        import manifold3d as md
        from .turned import outline
        made, size = 0, float((self.hi - self.lo).max())
        for d in [s.d for s in self.sides][:6]:
            u, v = frame(d)
            t = self.b.transform(np.c_[np.array([u, v, d]), np.zeros(3)].astype(float))
            box = t.bounding_box()
            seen = []
            for share in (0.3, 0.5, 0.75):
                if time.time() > deadline:
                    return made
                for q in t.slice(box[2] + share * (box[5] - box[2])).to_polygons():
                    q = np.asarray(q, float)
                    n = np.maximum((np.linalg.norm(np.roll(q, -1, 0) - q, axis=1) / (size / 300)).astype(int), 1)
                    if n.sum() < 60:
                        continue
                    X = np.vstack([a + (b - a) * np.linspace(0, 1, k, endpoint=False)[:, None] for a, b, k in zip(q, np.roll(q, -1, 0), n)])
                    got = arc_in(X, self.rng, size)
                    if got is None or any(np.hypot(*(got[0] - c)) < 0.02 * r for c, r in seen):
                        continue
                    seen.append(got)
                    f = arc_bar(self.b, self.m.V, d, u, v, *got, outline)
                    made += bool(f) and bool(self.register_tool(f, deadline + 2))
        return made

    def add_section_lofts(self, deadline, most=52):
        """Native lofts between spatially corresponding section components."""
        made = 0

        def describe(P):
            lo, hi = P.min(axis=0), P.max(axis=0)

            return (
                (lo + hi) / 2,
                np.maximum(hi - lo, 1e-6),
                abs(area2(P))
            )

        def matching(P, Q):
            a, size_a, area_a = describe(P)
            b, size_b, area_b = describe(Q)

            if min(area_a, area_b) < 0.2:
                return np.inf

            ratio = area_b / area_a

            if not 0.035 < ratio < 28:
                return np.inf

            drift = np.linalg.norm(
                (b - a) / np.maximum(size_a, size_b)
            )

            if drift > 1.4:
                return np.inf

            return (
                drift
                + 0.18 * abs(np.log(ratio))
                + 0.1 * np.abs(np.log(size_b / size_a)).sum()
            )

        for s in self.sides:
            if time.time() >= deadline or made >= most:
                break

            levels = np.asarray(s.levels, float)

            if len(levels) < 2:
                continue

            lo, hi = float(levels[0]), float(levels[-1])
            length = hi - lo

            if length < 1:
                continue

            # Include interior stations even without planar faces.
            stations = np.unique(np.r_[
                levels,
                np.linspace(lo, hi, 7)
            ])

            if len(stations) > 13:
                ids = np.linspace(
                    0, len(stations) - 1, 13
                ).round().astype(int)

                stations = stations[ids]

            eps = min(0.025, 0.002 * length)
            sample_z = stations.copy()
            sample_z[0] += eps
            sample_z[-1] -= eps

            sections = self.tool_sections(
                s, sample_z, deadline, maximum=3
            )

            if len(sections) != len(stations):
                continue

            pairs = []

            for i in range(len(stations) - 1):
                for j in range(i + 1, len(stations)):
                    span = float(stations[j] - stations[i])

                    if span < 0.6:
                        continue

                    # Long spans and adjacent natural intervals first.
                    priority = (
                        0 if i == 0 and j == len(stations) - 1
                        else 1 if j == i + 1 else 2
                    )

                    pairs.append((priority, -span, i, j))

            for _, _, i, j in sorted(pairs)[:18]:
                if time.time() >= deadline or made >= most:
                    break

                z0, z1 = float(stations[i]), float(stations[j])
                A, B = sections[i][1], sections[j][1]

                if not A or not B:
                    continue

                for P in A:
                    if time.time() >= deadline or made >= most:
                        break

                    choices = sorted(
                        [(matching(P, Q), k) for k, Q in enumerate(B)]
                    )

                    if not choices or choices[0][0] > 1.7:
                        continue

                    Q = B[choices[0][1]]

                    try:
                        p = self.tool_loop(P, 0.02)
                        q = self.tool_loop(Q, 0.02)

                        if p is None or q is None:
                            continue

                        f = dict(
                            type="loft",
                            plane=self.tool_plane(s, z0),
                            plane2=self.tool_plane(s, z1),
                            loops=[p],
                            loops2=[q],
                            mids=[],
                            dir=1,
                            distance=z1 - z0,
                            on_face=False
                        )

                        made += int(
                            self.register_tool(f, deadline)
                        )

                        if j - i < 2 or made >= most:
                            continue

                        # A genuine middle station captures a belly,
                        # a pinched throat or a changing canopy section.
                        h = min(
                            range(i + 1, j),
                            key=lambda k: abs(
                                stations[k] - 0.5 * (z0 + z1)
                            )
                        )

                        middle = sections[h][1]

                        if not middle:
                            continue

                        ranked = sorted(
                            (
                                matching(P, R) + matching(R, Q),
                                k
                            )
                            for k, R in enumerate(middle)
                        )

                        if ranked[0][0] > 2.8:
                            continue

                        r = self.tool_loop(
                            middle[ranked[0][1]], 0.02
                        )

                        if r is None:
                            continue

                        middle_feature = dict(
                            plane=self.tool_plane(
                                s, float(stations[h])
                            ),
                            loops=[r]
                        )

                        g = dict(f, mids=[middle_feature])

                        made += int(
                            self.register_tool(g, deadline)
                        )

                    except (
                        ValueError, RuntimeError, IndexError,
                        TypeError, np.linalg.LinAlgError
                    ):
                        continue

        return made

    def add_plate_lofts(self, deadline, most=6):
        """A body between two sketches: an outline that grows or shrinks evenly from one flat face to another. It is drawn once, inside,
        away from rounded edges; every curve then follows the outline to a second height, and on to the faces themselves. So both
        sketches have the same curves in the same order, as a loft wants them."""
        from . import curves
        made, known = 0, {}

        def outline(b, h):
            if (id(b), h) not in known:
                try:
                    p = max((np.asarray(p, float) for p in b.slice(h).simplify(0.02).to_polygons()), key=area2, default=None)
                    known[id(b), h] = p if p is None or area2(p) <= 0 else mended(p)
                except (ValueError, RuntimeError):
                    known[id(b), h] = None
            return known[id(b), h]

        def follow(A, Q):
            """The curves of A moved until they lie on the outline Q"""
            a, c = Q, np.roll(Q, -1, axis=0)
            mid = cKDTree(np.vstack([a + (c - a) * k for k in (0.0, 0.25, 0.5, 0.75)]))
            size = len(Q)

            def gap(X, n):
                """How far Q lies from each point, along the normal"""
                who = mid.query(X, k=min(12, 4 * size))[1] % size
                x, y = a[who], c[who]
                t = np.clip(((X[:, None] - x) * (y - x)).sum(axis=2) / (((y - x) ** 2).sum(axis=2) + 1e-18), 0, 1)
                d = x + t[:, :, None] * (y - x) - X[:, None]
                k = np.argmin((d ** 2).sum(axis=2), axis=1)
                d = d[np.arange(len(X)), k]
                side = np.sign((d * n).sum(axis=1))
                return side * np.linalg.norm(d, axis=1)

            def normal(T):
                return np.c_[T[:, 1], -T[:, 0]] / (np.linalg.norm(T, axis=1)[:, None] + 1e-12)

            new = []
            for e in A.ents:
                g = {k: (np.array(v, float) if k in ("a", "b", "c", "pts", "d") else v) for k, v in e.items()}
                for _ in range(8):
                    if g["t"] in ("arc", "circle"):
                        if g["t"] == "arc":
                            w0, sweep = arc_angles(g)
                            w = w0 + sweep * np.linspace(0.08, 0.92, 15)
                        else:
                            w = np.linspace(0, 2 * np.pi, 24, endpoint=False)
                        out = np.c_[np.cos(w), np.sin(w)]
                        way = gap(g["c"] + g["r"] * out, out)
                        # where it goes, and how much it grows; growing is held back where a short arc cannot tell the two apart
                        x = np.linalg.lstsq(np.vstack([np.c_[out, np.ones(len(w))], [0, 0, 0.3]]), np.r_[way, 0], rcond=None)[0]
                        g["c"], g["r"] = g["c"] + x[:2], g["r"] + x[2]
                        for k in ("a", "b"):
                            if k in g:
                                g[k] = g[k] + x[:2]
                                g[k] = g["c"] + g["r"] * (g[k] - g["c"]) / np.linalg.norm(g[k] - g["c"])
                    elif g["t"] == "line":
                        X = g["a"] + np.linspace(0.1, 0.9, 7)[:, None] * (g["b"] - g["a"])
                        n = normal((g["b"] - g["a"])[None])
                        way = gap(X, np.repeat(n, 7, axis=0))
                        x = np.polyfit(np.linspace(0.1, 0.9, 7), way, 1)
                        g["a"], g["b"] = g["a"] + n[0] * x[1], g["b"] + n[0] * (x[0] + x[1])
                    else:
                        X = g["pts"]
                        n = normal(np.gradient(X, axis=0))
                        way = gap(X, n)
                        x = np.linalg.lstsq(np.vstack([n, 0.02 * np.eye(2)]), np.r_[way, 0, 0], rcond=None)[0]
                        g["pts"] = X + x if _ < 5 else X + n * way[:, None]
                        for k, i in (("a", 0), ("b", -1)):
                            if k in g:
                                g[k] = g["pts"][i]
                    if np.abs(way).max() < 0.003:
                        break
                new.append(g)
            return new

        def joined(E):
            """The ends made to meet: a straight side goes from the end of one curve to the start of the next"""
            start = lambda e: e["a"] if "a" in e else e["pts"][0]
            stop = lambda e: e["b"] if "b" in e else e["pts"][-1]
            for i, e in enumerate(E):
                f = E[(i + 1) % len(E)]
                if e["t"] == "line" and f["t"] == "line":
                    M = np.c_[e["b"] - e["a"], f["a"] - f["b"]]
                    if abs(np.linalg.det(M)) < 1e-9:
                        p = (e["b"] + f["a"]) / 2
                    else:
                        p = e["a"] + np.linalg.solve(M, f["a"] - e["a"])[0] * (e["b"] - e["a"])
                elif e["t"] == "line":
                    p = start(f)
                elif f["t"] == "line":
                    p = stop(e)
                else:
                    p = (start(f) + stop(e)) / 2
                p = np.array(p, float)
                for q, k, j in ((e, "b", -1), (f, "a", 0)):
                    if k in q:
                        q[k] = p.copy()
                    if q["t"] == "spline":
                        q["pts"][j] = p
            return E

        def between(e, g, t):
            """The curve e moved on towards g; t = 0 is e, t = 1 is g"""
            return {k: (np.asarray(v, float) + t * (np.asarray(g[k], float) - np.asarray(v, float)) if k in ("a", "b", "c", "pts") else
                        float(v + t * (g[k] - v)) if k == "r" else v) for k, v in e.items() if k != "d"}

        todo = []
        for s in self.sides:
            z, b = [float(h) for h in s.levels], self.local_solid(s)
            # slices take time: a few between every two levels, and every span looks at those that lie in it
            cuts = np.array([x + k * (y - x) for x, y in zip(z, z[1:]) for k in ((0.1, 0.3, 0.475, 0.65, 0.9) if y - x >= 1.5 else (0.5,))])
            for i in range(len(z)):
                for j in range(i + 1, len(z)):
                    if z[j] - z[i] >= 1.5 and time.time() < deadline:
                        at = [float(cuts[np.abs(cuts - z[i] - k * (z[j] - z[i])).argmin()]) for k in (0.1, 0.3, 0.475, 0.65, 0.9)]
                        p = outline(b, at[2])
                        todo.append(((z[j] - z[i]) * (area2(p) if p is not None else 0), z[j] - z[i], s, b, z[i], z[j], at))
        seen = []
        for _, long, s, b, lo, hi, at in sorted(todo, key=lambda q: -q[0])[:150]:     # the main body first
            if time.time() >= deadline or made >= most:
                break
            if any(q is s and lo > l - 1e-6 and hi < h + 1e-6 for q, l, h in seen):
                continue
            hs = at[1:4]
            P = [outline(b, h) for h in hs]
            if not hs[0] < hs[1] < hs[2] or any(p is None or len(p) < 3 or area2(p) < 4 for p in P):
                continue
            box = [np.r_[p.min(axis=0), p.max(axis=0)] for p in P]
            grown = np.abs(box[2] - box[0]).max()
            if not 0.1 < grown < 1.5 * long or np.abs(box[1] - box[0] - (box[2] - box[0]) * (hs[1] - hs[0]) / (hs[2] - hs[0])).max() > 0.03 + 0.03 * grown:
                continue                          # straight walls, or not even
            even = np.polyfit(hs, [area2(p) for p in P], 2)
            near = [(outline(b, h), np.polyval(even, h)) for h in (at[0], at[4])]
            if any(p is None or abs(area2(p) - want) > 0.06 * area2(P[1]) for p, want in near):
                continue                          # it ends sooner, and something else goes on from there
            try:
                # drawn at a face, where the sketch was, unless its edge is rounded; between the faces there are only blends to see
                h0, h1, A = hs[0], hs[2], None
                for face, h, far in ((hi, hi - 0.01, hs[0]), (lo, lo + 0.01, hs[2])):
                    p = outline(b, h)
                    if p is None or np.abs(np.r_[p.min(axis=0), p.max(axis=0)] - box[0] - (box[2] - box[0]) * (h - hs[0]) / (hs[2] - hs[0])).max() > 0.05:
                        continue
                    A = curves.drawn(p, 1e-3, 0.06)
                    if A is not None:
                        h0, h1 = h, far
                        break
                if A is None or len(A.ents) > 20:         # what else ends at that face leaves its marks there
                    Q = curves.drawn(P[0], 1e-3, 0.06)
                    if Q is not None and (A is None or len(Q.ents) < 0.8 * len(A.ents)):
                        h0, h1, A = hs[0], hs[2], Q
                if A is None or any(e["t"] not in ("line", "arc", "circle", "spline") for e in A.ents):
                    continue
                B, ends = follow(A, P[0] if h1 == hs[0] else P[2]), []
                both = [[between(x, y, (h - h0) / (h1 - h0)) for x, y in zip(A.ents, B)] for h in (lo, hi)]
                if len(both[0]) > 4:
                    both = curves.touching(*both)
                for E in both:
                    loop = type(A)(curves.smooth(joined(E)) if len(E) > 1 else E, None)
                    loop.raw = loop.polygon(0.02)
                    if loop.area * A.area <= 0:
                        break
                    ends.append(loop)
                if len(ends) < 2:
                    continue
                f = dict(type="loft", plane=self.tool_plane(s, lo), plane2=self.tool_plane(s, hi), loops=[ends[0]], loops2=[ends[1]], mids=[], dir=1,
                         distance=hi - lo, on_face=False, rails=len(ends[0].ents) > 2)
                if self.register_tool(f, deadline + 1):
                    made += 1
                    seen.append((s, lo, hi))
                    self.bodies.append(len(self.ready) - 1)
            except (ValueError, RuntimeError, IndexError, TypeError, KeyError, np.linalg.LinAlgError) as exc:
                trace("plate loft failed", str(exc))
        return made

    def add_nozzle_bores(self, deadline, most=24):
        """Subtractive lofts through openings that change their size or shape on the way from one level to another."""
        made = 0
        centre = lambda q: (q.min(axis=0) + q.max(axis=0)) / 2

        def openings(b, h):
            try:
                rings = [np.asarray(p, float) for p in b.slice(h).simplify(0.004).to_polygons()]
            except (ValueError, RuntimeError):
                return []
            return sorted((p[::-1].copy() for p in rings if area2(p) < -0.3), key=lambda p: -abs(area2(p)))[:12]

        def nearest(rows, c, reach):
            q = min(rows, key=lambda q: np.linalg.norm(centre(q) - c), default=None)
            return q if q is not None and np.linalg.norm(centre(q) - c) <= reach else None

        for s in self.sides:
            z = [float(h) for h in s.levels]
            if len(z) > 14:                       # the ends, and levels spread evenly between them
                z = [z[i] for i in sorted({round(k * (len(z) - 1) / 13) for k in range(14)})]
            if len(z) < 2 or time.time() >= deadline or made >= most:
                continue
            b, eps = self.local_solid(s), min(0.025, 0.002 * (z[-1] - z[0]))
            over, under = [openings(b, h + eps) for h in z], [openings(b, h - eps) for h in z]
            spans = sorted(((z[j] - z[i], i, j) for i in range(len(z)) for j in range(i + 1, len(z)) if z[j] - z[i] >= 1 and over[i] and under[j]), reverse=True)
            taken = []                            # an opening is told once, over the longest way it can be followed
            for _, i, j in spans:
                lo, hi = z[i], z[j]
                halfway = None
                for P in over[i]:
                    if time.time() >= deadline or made >= most:
                        return made
                    c, wide = centre(P), np.ptp(P, axis=0).max()
                    if any(lo < h1 - 1e-6 and hi > h0 + 1e-6 and np.linalg.norm(c - q) < 0.25 * wide for q, h0, h1 in taken):
                        continue
                    Q = nearest(under[j], c, wide)
                    if Q is None or np.abs(np.r_[Q.min(axis=0) - P.min(axis=0), Q.max(axis=0) - P.max(axis=0)]).max() < 0.1:
                        continue                  # straight walls: a sketch and an extrusion do that
                    if halfway is None:
                        halfway = openings(b, 0.5 * (lo + hi))
                    R = nearest(halfway, (c + centre(Q)) / 2, 0.1 * wide)
                    if R is None:
                        continue
                    ends = lambda q: np.r_[q.min(axis=0), q.max(axis=0)]
                    straight = np.abs(ends(R) - (ends(P) + ends(Q)) / 2).max() < 0.05
                    try:
                        a, e = self.tool_loop(P, 0.02), self.tool_loop(Q, 0.02)
                        mid = None if straight else self.tool_loop(R, 0.02)
                        if a is None or e is None or not straight and mid is None:
                            continue
                        a, e = slots(a, e)
                        f = dict(type="loft", plane=self.tool_plane(s, lo), plane2=self.tool_plane(s, hi), loops=[a], loops2=[e], mids=[], dir=1, distance=hi - lo, on_face=False)
                        if mid is not None:
                            f["mids"] = [dict(plane=self.tool_plane(s, 0.5 * (lo + hi)), loops=[mid])]
                        if self.register_tool(f, deadline):
                            made += 1
                            taken.append((c, lo, hi))
                            self.bores.append(len(self.ready) - 1)
                    except (ValueError, RuntimeError, IndexError, TypeError, np.linalg.LinAlgError):
                        continue

        return made

    def add_webs(self, deadline, most=100):
        """Recover simple extended ribs and independently extrudable halves."""
        import manifold3d as md

        made = 0

        for s in self.sides:
            if time.time() >= deadline or made >= most:
                break

            old = len(s.cs)
            original = list(s.cs)
            seen = set()

            for row in s.A:
                seen.add(np.packbits(row).tobytes())

            def keep(c):
                nonlocal made

                if time.time() >= deadline or made >= most:
                    return False

                if c.is_empty() or c.area() < 0.3:
                    return False

                mask = np.asarray(c.winding_number(s.Q)) != 0
                key = np.packbits(mask).tobytes()

                if not mask.any() or key in seen:
                    return False

                seen.add(key)
                s.cs.append(c)
                made += 1
                return True

            def rectangle(u, v, a, b, c, d):
                P = np.array([
                    a * u + c * v,
                    b * u + c * v,
                    b * u + d * v,
                    a * u + d * v
                ])

                if area2(P) < 0:
                    P = P[::-1].copy()

                return md.CrossSection([P])

            for section in original[:55]:
                if time.time() >= deadline or made >= most:
                    break

                try:
                    plain = section.simplify(0.04)
                    rings = plain.to_polygons()

                    if not rings:
                        continue

                    P = max(
                        (np.asarray(p, float) for p in rings),
                        key=lambda p: abs(area2(p))
                    )

                    if not 6 <= len(P) <= 180:
                        continue

                    if area2(P) < 0:
                        P = P[::-1].copy()

                    D = np.roll(P, -1, axis=0) - P
                    lengths = np.linalg.norm(D, axis=1)
                    scale = float(np.ptp(P, axis=0).max())

                    edges = np.flatnonzero(
                        lengths > max(0.35, 0.055 * scale)
                    )

                    edges = sorted(
                        edges, key=lambda i: -lengths[i]
                    )[:20]

                    for ii, i in enumerate(edges):
                        if time.time() >= deadline or made >= most:
                            break

                        u = D[i] / lengths[i]
                        v = np.array([-u[1], u[0]])

                        for j in edges[ii + 1:]:
                            if time.time() >= deadline or made >= most:
                                break

                            w = D[j] / lengths[j]

                            # Oppositely directed edges of an outer ring.
                            if u @ w > -0.997:
                                continue

                            a0, a1 = sorted([
                                P[i] @ u,
                                P[(i + 1) % len(P)] @ u
                            ])

                            b0, b1 = sorted([
                                P[j] @ u,
                                P[(j + 1) % len(P)] @ u
                            ])

                            overlap = min(a1, b1) - max(a0, b0)

                            if overlap < 0.4 * min(
                                lengths[i], lengths[j]
                            ):
                                continue

                            c, d = sorted([P[i] @ v, P[j] @ v])
                            thickness = d - c

                            if not 0.15 < thickness < 0.45 * scale:
                                continue

                            if overlap < 0.65 * thickness:
                                continue

                            start = min(a0, b0)
                            finish = max(a1, b1)

                            for extension in (
                                0.0,
                                0.5 * thickness,
                                1.5 * thickness
                            ):
                                strip = rectangle(
                                    u, v,
                                    start - extension,
                                    finish + extension,
                                    c, d
                                )

                                covered = (strip ^ section).area()

                                if covered < 0.35 * strip.area():
                                    continue

                                keep(strip)

                            # Split at a narrow neck. The two components
                            # may have completely different depths.
                            mid = 0.5 * (
                                max(a0, b0) + min(a1, b1)
                            )

                            x = P @ u
                            y = P @ v
                            margin = 0.1

                            left = rectangle(
                                u, v,
                                float(x.min() - margin),
                                float(mid),
                                float(y.min() - margin),
                                float(y.max() + margin)
                            )

                            right = rectangle(
                                u, v,
                                float(mid),
                                float(x.max() + margin),
                                float(y.min() - margin),
                                float(y.max() + margin)
                            )

                            for half in (left, right):
                                part = (section ^ half).simplify(0.02)

                                if not (
                                    0.08 * section.area()
                                    < part.area()
                                    < 0.92 * section.area()
                                ):
                                    continue

                                if len(part.decompose()) == 1:
                                    keep(part)

                except (
                    ValueError, RuntimeError, IndexError,
                    np.linalg.LinAlgError
                ):
                    continue

            if len(s.cs) > old:
                self.finish(s, old)

        return made

    def enrich(self, seconds):
        """Generate constructive features and real openings."""
        begun = time.time()
        end = min(self.until, begun + max(0.0, seconds))

        generators = [
            ("plates", self.add_plate_lofts, 0.22),
            ("bores", self.add_nozzle_bores, 0.14),
            ("bars", self.add_arc_bars, 0.08),
            ("led", self.add_led_bars, 0.08),
            ("rods", self.add_rods, 0.12),
            ("slabs", self.add_slanted_slabs, 0.08),
            ("facets", self.add_facets, 0.08),
            ("webs", self.add_webs, 0.10),
            ("drafts", self.add_drafts, 0.10),
            ("revolves", self.add_local_revolves, 0.10),
            ("lofts", self.add_section_lofts, 0.12),
        ]

        counts = {}
        allocation = 0.0
        self.bodies, self.bores = [], []          # what the search is given to start from

        try:
            for name, generate, fraction in generators:
                allocation += fraction
                deadline = begun + allocation * (end - begun)
                if name in ("plates", "bores", "led"):   # they make the body and its openings: they get their time even if others were slow
                    deadline = max(deadline, min(time.time() + 4.0, self.until - 5.0))
                if name == "rods":                # slow, but where there are any, nothing else can make them
                    deadline = max(deadline, min(time.time() + 12.0, self.until - 15.0))

                if time.time() >= end and name not in ("plates", "bores", "led", "rods"):
                    break

                if time.time() >= deadline:
                    counts[name] = 0
                    continue

                try:
                    counts[name] = generate(deadline)
                except (
                    ValueError,
                    RuntimeError,
                    IndexError,
                    TypeError,
                    KeyError,
                    np.linalg.LinAlgError,
                ) as exc:
                    counts[name] = 0
                    trace("tool generation failed", name, str(exc))

        finally:
            self.__dict__.pop("_local_solids", None)
            self.__dict__.pop("_native_index", None)
            self.__dict__.pop("_native_count", None)

        first = lambda k: (("ready", k), True)
        for k in self.bodies[:2]:
            self.known.append([first(k)])
            if self.bores:                        # a body between two sketches with the openings that go through it
                span = lambda j: self.ready[j][3][0].get("distance", 0)
                self.known.append([first(k)] + [(("ready", j), False) for j in self.bores if abs(span(j) - span(k)) < 0.05][:12])
        return counts
