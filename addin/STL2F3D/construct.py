"""Fusion's Construct menu: the plane or axis a designer would reach for, tied to the part where it can be.

Planes: offset from a face, at an angle to an edge or axis, tangent to a round face, midway between two faces,
through two edges or three corners, across an edge at its end. (Planes along a path are made where sweeps are.)
Axes: of a round face, along an edge, where two faces meet, across a face at the middle of a circle.
Each one is checked against the exact plane or line the recipe asks for; what does not fit is taken back."""
import adsk.core as ac
import adsk.fusion as af

K = 0.1                                             # mm -> cm
TIGHT = 1e-6                                        # cm: Fusion's own idea of touching
MANY = 900                                          # faces; beyond this the search costs more than it gives


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def size(a):
    return dot(a, a) ** 0.5


def xyz(p):
    return [p.x, p.y, p.z]


class Construct:
    """Mixed into the builder, which brings root, line3d() and the log."""

    def tally(self, tool):
        self.tools[tool] = self.tools.get(tool, 0) + 1

    # ------------------------------------------------------------- what is there
    def around(self):
        """(flat faces, round faces, straight edges) of everything built so far, worked out once per step."""
        now = self.d.timeline.count
        if self.seen[0] != now:
            flat, round_, edges = [], [], []
            faces = [f for b in self.root.bRepBodies for f in b.faces]
            if len(faces) <= MANY:
                S = ac.SurfaceTypes
                for f in faces:
                    g = f.geometry
                    if g.surfaceType == S.PlaneSurfaceType:
                        n = xyz(g.normal)
                        flat.append((f, n, dot(xyz(g.origin), n), f.area))
                    elif g.surfaceType == S.CylinderSurfaceType:
                        round_.append((f, xyz(g.axis), xyz(g.origin), g.radius, f.area))
                    elif g.surfaceType == S.ConeSurfaceType:
                        round_.append((f, xyz(g.axis), xyz(g.origin), None, f.area))
                for b in self.root.bRepBodies:
                    for e in b.edges:
                        if e.geometry and e.geometry.curveType == ac.Curve3DTypes.Line3DCurveType:     # (an edge shrunk to a point has none)
                            a, c = xyz(e.startVertex.geometry), xyz(e.endVertex.geometry)
                            L = size(sub(c, a))
                            if L > 1e-3:
                                edges.append((e, a, c, [x / L for x in sub(c, a)], L))
            self.seen = now, (flat, round_, edges)
        return self.seen[1]

    # ------------------------------------------------------------- planes
    def lies(self, p, n, off, u):
        """Is this construction plane exactly the wanted one, with its axes along the wanted ones?"""
        g = p.geometry
        w = xyz(g.normal)
        if abs(abs(dot(w, n)) - 1) > 1e-11 or abs(dot(xyz(g.origin), n) - off) > TIGHT:
            return False
        t = abs(dot(xyz(g.uDirection), u))
        return t < 1e-7 or t > 1 - 1e-12

    def try_plane(self, tool, pl, fill):
        planes = self.root.constructionPlanes
        try:
            i = planes.createInput()
            if fill(i) is False:
                return None
            p = planes.add(i)
        except RuntimeError:
            return None
        if p is None:
            return None
        if self.lies(p, pl["n"], pl["offset"] * K, pl["u"]):
            self.tally(tool)
            return p
        p.deleteMe()
        return None

    def midplane(self, pl):
        """Halfway between two faces that look away from each other: for mirrored parts."""
        n, off = pl["n"], pl["offset"] * K
        flat = [(dot(m, n) * d, f, area) for f, m, d, area in self.around()[0] if abs(dot(m, n)) > 1 - 1e-10]
        best = None
        for i, (a, f, x) in enumerate(flat):
            for b, g, y in flat[:i]:
                if abs(a + b - 2 * off) < 2 * TIGHT and abs(a - b) > 1e-3 and (best is None or min(x, y) * abs(a - b) > best[0]):
                    best = min(x, y) * abs(a - b), f, g
        return self.try_plane("midplane", pl, lambda i: i.setByTwoPlanes(best[1], best[2])) if best else None

    def tangent(self, pl):
        """Touching a round face."""
        n, off = pl["n"], pl["offset"] * K
        for f, a, c, r, area in sorted(self.around()[1], key=lambda q: -q[4]):
            if r is None or abs(dot(a, n)) > 1e-9 or abs(abs(dot(c, n) - off) - r) > TIGHT:
                continue
            for base in (self.root.xYConstructionPlane, self.root.xZConstructionPlane, self.root.yZConstructionPlane):
                b = xyz(base.geometry.normal)
                if abs(dot(b, a)) > 1e-9:           # the plane it is measured from has to run along the axis
                    continue
                import math
                t = math.degrees(math.atan2(dot(cross(b, n), a), dot(b, n)))
                for w in (t, -t, t + 180, 180 - t, t + 90, 90 - t, t - 90, -t - 90):
                    p = self.try_plane("tangent plane", pl, lambda i: i.setByTangent(f, ac.ValueInput.createByString("%.9f deg" % w), base))
                    if p:
                        return p
                break
            break
        return None

    def tilted(self, pl):
        """A slanted plane, taken from the faces and edges that are there."""
        import math
        flat, _, edges = self.around()
        n, off = pl["n"], pl["offset"] * K
        same = [(abs(dot(m, n) * d - off) > TIGHT, abs(dot(m, n) * d - off), -area, k) for k, (f, m, d, area) in enumerate(flat) if abs(dot(m, n)) > 1 - 1e-11]
        for _, _, _, k in sorted(same)[:2]:         # parallel to a face: offset from it
            f, m, d, _ = flat[k]
            by = off * dot(m, n) - d
            p = self.try_plane("offset from a face", pl, lambda i: i.setByOffset(f, ac.ValueInput.createByReal(by)))
            if p:
                return p
        within = [q for q in edges if abs(dot(q[1], n) - off) < TIGHT and abs(dot(q[2], n) - off) < TIGHT]
        for e, a, c, d, _ in sorted(within, key=lambda q: -q[4])[:2]:      # through an edge, at an angle to a face beside it
            for f in e.faces:
                g = f.geometry
                if g.surfaceType != ac.SurfaceTypes.PlaneSurfaceType:
                    continue
                m = xyz(g.normal)
                t = math.degrees(math.atan2(dot(cross(m, n), d), dot(m, n)))
                for w in (t, -t, 180 - t, t - 180):
                    p = self.try_plane("plane at an angle", pl, lambda i: i.setByAngle(e, ac.ValueInput.createByString("%.9f deg" % w), f))
                    if p:
                        return p
        for f, a, c, r, _ in sorted(self.around()[1], key=lambda q: -q[4]):         # through the axis of a round face
            if abs(dot(a, n)) > 1e-9 or abs(dot(c, n) - off) > TIGHT:
                continue
            for base in (self.root.xYConstructionPlane, self.root.xZConstructionPlane, self.root.yZConstructionPlane):
                b = xyz(base.geometry.normal)
                if abs(dot(b, a)) < 1e-9:
                    t = math.degrees(math.atan2(dot(cross(b, n), a), dot(b, n)))
                    for w in (t, -t, 180 - t, t - 180):
                        p = self.try_plane("through the axis of a round face", pl, lambda i: i.setByAngleOnCurvedFace(
                            f, ac.ValueInput.createByString("%.9f deg" % w), base))
                        if p:
                            return p
                    break
            break
        for k, x in enumerate(within[:6]):          # through two edges
            for y in within[:k]:
                if size(cross(x[3], y[3])) > 0.1 or size(cross(sub(x[1], y[1]), x[3])) > 0.05:
                    p = self.try_plane("through two edges", pl, lambda i: i.setByTwoEdges(x[0], y[0]))
                    if p:
                        return p
        for e, a, c, d, _ in edges:                 # square to an edge at one of its ends
            if abs(dot(d, n)) > 1 - 1e-11:
                for at, q in ((0.0, a), (1.0, c)):
                    if abs(dot(q, n) - off) < TIGHT:
                        way = self.root.features.createPath(e, False)
                        p = self.try_plane("across an edge", pl, lambda i: i.setByPath(
                            way, af.PathDistanceTypes.ProportionalPathDistanceType, ac.ValueInput.createByReal(at)))
                        if p:
                            return p
        p = self.tangent(pl)
        if p:
            return p
        V, seen = [], set()                         # through three corners
        for e, *_ in edges[:400]:
            for v in (e.startVertex, e.endVertex):
                q = xyz(v.geometry)
                key = tuple(round(x, 5) for x in q)
                if key not in seen and abs(dot(q, n) - off) < TIGHT:
                    seen.add(key)
                    V.append((v, q))
        if len(V) >= 3:
            a = V[0]
            b = max(V, key=lambda v: size(sub(v[1], a[1])))
            c = max(V, key=lambda v: size(cross(sub(v[1], a[1]), sub(b[1], a[1]))))
            if size(cross(sub(c[1], a[1]), sub(b[1], a[1]))) > 0.05:
                return self.try_plane("through three corners", pl, lambda i: i.setByThreePoints(a[0], b[0], c[0]))
        return None

    # ------------------------------------------------------------- axes
    def on_line(self, a, point, along):
        """Does this construction axis run along the wanted line?"""
        g = a.geometry
        d = xyz(g.direction)
        L = size(d)
        d = [x / L for x in d]
        return abs(dot(d, along)) > 1 - 1e-11 and size(cross(sub(xyz(g.origin), point), along)) < TIGHT

    def axis(self, point, along, name):
        """An axis through a point (mm): of the part itself where possible, else a sketched line."""
        q = [x * K for x in point]
        for w, k in ((self.root.xConstructionAxis, 0), (self.root.yConstructionAxis, 1), (self.root.zConstructionAxis, 2)):
            if abs(along[k]) > 1 - 1e-10 and size(cross(q, along)) < 1e-6:
                self.tally("origin axis")
                return w
        key = tuple(round(x, 7) for x in along) + tuple(round(x, 5) for x in sub(q, [x * dot(q, along) for x in along]))
        if key in self.lines:
            return self.lines[key]
        flat, round_, edges = self.around()
        ways = []
        for f, a, c, r, area in sorted(round_, key=lambda q: -q[4]):
            if abs(dot(a, along)) > 1 - 1e-10 and size(cross(sub(c, q), along)) < TIGHT:
                ways.append(("axis of a round face", lambda i, f=f: i.setByCircularFace(f)))
                break
        for e, a, c, d, L in edges:
            if abs(dot(d, along)) > 1 - 1e-10 and size(cross(sub(a, q), along)) < TIGHT:
                ways.append(("axis along an edge", lambda i, e=e: i.setByEdge(e)))
                break
        through = [(f, m) for f, m, d, _ in flat if abs(dot(m, along)) < 1e-9 and abs(dot(q, m) - d) < TIGHT]
        for f, m in through[1:]:
            if size(cross(m, through[0][1])) > 0.1:
                ways.append(("axis where two faces meet", lambda i, f=f: i.setByTwoPlanes(through[0][0], f)))
                break
        axes = self.root.constructionAxes
        for tool, fill in ways:
            try:
                i = axes.createInput()
                fill(i)
                a = axes.add(i)
            except RuntimeError:
                continue
            if a and self.on_line(a, q, along):
                a.isLightBulbOn, a.name = False, name
                self.tally(tool)
                self.lines[key] = a
                return a
            if a:
                a.deleteMe()
        self.tally("sketched axis")
        self.lines[key] = line = self.line3d(name, point, [p + 10 * d for p, d in zip(point, along)])
        return line

    def heading(self, along, name):
        """Something straight that runs this way, for a pattern: (entity, +1 or -1)."""
        best = max((q for q in self.around()[2] if abs(dot(q[3], along)) > 1 - 1e-10), key=lambda q: q[4], default=None)
        if best:
            self.tally("direction from an edge")
            return best[0], 1 if dot(best[3], along) > 0 else -1
        self.tally("sketched direction")
        return self.line3d(name, [0, 0, 0], [10 * x for x in along]), 1
