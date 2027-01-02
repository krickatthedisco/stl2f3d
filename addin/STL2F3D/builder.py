"""Replay a recipe as native Fusion features. Recipe lengths are mm, Fusion's are cm."""
import json
import math
import os
import re
import struct
import time
import traceback

import adsk
import adsk.core as ac
import adsk.fusion as af

from . import construct

P3, V3, VI = ac.Point3D.create, ac.Vector3D.create, ac.ValueInput
K = 0.1                                             # mm -> cm


last = [0.0]


clock = {}


def timed(fn):
    """Adds up the time spent in a method, for finding out what makes a build slow."""
    def run(*a, **k):
        t = time.time()
        try:
            return fn(*a, **k)
        finally:
            clock[fn.__name__] = clock.get(fn.__name__, 0.0) + time.time() - t
    return run


class Cancelled(BaseException):
    """Whoever asked for this build no longer waits for it."""


def breathe():
    """Let Fusion's window catch up now and then, or Windows takes a long build for a hang."""
    if getattr(adsk, "stl2f3d_guarded", False) and time.time() - last[0] > 1.5:
        adsk.doEvents()
        last[0] = time.time()
        job = getattr(adsk, "stl2f3d_job", None)
        if job and os.path.exists(job + ".cancel"):
            raise Cancelled()


class Show:
    """Lets the person at the screen watch: the camera is set once so that the whole part fits, and every sketch and
    feature is drawn as soon as it is there. step: seconds to leave each on its own, hold: seconds to leave the result."""
    now = None

    def __init__(self, recipe):
        how = recipe.get("watch")
        try:
            with open(os.path.join(os.path.expanduser("~"), ".stl2f3d", "watch.json"), encoding="utf8") as fh:
                how = how or json.load(fh)
        except (OSError, ValueError):
            pass
        self.on = bool(how) and getattr(adsk, "stl2f3d_guarded", False)
        self.step, self.hold = (float(how.get(k, d)) for k, d in (("step", 0.25), ("hold", 3))) if self.on else (0, 0)
        self.view, self.spent = ac.Application.get().activeViewport, 0.0
        box = (recipe.get("source") or {}).get("bbox")
        if self.on and box:
            lo, hi = ([x * K for x in q] for q in box)
            c, r = [(a + b) / 2 for a, b in zip(lo, hi)], math.dist(lo, hi)
            cam = self.view.camera
            cam.isSmoothTransition = False
            cam.target = P3(*c)
            cam.eye = P3(c[0] + 1.1 * r, c[1] - 1.5 * r, c[2] + 1.1 * r)
            cam.upVector = ac.Vector3D.create(0, 0, 1)
            cam.viewExtents = 0.75 * r
            self.view.camera = cam

    def look(self, seconds=None):
        """Draw what there is now and leave it for a moment, without freezing Fusion."""
        if not self.on:
            return
        t = time.time()
        end = t + (self.step if seconds is None else seconds)
        try:
            self.view.refresh()
        except RuntimeError:
            return
        while True:
            adsk.doEvents()
            if time.time() >= end:
                break
            time.sleep(0.02)
        self.spent += time.time() - t
        clock["shown"] = clock.get("shown", 0.0) + time.time() - t


def real(mm):
    return VI.createByReal(mm * K)


def deg(a):
    return VI.createByString("%.6f deg" % a)


def add(a, b, k=1.0):
    return [x + k * y for x, y in zip(a, b)]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def pt(p):
    return P3(p[0] * K, p[1] * K, p[2] * K)


def coll(items):
    c = ac.ObjectCollection.create()
    for i in items:
        c.add(i)
    return c


def squared(sk, pl):
    """Do the recipe's u and v directions run along this sketch's axes?"""
    d = pt(pl["o"])
    a, b = sk.modelToSketchSpace(d), sk.modelToSketchSpace(pt(add(pl["o"], pl["u"], 10)))
    return min(abs(b.x - a.x), abs(b.y - a.y)) < 1e-5


def loops_in(sketch):
    """How many closed outlines a sketch of the recipe has"""
    near, alone = {}, 0

    def root(i):
        while near.setdefault(i, i) != i:
            i = near[i]
        return i
    alone += len((sketch or {}).get("offsets", []))
    for c in (sketch or {}).get("curves", []):
        if c.get("construction"):
            continue
        if "a" in c and "b" in c:
            near[root(c["a"])] = root(c["b"])
        else:
            alone += 1
    return alone + sum(1 for i in near if near[i] == i)


class Failed(Exception):
    pass


class NoTarget(Failed):
    """Fusion made a step that does nothing, because it did not find the body it is meant for"""


class Builder(construct.Construct):
    def __init__(self, design, recipe):
        self.d, self.r = design, recipe
        self.root = design.rootComponent
        self.bodies, self.made, self.log, self.free, self.partial = {}, {}, [], [], []
        self.groups = {}                            # steps that took more than one feature: a pattern repeats all of them
        self.order, self.deep, self.off, self.axes = [], set(), {}, {}
        self.pins = None                          # feature id -> three sketched points for the plane of a slit
        self.tools, self.seen, self.lines = {}, (-1, None), {}
        self.measure = ac.Application.get().measureManager

    def parts(self, f):
        """Fusion bodies that make up one recipe body. Lumps that do not touch yet stay
        separate in Fusion until a later feature joins them. The ones that were swallowed go on calling themselves
        valid, and stand for the joined body when they are used: a copy would then be made once for each of them."""
        got = []
        for b in self.bodies.get(f["body"], []):
            if b.isValid and not any(b == q for q in got):
                got.append(b)
        tl = self.d.timeline
        if tl.markerPosition < tl.count:            # rolled back: what is missing now comes back later, so nothing is forgotten
            return got
        if len(got) > 1:
            there = list(self.root.bRepBodies)
            left = [b for b in got if any(b == q for q in there)]
            if len(left) < len(got):                    # what was made of them may have a new name: it is nobody's yet
                known = left + [b for k, bs in self.bodies.items() if k != f["body"] for b in bs if b.isValid]
                got = left + [q for q in there if not any(q == b for b in known)]
        if not got and self.bodies.get(f["body"]):      # Fusion has made a new body of it: the one that is nobody else's
            others = [b for k, bs in self.bodies.items() if k != f["body"] for b in bs if b.isValid]
            got = [b for b in self.root.bRepBodies if not any(b == q for q in others)]
            if not got:                             # what others hold may be a name for this one by now: their tokens tell
                tokens = {b.entityToken for b in others}
                got = [b for b in self.root.bRepBodies if b.entityToken not in tokens]
            self.log.append("found body %s again (%d)" % (f["body"], len(got)))
        self.bodies[f["body"]] = got
        return got

    # ---------------------------------------------------------- planes
    def lift(self, pl, q):
        """2D recipe point -> 3D model point (mm)."""
        return add(add(pl["o"], pl["u"], q[0]), pl["v"], q[1])

    @timed
    def face_at(self, pl, pts, bodies):
        """Existing planar face lying in the plane and nearest the sketch."""
        best = None
        for f in [q for b in bodies for q in b.faces]:
            g = f.geometry
            if g.surfaceType != ac.SurfaceTypes.PlaneSurfaceType:
                continue
            n = [g.normal.x, g.normal.y, g.normal.z]
            if abs(dot(n, pl["n"])) < 1 - 1e-7:
                continue
            o = [g.origin.x, g.origin.y, g.origin.z]
            if abs(dot(o, pl["n"]) - pl["offset"] * K) > 2e-4:
                continue
            lo, hi, most = f.boundingBox.minPoint, f.boundingBox.maxPoint, 0.05 * len(pts)
            if any(max(a - q, q - b) > most for p in map(pt, pts) for a, q, b in zip((lo.x, lo.y, lo.z), (p.x, p.y, p.z), (hi.x, hi.y, hi.z))):
                continue                          # too far away for sure, and that is quick to see
            far = sum(self.gap(f, pt(p)) for p in pts)
            if best is None or far < best[0]:
                best = (far, f)
        return best[1] if best and best[0] < 0.05 * len(pts) else None

    def gap(self, q, p, near=0.6):
        """Distance from a point to an edge or face as it really ends. (Fusion's own measure
        treats a straight edge as an endless line and a flat face as an endless plane.)"""
        d = self.measure.measureMinimumDistance(q, p).value
        if d > near:                              # never less than this, so it is far enough away
            return d
        ev = q.evaluator
        if isinstance(q, af.BRepFace):
            if q.isPointOnFace(p, d + 1e-5):
                return d
            return min([self.gap(e, p, near) for e in q.edges] or [d])
        ends = [v.geometry.distanceTo(p) for v in (q.startVertex, q.endVertex) if v]
        try:
            ok, t = ev.getParameterAtPoint(p)
            ok2, t0, t1 = ev.getParameterExtents()
            for u in (t, t + 2 * math.pi, t - 2 * math.pi) if ok and ok2 else ():
                if t0 - 1e-9 <= u <= t1 + 1e-9:
                    ok3, c = ev.getPointAtParameter(max(t0, min(t1, u)))
                    if ok3:
                        ends.append(c.distanceTo(p))
        except RuntimeError:                      # no such point on this curve
            pass
        return min(ends) if ends else d

    @timed
    def plane(self, pl, name=None, mirror=False):
        r = self.root
        if "spin" in pl:
            return self.spun(pl, name)
        square = max(abs(x) for x in pl["n"]) > 1 - 1e-9
        p = None
        if not square:
            p = self.tilted(pl) if "light" not in pl else self.pinned(pl)
        elif abs(pl["offset"]) > 1e-6:
            p = self.midplane(pl) if mirror else self.tangent(pl)
        if p:
            p.isLightBulbOn = False
            if name:
                p.name = name + " plane"
            return p
        self.tally("three sketched points" if not square else "origin plane" if abs(pl["offset"]) < 1e-6 else "offset from an origin plane")
        for c in (r.xYConstructionPlane, r.xZConstructionPlane, r.yZConstructionPlane):
            g = c.geometry
            s = dot([g.normal.x, g.normal.y, g.normal.z], pl["n"])
            if abs(s) > 1 - 1e-9:
                if abs(pl["offset"]) < 1e-6:
                    return c
                i = r.constructionPlanes.createInput()
                i.setByOffset(c, real(pl["offset"] * s))
                p = r.constructionPlanes.add(i)
                break
        else:                                       # tilted: three sketched points define it
            s = r.sketches.add(r.xYConstructionPlane)
            s.name = "Plane points"
            q = [s.sketchPoints.add(s.modelToSketchSpace(pt(add(pl["o"], d, 10)))) for d in ([0, 0, 0], pl["u"], pl["v"])]
            s.isVisible = False
            i = r.constructionPlanes.createInput()
            i.setByThreePoints(*q)
            p = r.constructionPlanes.add(i)
        p.isLightBulbOn = False
        if name:
            p.name = name + " plane"
        return p

    def pinned(self, pl):
        """The plane of one of many slits, through three points. The points of all of them are in one sketch"""
        if self.pins is None:
            sk = self.root.sketches.add(self.root.xYConstructionPlane)
            sk.name, self.pins = "Slit points", {}
            sk.isComputeDeferred = True
            for f in self.r["features"]:
                q = f.get("plane")
                if f["name"].split(" (")[0] == "Slit" and q and max(abs(x) for x in q["n"]) <= 1 - 1e-9:
                    self.pins[f["id"]] = [sk.sketchPoints.add(sk.modelToSketchSpace(pt(add(q["o"], d, 10)))) for d in ([0, 0, 0], q["u"], q["v"])]
            sk.isComputeDeferred = False
            sk.isVisible = False
        at = self.pins.get(pl["light"])
        if at is None:
            return None
        i = self.root.constructionPlanes.createInput()
        i.setByThreePoints(*at)
        return self.root.constructionPlanes.add(i)

    def spun(self, pl, name):
        """A plane through an axis, given by its angle: one step in the timeline, and the angle can be edited."""
        q = pl["spin"]
        key = str(q["axis"]) + str(q["point"])
        if key not in self.axes:
            line = self.axis(q["point"], q["axis"], "Blade axis")
            sk2 = self.root.sketches.add(self.root.xYConstructionPlane)
            sk2.name, sk2.isVisible = "Blade start", False
            at = [sk2.sketchPoints.add(sk2.modelToSketchSpace(pt(p))) for p in (q["point"], add(q["point"], q["axis"], 10), add(q["point"], q["start"], 10))]
            i = self.root.constructionPlanes.createInput()
            i.setByThreePoints(*at)
            base = self.root.constructionPlanes.add(i)
            base.isLightBulbOn, base.name = False, "Blade start plane"
            self.axes[key] = line, base, 1
        line, base, sign = self.axes[key]
        for s in (sign, -sign):
            i = self.root.constructionPlanes.createInput()
            i.setByAngle(line, deg(s * q["angle"]), base)
            p = self.root.constructionPlanes.add(i)
            n = p.geometry.normal
            if abs(dot([n.x, n.y, n.z], pl["n"])) > 1 - 1e-8:
                self.tally("plane at an angle")
                self.axes[key] = line, base, s
                p.isLightBulbOn = False
                if name:
                    p.name = name + " plane"
                return p
            p.deleteMe()
        raise Failed("the plane at %g degrees could not be made" % q["angle"])

    # ---------------------------------------------------------- sketches
    @timed
    def sketch(self, f, key="sketch", plane="plane"):
        pl, plan = f[plane], f[key]
        breathe()
        def begin():
            sk = self.root.sketches.addWithoutEdges(host) if host else None
            if sk and not squared(sk, pl):          # odd orientation on this face: use a plane instead
                sk.deleteMe()
                sk = None
            sk = sk or self.root.sketches.addWithoutEdges(self.plane(pl, f["name"]))
            sk.name = f["name"] + " sketch"
            return sk
        host = None
        body = self.parts(f)
        if f.get("on_face", f["type"] == "hole") and body and key == "sketch":
            ids = plan["hole_points"] or sorted({c.get("a", c.get("c")) for c in plan["curves"]})
            host = self.face_at(pl, [self.lift(pl, plan["points"][i]) for i in ids[:6]], body)
        sk = begin()
        draw = Drawing(sk, lambda q: pt(self.lift(pl, q)), plan, pl)
        if draw.broken:                             # solving pulled the outline apart: leave it as drawn
            sk.deleteMe()
            sk = begin()
            draw = Drawing(sk, lambda q: pt(self.lift(pl, q)), dict(plan, constraints=[], dims=[]), pl)
            draw.skipped.append("constraints would have opened the outline, so it has none")
        for less in (("tangent",), ("tangent", "equal", "concentric"), None) if self.r.get("strict") else ():
            if draw.off[2] < 1e-5:                  # the solver moved something: try with fewer constraints
                break
            sk.deleteMe()
            sk = begin()
            draw = Drawing(sk, lambda q: pt(self.lift(pl, q)), dict(plan, dims=plan["dims"] if less else [], constraints=[
                c for c in plan["constraints"] if less and c["t"] not in less]), pl)
            draw.skipped.append("drawn with fewer constraints to keep its outline exactly in place")
            clock["redrawn"] = clock.get("redrawn", 0) + 1
        self.log += ["%s: %s" % (f["name"], m) for m in draw.skipped]
        if not f.get("light") and not sk.isFullyConstrained:
            self.free.append(sk.name)
        self.off[f["name"]] = [round(x, 8) for x in draw.off] + [bool(host)]
        Show.now.look(0 if f.get("light") else None)
        return sk, draw

    @timed
    def profile(self, sk):
        ps = [sk.profiles.item(i) for i in range(sk.profiles.count)]
        if not ps:
            raise Failed("the sketch did not close into a profile")
        # nested loops: the ring with the most boundaries is the solid region
        return max(ps, key=lambda p: (p.profileLoops.count, extent(p)))

    @timed
    def regions(self, sk, f):
        """Everything the outlines of this sketch enclose: one profile, or several that lie apart."""
        main = self.profile(sk)
        if loops_in(f.get("sketch")) < 2 or sk.profiles.count < 2:
            return main
        ps = [sk.profiles.item(i) for i in range(sk.profiles.count)]
        outer, inner = [], []
        for p in ps:
            ls = [(l.isOuter, frozenset(c.sketchEntity.entityToken for c in l.profileCurves)) for l in p.profileLoops]
            outer.append(next((k for o, k in ls if o), None))
            inner.append({k for o, k in ls if not o})
        # what lies in no other one is solid, what fills the hole of a solid one is not, and so on
        solid, todo = {}, set(range(len(ps)))
        for i in list(todo):
            if not any(outer[i] in inner[j] for j in range(len(ps)) if j != i):
                solid[i] = True
                todo.discard(i)
        while todo:
            step = [(i, not solid[j]) for i in todo for j in solid if outer[i] in inner[j]]
            if not step:
                break
            for i, v in step:
                solid[i] = v
                todo.discard(i)
        areas = [extent(p) for p in ps]
        got = [p for i, p in enumerate(ps) if solid.get(i) and areas[i] > 1e-5]        # no crumbs where curves cross by a hair
        if self.r.get("trace"):
            self.log.append("%s: areas %s, taken %s, cm2; outlines inside: %s" % (f["name"], [round(q, 4) for q in areas], [i for i in range(len(ps)) if solid.get(i)], [len(k) for k in inner]))
        return got[0] if len(got) == 1 else coll(got) if got else main

    def op(self, f):
        o = af.FeatureOperations
        if self.who == "apart":
            return o.NewBodyFeatureOperation
        return dict(new=o.NewBodyFeatureOperation, join=o.JoinFeatureOperation, cut=o.CutFeatureOperation)[f["op"]]

    @timed
    def finish(self, f, feat, strict=False):
        breathe()
        if feat is None:
            raise Failed("Fusion returned no feature")
        if feat.healthState == af.FeatureHealthStates.ErrorFeatureHealthState:
            m = feat.errorOrWarningMessage
            feat.deleteMe()
            raise Failed(m or "the feature failed to compute")
        if strict and feat.healthState == af.FeatureHealthStates.WarningFeatureHealthState:
            m = feat.errorOrWarningMessage          # e.g. "some edges could not be filleted"
            feat.deleteMe()
            raise Failed(m or "only partly computed")
        if feat.healthState == af.FeatureHealthStates.WarningFeatureHealthState:
            m = " ".join((feat.errorOrWarningMessage or "it does not say why").split())
            if "no target body" in m.lower():       # only a warning to Fusion, but the step does nothing
                feat.deleteMe()
                raise NoTarget(m[:160])
            self.log.append("%s: Fusion warns: %s" % (f["name"], m[:160]))
        feat.name = f["name"]
        if self.who == "apart" and f.get("op") in ("join", "cut"):
            feat = self.combine(f, feat)
        self.made[f["id"]] = feat
        self.order.append((f["id"], f["type"]))
        if f["type"] in ("mirror", "pattern_rect", "pattern_circ"):
            mine = self.parts(f)                    # copies that touch nothing yet are bodies of their own
            for b in feat.bodies:
                if not any(b == q for q in mine):
                    mine.append(b)
            self.unite(f)
        elif f.get("op") in ("new", "join"):
            mine = self.parts(f)
            for b in feat.bodies:
                if not any(b == q for q in mine):
                    mine.append(b)
            if f["op"] == "new":
                mine[0].name = "Body%d" % (f["body"] + 1)
        elif f.get("op") == "cut":
            self.offcuts(f, feat)
        return feat

    def combine(self, f, feat):
        """The step was made as a body of its own, because Fusion did not find the body it is meant for: put the two together."""
        cf, o = self.root.features.combineFeatures, af.FeatureOperations
        tools, mine = [b for b in feat.bodies], self.parts(f)
        if not tools or not mine:
            raise Failed("nothing to combine")
        for i, b in enumerate(mine if f["op"] == "cut" else mine[:1]):
            inp = cf.createInput(b, coll(tools))
            inp.operation = o.CutFeatureOperation if f["op"] == "cut" else o.JoinFeatureOperation
            inp.isKeepToolBodies = f["op"] == "cut" and i < len(mine) - 1
            done = cf.add(inp)
            if done.healthState != af.FeatureHealthStates.HealthyFeatureHealthState:
                raise Failed(done.errorOrWarningMessage or "could not be combined")
            done.name = f["name"] + " combined"
        self.log.append("%s: made as a body of its own, then combined" % f["name"])
        return done

    def offcuts(self, f, feat):
        """A cut may split a body. All pieces stay in play, but crumbs left at its edge go."""
        mine = self.parts(f)
        for b in feat.bodies:
            if b.isValid and not any(b == q for q in mine):
                mine.append(b)
        if len(mine) < 2:
            return
        size = [volume(b) for b in mine]
        for b, v in list(zip(mine, size)):
            if v < 2e-3 * max(size):
                try:
                    self.root.features.removeFeatures.add(b).name = f["name"] + " offcut"
                    mine.remove(b)
                except RuntimeError as e:
                    self.log.append("%s: a crumb of %.3g mm3 stays (%s)" % (f["name"], v * 1000, str(e).split("\n")[0][:60]))

    def unite(self, f):
        """A copy only merges with the body it came from. Join whatever else it touches."""
        mine = [b for b in self.parts(f) if b.isValid]
        if len(mine) < 2:
            return
        cf = self.root.features.combineFeatures
        big = max(mine, key=volume)
        try:
            inp = cf.createInput(big, coll([b for b in mine if b != big]))
            inp.operation = af.FeatureOperations.JoinFeatureOperation
            n = self.root.bRepBodies.count
            feat = cf.add(inp)
            if self.root.bRepBodies.count >= n:         # nothing touches: Fusion says yes all the same, a step for nothing
                feat.deleteMe()
                return
            feat.name = f["name"] + " joined"
        except RuntimeError as e:
            self.log.append("%s: %d bodies stay separate for now (%s)" % (f["name"], len(mine), str(e).split("\n")[0][:60]))

    def limit(self, inp, f):
        if f["op"] == "new" or self.who == "apart" or not self.parts(f):
            return
        inp.participantBodies = self.parts(f)

    def param(self, f, p, suffix):
        """Readable names for the numbers people will want to change."""
        try:
            p.name = re.sub(r"\W+", "_", f["name"] + "_" + suffix).strip("_")
        except RuntimeError:
            pass

    # ---------------------------------------------------------- features
    def extrude(self, f):
        if f["name"].split(" (")[0] == "Slit" and self.r.get("slits", 0) > 8:
            # dozens of cuts a hair wide: nobody dimensions those, or looks for something to lay their planes on
            f = dict(f, light=True, sketch=dict(f["sketch"], constraints=[], dims=[]), plane=dict(f["plane"], light=f["id"]))
        sk, _ = self.sketch(f)
        ex = self.root.features.extrudeFeatures
        inp = ex.createInput(self.regions(sk, f), self.op(f))
        x, y = sk.xDirection, sk.yDirection
        z = x.crossProduct(y)
        up = dot([z.x, z.y, z.z], f["plane"]["n"]) * f["dir"] > 0
        E = af.ExtentDirections
        side = E.PositiveExtentDirection if up else E.NegativeExtentDirection
        dist = af.DistanceExtentDefinition.create(real(f["distance"]))
        if "until" in f:                            # up to a sloping face
            to = self.plane(f["until"], f["name"] + " end")
            inp.setOneSideExtent(af.ToEntityExtentDefinition.create(to, False), side)
        elif f.get("taper"):                        # recipe: positive narrows; Fusion: negative narrows
            inp.setOneSideExtent(dist, side, deg(-f["taper"]))
        else:
            inp.setOneSideExtent(dist, side)
        self.limit(inp, f)
        e = ex.add(inp)
        self.finish(f, e)
        # A separate tool is consumed by Combine. Its extrusion owns the distance.
        d = af.DistanceExtentDefinition.cast(e.extentOne)
        if d:
            self.param(f, d.distance, "depth" if f["op"] == "cut" else "height")

    def rails(self, f, low, high):
        """Straight lines between the corners that belong together: where the outline is smooth, a loft would match its two sketches by
        length, and twist. -> sketch lines, or [] if they cannot be drawn"""
        try:
            pairs = []
            for x, y in zip(low.curves, high.curves):
                if x and y and hasattr(x, "startSketchPoint") and hasattr(y, "startSketchPoint") and not x.isConstruction:
                    # the ends of a curve may be stored the other way round: the pair that lies closer together belongs together
                    p, q = x.startSketchPoint.worldGeometry, x.endSketchPoint.worldGeometry
                    u, v = y.startSketchPoint.worldGeometry, y.endSketchPoint.worldGeometry
                    pairs += [(p, u), (q, v)] if p.distanceTo(u) + q.distanceTo(v) <= p.distanceTo(v) + q.distanceTo(u) else [(p, v), (q, u)]
            some = []
            for p, u in pairs:
                if not any(p.distanceTo(s) < 1e-4 for s, _ in some):
                    some.append((p, u))
            if len(some) < 3:
                return []
            sk = self.root.sketches.add(self.root.xYConstructionPlane)
            sk.name, sk.isVisible = f["name"] + " rails", False
            line = sk.sketchCurves.sketchLines.addByTwoPoints
            return [line(sk.modelToSketchSpace(p), sk.modelToSketchSpace(u)) for p, u in some]
        except (RuntimeError, AttributeError) as e:
            self.log.append("%s: made without rails (%s)" % (f["name"], str(e).split("\n")[0][:80]))
            return []

    def loft(self, f):
        if len(f.get("mids", [])) > 1:              # nobody dimensions a dozen sections, and solving them takes most of the time
            plain = lambda p: dict(p, constraints=[], dims=[])
            f = dict(f, light=True, sketch=plain(f["sketch"]), sketch2=plain(f["sketch2"]), mids=[dict(q, sketch=plain(q["sketch"])) for q in f["mids"]])
            self.log.append("%s: its %d sections are drawn to size, but not dimensioned" % (f["name"], 2 + len(f["mids"])))
        a, drawn = self.sketch(f)
        b, above = self.sketch(f, "sketch2", "plane2")
        rails = self.rails(f, drawn, above) if f.get("rails") and not f.get("mids") else []
        ps = [self.profile(a)]
        for i, q in enumerate(f.get("mids", [])):
            w, _ = self.sketch(dict(f, name="%s section %d" % (f["name"], i + 2), sketch2=q["sketch"], plane2=q["plane"]), "sketch2", "plane2")
            ps.append(self.profile(w))
        ps.append(self.profile(b))
        if rails:
            inp = self.root.features.loftFeatures.createInput(self.op(f))
            before = self.d.timeline.count
            try:
                for p in ps:
                    inp.loftSections.add(p)
                for q in rails:
                    inp.centerLineOrRails.addRail(q)
                self.limit(inp, f)
                return self.finish(f, self.root.features.loftFeatures.add(inp))
            except RuntimeError as e:
                for t in range(self.d.timeline.count - 1, before - 1, -1):
                    self.d.timeline.item(t).entity.deleteMe()
                self.log.append("%s: Fusion does not take its rails (%s)" % (f["name"], str(e).split("\n")[0][:110]))
        n, ways = len(ps), []
        # with a few left out, or piece by piece through all of them; only then as a mere sketch of itself
        for few in (list(range(n)), sorted({0, *range(0, n, 2), n - 1}) if n > 6 else "pieces", "pieces", sorted({0, n // 2, n - 1}), [0, n - 1]):
            if few not in ways and (few != "pieces" or n > 2):
                ways.append(few)
        for k, few in enumerate(ways):              # Fusion refuses some: with fewer sections it may do, and lie a little off
            if few == "pieces":
                try:
                    return self.stretch_by_stretch(f, ps)
                except (RuntimeError, Failed):
                    continue
            lf = self.root.features.loftFeatures
            inp = lf.createInput(self.op(f))
            for i in few:
                inp.loftSections.add(ps[i])
            self.limit(inp, f)
            before = self.d.timeline.count
            try:
                made = lf.add(inp)
                break
            except RuntimeError:
                for t in range(self.d.timeline.count - 1, before - 1, -1):
                    self.d.timeline.item(t).entity.deleteMe()
                if k == len(ways) - 1:
                    raise
        if k:
            self.log.append("%s: Fusion made it only with %d of its %d sections" % (f["name"], len(few), n))
        self.finish(f, made)

    def stretch_by_stretch(self, f, ps):
        """Build a failed smooth loft as adjacent, connected lofts."""
        lf = self.root.features.loftFeatures

        saved_made = dict(self.made)
        saved_order = list(self.order)
        saved_bodies = {
            k: list(v) for k, v in self.bodies.items()
        }

        first = None

        try:
            for i, (a, b) in enumerate(zip(ps, ps[1:]), 1):
                op = (
                    f["op"]
                    if i == 1 or f["op"] == "cut"
                    else "join"
                )

                current = dict(f, op=op)

                inp = lf.createInput(self.op(current))
                inp.loftSections.add(a)
                inp.loftSections.add(b)
                self.limit(inp, current)

                made = lf.add(inp)

                if made is None:
                    raise Failed("Fusion returned no loft stretch")

                if made.healthState == (
                    af.FeatureHealthStates.ErrorFeatureHealthState
                ):
                    raise Failed(
                        made.errorOrWarningMessage or
                        "a loft stretch failed to compute"
                    )

                if i == 1:
                    first = made
                    self.finish(f, made)
                else:
                    made.name = "%s stretch %d" % (f["name"], i)

                    if op == "cut":
                        self.offcuts(current, made)
                    else:
                        mine = self.parts(current)
                        for body in made.bodies:
                            if not any(body == q for q in mine):
                                mine.append(body)

            self.log.append(
                "%s: lofted from section to section, as Fusion "
                "would not lead it through all of them" % f["name"]
            )

            return first

        except BaseException:
            self.made = saved_made
            self.order = saved_order
            self.bodies = saved_bodies
            raise

    def revolve(self, f):
        sk, draw = self.sketch(f)
        a, b = f["axis2d"]
        axis = None
        for l in draw.curves:
            if l and l.objectType == af.SketchLine.classType():
                s, e = l.startSketchPoint.geometry, l.endSketchPoint.geometry
                w = [sk.modelToSketchSpace(pt(self.lift(f["plane"], q))) for q in (a, b)]
                t = w[0].vectorTo(w[1])
                if t.length and all(w[0].vectorTo(q).crossProduct(t).length / t.length < 1e-4 for q in (s, e)):
                    axis = l
        if axis is None:
            w = [sk.modelToSketchSpace(pt(self.lift(f["plane"], q))) for q in (a, b)]
            axis = sk.sketchCurves.sketchLines.addByTwoPoints(*w)
            axis.isConstruction = axis.isFixed = True
        rv = self.root.features.revolveFeatures
        inp = rv.createInput(self.regions(sk, f), axis, self.op(f))
        inp.setAngleExtent(False, deg(360))
        self.limit(inp, f)
        self.finish(f, rv.add(inp))

    def line3d(self, name, a, b):
        sk = self.root.sketches.add(self.root.xYConstructionPlane)
        sk.name, sk.isVisible = name, False
        return sk.sketchCurves.sketchLines.addByTwoPoints(*[sk.modelToSketchSpace(pt(p)) for p in (a, b)])

    def pipe(self, f, path, diameter):
        """Fusion's own Pipe: a path and a diameter, nothing else to draw. -> whether it worked"""
        before = self.d.timeline.count
        try:
            pf = self.root.features.pipeFeatures
            inp = pf.createInput(path, self.op(f))
            inp.sectionType = af.PipeSectionTypes.CircularPipeSectionType
            inp.sectionSize, inp.isHollow = real(diameter), False
            if f["op"] != "new":
                inp.participantBodies = self.parts(f)
            self.finish(f, pf.add(inp), True)
            self.tally("pipe")
            return True
        except (RuntimeError, AttributeError, Failed):
            for k in range(self.d.timeline.count - 1, before - 1, -1):
                self.d.timeline.item(k).entity.deleteMe()
            return False

    def swept(self, f, first, path, start, tangent, diameter):
        if self.pipe(f, path, diameter):
            return
        i = self.root.constructionPlanes.createInput()
        i.setByPath(path, af.PathDistanceTypes.ProportionalPathDistanceType, VI.createByReal(0))
        pl = self.root.constructionPlanes.add(i)
        pl.isLightBulbOn, pl.name = False, f["name"] + " plane"
        sk = self.root.sketches.addWithoutEdges(pl)
        sk.name = f["name"] + " section"
        c = sk.sketchCurves.sketchCircles.addByCenterRadius(sk.modelToSketchSpace(pt(start)), diameter / 2 * K)
        q = c.centerSketchPoint.geometry
        sk.sketchDimensions.addDiameterDimension(c, P3(q.x + diameter * K, q.y, 0))
        sw = self.root.features.sweepFeatures
        inp = sw.createInput(self.profile(sk), path, self.op(f))
        self.limit(inp, f)
        self.finish(f, sw.add(inp))

    def led(self, f, path, twist=None, rail=None):
        """Sweep the feature's own sketch along a path."""
        sk, _ = self.sketch(f)
        sw = self.root.features.sweepFeatures
        inp = sw.createInput(self.profile(sk), path, self.op(f))
        inp.orientation = af.SweepOrientationTypes.PerpendicularOrientationType
        if twist:
            inp.twistAngle = deg(twist)
        if rail:
            inp.guideRail = rail
            inp.profileScaling = af.SweepProfileScalingOptions.SweepProfileNoScalingOption
        self.limit(inp, f)
        self.finish(f, sw.add(inp))
        return inp

    def twist(self, f):
        """A straight extrusion that turns on the way: a sweep along its axis with a twist."""
        c, n = f["center"], f["plane"]["n"]
        ax = self.line3d(f["name"] + " axis", c, add(c, n, f["dir"] * f["distance"]))
        self.led(f, self.root.features.createPath(ax, False), f["angle"])

    def sweep(self, f):
        if "path_sketch" in f:                      # an edge profile led round an outline
            a, draw = self.sketch(dict(f, name=f["name"] + " path", on_face=False), "path_sketch", "path_plane")
            return self.led(dict(f, on_face=False), self.root.features.createPath(next(c for c in draw.curves if c), True))
        sk = self.root.sketches.add(self.root.xYConstructionPlane)
        sk.name = f["name"] + " path"
        at = lambda p: sk.modelToSketchSpace(pt(p))
        first, last = None, None
        for e in f["path"]:
            if e["t"] == "spline":
                c = sk.sketchCurves.sketchFittedSplines.add(coll([last or at(e["pts"][0])] + [at(q) for q in e["pts"][1:]]))
                first, last = first or c, c.endSketchPoint
                continue
            a = last or sk.sketchPoints.add(at(e["a"]))
            b = sk.sketchPoints.add(at(e["b"]))
            if e["t"] == "line":
                c = sk.sketchCurves.sketchLines.addByTwoPoints(a, b)
            else:
                c = sk.sketchCurves.sketchArcs.addByThreePoints(a, at(e["mid"]), b)
            first, last = first or c, b
        e = f["path"][0]
        if "sketch" in f:
            return self.led(dict(f, on_face=False), self.root.features.createPath(first, True))
        self.swept(f, first, self.root.features.createPath(first, True), e["a"] if "a" in e else e["pts"][0], None, f["diameter"])

    def coil(self, f):
        """The API cannot create coils, so sweep the wire along a helical spline."""
        sec = f["section"]
        a, c, R = f["axis"], f["point"], f["diameter"] / 2
        ref = [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0]
        u = add(ref, a, -dot(ref, a))
        L = math.sqrt(dot(u, u))
        u = [x / L for x in u]
        v = [a[1] * u[2] - a[2] * u[1], a[2] * u[0] - a[0] * u[2], a[0] * u[1] - a[1] * u[0]]
        base = add(c, a, -dot(c, a))
        n = max(8, int(round(16 * f["turns"])))
        sk = self.root.sketches.add(self.root.xYConstructionPlane)
        sk.name = f["name"] + " path"
        def helix(R):
            P = []
            for i in range(n + 1):
                t = 2 * math.pi * f["turns"] * i / n
                w = math.radians(f["start_angle"]) + (-t if f["left_hand"] else t)
                p = add(add(base, u, R * math.cos(w)), v, R * math.sin(w))
                P.append(add(p, a, f["start_height"] + f["pitch"] * t / (2 * math.pi)))
            return P, sk.sketchCurves.sketchFittedSplines.add(coll([sk.modelToSketchSpace(pt(p)) for p in P]))
        P, s = helix(R)
        if sec["shape"] == "rect":                  # a second helix keeps the section facing the axis
            out, rail = helix(R + sec["width"])
            d = math.sqrt(sum((x - y) ** 2 for x, y in zip(out[0], P[0])))
            e = [(x - y) / d for x, y in zip(out[0], P[0])]
            w = math.radians(f["start_angle"])
            sg = -1 if f["left_hand"] else 1
            t = add(add([0, 0, 0], u, -sg * R * math.sin(w)), v, sg * R * math.cos(w))
            t = add(t, a, f["pitch"] / (2 * math.pi))
            L = math.sqrt(dot(t, t))
            t = [x / L for x in t]
            h = [t[1] * e[2] - t[2] * e[1], t[2] * e[0] - t[0] * e[2], t[0] * e[1] - t[1] * e[0]]
            x, y = sec["width"] / 2, sec["height"] / 2
            pl = dict(n=[e[1] * h[2] - e[2] * h[1], e[2] * h[0] - e[0] * h[2], e[0] * h[1] - e[1] * h[0]], u=e, v=h, o=P[0])
            pl["offset"] = dot(pl["o"], pl["n"])
            plan = dict(points=[[-x, -y], [x, -y], [x, y], [-x, y]], hole_points=[], constraints=[], dims=[],
                        curves=[dict(t="line", a=i, b=(i + 1) % 4) for i in range(4)])
            return self.led(dict(f, plane=pl, sketch=plan, on_face=False), self.root.features.createPath(s, False), None,
                            self.root.features.createPath(rail, False))
        self.swept(f, s, self.root.features.createPath(s, False), P[0], None, sec["diameter"])

    def hole_probe(self, f):
        """Points that must lie on the finished hole: its wall, and its counterbore or countersink."""
        d = f["dir"]
        ref = [1, 0, 0] if abs(d[0]) < 0.9 else [0, 1, 0]
        u = add(ref, d, -dot(ref, d))
        L = math.sqrt(dot(u, u))
        u = [x / L for x in u]
        v = [d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]]
        r, top = f["diameter"] / 2, 0.0
        rings = []
        if f["kind"] == "counterbore":
            top = f["cb_depth"]
            rings.append((f["cb_diameter"] / 2, top / 2))
        elif f["kind"] == "countersink":
            R = f["cs_diameter"] / 2
            top = (R - r) / math.tan(math.radians(f["cs_angle"] / 2))
            rings.append(((R + r) / 2, top / 2))
        rings.append((r, (top + f["depth"]) / 2))
        if not f.get("through") and 0 < f.get("tip_angle", 180) < 179.9:
            tip = r / math.tan(math.radians(f["tip_angle"] / 2))
            rings.append((r / 2, f["depth"] + tip / 2))
        out = []
        for p in f["points"]:
            for rad, h in rings:
                c = add(p, d, h)
                out.append([pt(add(add(c, u, rad * math.cos(t)), v, rad * math.sin(t))) for t in
                            [math.pi / 4 * i for i in range(8)]])
        return out

    @timed
    def hole_ok(self, probes):
        faces = [q for b in self.parts(self.now) for q in b.faces
                 if q.geometry.surfaceType in (ac.SurfaceTypes.CylinderSurfaceType, ac.SurfaceTypes.ConeSurfaceType)]
        # any point of each ring may be missing where the hole breaks out, but not all of them
        return all(any(self.gap(q, p) < 0.002 for p in ring for q in faces) for ring in probes)

    def hole(self, f):
        sk, draw = self.sketch(f)
        self.now = f
        pts = coll([draw.points[i] for i in f["sketch"]["hole_points"]])
        hf = self.root.features.holeFeatures
        x, y = sk.xDirection, sk.yDirection
        z = x.crossProduct(y)
        along = dot([z.x, z.y, z.z], f["dir"]) > 0
        probes, why = self.hole_probe(f), ""
        E = af.ExtentDirections
        for default in (True, False):
            for flip in ((False, True) if f["through_all"] else (False,)):
                if f["kind"] == "counterbore":
                    inp = hf.createCounterboreInput(real(f["diameter"]), real(f["cb_diameter"]), real(f["cb_depth"]))
                elif f["kind"] == "countersink":
                    inp = hf.createCountersinkInput(real(f["diameter"]), real(f["cs_diameter"]), deg(f["cs_angle"]))
                else:
                    inp = hf.createSimpleInput(real(f["diameter"]))
                feat = None
                try:
                    inp.setPositionBySketchPoints(pts)
                    inp.tipAngle = deg(f["tip_angle"])
                    if f["through_all"]:
                        inp.setAllExtent(E.PositiveExtentDirection if along != flip else E.NegativeExtentDirection)
                    else:
                        inp.setDistanceExtent(real(f["depth"]))
                    inp.isDefaultDirection = default
                    inp.participantBodies = self.parts(f)
                    feat = hf.add(inp)
                except RuntimeError as e:
                    why = str(e).split("\n")[0][:120]
                if feat and feat.healthState != af.FeatureHealthStates.ErrorFeatureHealthState and self.hole_ok(probes):
                    return self.finish(f, feat)
                if feat:
                    feat.deleteMe()
        if f["kind"] == "countersink" or (not f.get("through") and f.get("tip_angle", 180) < 179.9):
            self.hole_as_revolves(f)
            self.log.append("%s: made with revolved cuts (%s)" % (f["name"], why or "wrong side"))
            return
        self.log.append("%s: made with circular cuts instead of a Hole feature (%s)" % (f["name"], why or "wrong side"))
        self.hole_as_cuts(f)

    def dimension_drill(self, sk, vertices, profile, name):
        """One dimension per distinct radius or depth, aligned points for shared levels."""
        g, dims = sk.geometricConstraints, sk.sketchDimensions
        o = af.DimensionOrientations
        anchor = vertices[0]
        a, b = anchor.geometry, vertices[1].geometry
        if min(abs(b.x-a.x), abs(b.y-a.y)) > 1e-7:
            self.free.append(name)
            return
        radial_x = abs(b.x-a.x) > abs(b.y-a.y)
        anchor.isFixed = True
        for column in (0, 1):
            horizontal = radial_x == (column == 0)
            orientation = o.HorizontalDimensionOrientation if horizontal else o.VerticalDimensionOrientation
            align = g.addVerticalPoints if horizontal else g.addHorizontalPoints
            levels = {profile[0][column]: anchor}
            for vertex, coordinates in zip(vertices[1:], profile[1:]):
                value = coordinates[column]
                try:
                    if value in levels:
                        align(levels[value], vertex)
                    else:
                        q = vertex.geometry
                        offset = .15 * (1 + len(levels))
                        at = P3((a.x+q.x)/2, a.y-offset, 0) if horizontal else P3(a.x-offset, (a.y+q.y)/2, 0)
                        dims.addDistanceDimension(anchor, vertex, orientation, at)
                        levels[value] = vertex
                except RuntimeError:
                    # Fusion may have inferred the same alignment while joining the lines.
                    pass
        if not sk.isFullyConstrained:
            self.free.append(name)

    def hole_as_revolves(self, f):
        """Cut the exact half-section around each bore axis, retaining pattern sources."""
        from .drill import section
        try:
            profile = section(f)
        except ValueError as exc:
            raise Failed(str(exc)) from exc
        d = f["dir"]
        ref = [1, 0, 0] if abs(d[0]) < .9 else [0, 1, 0]
        u = add(ref, d, -dot(ref, d))
        length = math.sqrt(dot(u, u))
        u = [x / length for x in u]
        n = [u[1]*d[2]-u[2]*d[1], u[2]*d[0]-u[0]*d[2], u[0]*d[1]-u[1]*d[0]]
        rv = self.root.features.revolveFeatures
        group = []
        for p in f["points"]:
            pl = dict(o=p, u=u, v=d, n=n, offset=dot(n, p))
            sk = self.root.sketches.addWithoutEdges(self.plane(pl, f["name"]))
            sk.name = f["name"] + " section"
            sk.isVisible = False
            lines = sk.sketchCurves.sketchLines
            pts = [sk.modelToSketchSpace(pt(add(add(p, u, r), d, z))) for r, z in profile]
            first = edge = lines.addByTwoPoints(pts[0], pts[1])
            vertices = [first.startSketchPoint, first.endSketchPoint]
            for q in pts[2:]:
                edge = lines.addByTwoPoints(edge.endSketchPoint, q)
                vertices.append(edge.endSketchPoint)
            axis = lines.addByTwoPoints(edge.endSketchPoint, first.startSketchPoint)
            self.dimension_drill(sk, vertices, profile, sk.name)
            if sk.profiles.count != 1:
                raise Failed("Drill section did not close")
            inp = rv.createInput(sk.profiles.item(0), axis, af.FeatureOperations.CutFeatureOperation)
            inp.setAngleExtent(False, deg(360))
            inp.participantBodies = self.parts(f)
            feat = rv.add(inp)
            if feat and not self.hole_ok(self.hole_probe(dict(f, points=[p]))):
                feat.deleteMe()
                raise Failed("Revolved cut missed the drill section")
            group.append(self.finish(f, feat))
        self.groups[f["id"]] = group

    def hole_as_cuts(self, f):
        """Last resort: concentric circles cut to their depths."""
        steps = [(f["diameter"], f["depth"])]
        if f["kind"] == "counterbore":
            steps.append((f["cb_diameter"], f["cb_depth"]))
        pl, group = f["plane"], []
        ex = self.root.features.extrudeFeatures
        for dia, depth in steps:
            sk = self.root.sketches.addWithoutEdges(self.plane(pl, f["name"]))
            sk.name = f["name"] + " circles"
            for p in f["points"]:
                c = sk.sketchCurves.sketchCircles.addByCenterRadius(sk.modelToSketchSpace(pt(p)), dia / 2 * K)
                q = c.centerSketchPoint.geometry
                sk.sketchDimensions.addDiameterDimension(c, P3(q.x + dia * K, q.y, 0))
            x, y = sk.xDirection, sk.yDirection
            z = x.crossProduct(y)
            up = dot([z.x, z.y, z.z], f["dir"]) > 0
            inp = ex.createInput(coll([sk.profiles.item(i) for i in range(sk.profiles.count)]),
                                 af.FeatureOperations.CutFeatureOperation)
            E = af.ExtentDirections
            deep, lip = (af.DistanceExtentDefinition.create(real(v)) for v in (depth, 0.1))   # start just outside
            inp.setTwoSidesExtent(*((deep, lip) if up else (lip, deep)))
            inp.participantBodies = self.parts(f)
            group.append(self.finish(f, ex.add(inp)))
        self.groups[f["id"]] = group

    def sources(self, f):
        """What a pattern or a mirror repeats"""
        return coll([q for i in f["of"] for q in self.groups.get(i) or [self.made[i]]])

    def rounded(self, p, size=None):
        """No sharp edge here because an earlier fillet's tangent chain already took it."""
        if size:                                    # really a rounding of this size, right here
            for q in (q for b in self.parts(self.now) for q in b.faces):
                g = q.geometry
                t = g.surfaceType
                r = g.radius if t in (ac.SurfaceTypes.CylinderSurfaceType, ac.SurfaceTypes.SphereSurfaceType) else \
                    g.minorRadius if t == ac.SurfaceTypes.TorusSurfaceType else None
                if (r is None and t == ac.SurfaceTypes.NurbsSurfaceType or r and abs(r - size * K) < 0.03 * size * K + 1e-3) and \
                        self.gap(q, p) < 1.7 * size * K:
                    return True
            return False
        # only what a fillet or a chamfer has really made: near a round bar there is always some curved face
        for i, t in self.order:
            if t in ("fillet", "chamfer") and i != self.now["id"]:
                try:
                    if any(self.gap(q, p) < 0.5 for q in self.made[i].faces):
                        return True
                except RuntimeError:              # nothing of it is left
                    pass
        return False

    @timed
    def edges(self, f):
        self.now = f
        out = []
        for q in f["edges"]:
            p = pt(q["p"])
            far = self.slack(f)
            es = self.edges_at(p, f, far + 0.001)
            best = min(((self.gap(e, p), i) for i, e in enumerate(es)), default=None)
            more = [e for x in q.get("along", []) for e in self.sharp_at(pt(x))]
            for e in more:                          # another feature may have cut the edge into pieces
                if not any(o == e for o in out) and any(e.body == b for b in self.parts(f)):
                    out.append(e)
            if best is None or best[0] > far:
                if not more and not self.rounded(p):
                    self.log.append("%s: no edge at (%s)" % (f["name"], ", ".join("%.2f" % v for v in q["p"])))
                continue
            if not any(o == es[best[1]] for o in out):
                out.append(es[best[1]])
        if not out:
            raise Failed("its edges were not found on the rebuilt body")
        return out

    def fillet(self, f):
        ff = self.root.features.filletFeatures

        def attempt(g, strict=True):
            inp = ff.createInput()
            if "variable" in f:                     # the radius changes evenly from one end to the other
                p, a, q, b = f["variable"]
                es = self.edges(g)
                s = es[0].startVertex.geometry
                a, b = (a, b) if s.distanceTo(pt(p)) < s.distanceTo(pt(q)) else (b, a)
                inp.edgeSetInputs.addVariableRadiusEdgeSet(coll(es), real(a), real(b), False)
            else:
                inp.edgeSetInputs.addConstantRadiusEdgeSet(coll(self.edges(g)), real(g["size"]), not g.get("solo"))
            was = self.bulk(f)
            self.sane(f, ff.add(inp), was, strict)
        self.blend(f, attempt)

    def bulk(self, f):
        return sum(volume(b) for b in self.parts(f))

    def sane(self, f, feat, was, strict=False):
        """Keeps a new fillet or chamfer, or takes it back if it eats the body: Fusion can do that without a word."""
        self.finish(f, feat, strict)
        change, skin = abs(self.bulk(f) - was), sum(q.area for q in feat.faces)
        if change > 0.02 * was and change > 2 * skin * max(f["size"], f.get("size2", 0)) * K:
            feat.deleteMe()
            self.order.pop()
            raise Failed("it would have changed the body by %.0f mm3, far more than such an edge can" % (change * 1000))

    def spent(self):
        """Share of the time for this build that is gone. Fillets that Fusion does not like can take minutes."""
        return (time.time() - self.begun - Show.now.spent) / float(self.r.get("limit") or 300)

    def blend(self, f, attempt):
        """All edges in one feature; if Fusion refuses, retry edge by edge and keep what works."""
        good, first = 0, None
        open_ = [e for e in f["edges"] if not self.already(dict(f, edges=[e]))]
        self.now = f
        if not open_ and all(self.rounded(pt(e["p"]), f["size"] if f["type"] == "fillet" else None) for e in f["edges"]):
            self.log.append("%s: not needed, an earlier rounding runs on over its edges" % f["name"])
            return
        if open_ and len(open_) < len(f["edges"]):
            f = dict(f, edges=open_)
        try:
            attempt(f)
            good = 1
            left = [e for e in f["edges"] if not self.already(dict(f, edges=[e]))]
            if not left:
                return
            first = Failed("Fusion left these edges sharp")     # it can skip edges without saying so
        except (RuntimeError, Failed) as e:
            first, left = e, f["edges"]
        if len(f["edges"]) < 2:
            if self.hair_smaller(f, attempt):
                return
            raise first
        if self.spent() > 0.5:
            if not good:
                raise first
            self.log.append("%s: not all edges done, because the build took too long" % f["name"])
            self.partial.append(f["name"])
            return
        todo = [dict(f, edges=[e]) for e in left]
        if len(todo) > 8:                           # halves first: usually only a few edges are trouble
            for half in (f["edges"][::2], f["edges"][1::2]):
                g = dict(f, edges=[e for e in half if not self.already(dict(f, edges=[e]))])
                try:
                    if g["edges"]:
                        attempt(g)
                        good += 1
                except (RuntimeError, Failed):
                    pass
        for _ in range(2):                          # an edge may only work after its neighbour
            left = []
            for g in todo:
                if self.already(g):
                    continue
                if self.spent() > 0.55:
                    left.append(dict(g, why="no time left"))
                    continue
                try:
                    attempt(g)
                    good += 1
                except (RuntimeError, Failed) as e:
                    left.append(dict(g, why=str(e).split("\n")[0][:110]))
            if len(left) == len(todo):
                break
            todo = left
        todo = [g for g in todo if not self.already(g) and not self.hair_smaller(g, attempt) and not self.earlier(g, attempt)]
        if len(todo) == len(f["edges"]):
            raise first
        if todo:
            self.log.append("%s: %d of %d edges could not be done" % (f["name"], len(todo), len(f["edges"])))
            self.log += ["  (%s): %s" % (", ".join("%.1f" % v for v in g["edges"][0]["p"]), g.get("why", "")) for g in todo[:12]]
            self.partial.append(f["name"])

    def hair_smaller(self, g, attempt):
        """Fusion refuses a blend that uses up a face to the last bit. One a little smaller leaves a hair of the face"""
        if "variable" in g:
            return False
        for k, solo in ((0.995, False), (0.98, False), (0.995, True)):
            if self.spent() > 0.5:
                return False
            try:
                attempt(dict(g, size=g["size"] * k, size2=g["size2"] * k, solo=solo or g.get("solo")))
            except (RuntimeError, Failed):
                continue
            if self.already(g):
                self.log.append("%s: %s to %g mm, as Fusion would not make it any bigger" % (g["name"], "one edge" if len(g["edges"]) < 2 else "some edges", round(g["size"] * k, 3)))
                return True
        return False

    def earlier(self, g, attempt):
        """An edge may run into something that was added later. Roll the timeline back and
        round it before that, as a designer would have."""
        if self.spent() > 0.35:
            return False
        tl = self.d.timeline
        steps, was = [i for i, k in self.order if k in ("extrude", "revolve", "loft", "sweep", "hole")], self.bulk(g)
        for i in steps[:6]:
            made, order, n = dict(self.made), list(self.order), tl.count
            before = {self.token(k) for k in range(tl.count)}
            done = False
            try:
                self.made[i].timelineObject.rollTo(False)
                if not self.already(g):             # else the edge does not exist yet at this point
                    attempt(g)
                    done = True
            except (RuntimeError, Failed):
                pass
            fine = self.to_end()
            if done and fine and self.already(g) and abs(self.bulk(g) - was) < 0.03 * was:      # nothing that came later got lost
                self.log.append("%s: one edge was rounded earlier in the timeline" % g["name"])
                self.overlap(g, i)
                return True
            if tl.count > n:                        # undo whatever this try inserted
                for k in range(tl.count - 1, -1, -1):
                    if self.token(k) not in before:
                        try:
                            tl.item(k).entity.deleteMe()
                        except RuntimeError:
                            pass
                self.to_end()
            self.made, self.order = made, order
        return False

    def token(self, k):
        e = self.d.timeline.item(k).entity
        return getattr(e, "entityToken", None) or k

    def to_end(self):
        """Run the whole timeline again; False if anything in it broke."""
        tl = self.d.timeline
        try:
            tl.moveToEnd()
        except RuntimeError:
            return False
        return tl.markerPosition == tl.count and not any(
            tl.item(k).healthState == af.FeatureHealthStates.ErrorFeatureHealthState for k in range(tl.count))

    def overlap(self, g, before):
        """Something joined onto a face whose rim is now rounded would sit on a groove:
        let it reach into the body by the fillet radius."""
        p, tl = g["edges"][0]["p"], self.d.timeline
        ids = [i for i, _ in self.order]
        for f in self.r["features"]:
            if f["type"] != "extrude" or f["op"] != "join" or f["id"] not in ids or f["id"] in self.deep or f.get("taper") or \
                    ids.index(f["id"]) <= ids.index(before):
                continue
            if abs(dot(p, f["plane"]["n"]) - f["plane"]["offset"]) > 0.01:
                continue
            e, was = self.made[f["id"]], self.bulk(g)
            if not hasattr(e, "extentOne"):  # Combine has no editable extrusion extent.
                continue
            try:
                one = e.extentOne.distance.expression
                e.timelineObject.rollTo(True)
                D = af.DistanceExtentDefinition.create
                fwd, back = D(VI.createByString(one.lstrip("-").strip("( )"))), D(real(g["size"]))
                pr = e.profile
                pr = pr if hasattr(pr, "parentSketch") else pr.item(0)      # several outlines at once
                x, y = pr.parentSketch.xDirection, pr.parentSketch.yDirection
                z = x.crossProduct(y)
                up = dot([z.x, z.y, z.z], f["plane"]["n"]) * f["dir"] > 0
                for side in (up, not up):
                    e.timelineObject.rollTo(True)
                    e.setTwoSidesExtent(*((fwd, back) if side else (back, fwd)), deg(0), deg(0))
                    self.to_end()
                    if self.r.get("trace"):
                        self.log.append("  overlap of %s by %s: %.1f, before %.1f, %d bodies" % (f["name"], one, self.bulk(g) * 1000, was * 1000, self.root.bRepBodies.count))
                    if self.bulk(g) > 0.995 * was:      # it may only have grown; else it went to the wrong side
                        break
                else:
                    e.timelineObject.rollTo(True)
                    e.setOneSideExtent(D(VI.createByString(one)), af.ExtentDirections.PositiveExtentDirection, deg(0))
                    self.to_end()
                    self.log.append("%s: left as it was, it would have been lost" % f["name"])
                    continue
                self.deep.add(f["id"])
                self.log.append("%s: overlaps the body by %g mm to fill the rounded rim" % (f["name"], g["size"]))
            except RuntimeError as x:
                self.log.append("%s: could not overlap the body (%s)" % (f["name"], str(x).split("\n")[0][:90]))
            finally:
                self.to_end()

    def slack(self, f):
        """How far an edge may be from where the original has it (cm). Next to a wide rounding there is no other one it could be"""
        return max(0.005, min(0.03, 0.01 * f.get("size", 0)))

    @timed
    def already(self, g):
        """The sharp edge is gone, so a tangent chain has dealt with it."""
        q = g["edges"][0]
        p, far = pt(q["p"]), self.slack(g)
        return all(self.gap(e, p) > far for e in self.edges_at(p, g, far + 0.001)) and \
            not any(self.sharp_at(pt(x)) for x in q.get("along", []))

    def edges_at(self, p, f, reach=0.006):
        """The edges of this feature's body close to a point, asked from Fusion's own index."""
        mine = self.parts(f)
        try:
            return [e for e in self.root.findBRepUsingPoint(p, af.BRepEntityTypes.BRepEdgeEntityType, reach, False) if any(e.body == b for b in mine)]
        except RuntimeError:
            return [e for b in mine for e in b.edges]

    def sharp_at(self, p):
        """Edges through this point where two faces really meet at an angle."""
        out = []
        try:
            for e in self.root.findBRepUsingPoint(p, af.BRepEntityTypes.BRepEdgeEntityType, 0.004, False):
                N = [q.evaluator.getNormalAtPoint(p) for q in e.faces]
                if len(N) == 2 and all(n[0] for n in N) and abs(N[0][1].dotProduct(N[1][1])) < 0.9995:
                    out.append(e)
        except RuntimeError:
            pass
        return out

    def chamfer(self, f):
        cf = self.root.features.chamferFeatures
        if abs(f["size"] - f["size2"]) < 2e-3:
            def attempt(g):
                inp = cf.createInput2()
                inp.chamferEdgeSets.addEqualDistanceChamferEdgeSet(coll(self.edges(g)), real(g["size"]), not g.get("solo"))
                was = self.bulk(f)
                self.sane(f, cf.add(inp), was)
            return self.blend(f, attempt)

        def uneven(g):
            chk = next((e["check"] for e in g["edges"] if e["check"]), None)
            was, off = self.bulk(f), []
            for flip in (False, True, False):       # which face gets which width: the side that comes closer to the original
                inp = cf.createInput2()
                inp.chamferEdgeSets.addTwoDistancesChamferEdgeSet(coll(self.edges(g)), real(g["size"]), real(g["size2"]), flip, not g.get("solo"))
                feat = cf.add(inp)
                off.append(min([self.gap(q, pt(chk)) for q in feat.faces] or [9]) if chk else 0)
                if off[-1] < 0.003 or len(off) == 3 or len(off) == 2 and off[1] <= off[0]:
                    return self.sane(f, feat, was)
                feat.deleteMe()
        self.blend(f, uneven)

    def shell(self, f):
        body = self.parts(f)
        faces = []
        for k, p in enumerate(f["open_faces"]):
            if "normals" in f:                    # of any shape: the face this point lies on
                near = sorted(((self.gap(w, pt(p)), i, w) for i, w in enumerate(w for b in body for w in b.faces)), key=lambda x: x[:2])
                q = near[0][2] if near and near[0][0] < 0.03 else None
                if q is not None and any(q == w for w in faces):
                    continue
            else:
                pl = dict(n=f["normal"], offset=dot(p, f["normal"]))
                q = self.face_at(pl, [p], body)
            if q is None:
                raise Failed("the open face was not found")
            faces.append(q)
        sf = self.root.features.shellFeatures
        inp = sf.createInput(coll(faces), False)
        inp.insideThickness = real(f["thickness"])
        s = self.finish(f, sf.add(inp))
        self.param(f, s.insideThickness, "thickness")

    def thread(self, f):
        body, want = self.parts(f), (f["minor"] if f["internal"] else f["major"]) / 2 * K
        zm = 0.5 * (f["z0"] + f["z1"])
        c = add(f["point"], f["axis"], zm - dot(f["point"], f["axis"]))
        ref = [1, 0, 0] if abs(f["axis"][0]) < 0.9 else [0, 1, 0]
        out = add(ref, f["axis"], -dot(ref, f["axis"]))
        p = add(c, out, want / K / math.sqrt(dot(out, out)))
        face = None
        for q in [w for b in body for w in b.faces]:
            if q.geometry.surfaceType == ac.SurfaceTypes.CylinderSurfaceType and abs(q.geometry.radius - want) < 0.005:
                if self.gap(q, pt(p)) < 0.005:
                    face = q
        if face is None:
            raise Failed("the threaded cylinder was not found")
        tf = self.root.features.threadFeatures
        dq = af.ThreadDataQuery.create()
        info, best = None, None
        name = f["standard"] or ""
        inch = "UN" in name
        special = next((k for q, k in (("TR", "Trapezoidal"), ("ACME", "ACME"), ("G ", "BSP Pipe")) if name.startswith(q)), None)
        for tt in [t for t in dq.allThreadTypes if special and special in t]:       # lead screws and pipe threads
            for size in dq.allSizes(tt):
                for des in dq.allDesignations(tt, size):
                    same = des.replace(" ", "").upper() == name.replace(" ", "").upper()
                    if special == "ACME" and not same:                             # size and pitch, however it is written
                        x, y = (re.findall(r"\d+(?:\.\d+)?", q) for q in (des, name))
                        same = float(x[0]) == float(y[0]) and (len(x) < 2 or float(x[1]) == float(y[1])) if x else False
                    if same:
                        cls = dq.allClasses(f["internal"], tt, des)
                        if cls and best is None:
                            best = (0, tt, des, cls[0])
        for tt in ([t for t in dq.allThreadTypes if ("Unified" if inch else "ISO Metric prof") in t] or dq.allThreadTypes) if best is None and not special else ():
            for size in dq.allSizes(tt):
                for des in dq.allDesignations(tt, size):
                    m = re.match(r"M([\d.]+)x([\d.]+)$", des)
                    if inch:
                        if des.replace(" ", "") == f["standard"].replace(" ", ""):
                            cls = dq.allClasses(f["internal"], tt, des)
                            if cls:
                                best = (0, tt, des, cls[0])
                        continue
                    if m and abs(float(m[2]) - f["pitch"]) < 0.02 * f["pitch"] + 1e-3:
                        e = abs(float(m[1]) - f["major"])
                        if e < 0.035 * f["major"] + 0.05 and (best is None or e < best[0]):
                            cls = dq.allClasses(f["internal"], tt, des)
                            if cls:
                                best = (e, tt, des, cls[0])
        if best is None:
            raise Failed("D%g x %g is not a standard thread; the plain cylinder was kept%s" % (
                f["major"], f["pitch"], " (%s: Fusion has %s)" % (name, ", ".join(dq.allThreadTypes)) if special else ""))
        info = af.ThreadInfo.create(False, f["internal"], best[1], best[2], best[3], not f["left_hand"])
        inp = tf.createInput(coll([face]), info)
        inp.isFullLength, inp.isModeled = True, True
        self.finish(f, tf.add(inp))

    def pattern_rect(self, f):
        src = self.sources(f)
        D, axes = f["directions"], []
        for i, d in enumerate(D):
            w = [self.root.xConstructionAxis, self.root.yConstructionAxis, self.root.zConstructionAxis]
            k = max(range(3), key=lambda j: abs(d["dir"][j]))
            if abs(d["dir"][k]) > 1 - 1e-7:
                axes.append((w[k], math.copysign(d["spacing"], d["dir"][k])))
            else:
                e, s = self.heading(d["dir"], f["name"] + " direction")
                axes.append((e, s * d["spacing"]))
        pf = self.root.features.rectangularPatternFeatures

        def make():
            inp = pf.createInput(src, axes[0][0], VI.createByReal(D[0]["count"]), real(axes[0][1]),
                                 af.PatternDistanceType.SpacingPatternDistanceType)
            if len(D) > 1:
                inp.setDirectionTwo(axes[1][0], VI.createByReal(D[1]["count"]), real(axes[1][1]))
            return inp
        self.repeat(f, pf, make)

    def mirror(self, f):
        mf = self.root.features.mirrorFeatures
        pl = self.plane(f["plane"], f["name"], True)
        if f.get("whole"):                          # the part was drawn as one half: its body, and the other side joined to it
            why = None
            for joined in (True, False):            # (what is not joined at once is combined in finish)
                try:
                    inp = mf.createInput(coll(self.parts(f)), pl)
                    inp.isCombine = joined
                    return self.finish(f, mf.add(inp))
                except (RuntimeError, Failed) as e:
                    why = e
            raise Failed("the other half could not be mirrored: %s" % str(why).split("\n")[0][:120])
        try:
            return self.repeat(f, mf, lambda: mf.createInput(self.sources(f), pl))
        except (RuntimeError, Failed) as e:
            why = str(e).split("\n")[0]
        n, off = f["plane"]["n"], f["plane"]["offset"]
        turn = lambda w: add(w, n, -2 * dot(w, n))
        at = lambda w: add(w, n, 2 * (off - dot(w, n)))
        for i in f["of"]:                           # Fusion refused: draw the other side as well
            g = next(q for q in self.r["features"] if q["id"] == i)
            q = g["plane"]
            q = dict(n=turn(q["n"]), u=turn(q["u"]), v=turn(q["v"]), o=at(q["o"]))
            q["offset"] = dot(q["o"], q["n"])
            self.extrude(dict(g, plane=q, name=g["name"] + " mirrored", id="%s-%s" % (f["id"], i)))
        self.made[f["id"]] = self.made["%s-%s" % (f["id"], f["of"][-1])]
        self.log.append("%s: drawn as separate features (%s)" % (f["name"], why[:90]))

    def copy(self, f):
        """A whole body again, as a body of its own: mirrored, or copied and moved."""
        src = self.parts(dict(body=f["source"]))
        if not src:
            raise Failed("the body to copy was not built")
        if f.get("mirror"):
            mf = self.root.features.mirrorFeatures
            inp = mf.createInput(coll(src), self.plane(f["mirror"], f["name"]))
            inp.isCombine = False
            feat = mf.add(inp)
            self.tally("mirrored body")
        else:
            feat = None
            new = []
            for b in src:
                feat = self.root.features.copyPasteBodies.add(b)
                new += [q for q in feat.bodies]
            self.tally("copied body")
        if f.get("mirror"):
            new = [b for b in feat.bodies if not any(b == q for q in src)]
        feat.name = f["name"]
        if f.get("move"):
            M = f["move"]
            mv = self.root.features.moveFeatures
            inp = mv.createInput2(coll(new))
            straight = all(abs(M[i][j] - (i == j)) < 1e-12 for i in range(3) for j in range(3))
            if straight:
                inp.defineAsTranslateXYZ(*(real(M[i][3]) for i in range(3)), True)
            else:
                T = ac.Matrix3D.create()
                T.setWithArray([x for i in range(3) for x in (*M[i][:3], M[i][3] * K)] + [0.0, 0.0, 0.0, 1.0])
                inp.defineAsFreeMove(T)
            m = mv.add(inp)
            m.name = f["name"] + " move"
        self.bodies[f["body"]] = new
        if not self.parts(f):
            raise Failed("Fusion made no new body")
        new[0].name = "Body%d" % (f["body"] + 1)
        self.made[f["id"]] = feat
        self.order.append((f["id"], f["type"]))

    def repeat(self, f, kind, make):
        """Patterns and mirrors: quick copies first, then copies worked out afresh at their place."""
        O, why = af.PatternComputeOptions, None
        for opt in (None, O.AdjustPatternCompute, O.IdenticalPatternCompute):
            inp = make()
            if opt is not None:
                inp.patternComputeOption = opt
            try:
                return self.finish(f, kind.add(inp), True)
            except (RuntimeError, Failed) as e:
                why = why or e
        raise why

    def pattern_circ(self, f):
        a, c = f["axis"], f["point"]
        off = add(c, a, -dot(c, a))
        axis = self.axis(off, a, f["name"] + " axis")
        g = axis.geometry if hasattr(axis, "geometry") else axis.worldGeometry
        d = g.direction if hasattr(g, "direction") else g.startPoint.vectorTo(g.endPoint)
        turn = f.get("angle", 360) * (1 if dot([d.x, d.y, d.z], a) > 0 or "angle" not in f else -1)
        pf = self.root.features.circularPatternFeatures

        def make():
            inp = pf.createInput(self.sources(f), axis)
            inp.quantity, inp.totalAngle, inp.isSymmetric = VI.createByReal(f["count"]), deg(turn), False
            return inp
        self.repeat(f, pf, make)

    def replay_step(self, f, tl, before):
        """Retry a failed boolean as an independent tool and a native combine."""
        self.who = None
        loose, count = len(self.free), len(self.order)
        try:
            getattr(self, f["type"])(f)
            return
        except (RuntimeError, Failed) as exc:
            if not isinstance(exc, NoTarget):
                if (f["type"] not in ("extrude", "loft") or f.get("op") not in ("join", "cut")
                        or len(self.parts(f)) != 1 or len(self.order) != count
                        or not any(key in str(exc) for key in ("ASM_EDGECOIN", "ASM_INCONS_VERT", "ASM_BAD_COIN", "ASM_BODY_VERTEX_CRUMBLE"))):
                    raise
            reason = str(exc).splitlines()[0][:100] if str(exc) else type(exc).__name__
            clear = (f["type"] == "loft" and f.get("op") == "cut" and
                     "ASM_BODY_VERTEX_CRUMBLE" in str(exc) and not f.get("rails"))
        for k in range(tl.count-1, before-1, -1):
            try:
                tl.item(k).entity.deleteMe()
            except (RuntimeError, AttributeError):
                pass
        if tl.count != before:
            raise Failed("Could not roll back the failed step: " + reason)
        del self.free[loose:]
        if clear:
            a, b = f["plane"], f["plane2"]
            if (a["n"] == b["n"] and abs(b["offset"]-a["offset"]) >= .5
                    and not f.get("on_face") and not f.get("closed")):
                # Move the end sections clear of a coincident vertex. Keep the
                # interior stations fixed and retain the original for Combine.
                def shift(pl, delta):
                    return dict(pl, offset=pl["offset"]+delta,
                                o=[x+delta*n for x,n in zip(pl["o"],pl["n"])])
                dz = .006 if b["offset"] > a["offset"] else -.006
                retry = dict(f, plane=shift(a,-dz), plane2=shift(b,dz))
                if "distance" in f:
                    retry["distance"] = f["distance"]+.012
                self.log.append("%s: retrying loft with 0.006 mm end clearance" % f["name"])
                try:
                    self.loft(retry)
                    return
                except (RuntimeError, Failed):
                    if len(self.order) != count:
                        raise
                    for k in range(tl.count-1, before-1, -1):
                        tl.item(k).entity.deleteMe()
                    if tl.count != before:
                        raise Failed("Could not roll back the extended loft")
                    del self.free[loose:]
        self.log.append("%s: retrying with a separate tool (%s)" % (f["name"], reason))
        self.who = "apart"
        try:
            getattr(self, f["type"])(f)
        finally:
            self.who = None

    def run(self):
        failed = []
        self.who = None
        tl = self.d.timeline
        self.begun = time.time()
        pending = {}

        def repair(body):
            for hole in pending.pop(body, []):
                try:
                    self.open_mouth(hole)
                except (RuntimeError, Failed) as e:
                    self.log.append("%s: could not check the hole's mouth (%s)" % (hole["name"], str(e)[:80]))

        for f in self.r["features"]:
            # A copy inherits any film covering a bore. Finish the source
            # first, outside the rollback range of the copy itself.
            if f["type"] == "copy":
                repair(f["source"])
            before = tl.count
            breathe()
            if f["type"] in ("fillet", "chamfer") and self.spent() > 0.62:
                failed.append(dict(id=f["id"], name=f["name"], type=f["type"], trace="", error="left out, because the build took too long"))
                continue
            try:
                self.replay_step(f, tl, before)
                if self.r.get("trace"):                 # for looking into a build that comes out wrong
                    mine = self.bodies.get(f.get("body"), [])
                    self.log.append("after %s: %d bodies in the design; body %s: %s" % (
                        f["name"], self.root.bRepBodies.count, f.get("body"), ", ".join(
                            "%s %.1f" % (q.name, volume(q) * 1000) if q.isValid else "gone" for q in mine)))
                for k in range(before, tl.count):   # a sketch that has been used is out of the way, as when made by hand
                    sk = af.Sketch.cast(tl.item(k).entity)
                    if sk:
                        sk.isLightBulbOn = False
                Show.now.look()
                if f["type"] == "hole":
                    pending.setdefault(f.get("body", 0), []).append(f)
            except Exception as e:
                for k in range(tl.count - 1, before - 1, -1):       # no stray sketches or planes
                    try:
                        tl.item(k).entity.deleteMe()
                    except (RuntimeError, AttributeError):
                        pass
                failed.append(dict(id=f["id"], name=f["name"], type=f["type"], error=str(e) or type(e).__name__,
                                   trace=traceback.format_exc()[-900:]))
        self.bundle([f for f in self.r["features"] if f["name"].split(" (")[0] in ("Slit", "Slits")], "Slits")
        for body in list(pending):
            repair(body)
        return failed

    def bundle(self, fs, name):
        """Group valid timeline entries without risking the build."""
        try:
            tl = self.d.timeline
            at = []

            for f in fs:
                made = self.made.get(f["id"])

                if made is None or not made.isValid:
                    continue

                obj = made.timelineObject

                if obj is not None and obj.index >= 0:
                    at.append(obj.index)

            at = sorted(set(at))

            if len(at) < 3:
                return

            lo, hi = at[0], at[-1]

            while lo > 0 and (af.Sketch.cast(tl.item(lo - 1).entity) or af.ConstructionPlane.cast(tl.item(lo - 1).entity)):
                lo -= 1

            tl.timelineGroups.add(lo, hi).name = name

        except (RuntimeError, AttributeError, ValueError) as e:
            self.log.append(
                "the %s could not be grouped (%s)" %
                (name.lower(), str(e).split("\n")[0][:60])
            )

    def covers(self, face, p):
        """Is the point on the face itself (not in one of its holes)?"""
        ev = face.evaluator
        ok, uv = ev.getParameterAtPoint(p)
        return ok and ev.isParameterOnFace(uv)

    @timed
    def open_mouth(self, f):
        """The sketch solver can leave a face 0.00002 mm off, so that a hole starts just inside
        it and stays covered by a film. Cut such films away."""
        n, shut = f["dir"], []
        for p in f["points"]:
            for q in (q for b in self.parts(f) for q in b.faces):
                g = q.geometry
                if g.surfaceType == ac.SurfaceTypes.PlaneSurfaceType and \
                        abs(abs(dot([g.normal.x, g.normal.y, g.normal.z], n)) - 1) < 1e-6 and \
                        abs(dot([g.origin.x, g.origin.y, g.origin.z], n) - dot(p, n) * K) < 1e-3 and \
                        self.covers(q, pt(p)):
                    shut.append(p)
                    break
        if not shut:
            return
        sk = self.root.sketches.addWithoutEdges(self.plane(f["plane"], f["name"] + " mouth"))
        sk.name = f["name"] + " mouth sketch"
        dia = f.get("cb_diameter") or f.get("cs_diameter") or f["diameter"]
        for p in shut:
            sk.sketchCurves.sketchCircles.addByCenterRadius(sk.modelToSketchSpace(pt(p)), dia / 2 * K)
        ex = self.root.features.extrudeFeatures
        inp = ex.createInput(coll([sk.profiles.item(i) for i in range(sk.profiles.count)]), af.FeatureOperations.CutFeatureOperation)
        inp.setSymmetricExtent(real(0.02), False)
        inp.participantBodies = self.parts(f)
        ex.add(inp).name = f["name"] + " mouth"
        self.log.append("%s: removed a film over %d opening(s)" % (f["name"], len(shut)))


def volume(body):
    """cm3; of a damaged body, which Fusion cannot measure, its box."""
    try:
        return body.volume
    except RuntimeError:
        try:
            a, b = body.boundingBox.minPoint, body.boundingBox.maxPoint
            return (b.x - a.x) * (b.y - a.y) * (b.z - a.z)
        except RuntimeError:                      # nothing is left of it
            return 0.0


def whole(root):
    """The bodies that have something to them: a failed cut can leave an empty one behind."""
    return [b for b in root.bRepBodies if volume(b) > 0]


def extent(p):
    """The area of a profile. Fusion cannot always work it out for an outline with ragged curves: its box will do then"""
    try:
        return p.areaProperties().area
    except RuntimeError:
        lo, hi = p.boundingBox.minPoint, p.boundingBox.maxPoint
        return (hi.x - lo.x) * (hi.y - lo.y)


class Drawing:
    """Draw planned geometry, then its constraints and dimensions."""

    def __init__(self, sk, to3, plan, pl):
        self.sk, self.plan, self.skipped = sk, plan, []
        self.flat = set()                         # arcs so flat that Fusion takes three of their points for a line
        raw = lambda q: sk.modelToSketchSpace(to3(q))

        def at(q):
            """In the plane exactly: with one point a hair above it, the sketch encloses nothing"""
            p = raw(q)
            if abs(p.z) < 0.01:
                p.z = 0
            return p
        P = plan["points"]
        self.points, self.curves = [None] * len(P), []
        sk.isComputeDeferred = True
        used = set(plan["hole_points"])
        for c in plan["curves"]:
            used |= {c[k] for k in ("a", "b") if k in c}
            if c["t"] in ("circle", "ellipse"):
                used.add(c["c"])
        used -= {c["c"] for c in plan["curves"] if c["t"] == "ellipse"}
        for i in used:
            self.points[i] = sk.sketchPoints.add(at(P[i]))
        S = sk.sketchCurves
        for c in plan["curves"]:
            if c["t"] == "line":
                e = S.sketchLines.addByTwoPoints(self.points[c["a"]], self.points[c["b"]])
                if c.get("construction"):
                    e.isConstruction = True
            elif c["t"] == "ellipse":
                o, m = P[c["c"]], P[c["m"]]
                d = [(m[0] - o[0]) / c["ra"], (m[1] - o[1]) / c["ra"]]
                h = math.sqrt(0.5)                  # a point on the curve at 45 degrees
                q = [o[0] + h * (c["ra"] * d[0] - c["rb"] * d[1]), o[1] + h * (c["ra"] * d[1] + c["rb"] * d[0])]
                e = S.sketchEllipses.add(at(o), at(m), at(q))
                self.points[c["c"]] = e.centerSketchPoint
                ax = e.majorAxisLine
                far = max((ax.startSketchPoint, ax.endSketchPoint), key=lambda p: -p.geometry.distanceTo(at(m)))
                self.points[c["m"]] = far
            elif c["t"] == "circle":
                e = S.sketchCircles.addByCenterRadius(self.points[c["c"]], c["r"] * K)
            elif c["t"] == "arc":
                o, a, b = P[c["c"]], P[c["a"]], P[c["b"]]
                t0 = math.atan2(a[1] - o[1], a[0] - o[0])
                sw = (math.atan2(b[1] - o[1], b[0] - o[0]) - t0) % (2 * math.pi)
                sw = sw if c["ccw"] else sw - 2 * math.pi
                m = [o[0] + c["r"] * math.cos(t0 + sw / 2), o[1] + c["r"] * math.sin(t0 + sw / 2)]
                try:
                    e = S.sketchArcs.addByThreePoints(self.points[c["a"]], at(m), self.points[c["b"]])
                    self.points[c["c"]] = e.centerSketchPoint
                except RuntimeError:
                    if c["r"] * (1 - math.cos(sw / 2)) > 0.02:
                        raise
                    e = S.sketchLines.addByTwoPoints(self.points[c["a"]], self.points[c["b"]])
                    self.flat |= {("curve", len(self.curves)), ("point", c["c"])}
            else:
                if c.get("closed"):
                    e = S.sketchFittedSplines.add(coll([self.points[c["a"]]] + [at(x) for x in c["pts"][1:-1]]))
                    e.isClosed = True
                else:
                    q = [self.points[c["a"]]] + [at(x) for x in c["pts"][1:-1]] + [self.points[c["b"]]]
                    e = S.sketchFittedSplines.add(coll(q))
            self.curves.append(e)
        sk.isComputeDeferred = False
        # which way do the recipe's u and v run in this sketch?
        o, u, v = at([0, 0]), at([10, 0]), at([0, 10])
        d = o.vectorTo(u)
        self.aligned = min(abs(d.x), abs(d.y)) < 1e-5
        self.swap = abs(d.y) > abs(d.x)
        self.home = sk.originPoint
        if abs(o.x) + abs(o.y) + abs(o.z) > 1e-6:
            self.home = sk.sketchPoints.add(o)
            self.home.isFixed = True
        if not self.aligned:
            self.skipped.append("sketch axes are not square to the part, so positions are not dimensioned")
        free = any(c["t"] == "spline" for c in plan["curves"])
        whole = free and sk.profiles.count
        self.off = [max([abs(raw(P[i]).z) for i in used] or [0]) / K, self.drift(at, P)]
        course = self.course()
        sk.isComputeDeferred = not free and plan.get("defer", True)       # the points are where they belong already
        self.constrain()
        sk.isComputeDeferred = False
        for q in plan.get("offsets", []):
            self.offset(q, to3)
        # a curve can keep its ends and still be bent by its dimensions
        bent = max([a.distanceTo(b) for a, b in zip(course, self.course())] or [0]) / K
        self.off.append(max(self.drift(at, P), bent if bent > 0.01 else 0))
        self.broken = bool(whole and sk.profiles.count < whole)

    def offset(self, q, to3):
        """An outline that follows another one: Offset, with a single dimension. If Fusion will not, it is drawn."""
        sk = self.sk
        E = q["ents"]
        z = to3(E[0]["a"] if "a" in E[0] else [E[0]["c"][0] + E[0]["r"], E[0]["c"][1]])
        want = sk.modelToSketchSpace(z)
        G = sk.geometricConstraints
        for sign in (-1, 1) if q["d"] < 0 else (1, -1):      # outwards is to the right of an outline that runs round the solid
            try:
                got = G.addOffset2(G.createOffsetInput([self.curves[i] for i in q["curves"]], VI.createByReal(sign * abs(q["d"]) * K)))
                kids = list(got.childCurves)
                if min(self.apart(k, want) for k in kids) < 1e-3:
                    return
                for k in [got] + kids:
                    if k.isValid:
                        k.deleteMe()
            except (RuntimeError, AttributeError, TypeError) as e:
                self.skipped.append("offset by %g mm not made (%s)" % (q["d"], str(e).split("\n")[0][:80]))
        at, pts = lambda p: sk.modelToSketchSpace(to3(p)), {}
        S = sk.sketchCurves

        def point(p):
            key = (round(p[0], 4), round(p[1], 4))
            if key not in pts:
                pts[key] = sk.sketchPoints.add(at(p))
            return pts[key]
        for e in E:
            if e["t"] == "line":
                S.sketchLines.addByTwoPoints(point(e["a"]), point(e["b"]))
            elif e["t"] == "circle":
                S.sketchCircles.addByCenterRadius(at(e["c"]), e["r"] * K)
            else:
                o, a, b = e["c"], e["a"], e["b"]
                t0 = math.atan2(a[1] - o[1], a[0] - o[0])
                sw = (math.atan2(b[1] - o[1], b[0] - o[0]) - t0) % (2 * math.pi)
                sw = sw if e["ccw"] else sw - 2 * math.pi
                m = [o[0] + e["r"] * math.cos(t0 + sw / 2), o[1] + e["r"] * math.sin(t0 + sw / 2)]
                S.sketchArcs.addByThreePoints(point(a), at(m), point(b))

    def apart(self, curve, p):
        """How far a point is from the nearer end of a curve, or from the rim of a circle"""
        if curve.objectType == af.SketchCircle.classType():
            return abs(curve.centerSketchPoint.geometry.distanceTo(p) - curve.radius)
        return min(curve.startSketchPoint.geometry.distanceTo(p), curve.endSketchPoint.geometry.distanceTo(p))

    def course(self):
        """Points along the free curves, to tell whether they still run where they were drawn"""
        got = []
        for c, e in zip(self.plan["curves"], self.curves):
            if c["t"] == "spline" and e and e.isValid:
                v = e.geometry.evaluator
                _, lo, hi = v.getParameterExtents()
                got += [v.getPointAtParameter(lo + (hi - lo) * k / 12)[1] for k in range(1, 12)]
        return got

    def drift(self, at, P):
        """How far the ends of the curves are from where they belong (mm)."""
        hubs = {c["c"] for c in self.plan["curves"] if c["t"] == "arc"}
        return max([p.geometry.distanceTo(at(P[i])) for i, p in enumerate(self.points) if p and i not in hubs] or [0]) / K

    @timed
    def constrain(self):
        G, D, C = self.sk.geometricConstraints, self.sk.sketchDimensions, self.curves
        O = af.DimensionOrientations
        pts = [p.geometry for p in self.points if p]
        w = max([1.0] + [max(q.x for q in pts) - min(q.x for q in pts), max(q.y for q in pts) - min(q.y for q in pts)])
        n = 0
        P = lambda i: self.home if i is None else self.points[i]

        def text(a, b):
            nonlocal n
            n += 1
            p, q = a.geometry, b.geometry
            s = 0.06 * w * (1 + n % 4)
            return P3((p.x + q.x) / 2 + s, (p.y + q.y) / 2 + s, 0)
        lost = lambda c: any(("curve", c[k]) in self.flat for k in ("a", "b", "line", "curve") if k in c) or any(("point", c[k]) in self.flat for k in "pq" if k in c)
        for c in self.plan["constraints"]:
            t = c["t"]
            if self.flat and lost(c):
                continue
            if not self.aligned and t in ("horizontal", "vertical", "align_x", "align_y", "symmetric"):
                continue
            try:
                if t in ("horizontal", "vertical"):
                    (G.addHorizontal if (t == "horizontal") != self.swap else G.addVertical)(C[c["line"]])
                elif t == "tangent":
                    G.addTangent(C[c["a"]], C[c["b"]])
                elif t == "equal":
                    G.addEqual(C[c["a"]], C[c["b"]])
                elif t == "symmetric":
                    G.addSymmetry(P(c["p"]), P(c["q"]), C[c["line"]])
                elif t == "polygon":
                    G.addPolygon([C[i] for i in c["lines"]])
                elif t == "parallel":
                    G.addParallel(C[c["a"]], C[c["b"]])
                elif t == "perpendicular":
                    G.addPerpendicular2(C[c["a"]], C[c["b"]]) if hasattr(G, "addPerpendicular2") else G.addPerpendicular(C[c["a"]], C[c["b"]])
                elif t == "concentric":
                    G.addCoincident(P(self.plan["curves"][c["b"]]["c"]), P(self.plan["curves"][c["a"]]["c"]))
                else:                               # equal x means vertically aligned points
                    (G.addVerticalPoints if (t == "align_x") != self.swap else G.addHorizontalPoints)(P(c["q"]), P(c["p"]))
            except RuntimeError as e:
                self.skipped.append("constraint %s skipped (%s)" % (t, str(e).split("\n")[0][:80]))
        for d in self.plan["dims"]:
            t = d["t"]
            if self.flat and lost(d):
                continue
            if not self.aligned and t in "xy":
                continue
            try:
                if t in ("major", "minor"):
                    e = C[d["curve"]]
                    q = e.centerSketchPoint.geometry
                    f = D.addEllipseMajorRadiusDimension if t == "major" else D.addEllipseMinorRadiusDimension
                    f(e, P3(q.x + d["value"] * K * 0.4, q.y + d["value"] * K * 0.6, 0))
                elif t in ("diameter", "radius"):
                    e = C[d["curve"]]
                    q = e.centerSketchPoint.geometry
                    s = d["value"] * K * 1.2
                    f = D.addDiameterDimension if t == "diameter" else D.addRadialDimension
                    f(e, P3(q.x + s, q.y + s, 0))
                else:
                    a, b = P(d["q"]), P(d["p"])
                    o = O.AlignedDimensionOrientation if t == "length" else O.HorizontalDimensionOrientation if (t == "x") != self.swap else O.VerticalDimensionOrientation
                    D.addDistanceDimension(a, b, o, text(a, b))
            except RuntimeError as e:
                self.skipped.append("dimension %s skipped (%s)" % (t, str(e).split("\n")[0][:80]))


def thin_faces(root, width=0.03):
    """Faces narrower than a hair: traces of cuts and joins that just miss each other. -> [[width, length, x, y, z, made by]]"""
    out, made = [], None
    for b in whole(root):
        for f in b.faces:
            rim = sum(e.length for e in f.edges)
            if rim <= 0:
                continue
            w = 2 * f.area / rim / K
            if w < width and rim / 2 / K > 5 * w:
                p = f.pointOnFace
                try:
                    if made is None:              # asked for once: every question to Fusion takes time
                        made = [(x.name, list(x.faces or [])) for x in root.features]
                    q = [n for n, fs in made if any(f == y for y in fs)] if len(out) < 5 else []
                except (RuntimeError, AttributeError):
                    q = []
                out.append([round(w, 5), round(rim / 2 / K, 3), *(round(c / K, 3) for c in (p.x, p.y, p.z)), q[0] if q else ""])
    return sorted(out)


def export_mesh(root, path):
    """Binary STL (mm) of the rebuilt bodies, for comparison with the original."""
    one, n, out = struct.Struct("<12fH"), 0, []
    for b in whole(root):
        c = b.meshManager.createMeshCalculator()
        lo, hi = b.boundingBox.minPoint, b.boundingBox.maxPoint
        c.surfaceTolerance = min(max(0.0005, 2e-5 * lo.distanceTo(hi)), 0.001)        # cm; a big part need not be finer than a hundredth of the limit
        m = c.calculate()
        x, i = m.nodeCoordinatesAsDouble, m.nodeIndices
        P = [(x[k] * 10, x[k + 1] * 10, x[k + 2] * 10) for k in range(0, len(x), 3)]
        out.append(b"".join([one.pack(0, 0, 0, *P[p], *P[q], *P[r], 0) for p, q, r in zip(i[::3], i[1::3], i[2::3])]))
        n += len(i) // 3
    with open(path, "wb") as fh:
        fh.write(b"stl2f3d result".ljust(80) + struct.pack("<I", n))
        fh.writelines(out)


def inspect(path, change=None):
    """Reopen an .f3d and report its history; optionally edit one parameter and recompute."""
    app = ac.Application.get()
    im = app.importManager
    doc = im.importToNewDocument(im.createFusionArchiveImportOptions(path))
    d = af.Design.cast(doc.products.itemByProductType("DesignProductType"))
    root = d.rootComponent
    vol = lambda: round(sum(b.volume for b in root.bRepBodies) * 1000, 3)
    res = dict(ok=True, parametric=d.designType == af.DesignTypes.ParametricDesignType, volume=vol(),
               timeline=[d.timeline.item(i).name for i in range(d.timeline.count)],
               sketches=[dict(name=k.name, dims=k.sketchDimensions.count, constraints=k.geometricConstraints.count,
                              full=k.isFullyConstrained) for k in root.sketches],
               parameters=[[p.name, p.expression] for p in d.allParameters][:60])
    if change:
        p = d.allParameters.itemByName(change[0])
        p.expression = change[1]
        d.computeAll()
        bad = [d.timeline.item(i).name for i in range(d.timeline.count)
               if d.timeline.item(i).healthState == af.FeatureHealthStates.ErrorFeatureHealthState]
        res.update(changed=change, volume_after=vol(), broken=bad)
    doc.close(False)
    return res


def only_mesh(recipe, f3d, close):
    """A design that holds the mesh itself, for shapes without a usable history."""
    app = ac.Application.get()
    doc = app.documents.add(ac.DocumentTypes.FusionDesignDocumentType)
    design = af.Design.cast(doc.products.itemByProductType("DesignProductType"))
    design.designType = af.DesignTypes.ParametricDesignType
    done = False
    try:
        root = design.rootComponent
        base = root.features.baseFeatures.add()
        base.startEdit()
        try:
            got = root.meshBodies.add(recipe["mesh"], af.MeshUnits.MillimeterMeshUnit, base)
            for i in range(got.count):
                got.item(i).name = recipe["name"] if got.count == 1 else "%s (%d)" % (recipe["name"], i + 1)
        finally:
            base.finishEdit()
        base.name = "Imported mesh, not converted"
        res = dict(ok=got.count > 0, meshes=got.count)
        if f3d:
            x = design.exportManager
            res["exported"] = bool(x.execute(x.createFusionArchiveExportOptions(f3d))) and os.path.exists(f3d)
        done = True
        return res
    finally:
        if close or not done:                       # it holds nothing but the copy of a mesh
            doc.close(False)


def documents():
    """What is open: name, saved to the cloud or not, and the first steps of its history"""
    app, out = ac.Application.get(), []
    docs = [app.documents.item(i) for i in range(app.documents.count)]
    for i, d in enumerate(docs):
        row = dict(i=i, name=d.name, saved=bool(d.isSaved), modified=bool(d.isModified), steps=0, first=[])
        try:
            t = af.Design.cast(d.products.itemByProductType("DesignProductType")).timeline
            row["steps"], row["first"] = t.count, [t.item(k).name for k in range(min(6, t.count))]
        except (RuntimeError, AttributeError):
            pass
        out.append(row)
    return dict(ok=True, documents=out)


def build(recipe, f3d=None, mesh=None, close=False):
    if "documents" in recipe:
        return documents()
    if "mesh" in recipe:
        return only_mesh(recipe, f3d, close)
    if "open" in recipe:
        app = ac.Application.get()
        m = app.importManager
        doc = m.importToNewDocument(m.createFusionArchiveImportOptions(recipe["open"]))
        try:
            doc.name = os.path.splitext(os.path.basename(recipe["open"]))[0]
        except RuntimeError:
            pass
        app.activeViewport.fit()
        return dict(ok=True)
    if "inspect" in recipe:
        return inspect(recipe["inspect"], recipe.get("change"))
    app, res = ac.Application.get(), None
    t0 = time.time()
    doc = app.documents.add(ac.DocumentTypes.FusionDesignDocumentType)
    design = af.Design.cast(doc.products.itemByProductType("DesignProductType"))
    design.designType = af.DesignTypes.ParametricDesignType
    design.fusionUnitsManager.distanceDisplayUnits = af.DistanceUnits.MillimeterDistanceUnits
    try:
        clock.clear()
        Show.now = Show(recipe)
        b = Builder(design, recipe)
        failed = b.run()
        root = design.rootComponent
        try:
            if not Show.now.on:
                app.activeViewport.fit()
        except RuntimeError:
            pass
        res = dict(built=len(recipe["features"]) - len(failed), total=len(recipe["features"]), failed=failed, log=b.log,
                   loose_sketches=b.free, timeline=design.timeline.count,
                   bodies=root.bRepBodies.count, volume=sum(volume(q) for q in root.bRepBodies) * 1000,
                   parameters=design.allParameters.count, faces=sum(q.faces.count for q in whole(root)))
        res["off"], res["construct"] = b.off, b.tools
        res["clock"] = {k: round(v, 2) for k, v in clock.items()}
        try:
            res["thin"] = thin_faces(root)
        except RuntimeError as e:
            res["thin"], res["log"] = [], res["log"] + ["could not look for thin faces (%s)" % str(e)[:80]]
        if mesh and root.bRepBodies.count:
            export_mesh(root, mesh)
        if f3d:
            x = design.exportManager
            res["exported"] = bool(x.execute(x.createFusionArchiveExportOptions(f3d))) and os.path.exists(f3d)
        res["ok"] = not failed and not b.partial and (not f3d or res["exported"])
        res["seconds"] = round(time.time() - t0, 1)
    except BaseException:
        close = True                              # nothing worth keeping open
        raise
    finally:
        if close:
            if Show.now and Show.now.on and res:
                Show.now.look(Show.now.hold)
            doc.close(False)
    return res
