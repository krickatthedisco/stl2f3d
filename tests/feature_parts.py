"""One small part for every solid modelling feature of Fusion that make_parts.py lacks."""
import math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from build123d import *

UP = (Align.CENTER, Align.CENTER, Align.MIN)


def partial_revolve():
    """Revolve through 250 degrees."""
    with BuildPart() as b:
        with BuildSketch(Plane.XZ):
            with Locations((20, 0)):
                Rectangle(8, 12, align=(Align.CENTER, Align.MIN))
            with Locations((26, 0)):
                Rectangle(6, 4, align=(Align.CENTER, Align.MIN))
        revolve(axis=Axis.Z, revolution_arc=250)
    return b.part


def sweep_rect():
    """Rectangular section along line - arc - line - arc - line."""
    with BuildPart() as b:
        with BuildLine() as p:
            Polyline((0, 0, 0), (30, 0, 0), (30, 25, 0), (60, 25, 0))
            fillet(p.vertices().group_by(Axis.X)[1], 9)
        with BuildSketch(Plane.YZ):
            Rectangle(6, 10)
        sweep()
    return b.part


def sweep_up():
    """L-shaped section led out of its plane: a bent profile bar."""
    f = make_face(Polygon((-4, -6), (4, -6), (4, -3), (-1, -3), (-1, 6), (-4, 6), align=None).edges())
    up = extrude(f, 15)
    top = Pos(0, 0, 15) * f
    turn = revolve(top, Axis((12, 0, 15), (0, 1, 0)), 90)
    end = turn.faces().sort_by(Axis.X)[-1]
    return up + turn + extrude(end, 28)


def sweep_spline():
    """D-shaped section along a free curve. Meshed here: OpenCascade's own mesh of it is broken."""
    import numpy as np
    from scipy.interpolate import CubicSpline
    P = np.array([(0, 0), (20, 12), (45, 4), (70, 15)], float)
    c = CubicSpline(np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))], P, bc_type=((1, (1, 0)), (1, (1, 0))))
    t = np.linspace(0, c.x[-1], 90)
    a = np.radians(np.linspace(-90, 90, 25))
    S = np.vstack([np.c_[3 * np.cos(a), 3 * np.sin(a)], [[-2, 3], [-2, -3]]])
    C, D = c(t), c(t, 1)
    D /= np.hypot(*D.T)[:, None]
    n, k = len(t), len(S)
    V = np.vstack([np.c_[C[i, 0] - D[i, 1] * S[:, 0], C[i, 1] + D[i, 0] * S[:, 0], S[:, 1]] for i in range(n)])
    F = [w for i in range(n - 1) for j in range(k) for w in
         ((i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k), (i * k + j, (i + 1) * k + (j + 1) % k, (i + 1) * k + j))]
    F += [(0, j + 1, j) for j in range(1, k - 1)] + [((n - 1) * k, (n - 1) * k + j, (n - 1) * k + j + 1) for j in range(1, k - 1)]
    from stl2f3d.mesh import Mesh
    m = Mesh(V, np.array(F))
    return m if m.volume > 0 else m.flipped()


def hose():
    """Round section along a curve in space."""
    import numpy as np
    from scipy.interpolate import CubicSpline
    P = np.array([(0, 0, 0), (0, 0, 18), (14, 8, 34), (34, 22, 36), (46, 40, 24)], float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    c = CubicSpline(s, P, bc_type=((1, (0, 0, 1)), "natural"))
    t = np.linspace(0, s[-1], 120)
    C, D = c(t), c(t, 1)
    D /= np.linalg.norm(D, axis=1)[:, None]
    u, k, V = np.array([1.0, 0, 0]), 40, []
    g = np.arange(k) * 2 * np.pi / k
    for p, d in zip(C, D):
        u = u - d * (u @ d)
        u /= np.linalg.norm(u)
        V.append(p + 3.5 * (np.cos(g)[:, None] * u + np.sin(g)[:, None] * np.cross(d, u)))
    n = len(t)
    F = [w for i in range(n - 1) for j in range(k) for w in
         ((i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k), (i * k + j, (i + 1) * k + (j + 1) % k, (i + 1) * k + j))]
    F += [(0, j + 1, j) for j in range(1, k - 1)] + [((n - 1) * k, (n - 1) * k + j, (n - 1) * k + j + 1) for j in range(1, k - 1)]
    from stl2f3d.mesh import Mesh
    return Mesh(np.vstack(V), np.array(F))


def moulding():
    """A shallow pocket whose rim follows an arc larger than the pocket is deep."""
    p = Box(70, 50, 8, align=UP)
    r, d = 3.5, 1.25
    w = math.sqrt(r * r - (r - d) ** 2)
    path = Pos(0, 0, 8 - d) * Wire(SlotOverall(46, 24).edges())
    c = path.edges().filter_by(GeomType.LINE).sort_by(Axis.Y)[-1].center()
    with BuildPart() as s:
        with BuildSketch(Plane(origin=(c.X, c.Y, c.Z), x_dir=(0, 1, 0), z_dir=(1, 0, 0))):
            with BuildLine():
                Line((-.5, 0), (0, 0))
                RadiusArc((0, 0), (w, d), -r)
                Polyline((w, d), (-.5, d), (-.5, 0))
            make_face()
        sweep(path=path)
    return p - extrude(make_face(path.edges()), d) - s.part


def loft_round():
    """Square to circle."""
    with BuildPart() as b:
        with BuildSketch():
            Rectangle(30, 30)
        with BuildSketch(Plane.XY.offset(25)):
            Circle(9)
        loft()
    return b.part


def loft_three():
    """Smooth loft through three sections. Meshed here: OpenCascade's own loft misses the middle one."""
    import numpy as np
    from scipy.interpolate import CubicSpline
    a = np.radians(np.linspace(0, 90, 13))

    def ring(w, h, r=4):
        out = []
        for x, y, k in ((1, 1, 0), (-1, 1, 1), (-1, -1, 2), (1, -1, 3)):
            g = a + k * np.pi / 2
            out.append(np.c_[x * (w / 2 - r) + r * np.cos(g), y * (h / 2 - r) + r * np.sin(g)])
        return np.vstack(out)
    R = np.array([ring(40, 24), ring(22, 30), ring(34, 16)])
    z = np.linspace(0, 45, 61)
    # the way Fusion blends: a parabola spaced by the mean distance between the sections
    d = [np.sqrt(((R[i + 1] - R[i]) ** 2).sum(1) + h * h).mean() for i, h in ((0, 20), (1, 25))]
    k = [0, d[0], d[0] + d[1]]
    t = np.linspace(0, k[2], 4001)
    Q = CubicSpline(k, R, axis=0)(np.interp(z, CubicSpline(k, [0, 20, 45])(t), t))
    n, k = Q.shape[:2]
    V = np.vstack([np.c_[q, np.full(k, h)] for q, h in zip(Q, z)])
    F = [t for i in range(n - 1) for j in range(k) for t in
         ((i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k), (i * k + j, (i + 1) * k + (j + 1) % k, (i + 1) * k + j))]
    F += [(0, j + 1, j) for j in range(1, k - 1)] + [((n - 1) * k, (n - 1) * k + j, (n - 1) * k + j + 1) for j in range(1, k - 1)]
    from stl2f3d.mesh import Mesh
    return Mesh(V, np.array(F))


def mirrored():
    """Two mirrored lugs that are not rotated copies of each other."""
    p = Box(80, 40, 6, align=UP)
    with BuildPart() as b:
        with BuildSketch(Plane.XY.offset(6)):
            Polygon((14, -12), (34, -12), (34, 4), (24, 14), (14, 14), align=None)
        extrude(amount=9)
    q = b.part - Pos(20, -4, 0) * Cylinder(2.5, 40)
    return p + q + mirror(q, Plane.YZ)


def coil_square():
    """Spring with a square section."""
    h = Helix(8, 40, 14)
    with BuildPart() as b:
        with BuildSketch(Plane(origin=h @ 0, x_dir=(1, 0, 0), z_dir=h % 0)):
            Rectangle(3, 3)
        sweep(path=h, frame=SweepFrame.FRENET)
    return b.part


def web():
    """Box with a web of crossing ribs."""
    p = Box(60, 40, 16, align=UP) - Pos(0, 0, 3) * Box(54, 34, 20, align=UP)
    for x in (-12, 12):
        p += Pos(x, 0, 3) * Box(2, 34, 8, align=UP)
    return p + Pos(0, 0, 3) * Box(54, 2, 8, align=UP)


def lettering():
    """Raised text."""
    p = Box(60, 24, 4, align=UP)
    return p + extrude(Pos(0, 0, 4) * Text("R2D", 14), 1.5)


def torus_ring():
    """Half-sunk torus on a disk, and a ball."""
    p = Cylinder(24, 6, align=UP) + Pos(0, 0, 6) * Torus(16, 3)
    return p + Pos(0, 0, 9) * Sphere(6)


def path_holes():
    """Holes spaced evenly along a bent line."""
    p = Box(110, 50, 5, align=UP)
    with BuildLine() as q:
        Polyline((-45, -12), (0, -12), (0, 12), (45, 12))
        fillet(q.vertices().group_by(Axis.X)[1], 10)
    w = q.wire()
    for i in range(9):
        c = w @ (i / 8)
        p -= Pos(c.X, c.Y, 0) * Cylinder(2.2, 30)
    return p


def drafted_sides():
    """Only two opposite walls lean."""
    with BuildPart() as b:
        with BuildSketch(Plane.XZ):
            Polygon((-20, 0), (20, 0), (15, 22), (-15, 22), align=None)
        extrude(amount=12, both=True)
    return b.part - Pos(0, 0, 0) * Cylinder(5, 60)


def full_round():
    """A tab whose end is fully rounded over its thickness."""
    p = Box(50, 20, 6, align=UP)
    e = [x for x in p.edges().filter_by(Axis.Y) if x.center().X > 0]
    return fillet(e, 2.999)


def twisted():
    """Extrusion with a twist (a helical gear blank). Not from OpenCascade: returns a mesh."""
    import manifold3d as md
    import numpy as np
    a = np.radians(np.arange(0, 360, 3))
    r = 12 + 2.2 * np.cos(6 * a)
    return md.Manifold.extrude(md.CrossSection([np.c_[r * np.cos(a), r * np.sin(a)]]), 30, 40, 40.0)


def sloped_lid():
    """Upright outline between two sloping faces, with a window and a lipped round opening."""
    a = 16.0
    slab = Pos(0, 0, 12) * Rot(X=a) * Box(200, 200, 2.5)
    outline = extrude(make_face(Polygon((-40, -25), (18, -25), (18, -8), (40, -8), (40, 30), (-30, 30), (-40, 18), align=None).edges()), 60, both=True)
    lid = outline & slab
    face = Pos(0, 0, 12) * Rot(X=a)
    lid -= face * Pos(18, 12, 0) * Box(24, 16, 10)
    lip = face * Pos(-12, 0, -4.5) * (Cylinder(12, 5, align=UP) - Pos(0, 0, -1) * Cylinder(9.5, 8, align=UP))
    lid -= face * Pos(-12, 0, -5) * Cylinder(9.5, 10, align=UP)
    return lid + lip


def nut_recess():
    """A nut recess at the foot of a wall: its rim runs up the hollow corner."""
    with BuildPart() as b:
        Box(50, 30, 10, align=UP)
        with Locations((-20, 0, 10)):
            Box(10, 30, 25, align=UP)
        fillet(b.edges().filter_by(Axis.Y).filter_by_position(Axis.X, -15.1, -14.9).filter_by_position(Axis.Z, 9.9, 10.1), 5.5)
        with BuildSketch(Plane.XY.offset(5)):
            with Locations((-9.8, 0)):
                Circle(4.3)
        extrude(amount=20, mode=Mode.SUBTRACT)
        with Locations((-9.8, 0, 0)):
            Cylinder(2.6, 40, mode=Mode.SUBTRACT)
    return b.part


def tabbed_disc():
    """Large arcs with a small bevel all round: each bevel is a single ring of facets."""
    with BuildPart() as b:
        with BuildSketch():
            Circle(77.5)
            with PolarLocations(82, 5):
                Rectangle(14, 26)
            Circle(18, mode=Mode.SUBTRACT)
        extrude(amount=3.25)
        chamfer(b.edges().filter_by(GeomType.LINE, reverse=True).filter_by(lambda e: e.radius > 70) + b.edges().filter_by(GeomType.LINE).filter_by(Axis.Z, reverse=True), 0.75)
    return b.part


def four_posts():
    """Four posts that do not form a grid: two mirror pairs share no plane."""
    with BuildPart() as b:
        Box(80, 70, 3, align=UP)
        for x, y in ((-14.2, -26.3), (13.7, -26.3), (28.9, 24.5), (-19.2, 25.8)):
            with Locations((x, y, 3)):
                Cylinder(2, 5, align=UP)
                Cylinder(1.3, 5, align=UP, mode=Mode.SUBTRACT)
    return b.part


def cut_posts():
    """A cover with two corner posts cut back by an S and by a free-form hollow. An oval hole in the
    end wall runs on into both of them, so that its mouth on the inside is ragged."""
    with BuildPart() as b:
        Box(60, 44, 30, align=UP)
        Box(56, 40, 28, align=UP, mode=Mode.SUBTRACT)
        with Locations((25.5, 17, 0)):
            Box(5, 6, 28, align=UP)
        with Locations((25.5, -15, 0)):
            Box(5, 10, 28, align=UP)
        with BuildSketch(Plane.XZ.offset(-20)):
            with BuildLine():                     # S: tangent to the post below, to the wall above
                a = RadiusArc((23, 8), (25.5, 14), 8.45)
                c = RadiusArc((25.5, 14), (28, 20), -8.45)
                Polyline((28, 20), (28, 28), (22, 28), (22, 8), (23, 8))
            make_face()
        extrude(amount=6, mode=Mode.SUBTRACT)
    cut = Pos(20, -8, 23) * scale(Sphere(1), by=(9, 11, 14))
    cut &= Pos(25.5, -15, 0) * Box(5, 10, 28, align=UP)
    hole = extrude(Plane.YZ.offset(22.5) * Pos(4, 15) * Ellipse(13, 7), 10)
    return b.part - cut - hole


def side_boss():
    """A round boss on the straight side of a block, a hair away from the next corner."""
    with BuildPart() as b:
        with BuildSketch():
            with BuildLine():
                Polyline((-30, 0), (13, 0), (13, -12), (30, -12), (30, 20), (-30, 20), (-30, 0))
            make_face()
            with Locations((5, 3)):
                Circle(8.5)
        extrude(amount=10)
        fillet(b.edges().filter_by_position(Axis.Z, 9.9, 10.1).filter_by_position(Axis.Y, -12.1, -11.9), 2)
    return b.part


def bevel_boss():
    """A coarsely meshed boss whose 30 degree bevel follows its wall smoothly enough to pass for a torus."""
    import manifold3d as md
    b = md.Manifold.cube([30, 20, 4])
    b += md.Manifold.revolve(md.CrossSection([[(0, 3.5), (5, 3.5), (5, 7), (4.42, 8), (0, 8)]]), 48).translate([15, 10, 0])
    return b - md.Manifold.cylinder(20, 1.6, 1.6, 48).translate([15, 10, -5])


def wide_bevel():
    """A fin whose curved front is bevelled over most of its thickness, more off the top than off the side."""
    with BuildPart() as b:
        with BuildSketch():
            with BuildLine() as l:
                Polyline((45, 25), (0, 25), (0, 18))
                Spline((0, 18), (12, 6), (28, 0), tangents=((0.6, -0.8), (1, 0)))
                Polyline((28, 0), (45, 0), (45, 25))
            make_face()
        extrude(amount=2.8)
        e = [x for x in b.edges().filter_by_position(Axis.Z, 2.79, 2.81) if x.center().Y < 20 and x.center().X < 44]
        chamfer(e, 2.4, 2.0)
    return b.part


def half_holes():
    """Small roundings on holes that are cut open by the side of the block."""
    with BuildPart() as b:
        Box(50, 30, 12, align=UP)
        with Locations((-12, 15, 0), (12, 15, 0), (0, -15, 0)):
            Cylinder(4, 40, mode=Mode.SUBTRACT)
        fillet([e for e in b.edges().filter_by(GeomType.CIRCLE) if e.center().Z > 11.9], 0.6)
        fillet(b.edges().filter_by(Axis.Z).filter_by_position(Axis.X, 24.9, 25.1), 5)
    return b.part


def notched_disc():
    """A disc with twelve notches and eight teeth of another ring on it: patterns, not one long outline."""
    with BuildPart() as b:
        Cylinder(40, 6, align=UP)
        with PolarLocations(39, 12):
            Box(8, 5, 6, align=UP, mode=Mode.SUBTRACT)
        with BuildSketch(Plane.XY.offset(6)):
            Circle(18)
            with PolarLocations(19, 8):
                Rectangle(8, 4)
            Circle(12, mode=Mode.SUBTRACT)
        extrude(amount=5)
    return b.part


def trimmed_bend():
    """A bent sheet, cut from above to an outline with trimmed corners and notches: several cuts in one sketch."""
    with BuildPart() as b:
        with BuildSketch(Plane.XZ):
            with BuildLine():
                Polyline((0, 0), (50, 0), (62, 10), (90, 10), (90, 13), (61, 13), (49, 3), (0, 3), close=True)
            make_face()
        extrude(amount=-60)
        with BuildSketch(Plane.XY.offset(-5)):
            with BuildLine():
                Polyline((-1, -1), (14, -1), (-1, 12), close=True)
            make_face()
            with BuildLine():
                Polyline((-1, 61), (20, 61), (-1, 45), close=True)
            make_face()
            with Locations((91, 0), (91, 60)):
                Rectangle(30, 24)
            with Locations((30, 60)):
                Rectangle(10, 16)
        extrude(amount=30, mode=Mode.SUBTRACT)
    return b.part


def turned_cone():
    """A V wheel whose rims carry different numbers of points: its facets fit no cone one by one."""
    import numpy as np
    from stl2f3d.mesh import Mesh
    ring = lambda r, z, n, t=0.0: np.c_[r * np.cos(t + np.arange(n) * 2 * np.pi / n), r * np.sin(t + np.arange(n) * 2 * np.pi / n), np.full(n, z)]
    R = [ring(4.15, -5.5, 90), ring(2.0, 0, 63, 0.01), ring(4.15, 5.5, 90)]
    V, F, at = np.vstack(R + [[[0, 0, -5.5], [0, 0, 5.5]]]), [], [0, 90, 153]
    ang = [np.arctan2(q[:, 1], q[:, 0]) % (2 * np.pi) for q in R]
    for a, b in ((0, 1), (1, 2)):                 # stitch two rings, always on to the nearer next point
        n, m, i, j = len(R[a]), len(R[b]), 0, 0
        while i < n or j < m:
            x = ang[a][(i + 1) % n] + 2 * np.pi * ((i + 1) // n) if i < n else 99
            y = ang[b][(j + 1) % m] + 2 * np.pi * ((j + 1) // m) if j < m else 99
            if x <= y:
                F.append((at[a] + i % n, at[a] + (i + 1) % n, at[b] + j % m))
                i += 1
            else:
                F.append((at[a] + i % n, at[b] + (j + 1) % m, at[b] + j % m))
                j += 1
    F += [((i + 1) % 90, i, 243) for i in range(90)] + [(153 + i, 153 + (i + 1) % 90, 244) for i in range(90)]
    m = Mesh(V, np.array(F))
    return m if m.volume > 0 else m.flipped()


def slanted_boss():
    """A bored boss square to a 30 degree face: its sketch belongs on a plane offset from that face."""
    with BuildPart() as b:
        with BuildSketch(Plane.XZ):
            Polygon((0, 0), (60, 0), (60, 10), (20, 10 + 40 * math.tan(math.radians(30))), (0, 10 + 40 * math.tan(math.radians(30))), align=None)
        extrude(amount=30, both=True)
        top = b.faces().filter_by(lambda f: 0.4 < f.normal_at().X < 0.6 and f.normal_at().Z > 0.5)[0]
        with BuildSketch(Plane(top.center(), x_dir=(0, 1, 0), z_dir=top.normal_at())):
            Circle(9)
        extrude(amount=12)
        with BuildSketch(Plane(top.center() + top.normal_at() * 12, x_dir=(0, 1, 0), z_dir=top.normal_at())):
            Circle(5)
        extrude(amount=-8, mode=Mode.SUBTRACT)
    return b.part


def roll_bar():
    """A round bar, slightly bowed and bent at one end, with a square tenon at either end and a hole across it."""
    path = Spline((0, 0, 0), (40, 3, 0), (80, 4, 0), (120, 0, 0), (140, -14, 0), tangents=[(1, 0.1, 0), (0.5, -1, 0)])
    bar = sweep(Plane(path @ 0, z_dir=path % 0) * Circle(4.5), path)
    for t, s in ((0, -1), (1, 1)):
        bar += Plane(path @ t, z_dir=(path % t) * s) * Pos(0, 0, 2) * Box(5, 5, 4.4)
    return bar - Pos(40, 3, 0) * Cylinder(1.2, 20)


def coarse(b):
    """As some programs save it: every point rounded, so that nothing lies exactly on its circle."""
    import numpy as np
    from stl2f3d.mesh import Mesh
    k = b.to_mesh64()
    return Mesh(np.round(np.asarray(k.vert_properties)[:, :3] / 0.003) * 0.003, np.asarray(k.tri_verts).astype(int))


def rod_end():
    """An eye with a bar, a hole through it that is rounded at both ends, and a bore. 24 flats to a circle."""
    import manifold3d as md
    import numpy as np
    t = np.linspace(0, np.pi / 2, 7)
    mouth = [(1.2 - 0.2 * np.sin(x), 0.2 - 0.2 * np.cos(x)) for x in t]           # radius, height
    tool = [(0, -1), (1.2, -1)] + mouth + [(r, 4.1 - z) for r, z in mouth[::-1]] + [(1.2, 5.1), (0, 5.1)]
    b = md.Manifold.cylinder(4.1, 2.25, 2.25, 48) + md.Manifold.cube([5.6, 4.0, 4.1]).translate([0, -2.0, 0])
    b -= md.CrossSection([np.array(tool)]).revolve(24)
    b -= md.Manifold.cylinder(3.4, 0.85, 0.85, 24).rotate([0, 90, 0]).translate([2.3, 0, 2.05])
    return coarse(b.translate([94.807, 99.2743, 0]))


def ribbed_knob():
    """A turned knob with seven ribs round it."""
    import manifold3d as md
    b = md.Manifold.cylinder(17, 4.8, 4.8, 48) - md.Manifold.cylinder(17, 2, 2, 24) - md.Manifold.cylinder(8, 3, 3, 24)
    for k in range(7):
        b += md.Manifold.cube([1.4, 1.6, 14.9], True).translate([4.6, 0, 8.5]).rotate([0, 0, 360 / 7 * k])
    return coarse(b.rotate([0, 90, 0]).translate([102.5, 111.671, 5.262]))


def spoked_ring():
    """A collar with five holes drilled towards its middle."""
    b = Cylinder(20, 12) - Cylinder(12, 12)
    for k in range(5):
        b -= Rot(0, 0, 72 * k + 11) * Pos(16, 0, 0) * Rot(0, 90, 0) * Cylinder(2, 10)
    return b


def open_hull():
    """The hull without its floor: a skin whose slices are open at the bottom, and a round post in it."""
    import manifold3d as md
    post = md.Manifold.cylinder(117, 3, 3, 48).translate([18, 13, 0])
    return (hull() + post) - md.Manifold.cube([60, 20, 130], True).translate([0, 0, 50])


def hull():
    """A hollow bow: five chines that run along curves, a skin 3 mm thick and a flat floor."""
    import manifold3d as md
    import numpy as np

    def body(d, lo, hi):
        base = np.array([(-40, 0), (40, 0), (48, 22), (0, 38), (-48, 22)], float)
        z = np.linspace(lo, hi, 60)
        size = lambda h: np.sqrt(1 - (h / 150.0) ** 2)
        V = []
        for h in z:
            q = md.CrossSection([base * [size(h), size(h) ** 1.3]]).offset(-d, md.JoinType.Miter, 4.0) if d else md.CrossSection([base * [size(h), size(h) ** 1.3]])
            P = np.asarray(max(q.to_polygons(), key=len), float)
            k = int(np.argmin(np.hypot(*(P - P[P[:, 1].argmin()] * 0 - [-40 * size(h), 0]).T)))
            V.append(np.c_[np.roll(P, -k, 0), np.full(5, h)])
        n, V = len(z), np.vstack(V)
        F = [w for i in range(n - 1) for j in range(5) for w in
             ((i * 5 + j, i * 5 + (j + 1) % 5, (i + 1) * 5 + (j + 1) % 5), (i * 5 + j, (i + 1) * 5 + (j + 1) % 5, (i + 1) * 5 + j))]
        F += [(0, j + 1, j) for j in range(1, 4)] + [((n - 1) * 5, (n - 1) * 5 + j, (n - 1) * 5 + j + 1) for j in range(1, 4)]
        return md.Manifold(md.Mesh64(vert_properties=V, tri_verts=np.array(F, np.uint64)))
    return body(0, 0, 120) - body(3, -1e-6, 116)


def impeller():
    """A turned hub with three blades that wind round it, their pitch growing."""
    import manifold3d as md
    import numpy as np

    def blade(t0):
        n, k = 90, 9
        th = np.linspace(0, 1.9, n)
        h = 6 + 9 * th + 3.2 * th ** 2
        r = np.linspace(6, 22, k)
        V = []
        for a, z in zip(th, h):
            for s in (-0.8, 0.8):
                V.append(np.c_[r * np.cos(a + t0), r * np.sin(a + t0), np.full(k, z + s)])
        V = np.vstack(V)
        q = lambda i, s, j: (i * 2 + s) * k + j
        F = []
        for i in range(n - 1):
            for j in range(k - 1):
                F += [(q(i, 1, j), q(i, 1, j + 1), q(i + 1, 1, j + 1)), (q(i, 1, j), q(i + 1, 1, j + 1), q(i + 1, 1, j)),
                      (q(i, 0, j), q(i + 1, 0, j + 1), q(i, 0, j + 1)), (q(i, 0, j), q(i + 1, 0, j), q(i + 1, 0, j + 1))]
            for j, w in ((0, 1), (k - 1, -1)):
                a, b, c, d = q(i, 0, j), q(i, 1, j), q(i + 1, 1, j), q(i + 1, 0, j)
                F += [(a, b, c)[::w], (a, c, d)[::w]]
        for i, w in ((0, 1), (n - 1, -1)):
            for j in range(k - 1):
                a, b, c, d = q(i, 0, j), q(i, 0, j + 1), q(i, 1, j + 1), q(i, 1, j)
                F += [(a, b, c)[::w], (a, c, d)[::w]]
        m = md.Manifold(md.Mesh64(vert_properties=V, tri_verts=np.array(F, np.uint64)))
        return m if m.volume() > 0 else md.Manifold(md.Mesh64(vert_properties=V, tri_verts=np.array(F, np.uint64)[:, ::-1].copy()))
    hub = md.Manifold.cylinder(40, 9, 7, 160)
    out = hub
    for i in range(3):
        out = out + blade(i * 2 * np.pi / 3)
    return out - md.Manifold.cylinder(50, 2.5, 2.5, 80).translate([0, 0, -5])


def finned_plate():
    """A plate with two fins: one outline pulled through, the fin tops cut from the side along an arc, and
    fillets at the foot of the fins whose radius grows from 0.5 to 3.5 mm."""
    import manifold3d as md
    import numpy as np

    def outline(r):
        lean = np.array([2.0, 14.0]) / np.hypot(2, 14)           # the fins lean outwards
        out = [(-15, 0), (15, 0), (17, 14), (15.5, 14)]
        for side in (1, -1):
            foot, up, flat = np.array([13.5 * side, 2.0]), lean * [side, 1], np.array([-side, 0.0])
            half = np.arccos(up @ flat) / 2
            t, mid = r / np.tan(half), (up + flat) / np.linalg.norm(up + flat)
            c = foot + mid * r / np.sin(half)
            a0, a1 = (np.arctan2(*(foot + d * t - c)[::-1]) for d in ((up, flat) if side > 0 else (flat, up)))
            a1 = a0 + (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
            out += [tuple(c + r * np.array([np.cos(w), np.sin(w)])) for w in np.linspace(a0, a1, 17)]
        return np.array(out + [(-15.5, 14), (-17, 14)])
    y = np.linspace(0, 32, 65)
    P = [outline(0.5 + 3.0 * w / 32) for w in y]
    k, n = len(P[0]), len(P)
    V = np.vstack([np.c_[q[:, 0], np.full(k, w), q[:, 1]] for q, w in zip(P, y)])
    F = [w for i in range(n - 1) for j in range(k) for w in
         ((i * k + j, (i + 1) * k + (j + 1) % k, i * k + (j + 1) % k), (i * k + j, (i + 1) * k + j, (i + 1) * k + (j + 1) % k))]
    for i, w in ((0, 1), (n - 1, -1)):
        F += [tuple(q[::w]) for q in np.asarray(md.triangulate([P[i]])) + i * k]
    b = md.Manifold(md.Mesh64(vert_properties=V, tri_verts=np.array(F, np.uint64)))
    c = np.array([44.0, -28.0])
    r = np.hypot(*(np.array([0.0, 4.0]) - c))
    a = np.linspace(np.arctan2(4 + 28, -44), np.arctan2(np.sqrt(r * r - 144), -12), 60)
    arc = [tuple(c + r * np.array([np.cos(w), np.sin(w)])) for w in a]
    cut = md.Manifold.extrude(md.CrossSection([np.array(arc + [(40, 40), (-5, 40), (-5, 4)])]), 60).transform(
        np.array([[0, 0, 1, -30], [1, 0, 0, 0], [0, 1, 0, 0]], float))
    return b - cut


def pair():
    """Left and right hand brackets in one file, the right one with an extra hole, and a plain copy of the left."""
    with BuildPart() as b:
        Box(40, 24, 5, align=(Align.MIN, Align.MIN, Align.MIN))
        Box(5, 24, 30, align=(Align.MIN, Align.MIN, Align.MIN))
        with Locations((28, 8, 5)):
            Hole(3)
        fillet(b.edges().filter_by(Axis.Z).filter_by_position(Axis.X, 39.9, 40.1), 4)
        with BuildSketch(Plane.YZ):
            with Locations((6, 20)):
                Rectangle(4, 9)
        extrude(amount=5, mode=Mode.SUBTRACT)
    left = b.part
    right = Pos(0, 60, 0) * mirror(left, Plane.XZ)
    right = right - Pos(14, 48, 0) * Cylinder(2, 20)
    return Compound([left, right, Pos(50, 0, 0) * left])


PARTS = [pair, finned_plate, notched_disc, trimmed_bend, turned_cone, slanted_boss, hull, open_hull, roll_bar, rod_end, ribbed_knob, spoked_ring, impeller, bevel_boss, wide_bevel, half_holes, cut_posts, side_boss, sloped_lid, nut_recess, tabbed_disc, four_posts, partial_revolve, sweep_rect, sweep_up, sweep_spline, hose, moulding, loft_round, loft_three, mirrored, coil_square, web, lettering,
         torus_ring, path_holes, drafted_sides, full_round, twisted]

if __name__ == "__main__":
    import json
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parts")
    for f in PARTS if len(sys.argv) < 2 else [g for g in PARTS if g.__name__ in sys.argv[1:]]:
        try:
            s = f()
            if hasattr(s, "twin"):
                from stl2f3d.mesh import write_stl
                write_stl(os.path.join(out, f.__name__ + ".stl"), s.V, s.F)
                print(f.__name__, round(s.volume, 2), "mesh")
                continue
            if hasattr(s, "to_mesh64"):
                from stl2f3d.mesh import write_stl
                k = s.to_mesh64()
                write_stl(os.path.join(out, f.__name__ + ".stl"), k.vert_properties[:, :3], k.tri_verts)
                print(f.__name__, round(s.volume(), 2), "mesh")
                continue
            fine = f in (cut_posts, wide_bevel)               # coarse meshes of scaled spheres are far off the surface
            export_stl(s, os.path.join(out, f.__name__ + ".stl"), tolerance=0.003 if fine else 0.02, angular_tolerance=0.05 if fine else 0.2)
            print(f.__name__, round(s.volume, 2), "solids", len(s.solids()), "valid", s.is_valid)
        except Exception as e:
            print(f.__name__, "ERROR", type(e).__name__, str(e)[:160])
