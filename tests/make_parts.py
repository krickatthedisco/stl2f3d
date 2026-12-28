"""Ground-truth CAD parts -> STL. Run: python tests/make_parts.py [outdir]"""
import json, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from build123d import *

HERE = os.path.dirname(os.path.abspath(__file__))


def vert(p):
    return p.edges().filter_by(Axis.Z)


def plate():
    p = Box(80, 50, 10, align=(Align.CENTER, Align.CENTER, Align.MIN))
    p = fillet(vert(p), 6)
    p = chamfer(p.faces().sort_by(Axis.Z)[-1].edges(), 1)
    for x in (-30, 30):
        for y in (-15, 15):
            p -= Pos(x, y, 5) * Cylinder(2.75, 20)
            p -= Pos(x, y, 10) * Cylinder(5, 10)
    return p - Pos(0, 0, 5) * Cylinder(9, 30)


def bracket():
    p = Box(60, 40, 8, align=(Align.MIN, Align.CENTER, Align.MIN))
    p += Box(8, 40, 50, align=(Align.MIN, Align.CENTER, Align.MIN))
    e = [e for e in p.edges().filter_by(Axis.Y) if abs(e.center().X - 8) < .01 and abs(e.center().Z - 8) < .01]
    p = fillet(e, 5)
    for y in (-12, 12):
        p -= Pos(45, y, 4) * Cylinder(3.3, 30)
        p -= Pos(4, y, 35) * Rot(0, 90, 0) * Cylinder(3.3, 30)
    return p


def flange():
    p = Cylinder(40, 10, align=(Align.CENTER, Align.CENTER, Align.MIN))
    p += Cylinder(18, 35, align=(Align.CENTER, Align.CENTER, Align.MIN))
    e = [e for e in p.edges().filter_by(GeomType.CIRCLE) if abs(e.radius - 18) < .01 and abs(e.center().Z - 10) < .01]
    p = fillet(e, 4)
    p -= Cylinder(10, 200)
    for i in range(6):
        a = math.radians(60 * i)
        p -= Pos(30 * math.cos(a), 30 * math.sin(a), 0) * Cylinder(3.5, 60)
    return p


def shaft():
    with BuildPart() as b:
        with BuildSketch(Plane.XZ):
            with BuildLine():
                Polyline((0, 0), (9, 0), (10, 1), (10, 20), (15, 20), (15, 45), (13, 45), (13, 48), (15, 48),
                         (15, 60), (8, 75), (8, 90), (0, 90), (0, 0))
            make_face()
        revolve(axis=Axis.Z)
    return b.part


def pocket_box():
    p = Box(70, 50, 25, align=(Align.CENTER, Align.CENTER, Align.MIN))
    p = fillet(p.edges(), 3)
    q = Pos(0, 0, 5) * Box(54, 34, 40, align=(Align.CENTER, Align.CENTER, Align.MIN))
    p -= fillet(vert(q), 5)
    p += Pos(10, 0, 5) * Cylinder(6, 12, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p - Pos(10, 0, 9) * Cylinder(2, 20, align=(Align.CENTER, Align.CENTER, Align.MIN))


def cross_tube():
    p = Cylinder(20, 60) - Cylinder(14, 100)
    p -= Pos(0, 0, 10) * Rot(0, 90, 0) * Cylinder(5, 100)
    return p - Pos(0, -20, -15) * Box(12, 30, 10)


def drafted():
    with BuildPart() as b:
        with BuildSketch():
            Rectangle(40, 30)
        extrude(amount=20, taper=10)
    return b.part


def hopper():
    a = Rectangle(40, 30).face()
    b = (Pos(3, 0, 25) * Rectangle(20, 20)).face()
    return loft([a, b])


def grooves():
    p = Box(60, 60, 20, align=(Align.CENTER, Align.CENTER, Align.MIN))
    p -= Pos(0, 0, 20) * Box(100, 10, 16)
    return p - Pos(15, 0, 20) * Box(8, 100, 8)


def tilted():
    return Pos(7, -4, 12) * Rot(23, 31, 12) * plate()


def slots():
    p = Box(90, 40, 12, align=(Align.CENTER, Align.CENTER, Align.MIN))
    p -= extrude(Pos(0, 10, 12) * SlotOverall(50, 10), -5)
    for x in (-30, 0, 30):
        p -= Pos(x, -10, 0) * Cylinder(2.5, 60)
        p -= Pos(x, -10, 12 - 2.5) * Cone(2.5, 5.0, 2.5, align=(Align.CENTER, Align.CENTER, Align.MIN))
    p -= Pos(-38, 10, 4) * Cylinder(3, 20, align=(Align.CENTER, Align.CENTER, Align.MIN))
    h = 3 / math.tan(math.radians(59))
    return p - Pos(-38, 10, 4 - h) * Cone(0, 3, h, align=(Align.CENTER, Align.CENTER, Align.MIN))


def wedge_mount():
    with BuildPart() as b:
        with BuildSketch(Plane.XZ):
            Polygon((0, 0), (70, 0), (70, 12), (30, 40), (0, 40), align=None)
        extrude(amount=30, both=True)
    d = Plane((50, 0, 26), z_dir=Vector(28, 0, 40))
    return b.part - d * Cylinder(6, 24)


def shell_box():
    p = Box(60, 40, 30, align=(Align.CENTER, Align.CENTER, Align.MIN))
    p = fillet(vert(p), 6)
    return offset(p, -2, openings=p.faces().sort_by(Axis.Z)[-1])


def ribbed():
    p = Box(60, 50, 6, align=(Align.MIN, Align.CENTER, Align.MIN))
    p += Box(6, 50, 40, align=(Align.MIN, Align.CENTER, Align.MIN))
    for y in (-15, 15):
        tri = Plane.XZ.offset(-y - 2) * Polygon((6, 6), (40, 6), (6, 32), align=None)
        p += extrude(tri, 4)
    return p


def pipe():
    path = Polyline((0, 0, 0), (0, 0, 30), (40, 0, 30), (40, 35, 30))
    path = FilletPolyline((0, 0, 0), (0, 0, 30), (40, 0, 30), (40, 35, 30), radius=10)
    a = sweep(Plane.XY * Circle(5), path=path)
    return a - sweep(Plane.XY * Circle(3.5), path=path)


def elbow():
    return revolve(Plane.XZ * Pos(30, 0) * Rectangle(12, 8), Axis.Z, 110)


def heatsink():
    p = Box(80, 40, 5, align=(Align.CENTER, Align.CENTER, Align.MIN))
    for i in range(8):
        p += Pos(-35 + 10 * i, 0, 5) * Box(3, 30, 15, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p


def vent():
    p = Cylinder(40, 4, align=(Align.CENTER, Align.CENTER, Align.MIN))
    for i in range(8):
        p -= Rot(0, 0, 45 * i) * Pos(25, 0, 0) * extrude(SlotOverall(20, 5), 10)
    return p


def turned_handle():
    with BuildPart() as b:
        with BuildSketch(Plane.XZ):
            with BuildLine():
                l = Line((0, 0), (8, 0))
                ThreePointArc((8, 0), (12, 15), (7, 30))
                Line((7, 30), (7, 40))
                ThreePointArc((7, 40), (7 * math.sqrt(.5), 40 + 7 * math.sqrt(.5)), (0, 47))
                Line((0, 47), (0, 0))
            make_face()
        revolve(axis=Axis.Z)
    return b.part


def spring():
    return sweep(Plane(Vector(12, 0, 0), x_dir=(1, 0, 0), z_dir=(0, 1, 0)) * Circle(1.5),
                 path=Edge.make_helix(6, 30, 12), is_frenet=True)


def _thread_mesh(r_root, r_crest, pitch, z0, z1, left=False, n=48):
    """Exact screw surface, trimmed flat at both ends."""
    import numpy as np, manifold3d as md
    s = [0, pitch / 8, pitch / 2, pitch * 5 / 8]                    # crest flat, flank, root flat, flank
    r = [r_crest, r_crest, r_root, r_root]
    t0, turns = z0 - 2 * pitch, int((z1 - z0) / pitch) + 5
    V, F = [], []
    m = 4 * turns + 1
    for i in range(n):
        a = 2 * math.pi * i / n
        for k in range(m):
            z = t0 + (k // 4) * pitch + s[k % 4] + pitch * i / n
            V.append((r[k % 4] * math.cos(a), (-1 if left else 1) * r[k % 4] * math.sin(a), z))
    for i in range(n):
        j, sh = (i + 1) % n, (4 if i == n - 1 else 0)
        for k in range(m - 1):
            a, b, c, d = i * m + k, i * m + k + 1, j * m + k - sh, j * m + k + 1 - sh
            if k - sh < 0:
                continue
            F += [(a, c, d), (a, d, b)]
    V, F = np.array(V), np.array(F)
    # close top and bottom with fans along the open boundary
    E = {(a, b) for f in F.tolist() for a, b in zip(f, f[1:] + f[:1])}
    nxt = {b: a for a, b in E if (b, a) not in E}
    while nxt:
        a = next(iter(nxt))
        ring = [a]
        while nxt.get(ring[-1]) not in (None, ring[0]):
            ring.append(nxt[ring[-1]])
        for q in ring:
            nxt.pop(q, None)
        V = np.vstack([V, [0, 0, V[ring][:, 2].mean()]])
        F = np.vstack([F, [(ring[i], ring[(i + 1) % len(ring)], len(V) - 1) for i in range(len(ring))]])
    used, inv = np.unique(F, return_inverse=True)
    V, F = V[used], inv.reshape(-1, 3)
    if left:
        F = F[:, ::-1]
    return md.Manifold(md.Mesh64(vert_properties=V, tri_verts=F.astype(np.uint64)))


def _cyl(r, z0, z1, n=48):
    import manifold3d as md
    return md.Manifold.cylinder(z1 - z0, r, r, n).translate([0, 0, z0])


def bolt():
    """M10x1.5-like rod: threaded 0..30, hex head 30..37."""
    import manifold3d as md
    t = _thread_mesh(4.08, 5.0, 1.5, 0, 30) ^ _cyl(9, 0, 30)
    return t + md.Manifold.cylinder(7, 9.24, 9.24, 6).translate([0, 0, 30])


def inch_bolt():
    """3/8-16 UNC rod with a hex head."""
    import manifold3d as md
    p, r = 25.4 / 16, 25.4 * .375 / 2
    t = _thread_mesh(r - 0.6134 * p, r, p, 0, 25) ^ _cyl(9, 0, 25)
    return t + md.Manifold.cylinder(6, 8.2, 8.2, 6).translate([0, 0, 25])


def nut():
    """Left-hand threaded through hole in a block."""
    import manifold3d as md
    t = _thread_mesh(4.08, 5.0, 1.5, 0, 12, left=True) ^ _cyl(9, -1, 13)
    return md.Manifold.cube([24, 24, 12]).translate([-12, -12, 0]) - t


def stator():
    """Repeated pockets with their own corner fillets."""
    p = Cylinder(50, 6, align=(Align.CENTER, Align.CENTER, Align.MIN))
    q = fillet(vert(Pos(32, 0, 2) * Box(18, 14, 10, align=(Align.CENTER, Align.CENTER, Align.MIN))), 2.5)
    for i in range(6):
        p -= Rot(0, 0, 60 * i) * q
    return p


def fan_slots():
    """Slots over part of a circle, and a row of stepped bosses (a repeated group)."""
    p = Box(120, 90, 5, align=(Align.CENTER, Align.CENTER, Align.MIN))
    for i in range(5):
        p -= Pos(-10, -30, 0) * Rot(0, 0, 30 + 25 * i) * Pos(45, 0, 0) * extrude(SlotOverall(20, 5), 10)
    for i in range(4):
        p += Pos(-45 + 30 * i, -34, 5) * Box(14, 10, 4, align=(Align.CENTER, Align.CENTER, Align.MIN))
        p += Pos(-45 + 30 * i, -34, 9) * Box(8, 5, 3, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p


def curvy():
    """Spline-sided web with rounded edges and a spline window."""
    with BuildPart() as b:
        with BuildSketch(Plane.XZ):
            with BuildLine():
                Spline([(0, 30), (25, 22), (50, 26), (80, 18)])
                Polyline((80, 18), (80, 0), (0, 0), (0, 30))
            make_face()
        extrude(amount=12)
        fillet(b.edges().filter_by(GeomType.BSPLINE), 2)
    return b.part


def oval_window():
    """Elliptical window, rounded on both sides."""
    p = Box(60, 30, 12, align=(Align.CENTER, Align.CENTER, Align.MIN))
    p -= extrude(Pos(4, 1) * Ellipse(20, 7), 12)
    return fillet(p.edges().filter_by(GeomType.ELLIPSE), 2)


def rim_hole():
    """Counterbore and screw hole whose rims run onto the fillets beside them."""
    p = Box(40, 16, 14, align=(Align.CENTER, Align.CENTER, Align.MIN))
    p = fillet(p.edges().filter_by(Axis.X), 2)
    p -= Pos(-9, 0, 0) * Cylinder(3, 14, align=(Align.CENTER, Align.CENTER, Align.MIN))
    p -= Pos(-9, 0, 9) * Cylinder(6.5, 5, align=(Align.CENTER, Align.CENTER, Align.MIN))
    p -= Pos(10, 2.5, 0) * Cylinder(3.8, 14, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p


def jaws():
    """Three clutch jaws with a turned bevel, on a flange with a bevelled rim and a through bore."""
    al = (Align.CENTER, Align.CENTER, Align.MIN)
    p = chamfer(Cylinder(18, 3, align=al).edges().sort_by(Axis.Z)[-1], 1.2)
    q = Pos(0, 0, 3) * chamfer(Cylinder(9, 8, align=al).edges().sort_by(Axis.Z)[-1], 1.8)
    for i in range(3):
        q -= Rot(0, 0, 120 * i) * Pos(5, 0, 7) * Box(12, 7, 5, align=al)
    return p + q - Cylinder(4, 20, align=al)


def tongue():
    """R2 between a straight side and an R10 arc, and an R5.5 over nearly the whole thickness."""
    with BuildPart() as b:
        with BuildSketch(Plane.YZ):
            with BuildLine():
                Polyline((0, 0), (0, 20), (30, 20), (30, 10), (10, 10))
                Line((10, 10), (10, 0))
                RadiusArc((10, 0), (0, -10), 10)
                Line((0, -10), (0, 0))
            make_face()
        extrude(amount=6)
    p = b.part
    corner = [e for e in p.edges().filter_by(Axis.X) if abs(e.center().Y) < .01 and abs(e.center().Z + 10) < .01]
    p = fillet(corner, 2)
    end = [e for e in p.edges().filter_by(Axis.Z) if abs(e.center().Y - 30) < .01 and abs(e.center().X - 6) < .01]
    return fillet(end, 5.5)


def side_arm():
    """A plate with a flared arm that is drawn from another side."""
    al = (Align.CENTER, Align.CENTER, Align.MIN)
    p = Box(50, 24, 6, align=al) - Pos(-10, 0, 0) * Cylinder(5, 6, align=al)
    with BuildPart() as b:
        with BuildSketch(Plane.YZ.offset(12)):
            with BuildLine():
                Polyline((-8, 6), (8, 6), (8, 7))
                RadiusArc((8, 7), (4, 11), 4)
                Polyline((4, 11), (4, 18), (-4, 18), (-4, 11))
                RadiusArc((-4, 11), (-8, 7), 4)
                Line((-8, 7), (-8, 6))
            make_face()
        extrude(amount=5)
    return p + b.part


MESH_PARTS = [bolt, inch_bolt, nut]
PARTS = [shell_box, ribbed, pipe, elbow, heatsink, vent, turned_handle, spring, stator, fan_slots, curvy, oval_window, rim_hole, jaws, tongue, side_arm, plate, bracket, flange, shaft, pocket_box, cross_tube, drafted, hopper, grooves, tilted, slots, wedge_mount]

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "parts")
    os.makedirs(out, exist_ok=True)
    truth = {}
    for f in PARTS:
        s = f()
        export_stl(s, os.path.join(out, f.__name__ + ".stl"), tolerance=0.02, angular_tolerance=0.2)
        truth[f.__name__] = dict(volume=s.volume, area=s.area)
        print(f.__name__, round(s.volume, 2), "solids", len(s.solids()))
    from stl2f3d.mesh import write_stl
    for f in MESH_PARTS:
        g = f()
        k = g.to_mesh64()
        write_stl(os.path.join(out, f.__name__ + ".stl"), k.vert_properties[:, :3], k.tri_verts)
        print(f.__name__, round(g.volume(), 2), "triangles", len(k.tri_verts), g.status())
        truth[f.__name__] = dict(volume=g.volume(), area=g.surface_area())
    json.dump(truth, open(os.path.join(out, "truth.json"), "w"), indent=1)
