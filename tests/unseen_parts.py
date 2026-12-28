"""Held-out parts: written after the recogniser, first run without tuning."""
import math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from build123d import *
LO = (Align.CENTER, Align.CENTER, Align.MIN)


def enclosure():
    p = fillet(Box(90, 60, 28, align=LO).edges().filter_by(Axis.Z), 4)
    p -= Pos(0, 0, 2.5) * fillet(Box(85, 55, 40, align=LO).edges().filter_by(Axis.Z), 1.5)
    for x in (-36, 36):
        for y in (-21, 21):
            p += Pos(x, y, 2.5) * Cylinder(3.5, 18, align=LO)
            p -= Pos(x, y, 6) * Cylinder(1.25, 30, align=LO)
    p -= Pos(45, 0, 14) * Box(10, 16, 8)
    return p - Pos(-45, 10, 14) * Rot(0, 90, 0) * Cylinder(4, 20)


def pulley():
    with BuildPart() as b:
        with BuildSketch(Plane.XZ):
            Polygon((4, 0), (30, 0), (30, 3), (24, 6), (24, 10), (30, 13), (30, 16), (4, 16), align=None)
        revolve(axis=Axis.Z)
    p = b.part
    for i in range(5):
        p -= Rot(0, 0, 72 * i) * Pos(15, 0, 0) * Cylinder(4, 60)
    return p - Pos(4.5, 0, 8) * Box(3, 2.5, 30)


def gear_like():
    p = Cylinder(20, 8, align=LO)
    for i in range(18):
        p += Rot(0, 0, 20 * i) * Pos(20.5, 0, 0) * Box(5, 3, 8, align=LO)
    return p - Cylinder(5, 40)


def clevis():
    p = Box(50, 30, 30, align=LO)
    p = fillet(p.edges().filter_by(Axis.Y).sort_by(Axis.X)[-2:], 14.9)
    p -= Pos(18, 0, 15) * Box(46, 12, 40)
    p -= Pos(10, 0, 15) * Rot(90, 0, 0) * Cylinder(5, 60)
    return p - Pos(-25, 0, 15) * Rot(0, 90, 0) * Cylinder(4, 24)


def knob():
    p = fillet(Cylinder(15, 12, align=LO).edges().sort_by(Axis.Z)[-1], 3)
    for i in range(12):
        p -= Rot(0, 0, 30 * i) * Pos(16, 0, 0) * Cylinder(2.2, 60)
    return p - Cylinder(3, 9, align=LO)


def bearing_block():
    p = Box(80, 24, 12, align=LO)
    p += Pos(0, 0, 30) * Rot(90, 0, 0) * Cylinder(18, 24)
    p += Pos(0, 0, 12) * Box(36, 24, 18, align=LO)
    p -= Pos(0, 0, 30) * Rot(90, 0, 0) * Cylinder(11, 60)
    for x in (-30, 30):
        p -= Pos(x, 0, 0) * extrude(SlotOverall(12, 6.6), 40)
    return p


def y_pipe():
    p = Cylinder(10, 60) + Pos(0, 0, 0) * Rot(0, 50, 0) * Cylinder(7, 35, align=LO)
    return p - Cylinder(8, 80) - Rot(0, 50, 0) * Cylinder(5, 50, align=LO)


def dome():
    return Cylinder(20, 10, align=LO) + Pos(0, 0, 10) * (Sphere(20) - Pos(0, 0, -20) * Box(60, 60, 40)) - Cylinder(3, 100)


def wave():
    with BuildPart() as b:
        with BuildSketch(Plane.XZ):
            with BuildLine():
                Spline([(0, 10), (15, 16), (30, 7), (45, 14), (60, 10)])
                Polyline((60, 10), (60, 0), (0, 0), (0, 10))
            make_face()
        extrude(amount=20)
    return b.part


def blob():
    import manifold3d as md, numpy as np
    s = md.Manifold.sphere(20, 64)
    return s.warp(lambda v: (v[0] * (1 + .2 * math.sin(v[2] / 5)), v[1] * (1 + .15 * math.cos(v[0] / 6)), v[2]))


PARTS = [enclosure, pulley, gear_like, clevis, knob, bearing_block, y_pipe, dome, wave, blob]
if __name__ == "__main__":
    from stl2f3d.mesh import write_stl
    for f in PARTS:
        if sys.argv[1:] and f.__name__ not in sys.argv[1:]:
            continue
        s, o = f(), os.path.join(os.path.dirname(os.path.abspath(__file__)), "parts", f.__name__ + ".stl")
        if f is blob:
            k = s.to_mesh64(); write_stl(o, k.vert_properties[:, :3], k.tri_verts)
        else:
            export_stl(s, o, tolerance=0.02, angular_tolerance=0.2)
