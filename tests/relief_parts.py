"""Test parts whose skin repeats all the way round: knurls and treads. Run it to write them into tests/parts."""
import os
import numpy as np
import manifold3d as md

HERE = os.path.dirname(os.path.abspath(__file__))


def star(r, n, deep, wide):
    """A circle with n V-notches: outline with exact corners, and the round between them in fine steps"""
    P = []
    for i in range(n):
        c = 2 * np.pi * i / n
        h = np.arcsin(wide / 2 / r)
        P += [(r * np.cos(c - h), r * np.sin(c - h)), ((r - deep) * np.cos(c), (r - deep) * np.sin(c))]
        P += [(r * np.cos(w), r * np.sin(w)) for w in np.linspace(c + h, c + 2 * np.pi / n - h, 4)[:-1]]
    return md.CrossSection([np.array(P)])


def ring(profile, seg=180):
    """A body of revolution about z from (r, z) points"""
    return md.CrossSection([np.array(profile, float)]).revolve(seg)


def knurl_straight():
    band = star(10, 40, 0.6, 1.0).extrude(8).translate((0, 0, 2))
    return band + ring([(0, 0), (9, 0), (10, 1), (10, 2), (0, 2)]) + ring([(0, 10), (10, 10), (10, 11), (9, 12), (0, 12)]) + md.Manifold.cylinder(20, 4, 4, 96)


def knurl_diamond(n=30, h=14.0, lean=30.0):
    turn = np.degrees(np.tan(np.radians(lean)) * h / 10)
    a, b = (star(10, n, 0.7, 1.2).extrude(h, 48, w) for w in (turn, -turn))
    return (a ^ b) - md.Manifold.cylinder(h, 3, 3, 72) + ring([(3, h), (6, h), (6, h + 5), (3, h + 5)])


def crown(R=30.0, r=7.0, wide=16.0):
    """Section of a tyre: a round crown, flat sides, a bore"""
    w = np.radians(np.linspace(-75, 75, 25))
    a = wide / 2 / np.sin(np.radians(75))
    P = [(R - a * np.cos(np.radians(0)) + a * np.cos(t), a * np.sin(t)) for t in w]
    return [(20.0, -wide / 2)] + P + [(20.0, wide / 2)]


def tyre_blocks(n=36):
    """Two staggered rows of blocks on a round crown"""
    body = ring(crown())
    one = lambda z, tilt, turn: md.Manifold.cube((6, 2.6, 3.4), True).translate((29.0, 0, 0)).rotate((0, tilt, 0)).translate((0, 0, z)).rotate((0, 0, turn))
    blocks = [one(z, tilt, 360 / n * (i + s)) for i in range(n) for z, tilt, s in ((3.0, -3, 0.0), (-3.0, 3, 0.5))]
    return md.Manifold.batch_boolean([body] + blocks, md.OpType.Add)


def tyre_chevron(n=24):
    """Lugs in the shape of a V, pointing the way the wheel turns, on a flat crown"""
    body = ring([(18, -8), (28, -8), (30, -6), (30, 6), (28, 8), (18, 8)])
    vee = md.CrossSection([np.array([(-1.2, 0.0), (1.2, 0.0), (4.2, 6.0), (1.8, 6.0)], float)])
    vee = vee + vee.mirror((0, 1))
    lug = vee.extrude(5).rotate((0, 90, 0)).rotate((90, 0, 0)).translate((27, 0, 0))
    lug = md.Manifold(lug.to_mesh())
    lugs = [lug.rotate((0, 0, 360 / n * i)) for i in range(n)]
    return md.Manifold.batch_boolean([body] + lugs, md.OpType.Add)


PARTS = dict(knurl_straight=knurl_straight, knurl_diamond=knurl_diamond, tyre_blocks=tyre_blocks, tyre_chevron=tyre_chevron)


def save(name, solid):
    g = solid.to_mesh64()
    V, F = np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int)
    T = np.zeros(len(F), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    T["v"] = V[F]
    with open(os.path.join(HERE, "parts", name + ".stl"), "wb") as f:
        f.write(b" " * 80 + np.uint32(len(F)).tobytes() + T.tobytes())


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "parts"), exist_ok=True)
    for name, make in PARTS.items():
        solid = make()
        save(name, solid)
        print(name, "volume %.1f" % solid.volume(), "triangles", solid.num_tri(), "pieces", len(solid.decompose()))
