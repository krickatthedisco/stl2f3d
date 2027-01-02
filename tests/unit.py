"""Quick checks of what needs neither CAD nor Fusion: reading files, meshes, handing meshes to workers, gears, the order
in which histories are tried. Run: python tests/unit.py"""
import argparse, io, os, pickle, subprocess, sys, tempfile, time, zipfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import manifold3d as md
from stl2f3d import cli, mesh, threemf, toothed, unrounded, verify

CUBE = md.Manifold.cube((10, 10, 10))
raises = lambda kind, f, *a: _raises(kind, f, *a)


def _raises(kind, f, *a):
    try:
        f(*a)
    except kind:
        return True
    raise AssertionError("%s did not raise %s" % (f.__name__, kind.__name__))


def of(b):
    g = b.to_mesh64()
    return mesh.Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))


def temp(data, end):
    fd, p = tempfile.mkstemp(end)
    os.write(fd, data)
    os.close(fd)
    return p


def test_ascii_stl():
    T = CUBE.to_mesh64()
    V = np.asarray(T.vert_properties)[:, :3][np.asarray(T.tri_verts).astype(int)]
    text = "solid x\n" + "".join("facet normal 0 0 0\nouter loop\n" + "".join("vertex %g %.3e %g\n" % tuple(p) for p in t) + "endloop\nendfacet\n" for t in V) + "endsolid x\n"
    p, bad = temp(text.encode(), ".stl"), temp(text.replace("1.000e+01", "aaa").encode(), ".stl")
    assert abs(mesh.load(p)[0].volume - 1000) < 1e-6
    raises(mesh.MeshError, mesh.load, bad)
    os.remove(p), os.remove(bad)


def test_open_mesh():
    m = of(CUBE)
    hole = mesh.Mesh(m.V, m.F[1:])
    assert (hole.twin < 0).sum() == 3 and (m.twin >= 0).all()
    V = np.vstack([m.V, m.V[0]])                  # a point twice: an edge of no length
    mesh._fix_t_junctions(V, np.vstack([m.F[1:], [[0, len(V) - 1, 1]]]), 1e-3)


def test_cut_open_mesh():
    m = of(CUBE)
    side = np.nonzero(np.abs(m.N[:, 2]) < 0.5)[0][0]
    hole = mesh.Mesh(m.V, np.delete(m.F, side, axis=0), np.zeros(len(m.F) - 1, int))
    raises(mesh.MeshError, mesh.section, hole, np.zeros(3), np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 5.0)


def test_to_a_worker():
    """What is kept on the side of a mesh must not get in the way when it goes to another process"""
    m, N = of(CUBE - md.Manifold.cube((4, 4, 12)).translate((3, 3, -1))), of(CUBE)
    unrounded.add([], m, N, 1e-3)
    verify.closest(np.random.default_rng(0).random((3000, 3)) * 12, m)
    q = pickle.loads(pickle.dumps(m))
    assert np.array_equal(q.V, m.V) and np.array_equal(q.F, m.F)
    assert np.allclose(verify.closest(m.V + 0.1, q)[0], verify.closest(m.V + 0.1, m)[0])


def test_distances():
    """The quick way through short pieces gives the same distances as looking at every triangle"""
    b = md.Manifold.cylinder(80, 5, 5, 200) + md.Manifold.cube((60, 3, 3))
    m, rng = of(b), np.random.default_rng(1)
    P = rng.random((2500, 3)) * [70, 14, 90] - [6, 6, 5]
    d, who = verify.closest(P, m)
    T = m.V[m.F]
    slow = np.array([verify._exact(np.repeat(p[None], len(T), 0), T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]).min() for p in P[:400]])
    assert np.abs(slow - d[:400]).max() < 1e-7
    assert who.max() < len(m.F)


def test_degenerate_edges():
    # The nearest point is on the surviving edge, not necessarily its first endpoint.
    a = np.zeros((3, 3))
    p = np.tile([.5, 1., 0.], (3, 1))
    ab = np.array([[1.,0,0], [0.,0,0], [0.,0,0]])
    assert np.allclose(verify._exact(p, a, ab, ab[[1,0,2]]), [1., 1., np.sqrt(1.25)])


def test_gpu_distance_parity():
    if os.getenv("STL2F3D_OPENCL") != "1":
        return
    from stl2f3d.opencl_distance import distances
    rows = np.random.default_rng(17).normal(size=(4, 50000, 3))
    rows[3, :500] = rows[2, :500] + 1e-9 * rows[3, :500]
    rows[3, 500:1000] = 0.
    actual = distances(*rows)
    if actual is not None:
        np.testing.assert_allclose(actual, verify._exact(*rows), atol=1e-8, rtol=1e-8)


def test_needle():
    """A point on a triangle that is a millionth of a hair wide"""
    one = lambda *v: np.array([v], float)
    assert verify._exact(one(0.5, 2e-10, 0), one(0, 0, 0), one(1, 0, 0), one(1, 1e-9, 0))[0] < 1e-9


def test_two_parts_a_hair_apart():
    """The gap between two parts is no printing slit"""
    from stl2f3d import slits
    two = CUBE + md.Manifold.cube((10, 10, 10)).translate((10.05, 0, 0))
    assert not slits.gaps(of(two)) and slits.all_closed(of(two), 1e-3) is None
    slit = CUBE - md.Manifold.cube((0.05, 8, 20)).translate((5, 3, -5))
    body, cuts = slits.all_closed(of(slit), 1e-3)
    assert abs(body.volume - 1000) < 1e-3 and len(cuts) == 1


def test_no_scraps_where_slits_meet():
    """A filled body is one body, but a real hollow stays"""
    from stl2f3d import slits
    big = md.Manifold.cube((30, 30, 30))
    scrap = md.Manifold.cube((0.2, 0.2, 0.2)).translate((5, 5, 5))
    assert slits._whole(of(big - scrap), of(big)).components().max() == 0
    assert slits._whole(of(big - md.Manifold.cube((9, 9, 9)).translate((5, 5, 5))), of(big)).components().max() == 1


def test_mitred_tube():
    """A round bar led round a sharp corner keeps its thickness: as much volume as its middle line is long"""
    path = [dict(t="line", a=[0, 0, 0], b=[20, 0, 0]), dict(t="line", a=[20, 0, 0], b=[20, 30, 0])]
    b = verify.simulate([dict(type="sweep", op="new", diameter=4.0, path=path, body=0)], 1)[0]
    assert abs(b.volume() / (np.pi * 4 * 50) - 1) < 0.01


def test_openings_of_a_shell():
    """Only faces that are still there, and a point that lies on them"""
    from stl2f3d import hollow
    b = CUBE - md.Manifold.cube((20, 20, 9)).translate((-1, 0.5, 5))          # of the top only a rim half a millimetre wide is left
    got = hollow.openings(b, 1.0, [((5, 5, 10), (0, 0, 1)), ((99, 99, 0), (0, 0, -1))])
    assert [i for i, _ in got] == [1]
    x = got[0][1]
    assert abs(x[2]) < 1e-9 and 0 < x[0] < 10 and 0 < x[1] < 10


def test_a_loft_sits_on_its_neighbour():
    """A loft that begins a hair above the block below it begins on the block"""
    from stl2f3d.flush import flush
    from stl2f3d.loops import Loop
    plane = lambda z: dict(n=[0., 0., 1.], u=[1., 0., 0.], v=[0., 1., 0.], o=[0., 0., z], offset=z)

    def square(a):
        P = np.array([[-a, -a], [a, -a], [a, a], [-a, a]], float)
        return [Loop([dict(t="line", a=p, b=q) for p, q in zip(P, np.roll(P, -1, 0))], P)]
    F = [dict(type="extrude", op="new", plane=plane(0.), dir=1, distance=5.3, loops=square(20.), body=0),
         dict(type="loft", op="join", plane=plane(5.3000673), plane2=plane(6.80009), dir=1, distance=1.5, loops=square(9.), loops2=square(7.), body=0)]
    flush(F)
    assert F[1]["plane"]["offset"] == 5.3 and F[1]["plane"]["o"][2] == 5.3 and abs(F[1]["distance"] - 1.50009) < 1e-9


def stepwise(m):
    from stl2f3d import hand, recognize
    r = recognize.Recognizer(m, 31.0, lambda s: None)
    r.tol, r.solid_volume = 1e-3, m.volume
    return hand.model(r, m, 1e-3, 0, 60)


def test_a_turned_bore_is_a_step():
    # a square block with a stepped and tapered bore: nothing about the block itself is turned
    from stl2f3d import hand, recognize
    b = md.Manifold.cube((40, 50, 30)) - (md.Manifold.cylinder(20, 14, 9, 128).translate((20, 25, 12)) + md.Manifold.cylinder(14, 6, 6, 128).translate((20, 25, -1)))
    b = b - md.Manifold.cylinder(40, 2, 2, 48).translate((4, 4, -5))
    m = of(b)
    feats = stepwise(m)
    cut = [f for f in feats if f["type"] == "revolve" and f["op"] == "cut"]
    assert cut and np.allclose(cut[0]["point"][:2], (20, 25), atol=0.02), [f["type"] for f in feats]
    left = verify.compare(m, hand.mesh(verify.simulate(feats, 1)[0]))
    assert left["within"] > 0.99, left


def test_a_slot_that_becomes_round():
    from stl2f3d import hand, recognize
    slot = lambda l, x: md.CrossSection.circle(4, 96).translate((x - l / 2, 0)) + md.CrossSection.circle(4, 96).translate((x + l / 2, 0))
    P, Q = (np.asarray(s.hull().to_polygons()[0]) for s in (slot(8, 0), slot(0, 3)))
    hole = md.Manifold.hull_points(np.vstack([np.c_[P, np.full(len(P), -0.0)], np.c_[Q, np.full(len(Q), 10.0)]]))
    m = of(md.Manifold.cube((40, 30, 10)).translate((-20, -15, 0)) - hole)
    feats = stepwise(m)
    lofts = [f for f in feats if f["type"] == "loft"]
    assert len(feats) == 2 and len(lofts) == 1 and "mids" not in lofts[0], [f["type"] for f in feats]
    assert len(lofts[0]["loops"][0].ents) == len(lofts[0]["loops2"][0].ents) == 4
    assert verify.compare(m, hand.mesh(verify.simulate(feats, 1)[0]))["within"] > 0.99


def test_two_stretches_meet():
    # a foot: straight at the bottom, then narrower and narrower, the edge between the two rounded off
    from stl2f3d import mesh as M, shells
    d = lambda a, b, z: np.c_[a * np.cos(np.arange(96) * np.pi / 48), b * np.sin(np.arange(96) * np.pi / 48), np.full(96, z)]
    foot = md.Manifold.hull_points(np.vstack([d(10, 8, 0), d(10, 8, 1.7), d(9.9, 7.9, 1.95), d(9.75, 7.75, 2.2), d(3, 3, 9)]))
    S = shells.Stack(foot, np.array([0, 0, 1.0]), 41, 0.0)
    runs = shells.even(S, max(S.tracks, key=len), 0.0, 9.0)
    assert len(runs) == 2 and runs[0][2] == runs[1][1] and 1.7 < runs[0][2] < 2.2, [(a, b) for _, a, b in runs]
    plane = lambda z: dict(n=[0, 0, 1.0], u=[1.0, 0, 0], v=[0, 1.0, 0], o=[0, 0, z], offset=z)
    fs = [shells.ruled(*q, plane, "join") for q in runs]
    assert [f["type"] for f in fs] == ["extrude", "loft"] and fs[1]["loops2"][0].ents[0]["t"] == "circle"
    assert abs(fs[0]["loops"][0].ents[0]["ra"] - 10) < 0.02


def test_a_bent_pipe_in_space():
    from stl2f3d import rods
    C = np.array([[0, 0, 0], [30, 0, 0], [30, 25, 0], [30, 25, 30.0]])      # no plane holds all of it
    path = rods.drawn([(C[0], None), (C[1], 8.0), (C[2], 8.0), (C[3], None)], 3.0)
    Q = np.vstack([np.linspace(e["a"], e["b"], 12)[:-1] if e["t"] == "line" else rods._arc(e)[:-1:3] for e in path] + [C[3:]])
    got = rods.cornered(Q, 3.0)
    assert [e["t"] for e in got] == ["line", "arc", "line", "arc", "line"], got
    assert all(abs(e["r"] - 8) < 0.25 for e in got if e["t"] == "arc"), [e.get("r") for e in got]


def test_within_a_profile():
    from stl2f3d import turned
    P = np.array([[0, 0], [5, 0], [5, 4], [2, 10], [0, 10.0]])
    X = np.array([[1, 5], [4.99, 2], [6, 2], [0, 5], [4, 9], [1, -1.0]])
    assert turned.within(X, P, 0.05).tolist() == [True, False, False, True, False, False]


def test_flat_shells_and_pieces():
    a, b = md.Manifold.cube((10, 10, 10)), md.Manifold.cube((4, 4, 6)).translate((3, 3, 6))
    A, B = of(a), of(b)
    # a sheet of no thickness beside a solid is left out; two solids that only overlap stay two
    sheet = np.array([[[20, 0, 0], [21, 0, 0], [20, 1, 0]], [[20, 0, 0], [20, 1, 0], [21, 0, 0]]], float)
    warnings = []
    V = np.vstack([A.V, B.V])
    F = np.vstack([A.F, B.F + len(A.V)])
    assert mesh._in_one_piece(V, F, warnings)[1].shape == F.shape and not warnings
    V2, F2 = mesh._in_one_piece(np.vstack([A.V, sheet[0]]), np.vstack([A.F, np.array([[0, 1, 2], [0, 2, 1]]) + len(A.V)]), warnings)
    assert len(F2) == len(A.F) and "flat" in warnings[0], warnings
    # drawn in pieces that share edges: one part
    V, F = mesh._in_one_piece(V, F, ["the part touches itself along 4 edges"])
    one = mesh.Mesh(V, F)
    assert one.components().max() == 0 and abs(one.volume - (1000 + 4 * 4 * 2)) < 1e-6


def test_label_only_when_certain():
    from stl2f3d import hardware
    assert hardware.nut(18.05) is None and hardware.nut(5.55) == "M3"
    # 625 and 688 are both 16 mm wide outside and 5 mm thick: the opening behind it may tell
    assert hardware.bearing(16.05, 5, [9]) is None and hardware.bearing(16.05, 5, [6]) == "625" and hardware.bearing(22.1, 7, [12]) == "608"


BOX = """<object id="%s" type="model"><mesh><vertices>%s</vertices><triangles>%s</triangles></mesh></object>"""


def threemf_file(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for n, t in files.items():
            z.writestr(n, t)
    return temp(out.getvalue(), ".3mf")


def model(unit, inside, build=""):
    return ('<?xml version="1.0"?><model unit="%s" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
            'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06"><resources>%s</resources>%s</model>') % (unit, inside, build)


def test_3mf_units():
    m = of(CUBE)
    box = lambda i: BOX % (i, "".join('<vertex x="%g" y="%g" z="%g"/>' % tuple(p) for p in m.V), "".join('<triangle v1="%d" v2="%d" v3="%d"/>' % tuple(f) for f in m.F))
    part = '<object id="9" type="model"><components><component p:path="/3D/part.model" objectid="1" transform="1 0 0 0 1 0 0 0 1 2 0 0"/></components></object>'
    item = '<build><item objectid="9" transform="1 0 0 0 1 0 0 0 1 0 3 0"/></build>'
    p = threemf_file({"3D/3dmodel.model": model("centimeter", part, item), "3D/part.model": model("inch", box(1))})
    (_, V, F), = threemf.read(p)                  # 10 inches wide, moved by 2 and 3 centimetres
    assert np.allclose(V.min(0), [20, 30, 0]) and np.allclose(np.ptp(V, axis=0), 254)
    os.remove(p)
    for bad in (model("furlong", box(1), '<build><item objectid="1"/></build>'),
                model("inch", box(1), '<build><item objectid="1"/></build>').replace("<model", " " * 5000 + "<!DocType x><model", 1)):
        p = threemf_file({"3D/3dmodel.model": bad})
        raises(ValueError, threemf.read, p)
        os.remove(p)


def test_failed_recognition():
    """A recogniser that dies after writing half its answer is reported, not read"""
    a = argparse.Namespace(unit="mm", keep_orientation=False, max_angle=31.0, limit=0.1, think=60)
    real = subprocess.Popen
    code = "import sys; open(sys.argv[2], 'w').write('{'); sys.exit('it broke')"
    cli.subprocess.Popen = lambda cmd, **k: real([sys.executable, "-c", code, *cmd[3:]], **k)
    try:
        cli.recognise("x.stl", a)
    except RuntimeError as e:
        assert "it broke" in str(e)
    else:
        raise AssertionError("no error")
    finally:
        cli.subprocess.Popen = real


def gear(m, n, al=20.0, x=0.0, inner=False):
    """An involute gear as an outline, from its numbers"""
    al = np.radians(al)
    inv = lambda t: np.tan(t) - t
    r, rb = m * n / 2, m * n / 2 * np.cos(al)
    ra, rf = r + m * (1 + x), r - m * (1.25 - x)
    q = np.linspace(max(rb, rf), ra, 12)
    half = np.pi / (2 * n) + 2 * x * np.tan(al) / n + inv(al) - inv(np.arccos(np.clip(rb / q, -1, 1)))
    one = [(rf, -half[0])] * int(rb > rf) + [(a, -b) for a, b in zip(q, half)] + [(a, b) for a, b in zip(q[::-1], half[::-1])] + [(rf, half[0])] * int(rb > rf)
    P = [(a * np.cos(b + 2 * np.pi * k / n), a * np.sin(b + 2 * np.pi * k / n)) for k in range(n) for a, b in one]
    return md.CrossSection([np.array(P)])


def test_gears():
    for m, n, al, x in ((1, 24, 20, 0), (0.5, 40, 20, 0), (2, 17, 25, 0), (1.5, 12, 20, 0.3), (25.4 / 32, 20, 20, 0)):
        b = md.Manifold.extrude(gear(m, n, al, x), 8) - md.Manifold.cylinder(20, 2, 2, 64).translate((0, 0, -1))
        w, = toothed.wheels(of(b))
        got = toothed.kind(w, toothed.space(w))
        assert got["kind"] == "gear" and got["teeth"] == n and abs(got["module"] - m) < 0.002 * m and got["angle"] == al, (m, n, al, x, got)
        assert abs(got["shift"] - x) < 0.02 and abs(got["play"]) < 0.02 * m, got


def test_helical():
    b = md.Manifold.extrude(gear(1, 30), 10, 60, 15)
    w, = toothed.wheels(of(b))
    cut, ring = toothed.features(w)
    assert cut["type"] == "twist" and abs(cut["angle"] - 15) < 0.1 and ring["count"] == 30 and abs(cut["wheel"]["helix"] - np.degrees(np.arctan(np.radians(15) * 15 / 10))) < 0.3


def test_belts():
    for name, n in (("GT2 2M", 20), ("HTD 5M", 24), ("T5", 16), ("XL", 15), ("GT2 3M", 30), ("MXL", 40)):
        p, line, h, wide = toothed.BELTS[name]
        if name in toothed.CURVED:
            k, c, d = toothed.CURVED[name]
            od = c * n ** d / (k + n ** d) * n
        else:
            od = 2 * (n * p / 2 / np.pi - line)
        t = np.linspace(np.pi / 2, 3 * np.pi / 2, 20)
        groove = np.c_[od / 2 - h + min(h, wide / 2) + min(h, wide / 2) * np.cos(t), wide / 2 * np.sin(t)]
        groove = np.vstack([[od, wide / 2], groove, [od, -wide / 2]])
        b = md.Manifold.cylinder(9, od / 2, od / 2, 360)
        for i in range(n):
            b -= md.Manifold.extrude(md.CrossSection([groove[::-1]]) if mesh.area2(groove) < 0 else md.CrossSection([groove]), 9).rotate((0, 0, 360 * i / n))
        w, = toothed.wheels(of(b))
        got = toothed.kind(w, toothed.space(w))
        assert got.get("belt") == name and got["teeth"] == n, (name, n, got)


def recipe(b, name="part"):
    from stl2f3d import convert
    return convert.attempt(of(b), name + ".stl", "mm", 31.0, 0.1, None, [], "first", 0, None, lambda s: None)[0]


def test_hardware():
    """Holes and pockets for bought parts are called what they are for"""
    tube = lambda d, h, x, y, z=0: md.Manifold.cylinder(h, d / 2, d / 2, 96).translate((x, y, z))
    b = md.Manifold.cube((90, 60, 12))
    b -= tube(3.2, 14, 8, 8, -1) + md.Manifold.cylinder(4, 5.6 / np.sqrt(3), 5.6 / np.sqrt(3), 6).translate((8, 8, 9.5))       # screw and nut
    b -= tube(22.1, 8, 40, 30, 5) + tube(12, 14, 40, 30, -1)                 # 608 bearing on a shoulder
    b -= tube(4, 6.5, 80, 8, 6)                                              # heat-set insert
    b -= tube(4.5, 14, 8, 50, -1) + tube(8, 5, 8, 50, 7.5)                   # socket head screw
    b -= tube(13.5, 14, 80, 45, -1)
    names = [f["name"] for f in recipe(b)["features"]]
    for want in ("M3 Nut Pocket", "608 Bearing Seat", "M3 Insert Hole", "M4 Counterbore"):
        assert any(n.startswith(want) for n in names), (want, names)
    b = md.Manifold.cube((42, 42, 5)) - tube(23, 7, 21, 21, -1)
    for x in (5.5, 36.5):
        for y in (5.5, 36.5):
            b -= tube(3.3, 7, x, y, -1)
    names = [f["name"] for f in recipe(b)["features"]]
    assert any(n.startswith("NEMA 17 Mount") for n in names), names


def test_hardware_odd_input():
    from stl2f3d import hardware
    hole = lambda P, **k: dict(dict(type="hole", kind="simple", points=P, dir=[0, 0, 1.0], diameter=3.2, through=True, name="Hole"), **k)
    q = [[0, 0, 0], [31, 0, 0], [0, 31, 0], [31, 31, 0]]
    fs = hardware.label([hole([[0, 0, 0]], kind="counterbore", cb_diameter=None), dict(type="extrude", op="cut", loops=[], plane=dict(n=[0, 0, 1.0], u=[1, 0, 0], v=[0, 1, 0], o=[0, 0, 0]), distance=1, name="Cut"),
                         hole(q), hole([p[:2] + [9.0 * k] for k, p in enumerate(q)])])
    assert fs[2]["name"] == "NEMA 17 Mount" and fs[3]["name"] == "M3 Hole", [f["name"] for f in fs]


def test_nothing_turned():
    from stl2f3d import turned
    assert turned.axis(of(CUBE)) is None and turned.body(of(CUBE)) is None


def screwed(D, p, deep, crest, slope, L, n=72):
    """A threaded rod: how far out its surface is goes round once per pitch"""
    z = np.linspace(0, L, int(L / p * 24) + 1)
    t = 2 * np.pi * np.arange(n) / n
    def r(s):                                     # s: 0..1 along the pitch, the crest in the middle
        d = np.abs(s - 0.5) * p
        return D / 2 - np.clip((d - crest / 2) / np.tan(np.radians(slope)), 0, deep)
    V = [np.c_[r((h / p - t / (2 * np.pi)) % 1) * np.cos(t), r((h / p - t / (2 * np.pi)) % 1) * np.sin(t), np.full(n, h)] for h in z]
    F = []
    for k in range(len(z) - 1):
        for i in range(n):
            j = (i + 1) % n
            F += [(k * n + i, k * n + j, k * n + n + j), (k * n + i, k * n + n + j, k * n + n + i)]
    m = len(z) * n
    F += [(m, (i + 1) % n, i) for i in range(n)] + [(m + 1, m - n + i, m - n + (i + 1) % n) for i in range(n)]
    return mesh.Mesh(np.vstack([*V, [[0, 0, 0], [0, 0, L]]]), np.array(F))


def test_threads():
    from stl2f3d import convert
    for name, D, p, deep, crest, slope in (("TR10x2", 10, 2, 1.25, 0.73, 15), ("G 1/4-19", 13.157, 25.4 / 19, 0.856, 0.22, 27.5), ("M10", 10, 1.5, 0.92, 0.19, 30)):
        got = convert.attempt(screwed(D, p, deep, crest, slope, 7 * p), "x.stl", "mm", 31.0, 0.1, None, [], "first", 0, None, lambda s: None)[0]
        std = [f["standard"] for f in got["features"] if f["type"] == "thread"]
        assert std == [name], (name, std, [f["name"] for f in got["features"]])


def test_no_wheel():
    for b in (CUBE, md.Manifold.cylinder(5, 10, 10, 200), md.Manifold.cylinder(5, 10, 10, 6), CUBE - md.Manifold.cylinder(20, 2, 2, 64).translate((5, 5, -1))):
        assert not toothed.wheels(of(b))


def circle(r, x=0.0, y=0.0):
    from stl2f3d.loops import Loop
    return Loop([dict(t="circle", c=np.array([x, y]), r=r)], None)


FLOOR = dict(n=[0, 0, 1.0], u=[1.0, 0, 0], v=[0, 1.0, 0], o=[0, 0, 0], offset=0.0)


def test_nested_outlines():
    """An opening in a sketch stays open, and what lies in it is solid again: that is how Fusion reads it"""
    f = dict(type="extrude", op="new", body=0, plane=FLOOR, dir=1, distance=10, loops=[circle(10), circle(20), circle(4), circle(5, 40)])
    want = np.pi * 10 * (400 - 100 + 16 + 25)
    assert abs(verify.simulate([f], 1)[0].volume() / want - 1) < 0.002


def test_an_outline_that_bends_inwards():
    from stl2f3d.loops import Loop
    P = np.array([[0, 0], [30, 0], [30, 30], [26, 30], [26, 4], [4, 4], [4, 30], [0, 30]], float)
    q = Loop([dict(t="line", a=P[i], b=P[(i + 1) % 8]) for i in range(8)], P)
    b = verify.simulate([dict(type="extrude", op="new", body=0, plane=FLOOR, dir=1, distance=10, loops=[q], taper=1.0)], 1)[0]
    assert b.winding_number(np.array([[15.0, 20.0, 0.01], [15.0, 20.0, 9.99], [2.0, 20.0, 5.0]])) == [0, 0, 1]


def test_big_circles_are_round():
    for r in (0.005, 5, 60, 400):
        assert r * (1 - np.cos(np.pi / verify.segments(r))) < 0.0101
    f = dict(type="hole", kind="simple", diameter=240.0, depth=5.0, through=True, dir=[0, 0, 1.0], points=[[0, 0, 0.0]], tip_angle=180.0, body=0)
    block = md.Manifold.cube((400, 400, 5), True).translate((0, 0, 2.5)) + md.Manifold.cube((400, 400, 5), True).translate((0, 0, 900))
    left = verify.simulate([f], 1, start=[block])[0]          # through all there is, however far away
    assert left.winding_number(np.array([[119.98, 0.0, 2.5], [120.02, 0.0, 2.5], [0.0, 0.0, 900.0]])) == [0, 1, 0]


def test_inside_out():
    g = CUBE.to_mesh64()
    p = os.path.join(tempfile.mkdtemp(), "x.stl")
    mesh.write_stl(p, np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int)[:, ::-1])
    m, said = mesh.load(p)
    assert abs(m.volume - 1000) < 1e-6 and said


def test_an_existing_design_stays():
    d = tempfile.mkdtemp()
    p, q = os.path.join(d, "x.stl"), os.path.join(d, "x.f3d")
    m = of(CUBE)
    mesh.write_stl(p, m.V, m.F)
    for more in ([], ["--always"]):
        open(q, "w").write("somebody's work")
        assert cli.main([p, *more]) == 2 and open(q).read() == "somebody's work"
    assert cli.main([p, "-o", p]) == 2 and os.path.getsize(p) > 600
    cli.publish(p, q)
    assert open(q, "rb").read() == open(p, "rb").read() and len(os.listdir(d)) == 2


def test_another_history_gets_a_try():
    rec = lambda n, w: dict(features=[dict(type="extrude", name="x%d" % k, id=k) for k in range(n)], deviation=dict(within=w, max=1.0), cost=n, complete=False)
    w = cli.Ways(rec(5, 0.9), [rec(7, 0.89)])
    w.queues[0] = w.queues[0] * 3
    for _ in range(2):
        w.next()
        w.result(dict(within=0.4, max=9.0), False)
    assert w.next()[1]["features"][-1]["id"] == 6


def puzzled(b, pick=0, pool=()):
    """What the puzzle makes of a solid: (features, share that is right)"""
    from stl2f3d import convert
    m = of(b)
    m.pool = pool
    got = convert.attempt(m, "x.stl", "mm", 31.0, 0.1, None, [], "puzzle", pick, None, lambda s: None)
    return [f for f in got[2] if f["type"] not in ("fillet", "chamfer")], got[0]["deviation"]["within"], got


def test_puzzle():
    """A plate, a leaning wall on it, a boss that runs into the wall, a bore through boss and plate, a pocket from below"""
    bar = lambda *q: md.Manifold.cube(q)
    plate = bar(60, 40, 5) - md.Manifold.cylinder(2, 6, 6, 96).translate((45, 20, 0))
    wall = bar(60, 4, 25).rotate((-12, 0, 0)).translate((0, 2, 2)) ^ bar(60, 60, 60)
    part = plate + wall + md.Manifold.cylinder(18, 8, 8, 128).translate((18, 14, 0)) - md.Manifold.cylinder(40, 4, 4, 96).translate((18, 14, -5))
    feats, right, _ = puzzled(part)
    assert right > 0.995 and len(feats) <= 7, (right, [f["type"] + ":" + f.get("op", "") for f in feats])


def test_puzzle_uses_what_others_found():
    """A bent bar is no straight step: it has to come from somebody else"""
    path = [dict(t="line", a=np.array([10.0, 10, 3]), b=np.array([10.0, 10, 20])), dict(t="line", a=np.array([10.0, 10, 20]), b=np.array([40.0, 10, 38]))]
    sweep = dict(type="sweep", op="new", body=0, diameter=8.0, path=path, name="Bar")
    part = md.Manifold.cube((60, 20, 5)) + verify.simulate([sweep], 1)[0] - md.Manifold.cylinder(9, 2, 2, 64).translate((50, 10, -1))
    feats, right, _ = puzzled(part, 1, [[dict(sweep)]])
    assert right > 0.985 and any(f["type"] == "sweep" for f in feats), (right, [f["type"] for f in feats])


def poly(P):
    from stl2f3d.loops import Loop
    P = np.array(P, float)
    return Loop([dict(t="line", a=P[i], b=P[(i + 1) % len(P)]) for i in range(len(P))], P)


def step(op, q, z, d, name="x", **more):
    return dict(type="extrude", op=op, body=0, plane=dict(FLOOR, o=[0, 0, z], offset=float(z)), dir=1, distance=float(d), loops=[q if hasattr(q, "ents") else poly(q)], name=name, **more)


def box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def test_arcs_sit_on_their_ends():
    from stl2f3d.loops import seat
    for turn in (1, -1):
        e = dict(t="arc", a=np.array([4.75, 0.0]), b=np.array([0.0, 4.68 * turn]), c=np.array([0.0, 0.0]), r=4.7, ccw=turn > 0)
        assert seat(e) and not seat(e)
        assert abs(np.hypot(*(e["a"] - e["c"])) - e["r"]) < 1e-9 and abs(np.hypot(*(e["b"] - e["c"])) - e["r"]) < 1e-9 and np.hypot(*e["c"]) < 0.1
    e = dict(t="arc", a=np.array([20.0, 0.0]), b=np.array([-19.9999, 0.0]), c=np.array([0.0, 0.0]), r=20.0, ccw=True)
    assert seat(e) and np.hypot(*e["c"]) < 1e-4 and abs(e["r"] - 20) < 1e-3      # a half circle stays where it is


def test_accuracy_comes_first():
    from stl2f3d.convert import histories, loss
    item = lambda steps, within: ((loss(within, steps, False),), 0, (dict(deviation=dict(within=within)),))
    long, short, equal = item(20, .97), item(5, .96), item(6, .9685)
    assert histories([short, long])[0] is long and histories([long, equal])[0] is equal


def test_corners_go_into_the_sketch():
    """An L with six corners of three radii: drawn round, not rounded six times. Four equal ones may stay fillets"""
    from stl2f3d import manner
    P = [[0, 0], [60, 0], [60, 40], [30, 40], [30, 20], [0, 20]]
    f = step("new", P, 0, 8)
    blend = lambda r, *ks: dict(type="fillet", size=r, size2=r, vertical=True, body=0, name="F", edges=[dict(p=[*map(float, P[k]), 4.0], check=None) for k in ks])
    got = manner.into_sketch([f, blend(3, 0, 1), blend(5, 2, 3), blend(2, 4, 5)])
    assert [q["type"] for q in got] == ["extrude"] and sum(e["t"] == "arc" for e in got[0]["loops"][0].ents) == 6
    want = 1800 - (4 - np.pi) / 4 * (9 * 2 + 25 * 2 + 4 - 4)          # the one that points inwards adds what the others take away
    assert abs(got[0]["loops"][0].area - want) < 0.5
    plate = step("new", box(0, 0, 60, 40), 0, 8)
    four = dict(blend(3), edges=[dict(p=[float(x), float(y), 4.0], check=None) for x, y in box(0, 0, 60, 40)])
    assert manner.into_sketch([plate, four]) is None


def test_small_roundings_are_arcs():
    """A corner of 0.4 mm that the mesh has in three facets"""
    from stl2f3d import curves
    P = []
    for x, y, a in ((29.6, 19.6, 0), (0.4, 19.6, 90), (0.4, 0.4, 180), (29.6, 0.4, 270)):
        P += [[x + 0.4 * np.cos(w), y + 0.4 * np.sin(w)] for w in np.radians(np.linspace(a, a + 90, 4))]
    q = curves.drawn(np.array(P), 1e-3)
    assert sorted(e["t"] for e in q.ents) == ["arc"] * 4 + ["line"] * 4 and all(abs(e["r"] - 0.4) < 0.02 for e in q.ents if e["t"] == "arc")


def test_no_spline_round_a_corner():
    """Straight, round a tight corner, straight on: lines and an arc, never one spline through all of it"""
    from stl2f3d import curves
    w = np.radians(np.linspace(-90, 0, 9))
    P = np.vstack([[[0, 0]], np.c_[48 + 2 * np.cos(w), 2 + 2 * np.sin(w)], [[50, 40], [0, 40]]])
    q = curves.drawn(P, 1e-3)
    assert sorted(e["t"] for e in q.ents) == ["arc", "line", "line", "line", "line"], [e["t"] for e in q.ents]
    bad = dict(t="spline", pts=[[0, 0], [0.1, 2], [0.4, 2.6], [40, 41], [41, 41.3]])
    assert not curves.even(bad)


def test_bosses_before_openings():
    from stl2f3d import manner
    a, b, c, d = step("new", box(0, 0, 80, 50), 0, 6, "plate"), step("cut", box(35, 5, 45, 15), 3, 3, "pocket"), step("join", circle(9, 20, 25), 6, 14, "boss"), step("cut", circle(4, 20, 25), 0, 20, "bore")
    plug = step("join", circle(4, 20, 25), 0, 3, "plug")
    assert [f["name"] for f in manner.in_order([a, b, c, d])] == ["plate", "boss", "pocket", "bore"]
    assert [f["name"] for f in manner.in_order([a, c, d, plug, b])] == ["plate", "boss", "bore", "plug", "pocket"]


def test_biggest_shape_first():
    """A lip, a pin and a groove were found before the block they belong to: the block comes first, the hole last"""
    from stl2f3d import manner
    lip, pin, block = step("new", box(0, 0, 40, 3), 10, 4, "lip"), step("join", circle(3, 30, 15), 9, 9, "pin"), step("join", box(0, 0, 40, 30), 0, 10, "block")
    hole, groove = step("cut", circle(2, 10, 20), -1, 12, "hole"), step("cut", box(-1, 24, 41, 26), 8, 3, "groove")
    F = [lip, pin, block, hole, groove]
    G = manner.in_order(F)
    assert [f["name"] for f in G] == ["block", "lip", "pin", "groove", "hole"] and [f["op"] for f in G] == ["new", "join", "join", "cut", "cut"], [f["name"] for f in G]
    assert abs(verify.simulate(F, 1)[0].volume() - verify.simulate(G, 1)[0].volume()) < 20
    for f, name in zip(F, ("Extrude New Body", "Extrude Join", "Extrude Join (2)", "Extrude Cut", "Extrude Cut (2)")):
        f["name"] = name
    assert [f["name"] for f in manner.in_order(F)] == ["Extrude New Body", "Extrude Join", "Extrude Join (2)", "Extrude Cut", "Extrude Cut (2)"]


def test_faces():
    """Counted as a person would, whatever the mesh looks like"""
    from stl2f3d import faces
    M = md.Manifold
    def n(s):
        g = s.to_mesh64()
        return faces.count(mesh.Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int)))
    block, pin = M.cube((30, 20, 5)), M.cylinder(5, 4, 4, 64)
    slot = M.extrude(md.CrossSection.square((20, 6)).offset(3, md.JoinType.Round, 2, 64), 4)
    assert [n(block), n(pin), n(block - pin.translate((10, 10, 0))), n(slot), n(M.sphere(5, 48))] == [6, 3, 7, 10, 1]
    # a hole that breaks through a round wall cuts its strips into odd pieces: still two walls, two ends and the hole on both sides
    tube = M.cylinder(60, 20, 20, 72) - M.cylinder(62, 14, 14, 60).translate((0, 0, -1)) - M.cylinder(80, 5, 5, 40, True).rotate((0, 90, 0)).translate((0, 0, 33))
    assert n(tube) == 6
    # walls that overlap by a hair, as simulated steps do, are still one face
    assert n(block + M.cube((5.002, 20.004, 5)).translate((-.002, -.002, 4.99))) == 8


def test_faces_of_a_loft():
    """Each curve of a loft's outline makes one face, however much it twists and however fine the simulation is"""
    from stl2f3d import faces
    from stl2f3d.loops import Loop
    t = np.linspace(0, np.pi, 30)
    def outline(turn, r):                         # a half moon that turns on its way up
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        P = np.c_[r * np.cos(t), 0.5 * r * np.sin(t)] @ np.array([[c, s], [-s, c]])
        return Loop([dict(t="spline", a=P[0], b=P[-1], pts=P), dict(t="line", a=P[-1], b=P[0])], None)
    at = lambda z: dict(n=[0, 0, 1], u=[1, 0, 0], v=[0, 1, 0], o=[0, 0, z], offset=z)
    f = dict(type="loft", op="new", body=0, plane=at(0.0), loops=[outline(0, 10)], mids=[dict(plane=at(10.0 * k), loops=[outline(35 * k, 10 - k)]) for k in (1, 2, 3)],
             plane2=at(40.0), loops2=[outline(140, 6)], distance=40.0, dir=1)
    b = verify.simulate([f], 1)[0]
    assert faces.of_solid(b) == 4 and b.num_tri() < 20000, (faces.of_solid(b), b.num_tri())
    top = dict(step("cut", box(-20, -20, 20, 20), 25, 30, "top"), body=0)       # what is cut off it leaves the rest as it was
    n = faces.of_solid(verify.simulate([f, top], 1)[0])
    assert n == 4, n


def test_loft_that_repeats():
    """Four equal lofted passages round an axis are one of them and a circular pattern"""
    from stl2f3d import convert, semantics
    from stl2f3d.loops import Loop
    at = lambda z: dict(n=[0, 0, 1], u=[1, 0, 0], v=[0, 1, 0], o=[0, 0, z], offset=z)
    def duct(k, r):
        w, p = np.radians(90 * k), np.radians(np.array([45, 135, 225, 315]))
        P = (np.c_[10 + r * np.cos(p), 1.5 * r * np.sin(p)]) @ np.array([[np.cos(w), np.sin(w)], [-np.sin(w), np.cos(w)]])
        return Loop([dict(t="line", a=a, b=b) for a, b in zip(P, np.roll(P, -1, 0))], None)
    F = [dict(step("new", circle(20, 0, 0), 0, 12, "disc"), body=0)] + [
        dict(type="loft", op="cut", body=0, plane=at(-1.0), loops=[duct(k, 2)], plane2=at(13.0), loops2=[duct(k, 4)], distance=14.0, dir=1, name="duct %d" % k) for k in range(4)]
    G = semantics.around(F, lambda a, b: convert.same_solid(a, b, 1))
    assert G and [f["type"] for f in G] == ["extrude", "loft", "pattern_circ"] and G[-1]["count"] == 4, G and [f["type"] for f in G]


def test_outline_across_itself():
    """A section like that makes no solid, in Fusion neither"""
    from stl2f3d.mesh import crossed
    assert not crossed([(0, 0), (4, 0), (4, 3), (2, 1), (0, 3)]) and crossed([(0, 0), (4, 0), (0, 3), (4, 3)])


def test_bevel_along_a_curve():
    """A plate whose curved front is bevelled over most of its thickness: an extrusion, and a loft cut that begins where the bevel does"""
    import manifold3d as md
    from stl2f3d import convert
    from stl2f3d.mesh import Mesh
    x = np.linspace(0, 45, 61)
    y = 18 * np.exp(-(x / 17) ** 1.5)
    d = np.gradient(y, x)
    X, Y = x - 2 * d / np.hypot(1, d), y + 2 / np.hypot(1, d)
    X[0], X[-1] = x[0], x[-1]
    up = lambda k, a, b, z: [(a[i], b[i], z) for i in (k, k + 1)]
    body = md.Manifold.batch_boolean([md.Manifold.hull_points(np.array(
        up(k, x, y, 0) + up(k, x, y, 0.4) + up(k, X, Y, 2.8) + [(q, 30, z) for q in (x[k], x[k + 1], X[k], X[k + 1]) for z in (0, 2.8)], float)) for k in range(60)], md.OpType.Add)
    g = body.to_mesh64()
    m = Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))
    r = convert.quiet(m, "x.stl", "mm", 31.0, 0.1, None, [], "hand", 0)[0]
    cuts = [f for f in r["features"] if f["type"] == "loft"]
    assert r["features"][0]["type"] == "extrude" and len(r["features"]) <= 3 and len(cuts) == 1 and cuts[0]["op"] == "cut", [f["name"] for f in r["features"]]
    assert abs(cuts[0]["distance"] - 2.4) < 0.1 and r["deviation"]["within"] > 0.99


def test_rounded_corner_is_one_curve():
    """A chain of short lines that keeps bending the same way becomes one arc or one curve; corners and polygons stay as they are"""
    from stl2f3d import bends
    from stl2f3d.loops import Loop
    ring = lambda P: Loop([dict(t="line", a=np.array(a, float), b=np.array(b, float)) for a, b in zip(P, P[1:] + P[:1])], None)
    w = np.radians(np.linspace(0, 90, 13))
    box = lambda a, b: ring([(0, 0), (30, 0)] + [(20 + a * np.cos(t), 10 + b * np.sin(t)) for t in w] + [(0, 10 + b)])
    for a, b, kind in ((10, 10, "arc"), (10, 8, "spline")):      # an ellipse is what a rounding looks like from the side
        q = bends.rounded(box(a, b))
        assert [e["t"] for e in q.ents].count("line") == 4 and [e["t"] for e in q.ents].count(kind) == 1, [e["t"] for e in q.ents]
        assert abs(abs(q.area) - (300 + 20 * b + np.pi * a * b / 4)) < 0.6
    # two arcs of different size that run into each other are two curves
    u = np.radians(np.linspace(0, 45, 9))
    far = [(20 + 10 * np.cos(t), 20 + 10 * np.sin(t)) for t in u]
    d = np.array([np.cos(u[-1]), np.sin(u[-1])])
    c = np.array(far[-1]) - 40 * d
    wide = [tuple(c + 40 * np.array([np.cos(t), np.sin(t)])) for t in u[-1] + np.radians(np.linspace(0, 30, 11))[1:]]
    q = bends.rounded(ring([(0, 0), (30, 0)] + far + wide + [(0, wide[-1][1])]))
    assert 1 <= sum(e["t"] != "line" for e in q.ents) <= 2 and sum(e["t"] == "line" for e in q.ents) == 4, [e["t"] for e in q.ents]
    gon = lambda n, r=20: ring([(r * np.cos(t), r * np.sin(t)) for t in 2 * np.pi * np.arange(n) / n])
    assert bends.rounded(gon(12)) is None and bends.rounded(gon(6)) is None
    notched = ring([(0, 0), (40, 0), (40, 10), (30, 14), (22, 20), (16, 28), (12, 38), (0, 38)])       # a facetted slope somebody drew
    assert bends.rounded(notched) is None


def test_part_turned_on_its_base_is_squared():
    """A box whose walls lean, turned on its base as for a print bed, is put square; a V stays as it was drawn"""
    import manifold3d as md
    from stl2f3d import convert
    from stl2f3d.mesh import Mesh

    def mesh(b):
        g = b.to_mesh64()
        return Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))
    leaning = md.Manifold.extrude(md.CrossSection.square((60, 24), True), 15, scale_top=(0.9, 0.8))
    for angle in (2.1, 36.8, 45, -20):
        R = convert.alignment(mesh(leaning.rotate((0, 0, angle))))
        assert R is not None and abs(np.linalg.det(R) - 1) < 1e-9
        t = np.radians(angle)
        x = R @ np.array([np.cos(t), np.sin(t), 0])
        assert np.abs(x).max() > np.cos(np.radians(0.05)) and abs(R[2, 2] - 1) < 1e-9, (angle, x)
    assert convert.alignment(mesh(leaning)) is None
    wedge = md.Manifold.hull_points(np.array([(x, y, z) for x, y in ((0, 0), (40, 30), (40, -30), (60, 0)) for z in (0, 10)], float))
    assert convert.turned_flat(mesh(wedge)) is None      # even as it lies, though none of its walls is square
    leg = md.Manifold.cube((60, 6, 8), True).translate((28, 0, 0))
    assert convert.turned_flat(mesh(leg.rotate((0, 0, 24)) + leg.rotate((0, 0, -24)))) is None


def test_pattern_of_a_pattern():
    """A row of holes that is repeated itself: every copy of the row is cut, and a row of pins is added, not cut"""
    from stl2f3d.loops import Loop
    from stl2f3d.verify import simulate
    flat = lambda z: dict(n=[0, 0, 1], u=[1, 0, 0], v=[0, 1, 0], o=[0, 0, z], offset=z)
    box = lambda x, y, w, h: Loop([dict(t="line", a=np.array(a, float), b=np.array(b, float)) for a, b in zip(
        [(x, y), (x + w, y), (x + w, y + h), (x, y + h)], [(x + w, y), (x + w, y + h), (x, y + h), (x, y)])], None)
    plate = dict(type="extrude", op="new", body=0, plane=flat(0), loops=[box(0, 0, 60, 40)], dir=1, distance=5.0)
    for op, sign in (("cut", -1), ("join", 1)):
        one = dict(type="extrude", op=op, body=0, plane=flat(0 if op == "cut" else 5), loops=[box(4, 4, 2, 2)], dir=1, distance=5.0)
        row = dict(type="pattern_rect", op="pattern", body=0, of=[one], directions=[dict(dir=[1, 0, 0], spacing=10.0, count=5)])
        rows = dict(type="pattern_rect", op="pattern", body=0, of=[one, row], directions=[dict(dir=[0, 1, 0], spacing=10.0, count=3)])
        assert abs(simulate([plate, one, row, rows], 1)[0].volume() - (12000 + sign * 15 * 20)) < 2      # every step overlaps by a hair
        edge = dict(type="fillet", body=0, size=0.5, size2=0.5, edges=[])      # a step that is repeated together with its rounding
        both = dict(row, of=[one, edge])
        half = dict(type="mirror", op="mirror", body=0, of=[one, edge], plane=dict(n=[1, 0, 0], u=[0, 1, 0], v=[0, 0, 1], o=[30, 0, 0], offset=30.0))
        assert abs(simulate([plate, one, edge, both], 1)[0].volume() - (12000 + sign * 5 * 20)) < 1
        assert abs(simulate([plate, one, edge, half], 1)[0].volume() - (12000 + sign * 2 * 20)) < 1


def test_no_hole_is_missing():
    """Two small holes in a large plate and a blind one from the side: a history without them gets them, a pin is none"""
    from stl2f3d import bores
    M = md.Manifold
    plate = M.cube((80, 50, 6)) + M.cylinder(10, 4, 4, 48).translate((20, 25, 5))
    b = plate - M.cylinder(8, 1, 1, 32).translate((60, 10, -1)) - M.cylinder(8, 1, 1, 32).translate((60, 40, -1)) - M.cylinder(12, 1.5, 1.5, 32).rotate((0, 90, 0)).translate((-1, 40, 3))
    g = b.to_mesh64()
    m = mesh.Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))
    F = [step("new", box(0, 0, 80, 50), 0, 6, "plate"), step("join", circle(4, 20, 25), 6, 9, "pin")]
    G = bores.drill(F, m)
    assert len(bores.bores(m)) == 3 and sorted(len(f["loops"]) for f in G[2:]) == [1, 2], [len(f["loops"]) for f in G]
    H = verify.simulate(G, 1)[0]
    assert (H - b).volume() + (b - H).volume() < 3 and not bores.lacking(bores.bores(m), H) and bores.drill(G, m) is G
    F.insert(1, dict(type="fillet", size=1.0, edges=[]))        # and what was in between stays there
    assert [f["type"] for f in bores.drill(F, m)] == ["extrude", "fillet", "extrude", "extrude", "extrude"]


def test_bar_with_bent_ends():
    """An oval bar, bent at both ends and cut flat there: one profile led along line, arc, line, arc, line"""
    from stl2f3d import along
    from stl2f3d.loops import Loop
    w = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    oval = np.c_[2.4 * np.cos(w), 5 * np.sin(w)]
    at = lambda x, z: [float(x), 0.0, float(z)]
    def arc(m, r, p, q):
        h = (np.array(p) + q) / 2 - m
        return dict(t="arc", a=at(*p), b=at(*q), mid=at(*(np.array(m) + r * h / np.hypot(*h))), c=at(*m), r=r)
    c, s = np.cos(np.radians(30)), np.sin(np.radians(30))
    p, q = (0, 100), (8 - 8 * c, 100 + 8 * s)
    e = (q[0] + 12 * s, q[1] + 12 * c)
    low = [(e[0], -e[1]), (q[0], -q[1]), (0, -100)]
    path = [dict(t="line", a=at(*low[0]), b=at(*low[1])), arc((8, -100), 8.0, low[1], low[2]), dict(t="line", a=at(0, -100), b=at(0, 100)), arc((8, 100), 8.0, p, q), dict(t="line", a=at(*q), b=at(*e))]
    n = along.tangent(path[0])
    v = np.array([0.0, 1.0, 0.0])
    u = np.cross(v, n)
    o = np.array(path[0]["a"])
    L = Loop([dict(t="spline", pts=oval + [o @ u, o @ v], closed=True)], oval + [o @ u, o @ v])
    bar = verify.simulate([dict(type="sweep", op="new", body=0, path=path, loops=[L], plane=dict(n=n.tolist(), u=u.tolist(), v=v.tolist(), o=(n * (o @ n)).tolist(), offset=float(o @ n)))], 1)[0]
    flat = np.array([c, 0, -s])                   # a slice off the inner side of the upper end
    bar = bar - bar.trim_by_plane([0, 0, 1], 100).trim_by_plane(flat.tolist(), float(np.array(at(*q)) @ flat + 1.0))
    V = np.asarray(bar.to_mesh64().vert_properties)[:, :3]
    got = along.sweeps(bar, V, [0, 0, 1])
    assert got, "no sweep"
    assert [e["t"] for e in got[0]["path"]] == ["line", "arc", "line", "arc", "line"] and all(abs(e["r"] - 8) < 0.5 for e in got[0]["path"] if e["t"] == "arc"), got[0]["path"]
    H = verify.simulate([dict(got[0], op="new")], 1)[0]
    assert (bar - H).volume() < 0.01 * bar.volume()


def test_bar_along_an_arc():
    """A bent bar is one outline and one sweep, not a stack of slabs"""
    from stl2f3d import tiles, turned
    L = md.CrossSection([np.array([[60, 0], [72, 0], [72, 4], [64, 4], [64, 10], [60, 10]], float)])
    b = md.Manifold.revolve(L, 360, 50.0)
    g = b.to_mesh64()
    m = mesh.Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))
    q = np.asarray(b.slice(2.0).to_polygons()[0], float)
    n = np.maximum((np.linalg.norm(np.roll(q, -1, 0) - q, axis=1) / 0.2).astype(int), 1)
    X = np.vstack([a + (c - a) * np.linspace(0, 1, k, endpoint=False)[:, None] for a, c, k in zip(q, np.roll(q, -1, 0), n)])
    c, r = tiles.arc_in(X, np.random.default_rng(1), np.ptp(m.V, axis=0).max())
    assert np.hypot(*c) < 0.05 and min(abs(r - 60), abs(r - 72)) < 0.05
    f = tiles.arc_bar(b, m.V, *np.eye(3)[[2, 0, 1]], c, r, turned.outline)
    assert f["type"] == "sweep" and [e["t"] for e in f["loops"][0].ents] == ["line"] * 6 and f["path"][0]["t"] == "arc"
    H = verify.simulate([dict(f, op="new")], 1)[0]
    assert (H - b).volume() + (b - H).volume() < 0.01 * b.volume()


def test_plate_with_slanted_ends():
    """One outline extruded along its walls and two ends that are not square to them, with a block on top"""
    from stl2f3d import puzzle
    C = md.CrossSection.square((30, 16)).offset(4, md.JoinType.Round, 2, 48)
    b = md.Manifold.extrude(C, 40).translate((0, 0, -20))
    tilt = lambda a: np.array([np.sin(np.radians(a)), 0, np.cos(np.radians(a))])
    plate = b.trim_by_plane((-tilt(15)).tolist(), -9.0).trim_by_plane(tilt(-8).tolist(), -8.0)
    block = md.Manifold.cube((8, 8, 9)).translate((4, 4, 2))
    g = (plate + block).to_mesh64()
    m = mesh.Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))
    z = puzzle.Puzzle(m, time.time() + 60, 1e-3)
    z.library()
    assert z.add_slanted_slabs(time.time() + 20)
    z.pack()
    along = [q for q in z.known if abs(z.ready[q[0][0][1]][3][0]["plane"]["n"][2]) > 0.999]
    best = min(along, key=lambda q: z.lost([(t, add, z.bits(t)) for t, add in q]))
    F = [dict(f, op="new" if i == 0 else "cut") for i, (t, _) in enumerate(best) for f in z.ready[t[1]][3]]
    H = verify.simulate(F, 1)[0]
    assert len(F) == 3 and len(F[0]["loops"][0].ents) == 8 and (plate - H).volume() + (H - plate).volume() < 0.01 * plate.volume(), [len(f["loops"][0].ents) for f in F]


def test_faces_before_accuracy():
    from stl2f3d.convert import absurd, histories, rate
    def told(within, made, pieces=2, first=.8, steps=5):
        r = dict(features=[dict(type="extrude", distance=1.)] * steps, cost=steps, deviation=dict(within=within, max=.5), unexplained=[], faces=dict(part=40, made=made, pieces=pieces, first=first))
        r["deviation"]["absurd"] = absurd(r)
        return rate(r, .1), 0, (r,)
    plain, busy, glued, scrap = told(.95, 44), told(.99, 160), told(.97, 44, pieces=22), told(.96, 44, first=.02)
    assert histories([busy, glued, scrap, plain])[0] is plain
    wrong, more = told(.76, 45), told(.95, 78)
    exact = dict(features=[], complete=True, deviation=dict(within=1., max=.0), faces=dict(part=49, made=7, pieces=1, first=1.))
    assert absurd(exact) == 0                     # a nut whose thread has no faces in the simulation
    bare = told(.955, 20)                         # half the faces: small features are missing
    assert histories([bare, plain])[0] is plain
    assert histories([wrong, more])[0] is more    # but a few faces more are better than a wrong part


def test_one_curve_for_many_facets():
    """An egg, a rounded box and a circle, each as a mesh has them"""
    from stl2f3d import curves
    t = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    egg = np.c_[20 * np.cos(t), (12 + 3 * np.cos(t)) * np.sin(t)]
    arc = lambda x, y, a: [[x + 4 * np.cos(w), y + 4 * np.sin(w)] for w in np.radians(np.linspace(a, a + 90, 10))]
    rounded = np.array(arc(26, 16, 0) + arc(4, 16, 90) + arc(4, 4, 180) + arc(26, 4, 270))
    ring = 7.5 * np.c_[np.cos(t), np.sin(t)]
    for P, kinds in ((egg, {"spline": 1}), (rounded, {"line": 4, "arc": 4}), (ring, {"circle": 1})):
        for Q in (P, P[::-1]):
            q = curves.drawn(Q, 1e-3)
            have = {k: sum(e["t"] == k for e in q.ents) for k in {e["t"] for e in q.ents}}
            assert have == kinds and curves.two_way(q, Q) < 0.045 and q.area * mesh.area2(Q) > 0, (have, kinds)


def test_boss_first():
    """A round opening that a boss closes again is drawn after the boss, even if the two overlap by a hair"""
    from stl2f3d import manner
    from stl2f3d.loops import Loop
    rect = lambda x0, y0, x1, y1: Loop([dict(t="line", a=np.array(a, float), b=np.array(b, float)) for a, b in
                                        (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0)))], None)
    ring = lambda x, y, r: Loop([dict(t="circle", c=np.array([x, y], float), r=r, ccw=True)], None)
    top = lambda z: dict(n=[0.0, 0.0, 1.0], u=[1.0, 0.0, 0.0], v=[0.0, 1.0, 0.0], o=[0.0, 0.0, z], offset=z)
    side = dict(n=[0.0, 1.0, 0.0], u=[1.0, 0.0, 0.0], v=[0.0, 0.0, -1.0], o=[0.0, 3.0, 0.0], offset=3.0)
    ext = lambda op, q, pl, d: dict(type="extrude", op=op, loops=[q], plane=pl, dir=1, distance=float(d), body=0, on_face=False)
    F = [ext("new", rect(-40, -26, 40, 31), top(10.0), 2.5), ext("cut", ring(-12, 0, 9.5), top(10.0), 2.5), ext("join", ring(-12, 0, 12), top(7.0), 3.0),
         ext("cut", rect(6, -14, 30, -9), side, 16)]
    G = manner.in_order(F)
    assert [f["op"] for f in G] == ["new", "join", "cut", "cut"]
    a, b = verify.simulate(F, 1)[0], verify.simulate(G, 1)[0]
    assert abs(a.volume() - b.volume()) < 5
    for i, f in enumerate(G):
        f["name"] = "Step %d" % i
    Q = manner.as_holes(G)                        # and the round one is a Hole with a flat bottom, drilled from the open side
    assert [f["type"] for f in Q] == ["extrude", "extrude", "extrude", "hole"] and not Q[3]["through"] and Q[3]["dir"][2] < -0.99 and \
        abs(Q[3]["diameter"] - 19) < 1e-6 and abs(Q[3]["points"][0][2] - 12.5) < 0.02, Q[3]
    assert abs(verify.simulate(Q, 1)[0].volume() - b.volume()) < 5 and [f["name"] for f in Q] == ["Step 0", "Step 1", "Step 2", "Hole D19"]


def test_few_points_for_a_wing():
    """A section through a hundred points is drawn through about ten, and stays where it was; its ends do not move"""
    from stl2f3d import curves
    from stl2f3d.loops import Loop, spline_curve
    x = (1 - np.cos(np.linspace(0, np.pi, 106))) / 2
    top = 60 * np.c_[x, 0.6 * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)]
    low = (top * [1, -0.5])[::-1]
    f = dict(type="loft", loops=[Loop([dict(t="spline", pts=top.copy()), dict(t="spline", pts=low.copy())], None)],
             loops2=[Loop([dict(t="spline", pts=0.8 * top), dict(t="spline", pts=0.8 * low)], None)], mids=[])
    curves.lighter([f])
    for q, P in zip(f["loops"][0].ents, (top, low)):
        assert len(q["pts"]) <= 24 and np.allclose(q["pts"][0], P[0]) and np.allclose(q["pts"][-1], P[-1]), len(q["pts"])
        assert curves.to_chain(spline_curve(q["pts"], 12), spline_curve(P, 6)).max() < 0.03
    w = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    egg = np.c_[20 * np.cos(w), (12 + 3 * np.cos(w)) * np.sin(w)]
    Q = curves.fewer(egg, 0.03, True)
    assert len(Q) < 30 and curves.to_chain(egg, spline_curve(np.vstack([Q, Q[:1]]), 12, True)).max() < 0.06, len(Q)


def test_long_histories():
    """A few percent win over a few steps, and a bare turned shape does not win over an impeller with its blades"""
    from stl2f3d.convert import loss
    assert loss(0.97, 24, False) < loss(0.95, 8, False)
    assert loss(0.94, 186, False, 3.4) < loss(0.69, 1, False, 11.8)
    all_of = [loss(0.95, n, False) for n in range(1, 400)]
    assert all(a < b for a, b in zip(all_of, all_of[1:]))           # one more step never makes it better


def test_circle_to_slot():
    """Both ends of such a loft are drawn alike, whichever comes first and whichever way they run; anything else is left alone"""
    from stl2f3d import tiles
    from stl2f3d.loops import Loop
    ring = Loop([dict(t="circle", c=np.array([1.0, 2.0]), r=4.25, ccw=True)], None)
    for way in (1, -1):
        c1, c2 = np.array([-3.0, 2.0]), np.array([-3.0 + way * 8.0, 2.0])
        long = tiles.slot(c1, c2, 4.25, ring)
        assert abs(long.area - (np.pi * 4.25 ** 2 + 2 * 4.25 * 8)) < 0.1 and np.allclose(tiles.slot_of(long)[2], 4.25)
        for a, b in ((ring, long), (long, ring)):
            p, q = tiles.slots(a, b)
            thin = p if a is ring else q
            assert [e["t"] for e in p.ents] == [e["t"] for e in q.ents] and len(p.ents) == 4 and abs(thin.area - ring.area) < 0.2
            for e, f in zip(p.ents, q.ents):      # every curve goes to its like
                d, g = np.asarray(e["b"]) - e["a"], np.asarray(f["b"]) - f["a"]
                assert d @ g > 0
    box = Loop([dict(t="line", a=np.array(a, float), b=np.array(b, float)) for a, b in (((0, 0), (9, 0)), ((9, 0), (9, 9)), ((9, 9), (0, 9)), ((0, 9), (0, 0)))], None)
    assert tiles.slots(ring, box) == (ring, box)


def test_bends_are_arcs():
    """A rounded corner, and a swing to and fro, between straight sides: arcs, not splines"""
    from stl2f3d import curves
    w = lambda a, b, n=14: np.radians(np.linspace(a, b, n))
    path = [[0, 0], [20, 0]] + [[20 + 6 * np.cos(t), 6 + 6 * np.sin(t)] for t in w(-90, 0)] + [[30 - 4 * np.cos(t), 9 + 4 * np.sin(t)] for t in w(0, 90)] + \
        [[45, 13], [45, 30], [0, 30]]
    P = np.array(path, float)
    mid = [dict(t="line", a=P[0], b=P[1]), dict(t="spline", pts=np.vstack([P[2:16], P[16:30]])), dict(t="line", a=P[29], b=P[30]),
           dict(t="line", a=P[30], b=P[31]), dict(t="line", a=P[31], b=P[32]), dict(t="line", a=P[32], b=P[0])]
    got = [e for e in curves.bends(mid) if e["t"] != "line"]
    assert [e["t"] for e in got] == ["arc", "arc"] and abs(got[0]["r"] - 6) < 0.1 and abs(got[1]["r"] - 4) < 0.1, [(e["t"], e.get("r")) for e in got]


def test_tangent():
    """Sides that almost touch their arcs touch them, and the shape stays where it was"""
    from stl2f3d import curves
    from stl2f3d.loops import Loop
    w = lambda c, r, a: np.array(c, float) + r * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
    arc = lambda c, r, a, b, ccw: dict(t="arc", a=w(c, r, a), b=w(c, r, b), c=np.array(c, float), r=r, ccw=ccw)
    # a corner of radius 6, a swing of 6 and 4; every arc ends three degrees early or late
    E = [arc((20, 6), 6.0, -87, -1, True), arc((30, 6), 4.0, 180, 93, False)]
    E = [dict(t="line", a=np.array([0.0, 0]), b=E[0]["a"]), E[0], E[1], dict(t="line", a=E[1]["b"], b=np.array([45.0, 10])),
         dict(t="line", a=np.array([45.0, 10]), b=np.array([45.0, 30])), dict(t="line", a=np.array([45.0, 30]), b=np.array([0.0, 30])),
         dict(t="line", a=np.array([0.0, 30]), b=np.array([0.0, 0]))]
    E[2] = dict(E[2], a=E[1]["b"].copy())
    old = Loop([dict(e) for e in E], None).polygon(0.02)
    S = curves.smooth(E)

    def way(e, k):
        if e["t"] == "line":
            d = e["b"] - e["a"]
        else:
            q = e[k] - e["c"]
            d = np.array([-q[1], q[0]]) * (1 if e["ccw"] else -1)
        return d / np.linalg.norm(d)
    for a, b in zip(S[:3], S[1:4]):
        assert way(a, "b") @ way(b, "a") > 1 - 1e-9 and np.allclose(a["b"], b["a"])
    assert curves.two_way(Loop(S, None), old) < 0.12


def test_two_sketches_and_a_loft():
    """A plate that widens evenly is found as one loft over its whole height, with the openings that widen too"""
    import manifold3d as md
    from stl2f3d import puzzle, verify
    w = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    corner = lambda x, y, a: [[x + 3 * np.cos(t), y + 3 * np.sin(t)] for t in np.radians(np.linspace(a, a + 90, 9))]
    plate = md.CrossSection([np.array(corner(17, 9, 0) + corner(-17, 9, 90) + corner(-17, -9, 180) + corner(17, -9, 270))])
    hole = md.CrossSection([np.c_[4 * np.cos(w), 4 * np.sin(w)]])
    solid = plate.extrude(5, scale_top=(1.1, 1.05)) - hole.extrude(5.002, scale_top=(1.6, 1.6)).translate((-6, 0, -0.001))
    solid = solid + md.Manifold.cube((4, 30, 3), True).translate((12, 0, 6.4))       # a bar on top hides the upper face from a look at the ends
    q = solid.to_mesh64()
    m = mesh.Mesh(np.asarray(q.vert_properties)[:, :3], np.asarray(q.tri_verts).astype(int))
    z = puzzle.Puzzle(m, time.time() + 60, 1e-3, 0)
    z.library()
    z.enrich(20)
    assert len(z.bodies) >= 1 and z.known, "no body between two sketches"
    f = z.ready[z.bodies[0]][3][0]
    H = verify.simulate([dict(f, op="new", body=0)], 1)[0]
    full = plate.extrude(5, scale_top=(1.1, 1.05)).volume()
    assert f["type"] == "loft" and abs(f["distance"] - 5) < 0.05 and abs(H.volume() - full) < 0.006 * full, (f["distance"], H.volume(), full)


def test_radius_from_the_corners():
    """A rounding is as large as the circle its corners lie on, even if the outline is a little off and other corners are near"""
    from types import SimpleNamespace
    from stl2f3d import recognize
    owner = next(c for c in vars(recognize).values() if isinstance(c, type) and hasattr(c, "exact_radius"))
    w = np.radians(np.linspace(0, 90, 7))
    for r in (0.4, 1.0, 1.05, 2.7, 6.0):
        for x in (0.0, 30.0), (0.0, 10.0, 20.0, 30.0):          # corners at the ends only, and along the edge
            V = [[t, r - r * np.cos(a), 5 - r + r * np.sin(a)] for t in x for a in w] + [[15.0, 0.4 * r, 5 - 0.1 * r], [15.0, 3 * r, 5.0]]
            part = SimpleNamespace(m=SimpleNamespace(V=np.array(V)), u=np.eye(3)[0], v=np.eye(3)[1], a=np.eye(3)[2])
            line = dict(t="line", a=(30.0, -0.01), b=(0.0, -0.01))      # the part lies on the inner side, y > 0
            got = [owner.exact_radius(part, dict(ent=line if way > 0 else dict(line, a=line["b"], b=line["a"]), size=1.04 * r, up=1, level=5.0, side=side))
                   for way in (1, -1) for side in (-1, 1)]
            assert sum(g is not None for g in got) == 2 and all(abs(g - r) < 0.004 for g in got if g is not None), (r, x, got)
            assert owner.exact_radius(part, dict(ent=line, size=2 * r, up=1, level=5.0, side=1)) is None


def test_a_fusion_that_hangs():
    from stl2f3d import cli
    old = cli.alive, cli.running
    try:
        for there, sign, want in ((True, False, True), (True, True, False), (False, False, False)):
            cli.alive, cli.running = (lambda: sign), (lambda: there)
            assert cli.hangs(0.2) is want
    finally:
        cli.alive, cli.running = old
    assert cli.RESTART is False                  # nobody loses an open design without having asked for it


def test_coverage_budget():
    from stl2f3d.convert import histories
    def item(cost, within):
        return ((cost,), 0, (dict(deviation=None if within is None else dict(within=within)),))
    a, b, c = item(1, .98), item(3, .998), item(20, 1.)
    assert histories([a, b, c])[0] == b
    assert histories([c, b, a])[0] == b
    assert histories([a, b], peak=1.)[0] == b
    assert histories([item(0, None), item(1, .9969), c])[0] == c
    assert histories([]) == []
    from stl2f3d.convert import by_coverage
    builds = [(5, None), (4, dict(within=.91)), (3, dict(within=.973)), (2, dict(within=.975))]
    rank = lambda pool: by_coverage(pool, lambda b: b[1], lambda b: b[0], reverse=True)[0]
    assert rank(builds) == builds[2]
    assert rank(builds[::-1]) == builds[2]


def test_bevel_end():
    from scipy.spatial import ConvexHull
    from stl2f3d.bevels import finish_bevels
    # Extrusion with an inset front face. The diagonal corner is 2 mm wide.
    outline = np.array([[0,0], [8,0], [10,2], [10,10], [0,10]], float)
    inset = outline + [[.4,.4], [.4-.4*np.sqrt(2),.4], [-.4,.4*np.sqrt(2)-.4], [-.4,-.4], [.4,-.4]]
    v = np.vstack([np.column_stack((q,np.full(len(q),z))) for q,z in
                   [(inset,0), (outline,.4), (outline,6)]])
    hull = ConvexHull(v)
    f = hull.simplices.copy()
    a,b,c = v[f].transpose(1,0,2)
    rev = (np.cross(b-a,c-a)*hull.equations[:,:3]).sum(1) < 0
    f[rev] = f[rev,::-1]
    m = mesh.Mesh(v,f)
    big = dict(type="chamfer", size=2., size2=2., edges=[dict(p=[10,0,3],check=[9,1,3])])
    small = dict(type="chamfer", size=.4, size2=.4, edges=[])
    finish_bevels(m,[small,big])
    assert not small["edges"]
    for _ in range(2):
        finish_bevels(m,[big,small])
    edge, = small["edges"]
    assert np.allclose(edge["p"], [9,1,0])


def test_split_bevel_strip():
    from scipy.spatial import ConvexHull
    from stl2f3d.bevels import strips
    profile = np.array([[0.,0.], [4.,0.], [5.,1.], [5.,4.], [0.,4.]])
    v = np.vstack([np.column_stack((profile, np.full(5, z))) for z in (0, 6)])
    hull = ConvexHull(v)
    f = hull.simplices.copy()
    a,b,c = v[f].transpose(1,0,2)
    rev = (np.cross(b-a,c-a)*hull.equations[:,:3]).sum(1) < 0
    f[rev] = f[rev,::-1]
    # Split every triangle at its centroid. Both support rails remain continuous.
    ids = np.arange(len(f)) + len(v)
    refined = np.vstack([np.column_stack((f[:,i], f[:,(i+1)%3], ids)) for i in range(3)])
    vertices = np.vstack((v, v[f].mean(1)))
    strip, = strips(mesh.Mesh(vertices,refined))
    assert np.allclose(strip[0], [5.,0.,3.]) and abs(strip[2]-1) < 1e-7
    assert not list(strips(mesh.Mesh(vertices,refined[:-1])))


def test_flat_section_centroid():
    from stl2f3d.skins import centre
    assert np.allclose(centre(np.array([[0.,0.],[1.,1.],[2.,2.]])), [1,1])


def test_opposed_bores():
    from stl2f3d.recognize import group_holes
    from stl2f3d.semantics import patterns

    def pair(clear=lambda *args: True, **override):
        first = dict(type="hole", kind="simple", diameter=3., depth=5., tip_angle=180.,
                     through=True, through_all=True, points=[[0.,0.,5.]], dir=[0.,0.,-1.])
        first.update(override)
        other = dict(first, points=[[10.,0.,0.], [20.,0.,0.]], dir=[0.,0.,1.])
        return group_holes([first, other], clear)

    h, = patterns(pair())
    assert h["points"] == [[0.,0.,5.], [10.,0.,5.], [20.,0.,5.]]
    assert h["layout"]["kind"] == "grid"
    assert len(pair(clear=lambda p, d, r: p[0] < 15)) == 2
    assert len(pair(clear=None)) == 2
    assert len(pair(kind="countersink", cs_diameter=6.)) == 2
    assert len(pair(through=False, through_all=False)) == 2
    assert len(pair(tip_angle=118.)) == 2


def test_drill_sections():
    import runpy
    section = runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "addin", "STL2F3D", "drill.py"))["section"]
    hole = dict(kind="simple", diameter=4, depth=8, tip_angle=118)
    apex = 8 + 2 / np.tan(np.radians(59))
    assert np.allclose(section(hole), [(0,-.1), (2,-.1), (2,8), (0,apex)])
    step = dict(hole, kind="counterbore", cb_diameter=8, cb_depth=3)
    assert np.allclose(section(step)[2:], [(4,3), (2,3), (2,8), (0,apex)])
    sink = dict(hole, kind="countersink", cs_diameter=8, cs_angle=90, through=True)
    assert np.allclose(section(sink)[2:], [(4,0), (2,2), (2,8), (0,8)])
    raises(ValueError, section, dict(step, cb_depth=9))
    raises(ValueError, section, dict(sink, cs_angle=0))


def test_split_bore():
    from copy import deepcopy
    from stl2f3d.facegraph import join_cylinder_patches, peel
    from stl2f3d.recognize import Recognizer
    from stl2f3d.segment import Segmenter

    tool = md.Manifold.cylinder(12, 2, 2, 64).translate((5, 5, -1))
    g = (CUBE - tool).to_mesh64()
    m = mesh.Mesh(g.vert_properties[:, :3], g.tri_verts)
    seg = Segmenter(m, 31, None)
    regs = seg.run()
    wall, = [i for i, r in enumerate(regs) if r.kind == "cyl"]
    other = deepcopy(regs[wall])
    other.surf.a *= -1
    other.faces = np.flatnonzero((m.label == wall) & (m.V[m.F, 0].mean(1) < 5))
    assert len(other.faces)
    m.label[other.faces] = len(regs)
    regs[wall].faces = np.flatnonzero(m.label == wall)
    regs.append(other)
    before = m.label.copy()
    rec = Recognizer(m)
    rec.tol = seg.tol
    healed, features = peel(rec, m, regs)
    h, = features
    assert h["kind"] == "simple" and abs(h["diameter"] - 4) < .01
    assert abs(healed.volume - 1000) < .01 and np.array_equal(before, m.label)
    other.surf.c[0] += .2
    assert join_cylinder_patches(m, regs) is m
    other.surf.c[0] -= .2
    other.sign = 1
    assert join_cylinder_patches(m, regs) is m


def test_face_graph():
    from manifold3d import Manifold as Solid
    from stl2f3d.mesh import Mesh
    from stl2f3d.recognize import Recognizer
    from stl2f3d.verify import simulate, compare

    def check(solid, expected):
        g = solid.to_mesh64()
        m = Mesh(g.vert_properties[:, :3], g.tri_verts)
        logs = []
        rec = Recognizer(m, log=logs.append)
        rec.graph_enabled = True
        fs = rec.run()
        actual = [s.split()[2] for s in logs if s.startswith('graph peel')]
        print(actual, [f['type'] for f in fs])
        assert sorted(actual) == sorted(expected)
        rebuilt = simulate(fs,1)[0].to_mesh64()
        result = compare(m, Mesh(rebuilt.vert_properties[:, :3],rebuilt.tri_verts))
        assert result['max'] < .1, result

    base = Solid.cube((30,25,8))
    box = Solid.cube((6,5,5)).translate((9,7,5))
    boss = Solid.cube((6,5,5)).translate((9,7,7))
    bore = Solid.cylinder(12,2,2,64).translate((5,5,-1))
    check(base, [])
    check(base - box, ['cut'])
    check(base + boss, ['join'])
    check(base - bore - bore.translate((15,0,0)), ['simple','simple'])
    check(base + boss - bore, ['simple','join'])
    recess = Solid.cylinder(4, 3, 3, 64).translate((5,5,6))
    taper = Solid.cylinder(2, 2, 4, 64).translate((5,5,7))
    check(base - bore - recess, ['counterbore'])
    check(base - bore - taper, ['countersink'])
    check(base + recess, [])
    check(base - bore.translate((0,0,4)), ['simple'])
    # a recess whose mouth climbs a wall has no flat rim: its bore is not taken away alone
    wall = Solid.cube((4,25,20))
    check(base + wall - bore - Solid.cylinder(30, 3, 3, 64).translate((5,5,5)), [])


def test_opposed_pockets():
    from stl2f3d.pockets import pockets, align_loft
    def ring(points):
        return dict(points=points, curves=[dict(t="line",a=i,b=(i+1)%len(points))
                    for i in range(len(points))], constraints=[], dims=[])
    square = [[1,1],[3,1],[3,3],[1,3]]
    tool = ring(square)
    base = ring([[0,0],[4,0],[4,4],[0,4]])
    base["points"].extend(square[::-1])
    base["curves"].extend(dict(t="line",a=4+i,b=4+(i+1)%4) for i in range(4))
    def pad(s,z,h,op):
        pl = dict(u=[1,0,0],v=[0,1,0],n=[0,0,1],o=[0,0,z],offset=z)
        return dict(type="extrude",op=op,body=0,plane=pl,dir=1,distance=h,sketch=s)
    fs = [pad(tool,2,5,"new"),pad(base,0,10,"join"),dict(type="fillet",edges=[dict(host=1)])]
    got = pockets(fs)
    assert [f["distance"] for f in got[:3]] == [10,2,3]
    assert got[2]["dir"] == -1 and got[2]["plane"]["offset"] == 10
    assert got[-1]["edges"][0]["host"] == 0 and len(base["points"]) == 8
    assert pockets(fs+[dict(type="mirror",of=[1])])[-1]["of"] == [1]
    base["points"][4] = [1.1,3]
    assert pockets(fs) is fs
    loft = dict(type="loft",sketch=tool,sketch2=ring([[2,1],*square[1:],square[0]]))
    align_loft(loft)
    assert np.allclose(loft["sketch2"]["points"],square)
    loft["sketch2"] = ring([[2,1.05],*square[1:],square[0]])
    align_loft(loft)
    assert len(loft["sketch2"]["points"]) == 5


def test_fillet_chains():
    from stl2f3d.manner import limit_chains
    def rim(*hosts):
        return dict(type="fillet",size=1,edges=[dict(host=h) for h in hosts])
    fs = [rim(1),dict(type="extrude"),rim(1),rim(2,1),rim(3)]
    limit_chains(fs)
    assert [bool(f.get("solo")) for f in fs] == [False,False,True,True,False]



def test_opposed_drills():
    from types import SimpleNamespace
    from stl2f3d.seats import seats
    theta = np.arange(16)*(-np.pi/8)
    ring = np.c_[np.cos(theta),np.sin(theta)]
    square = [[-4,-4],[4,-4],[4,4],[-4,4]]
    edges = [dict(t="line",a=j,b=(j+1)%4 if j<4 else 4+(j-3)%16) for j in range(20)]
    s = dict(points=square+ring.tolist(),curves=edges,constraints=[],dims=[])
    def pad(z,h,sketch,op):
        pl = dict(n=[0,0,1],u=[1,0,0],v=[0,1,0],o=[0,0,z],offset=z)
        return dict(type="extrude",dir=1,distance=h,plane=pl,sketch=sketch,body=0,op=op)
    fs = [pad(0,10,s,"new"),pad(3,4,dict(points=[[0,0]],curves=[dict(t="circle",r=1,c=0)]),"join"),
          dict(type="chamfer",size=.5,size2=.5,edges=[dict(host=0,p=[1,0,z]) for z in (0,10)])]
    tip = 3+1/np.tan(np.deg2rad(59))
    half = np.vstack([np.c_[r*ring,np.full(16,z)] for r,z in [(1.5,0),(1,.5),(1,3)]]+[[0,0,tip]])
    source = SimpleNamespace(V=half)
    assert seats(fs,source) is fs
    source.V = np.vstack((half,half*[1,1,-1]+[0,0,10]))
    got = seats(fs,source)
    assert len(got[0]["sketch"]["points"])==4 and len(s["points"])==20
    assert all(f["kind"]=="countersink" and f["depth"]==3 for f in got[1:])
    assert got[2]["dir"]==[0,0,-1] and got[2]["plane"]["offset"]==-10


def test_relief_span():
    from types import SimpleNamespace
    from stl2f3d.seats import extend_slopes
    plane = dict(n=[1,0,0],u=[0,1,0],v=[0,0,1],o=[3,0,0],offset=3)
    sketch = dict(points=[[0,0],[2,2],[2,4],[0,6]],
                  curves=[dict(t="line",a=j,b=(j+1)%4) for j in range(4)])
    fs = [dict(type="extrude",op="cut",dir=1,distance=5,plane=plane,sketch=sketch)]
    source = SimpleNamespace(N=np.array([[0,-1,1],[0,-1,-1]])/np.sqrt(2),
        F=np.arange(6).reshape(2,3),V=np.array([[1,0,0],[9,0,0],[1,2,2],[1,0,6],[9,0,6],[9,2,4]]))
    got = extend_slopes(fs,source)
    assert got[0]["distance"]==8 and got[0]["plane"]["offset"]==1 and plane["offset"]==3
    source.V[3,0]=2
    assert extend_slopes(fs,source) is fs



def test_rings_about_two_axes():
    """Points that were put right on a ring about one axis are left alone by the next: an empty ring once ended every way of telling a part"""
    from stl2f3d import rings, straighten
    m = of(md.Manifold.cylinder(20, 8, 8, 64))
    r = np.hypot(m.V[:, 0], m.V[:, 1])
    rough = mesh.Mesh(m.V * np.c_[1 + 0.01 / r * np.where(np.arange(len(r)) % 2, 1, -1), 1 + 0.01 / r * np.where(np.arange(len(r)) % 2, 1, -1), np.ones(len(r))], m.F)
    assert rings.true(rough)[1] == 2
    old, z = straighten.axes, np.array([0., 0., 1.])
    try:
        straighten.axes = lambda m: [z, z]
        got, n = rings.true(rough)
    finally:
        straighten.axes = old
    assert n == 2 and np.ptp(np.hypot(got.V[:, 0], got.V[:, 1])) < 2e-3


def test_rails_from_any_start():
    """Where the outline of a slice begins is chance: faint corners stay where they are all the same, and a hull stays one loft"""
    from stl2f3d import shells
    rng, zs = np.random.default_rng(3), np.linspace(0, 130, 48)
    C = np.array([[0, 0], [60, -12], [105, -4], [118, 30], [60, 62], [2, 30]], float)      # (some of these turn by little)
    rings = []
    for z in zs:
        k, P = 1 - 0.6 * (z / 130) ** 2, []
        for a, b in zip(C, np.roll(C, -1, 0)):
            P += [a + (b - a) * t for t in np.linspace(0, 1, 12, endpoint=False)]
        rings.append(np.roll(np.array(P) * k, int(rng.integers(0, 9)), 0))
    R = shells.Rails(zs, rings)
    assert len(R.run) == 48 and len(R.S) >= 5
    for row in R.S:
        q = np.array([R.B[i][1](np.array([x]))[0] / (1 - 0.6 * (zs[i] / 130) ** 2) for i, x in zip(R.run, row)])
        assert np.ptp(q, axis=0).max() < 0.5


def test_free_form():
    """What is extruded or turned square to the axes is no skin; an egg is nothing else"""
    from stl2f3d import convert
    rod = md.Manifold.cylinder(40, 9, 9, 200).rotate([0, 90, 0])
    egg = md.Manifold.sphere(20, 160).scale([1, 1.5, 0.7])
    assert convert.free_form(of(CUBE.scale([3, 2, 1]) + rod)) < 0.02 and convert.free_form(of(egg)) > 0.9


def test_many_facets():
    """With more than 46340 facets the numbers of their pairs once ran out of 32 bits, and no rounding of a large part was ever taken off"""
    from stl2f3d import sharpen
    f = sharpen.Facets(of(md.Manifold.sphere(40, 400)), 1e-3)
    assert f.n > 46340 and f.a.min() >= 0 and f.b.max() < f.n


def test_openings():
    """A duct that changes on its way is found by itself, whatever the block around it is like; one that would cut into the part is not taken"""
    from stl2f3d import shells
    duct = md.Manifold.extrude(md.CrossSection.square((18, 12), True), 30, 30, 0, (0.6, 0.9))
    b = md.Manifold.cube((40, 30, 30)).translate((-20, -15, 0)) - duct
    lofts = [f for _, f in shells.Stack(b, np.array([0., 0., 1.]), 41, 0.0).lofts(0.05, time.time() + 60)]
    got = shells.openings(b, lofts)
    assert len(got) == 1 and got[0]["type"] == "loft" and abs(got[0]["distance"] - 30) < 0.1
    assert shells.openings(b.translate((-9, 0, 0)), got) == []


def test_way_to_slice_a_thin_skin():
    """A trough that swings to the side: its slices hardly lie on each other whichever way they are cut, but along z its outer skin is one loft"""
    from stl2f3d import shells
    S = [(z, 14 * np.sin(z / 30)) for z in np.linspace(0, 90, 46)]
    U = lambda w, d, y: np.array([[-w, y + 30], [-w, y + 6], [-w + 6, y], [w - 6, y], [w, y + 6], [w, y + 30]]) + [0, d]
    def skin(w, d):
        P = [U(w * (1 - z / 400), d, y) for z, y in S]
        n, k = len(P), 6
        V = np.vstack([np.c_[p, np.full(k, z)] for p, (z, _) in zip(P, S)])
        F = [q for i in range(n - 1) for j in range(k) for q in ((i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k), (i * k + j, (i + 1) * k + (j + 1) % k, (i + 1) * k + j))]
        F += [(0, j + 1, j) for j in range(1, k - 1)] + [((n - 1) * k, (n - 1) * k + j, (n - 1) * k + j + 1) for j in range(1, k - 1)]
        m = mesh.Mesh(V, F)
        m = m if m.volume > 0 else m.flipped()
        return md.Manifold(md.Mesh64(vert_properties=m.V, tri_verts=m.F.astype(np.uint64)))
    b = skin(20, 0) - skin(18, 2)
    assert not b.is_empty() and abs(shells.along_first(b, list(np.eye(3)), time.time() + 60)[0][2]) == 1
    # and what is hollow is cut after all of the skin it lies in, though it reaches a little way out at the open side
    fs = [f for _, f in shells.Stack(b, np.array([0., 0., 1.]), 41, shells.TAUT).lofts(0.25, time.time() + 60)]
    assert {f["op"] for f in fs} == {"join", "cut"} and shells.weed(fs, b, time.time() + 60)[2] < 0.25 * b.volume()
    trough, hollow = np.array([[0, 0], [20, 0], [20, 10], [0, 10]], float), np.array([[1, -0.05], [19, -0.05], [19, 9], [1, 9]], float)
    assert shells.mostly_inside(trough, hollow) and not shells.mostly_inside(trough, hollow + [30, 0])


def test_rounding_is_one_corner():
    """A rounded corner shows as two or three bends that come and go from slice to slice; taken as one, its rail goes all the way"""
    from stl2f3d import shells
    zs, rings = np.linspace(0, 90, 48), []
    for i, z in enumerate(zs):
        r, w, y = 3.0 + 0.3 * np.sin(z / 9), 20 - z / 30, 12 * np.sin(z / 40)
        box = md.CrossSection.square((2 * (w - r), 24 - 2 * r), True).offset(r, md.JoinType.Round, 2.0, 32).translate((0, y))
        rings.append(np.roll(np.asarray(box.to_polygons()[0], float), 3 * i, 0))
    R, S, i, j = shells.railed(zs, rings)
    assert len(R.S) == 4 and j - i == 48 and all(len(q.ents) == 4 for _, q in S)


def test_shell_of_any_shape():
    """A wall of one thickness: the thickness, the sides one can look into (curved ones as well), and the Shell that makes it"""
    from stl2f3d import faces, hollow
    from stl2f3d.loops import Loop
    box = md.Manifold.cube((60, 40, 30))
    cone, back = md.Manifold.cylinder(60, 20, 14, 96), md.Manifold.cube((60, 60, 80)).translate((8, -30, -5))
    for whole, part, count in ((box, box - md.Manifold.cube((56, 36, 30)).translate((2, 2, 2)), 1),
                               (cone - back, cone - md.Manifold.cylinder(60, 17.99, 11.99, 96) - back, 3)):
        m = of(part)
        t, share = hollow.wall(m)
        opens = hollow.gaps(whole, m, t)
        assert abs(t - 2) < 0.011 and share > 0.8 and len(opens) == count
        f = dict(type="shell", op="shell", thickness=2.0, open_faces=[p for p, _ in opens], normals=[n for _, n in opens], body=0)
        got = whole - hollow.scooped(whole, 2.0, opens)
        assert (got - part).volume() + (part - got).volume() < 3e-3 * part.volume()
        assert verify.simulate([f], 1, start=[whole])[0].volume() == got.volume()
    block = dict(type="extrude", op="new", body=0, dir=1, distance=30.0, loops=[Loop([dict(t="line", a=np.array(a, float), b=np.array(b, float)) for a, b in
                 (((0, 0), (60, 0)), ((60, 0), (60, 40)), ((60, 40), (0, 40)), ((0, 40), (0, 0)))], None)], plane=dict(n=[0, 0, 1], u=[1, 0, 0], v=[0, 1, 0], o=[0, 0, 0], offset=0.0))
    f = dict(type="shell", op="shell", thickness=2.0, open_faces=[[30, 20, 30]], normals=[[0, 0, 1]], body=0)
    made = verify.simulate([block, f], 1)[0]
    assert faces.shape(of(made), of(made), made, [block, f])["made"] == 11      # five outside, five inside and the rim


def test_round_ducts():
    """An outline without corners is followed as well, and drawn as one curve: a circle, an ellipse or a closed spline; a duct that stays the same is no loft"""
    from stl2f3d import shells
    t, n = np.arange(96) * 2 * np.pi / 96, 40

    def duct(outline):
        P = [outline(h) for h in np.linspace(0, 1, n)]
        V, k = np.vstack([np.c_[p, np.full(96, 30 * i / (n - 1))] for i, p in enumerate(P)]), 96
        F = [w for i in range(n - 1) for j in range(k) for w in ((i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k), (i * k + j, (i + 1) * k + (j + 1) % k, (i + 1) * k + j))]
        F += [(0, j + 1, j) for j in range(1, k - 1)] + [((n - 1) * k, (n - 1) * k + j, (n - 1) * k + j + 1) for j in range(1, k - 1)]
        return md.Manifold(md.Mesh64(vert_properties=V, tri_verts=np.array(F, np.uint64)))
    for outline, kind, most, curve in ((lambda h: np.c_[9 * (1 - 0.4 * h) * np.cos(t), 6 * (1 - 0.1 * h) * np.sin(t)], "loft", 3, ("circle", "ellipse")),
                                       (lambda h: np.c_[7 * np.cos(t) + 6 * h * h, 7 * np.sin(t)], "loft", 3, ("circle",)),
                                       (lambda h: np.c_[(8 + 1.5 * np.cos(t) - 2 * h) * np.cos(t), (6 + h) * np.sin(t)], "loft", 3, ("spline",)),
                                       (lambda h: np.c_[9 * np.cos(t), 5 * np.sin(t)], "extrude", 2, ("ellipse",))):
        d = duct(outline)
        b = md.Manifold.cube((44, 34, 30)).translate((-20, -17, 0)) - d
        got = shells.openings(b, [shells.upright(f) for _, f in shells.Stack(b, np.array([0., 0., 1.]), 41, 0.0).lofts(0.05, time.time() + 60)])
        assert len(got) == 1 and got[0]["type"] == kind and 2 + len(got[0].get("mids", [])) <= most
        assert all(len(q.ents) == 1 and q.ents[0]["t"] in curve for q in got[0]["loops"] + got[0].get("loops2", []))
        q = verify.simulate([dict(got[0], op="new", body=0)], 1)[0]
        assert (q - d).volume() + (d - q).volume() < 0.006 * d.volume()
    cone = duct(lambda h: np.c_[(9 - 4 * h) * np.cos(t), (9 - 4 * h) * np.sin(t)])      # round about one axis: turned, not lofted
    assert not [f for _, f in shells.Stack(md.Manifold.cube((44, 34, 30)).translate((-20, -17, 0)) - cone, np.array([0., 0., 1.]), 41, 0.0).lofts(0.05, time.time() + 60) if f["op"] == "cut"]


def test_side_that_shrinks_to_a_point():
    from stl2f3d import shells
    line = np.c_[np.linspace(0, 10, 129), np.zeros(129)]
    assert shells.points([np.zeros((129, 2)), line]) == shells.points([line]) == [0, 32, 64, 96, 128]


def test_as_long_as_it_helps():
    """Without a limit a part is searched again with twice the time until it is right, or until two rounds in a row bring nothing; what was found is never lost"""
    from stl2f3d import convert
    faces = dict(part=10, made=10, films=0, edges=0, pieces=1, first=1.0, biggest=1.0)
    rec = lambda within: (dict(features=[], deviation=dict(within=within, max=0.01 if within == 1 else 5.0), unexplained=[], complete=within == 1, faces=faces, cost=3), None, [], ("puzzle", 0))

    def run(results, patient, budget=400):
        asked, todo = [], list(results)

        def fake(*a):
            asked.append(a[8])
            got = todo.pop(0)
            if got is None:
                raise RuntimeError("no history found in time")
            return rec(got)
        old, env = convert.best_history, os.environ.get("STL2F3D_PATIENT")
        convert.best_history, os.environ["STL2F3D_PATIENT"] = fake, str(int(patient))
        try:
            got = convert.thorough(None, "x", "mm", 31.0, 0.1, None, [], lambda s: None, budget)
        except RuntimeError:
            got = None
        finally:
            convert.best_history = old
            os.environ.pop("STL2F3D_PATIENT") if env is None else os.environ.update(STL2F3D_PATIENT=env)
        return got and got[0]["deviation"]["within"], asked
    assert run([1.0, 0.5], True) == (1.0, [400])
    assert run([0.5, 0.7, 0.6, 1.0, 0.9], True) == (1.0, [400, 800, 1600, 1600])
    assert run([0.5, 0.7, 0.6, 0.7, 0.9], True) == (0.7, [400, 800, 1600, 1600])
    assert run([None, 0.4, 1.0], True, 40) == (1.0, [40, 80, 160])
    assert run([None] * 9, True)[0] is None
    assert run([0.5, 0.9], False) == (0.5, [400]) and run([None, 0.9], False, 40) == (0.9, [40, 120]) and run([None, 0.9], False) == (None, [400])


def test_one_loft_where_one_will_do():
    """A hull whose floor has a window for most of its height is one skin, and the mouth of a hollow comes clear out of it"""
    from stl2f3d import shells
    size = lambda h: np.sqrt(1 - (h / 150) ** 2)
    base = np.array([(-40, 0), (40, 0), (48, 22), (0, 38), (-48, 22)], float)
    z = np.linspace(0, 120, 60)
    V = np.vstack([np.c_[base * [size(h), size(h) ** 1.3], np.full(5, h)] for h in z])
    F = [t for i in range(59) for j in range(5) for t in ((i * 5 + j, i * 5 + (j + 1) % 5, i * 5 + 5 + (j + 1) % 5), (i * 5 + j, i * 5 + 5 + (j + 1) % 5, i * 5 + 5 + j))]
    F += [(0, j + 1, j) for j in range(1, 4)] + [(295, 295 + j, 296 + j) for j in range(1, 4)]
    hull = md.Manifold(md.Mesh64(vert_properties=V, tri_verts=np.array(F, np.uint64)))
    part = hull - md.Manifold.cube([60, 20, 130], True).translate([0, 0, 50])
    skin = [f for d, f in shells.Stack(part, np.array([0, 0, 1.0]), 81, shells.TAUT).lofts(0.05, 9e99) if f["op"] == "join"]
    assert len(skin) == 1 and abs(skin[0]["distance"] - 120) < 0.1 and len(skin[0]["loops"][0].ents) == 5
    assert all("followed" not in f for f in skin)
    square, cup = np.array([[0, 0], [40, 0], [40, 20], [0, 20.0]]), np.array([[3, 3], [37, 3], [35, 20.05], [5, 20.05]])
    q = shells.opened(cup, square, 1.0)
    assert np.allclose(q[:2], cup[:2]) and np.allclose(q[2:, 1], 21.05) and abs(np.linalg.det([q[2] - q[1], cup[2] - cup[1]])) < 1e-9
    shut = cup * [1, 0.5]
    assert np.allclose(shells.opened(shut, square, 1.0), shut)


def test_every_step_earns_its_faces():
    from stl2f3d import faces, worth
    from stl2f3d.loops import Loop

    def box(x, y, w, d, h, op):
        P = [np.array([x + a * w / 2, y + b * d / 2]) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        q = Loop([dict(t="line", a=P[k], b=P[(k + 1) % 4]) for k in range(4)], None)
        q.raw = np.array(P)
        return dict(type="extrude", op=op, body=0, plane=FLOOR, loops=[q], dir=1, distance=float(h))
    comb = [box(-18 + 4 * k, 0, 1, 30, 20.15, "join") for k in range(10)]       # ridges nobody can see
    good = [box(0, 0, 40, 30, 20, "new"), box(0, 0, 20, 10, 30, "join")]
    m = of(verify.simulate(good, 1)[0])
    assert len(worth.earned(good + comb, m, 9e99)) == 2 and len(worth.earned(good, m, 9e99)) == 2
    A = np.array([500.0, 400, 100, 0.01, 0.01, 0.01])
    assert faces.told(A, 0) == (3, 3) and faces.told(A, 2) == (5, 1)


def test_post_through_a_roof():
    """A round post that comes out through a roof ends where it ends, all of it: not one half of it here and the other half there"""
    from stl2f3d.hand import Hand
    post, up = md.CrossSection.circle(3, 48), np.array([0, 0, 1.0])
    part = md.Manifold.cylinder(17, 3, 3, 48) + md.Manifold.cube((10, 20, 10)).translate((-10, -10, 10))
    wrong = md.Manifold.extrude(post, 20) - part                       # above 17, beside the block
    got = list(Hand.shorter(post, up, 0.0, 20.0, wrong, 1.0))
    assert len(got) == 1 and abs(got[0][0].area() - post.area()) < 0.05 and got[0][1] == 0 and abs(got[0][2] - 17) < 0.01, got
    beam = md.Manifold.extrude(post, 20) - md.Manifold.cube((20, 20, 40)).translate((0, -10, -10))
    assert not list(Hand.shorter(post, up, 0.0, 20.0, md.Manifold.extrude(post, 20) - beam, 1.0))    # wrong all along: nothing to end sooner


def test_lofts_of_circles():
    """Between two equal circles side by side lies a hole drilled at an angle, and about one axis a cone: nobody lofts those"""
    from stl2f3d.semantics import plain_lofts
    from stl2f3d.loops import Loop

    def round_(x, r, z):
        q = Loop([dict(t="circle", c=np.array([x, 0.0]), r=r, ccw=True)], None)
        q.raw = q.polygon(0.01)
        return dict(FLOOR, o=[0, 0, z], offset=z), [q]
    way = np.radians(10)
    block = md.Manifold.cube((30, 30, 16), True).translate((0, 0, 8))
    drill = md.Manifold.cylinder(60, 1.75, 1.75, 96, True).rotate((0, np.degrees(way), 0)).translate((0, 0, 8))
    (p0, l0), (p1, l1) = round_(-8 * np.tan(way), 1.7635, 0.0), round_(8 * np.tan(way), 1.7635, 16.0)
    Q = np.array([[-15.0, -15], [15, -15], [15, 15], [-15, 15]])
    q = Loop([dict(t="line", a=Q[k], b=Q[(k + 1) % 4]) for k in range(4)], None)
    q.raw = Q
    body = dict(type="extrude", op="new", body=0, plane=FLOOR, loops=[q], dir=1, distance=16.0)
    loft = dict(type="loft", op="cut", body=0, plane=p0, plane2=p1, loops=l0, loops2=l1, dir=1, distance=16.0, name="Loft Cut")
    got = plain_lofts([body, loft], block - drill)[1]
    assert got["type"] == "extrude" and got["name"] == "Extrude Cut" and abs(got["loops"][0].ents[0]["r"] - 1.75) < 1e-6 and abs(got["plane"]["n"][2] - np.cos(way)) < 1e-6, got
    (p0, l0), (p1, l1) = round_(0, 5.0, 0.0), round_(0, 4.0, 16.0)
    loft = dict(loft, plane=p0, plane2=p1, loops=l0, loops2=l1)
    got = plain_lofts([body, loft], block - md.Manifold.cylinder(16, 5, 4, 200))[1]
    assert got["type"] == "revolve" and got["op"] == "cut"
    assert plain_lofts([body, loft], block - md.Manifold.cylinder(16, 5, 4, 200).translate((3, 0, 0)))[1]["type"] in ("loft", "revolve")


def test_pieces_that_hang_together_by_a_film():
    """A tube two hundredths too thin leaves a film all along it, and by that two plates at its ends are one leftover: taken apart
    they are two plates, each offered in one piece with its hole, also one that looks no way the world does"""
    from stl2f3d import air, hand
    from stl2f3d.recognize import Recognizer
    tilt = lambda q: q.rotate((0, 24, 17))
    plate = md.Manifold.cube((30, 24, 2), True) - md.Manifold.cylinder(9, 2, 2, 48, True).translate((9, 5, 0))
    one, two = tilt(plate).translate((-40, 0, 0)), md.Manifold.cube((2, 20, 20), True).translate((40, 0, 0))
    tube = lambda r: md.Manifold.cylinder(80, r, r, 64, True).rotate((0, 90, 0))
    part, H = one + two + tube(3.0), tube(2.98)
    m = of(part)
    h = hand.Hand(Recognizer(m, 31.0), m, 0.02, 9e99)
    h.seen = {}
    left = max((h.b - H).decompose(), key=lambda q: q.volume())
    got = [q for q in h.freed("join", left) if q.volume() > 100]
    assert len(got) == 2 and abs(sum(q.volume() for q in got) / (one + two - H).volume() - 1) < 0.02, got
    q = max(got, key=lambda q: q.volume())
    n = np.array(tilt(md.Manifold.cube((1, 1, 1)).translate((0, 0, 1e6))).bounding_box()).reshape(2, 3).mean(0)
    n = n / np.linalg.norm(n)
    assert any(abs(d @ n) > 0.99999 for d in hand.flats(hand.mesh(q)))
    best = max(h.bars(q, "join"), key=lambda b: (b[4] ^ q).volume())
    assert abs(best[1] @ n) > 0.99999 and best[0].num_contour() == 2 and abs(best[4].volume() / plate.volume() - 1) < 0.02, best[4].volume()
    big = air.thicker(md.Manifold.cube((10, 10, 10)), 0.05)
    assert abs(big.volume() - 10.1 ** 3) < 3 and abs(air.thicker(tube(3.0), -0.05).volume() / tube(2.95).volume() - 1) < 3e-3


def test_what_is_lettering():
    """Letters stand close together and are of one size; scraps all over a face are something else that is still missing"""
    from stl2f3d.manner import written
    L = md.CrossSection([np.array([[0, 0], [4, 0], [4, 1], [1, 1], [1, 6], [0, 6.0]])])
    at = lambda X: [L.translate(x) for x in X]
    assert written(at([(0, 0), (5, 0), (10, 0), (15, 0)]), 0.6)
    assert not written(at([(0, 0), (60, 0), (0, 40), (60, 40)]), 0.6) and not written(at([(0, 0), (5, 0)]), 0.6)
    assert not written(at([(0, 0), (5, 0), (200, 0), (205, 0)]), 0.6) and not written(at([(0, 0), (5, 0), (10, 0)]), 5.0)
    hair = [md.CrossSection.square((0.1, 6)).rotate(40).translate((3 * k, 0)) for k in range(5)]
    assert not written(hair, 0.6)


def test_ear_on_a_big_leftover():
    """Where half the part is still missing in one piece, an ear that is a hundredth of it is still a step worth doing"""
    from stl2f3d import hand
    from stl2f3d.recognize import Recognizer
    ball = md.Manifold.sphere(20, 160).scale((1.0, 0.8, 1.2)).translate((0, 0, 30))         # nothing a straight bar could fill
    base = md.Manifold.cube((60, 60, 10), True)
    ear = md.Manifold.cube((8, 6, 7), True).translate((0, 15, 30))
    b = base + ball + ear
    m = of(b)
    rec = Recognizer(m, 31.0)
    rec.tol = 0.1
    h = hand.Hand(rec, m, 0.1, time.time() + 60)
    h.seen, h.turn, h.axis = {}, None, ()
    hit = h.far(h.P, base, hand.NEAR) < hand.NEAR
    todo = [("join", q) for q in (h.b - base).decompose()]
    assert len(todo) == 1
    h.stray = h.astray(base)
    h.step(base, hit, todo)
    bars = next(v for k, v in h.seen.items() if k[0] == "join" and isinstance(v, list) and v and isinstance(v[0], tuple))
    out = ear - ball
    assert any((x[4] ^ out).volume() > 0.5 * out.volume() for x in bars), len(bars)


def test_crumpled_crust():
    """What a loft leaves over can be a crust with thousands of folds. Grown by a few hundredths it cuts through itself everywhere, and
    the next look at it never came back"""
    from stl2f3d import air
    from stl2f3d.hand import Hand
    n, r = 60, np.random.default_rng(1)
    g = np.arange(n + 1) * 0.2
    x, y = np.meshgrid(g, g, indexing="ij")
    k = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel()
    F = np.vstack([np.c_[k, k + n + 1, k + n + 2], np.c_[k, k + n + 2, k + 1]])
    rim = np.concatenate([np.arange(n) * (n + 1), n * (n + 1) + np.arange(n), (n - np.arange(n)) * (n + 1) + n, n - np.arange(n)])
    a, b, m = rim, np.roll(rim, -1), (n + 1) ** 2
    F = np.vstack([F, F[:, ::-1] + m, np.c_[a, a + m, b + m], np.c_[a, b + m, b]]).astype(np.uint64)
    fold = r.uniform(0, 0.3, x.shape)
    layer = lambda z: np.c_[x.ravel(), y.ravel(), (z + fold + r.uniform(-0.02, 0.02, x.shape)).ravel()]
    crust = md.Manifold(md.Mesh64(vert_properties=np.vstack([layer(0.4), layer(0)]), tri_verts=F))
    bare = crust ^ air.thicker(crust, -0.05)
    assert bare.num_tri() > 10000 and Hand.grown(bare, crust).num_tri() < 1.1 * bare.num_tri()
    cube = md.Manifold.cube((5, 5, 5), True)
    assert abs(Hand.grown(md.Manifold.cube((4.9, 4.9, 4.9), True), cube).volume() - 125) < 0.1


def test_outlines_run_into_what_is_there():
    """A plate that meets a tube is drawn on into the tube, not along the line where they meet; a round bar through it is no hole in it;
    and a notch in the rim of a disc goes on into the open"""
    from stl2f3d import air, eased
    up = np.array([0, 0, 1.0])
    tube = md.Manifold.cylinder(60, 3, 3, 96, True).rotate((90, 0, 0))
    post = md.Manifold.cylinder(30, 3, 3, 96, True).translate((12, 0, 0))
    plate = md.Manifold.cube((20, 20, 2), True).translate((10, 0, 0))
    H, b = tube + post, tube + post + plate
    c = (b - H).slice(0.0)
    assert c.num_contour() == 2
    got = eased.eased("join", c, up, -1.0, 1.0, H, b)
    assert got[0].num_contour() == 1 and got[0].num_vert() < 8 and got[0].bounds()[0] < 2.75 and got[2:] == (-1.0, 1.0), got
    G = H + air.prism(*got)
    assert (G - b).volume() + (b - G).volume() < 0.01
    disc = md.Manifold.cylinder(4, 20, 20, 200, True)
    b = disc - md.Manifold.cube((10, 8, 10), True).translate((18, 0, 0))
    got = eased.eased("cut", (disc - b).slice(0.0), up, -2.0, 2.0, disc, b)
    assert got[0].num_vert() < 8 and got[2] < -2.1 and got[3] > 2.1, got
    G = disc - air.prism(*got)
    assert (G - b).volume() + (b - G).volume() < 0.01


def test_strip_in_the_open():
    """What was left standing far from every wall of the part is no less wrong for that"""
    from stl2f3d import hand
    from stl2f3d.recognize import Recognizer
    box = md.Manifold.cube((60, 40, 30), True) - md.Manifold.cube((50, 60, 40), True).translate((0, 0, 20))
    strip = md.Manifold.cube((52, 1, 1), True).translate((0, 0, 10))
    m = of(box)
    h = hand.Hand(Recognizer(m, 31.0), m, 0.02, 9e99)
    h.seen = {}
    H = box + strip
    hit = h.far(h.P, H, 0.08) < 0.08
    best = h.steps(H, hit)
    assert best and best[2] == "cut" and (strip - box - best[3]).volume() < 1, best
    Y, n = h.astray(box)
    assert len(Y) == 0 and len(h.astray(H)[0]) > 0


def test_errors_of_the_geometry_kernel():
    """They have to be of a kind that the guards catch"""
    def bad(*a):
        return md.Manifold.cube((-1, 2, 3)).num_tri()
    raises(ValueError, verify.plain_errors(bad))


def test_light_mesh():
    """A very fine mesh is looked at with far fewer triangles, that hardly move, and its faces are counted on the full one"""
    from stl2f3d import convert, faces
    m = of(md.Manifold.sphere(30, 400) + md.Manifold.cylinder(60, 12, 12, 200))
    q = convert.prepared(m, 0.1)
    true, k, thin = q.ready
    assert len(m.F) > 50000 and len(thin.F) < 0.5 * len(m.F) and abs(thin.volume / m.volume - 1) < 2e-3
    assert verify.compare(m, thin)["max"] < 0.03 and true.faces == faces.of_part(true)
    small = convert.prepared(of(CUBE), 0.1)
    assert not hasattr(small, "ready")


def test_one_face_on_one_spline():
    """A wall that stands on a spline is drawn with few points, and counted as one face: extruded, turned, and with a slot cut into it"""
    from stl2f3d import faces, verify
    from stl2f3d.loops import Loop, evened, spline_curve
    x = np.linspace(0, 40, 60)
    top = np.c_[x, 12 + 3 * np.sin(x / 5) + 0.02 * x][::-1]
    fine = spline_curve(top, 32)
    lean = evened(spline_curve(top, 8))
    off = [np.hypot(*(np.c_[np.interp(fine[:, 0], lean[::-1, 0], lean[::-1, 0]), np.interp(fine[:, 0], lean[::-1, 0], lean[::-1, 1])] - fine).T).max()]
    assert len(lean) < 130 and max(off) < 0.006, (len(lean), off)
    assert np.abs(lean[0] - top[0]).max() < 1e-9 and np.abs(lean[-1] - top[-1]).max() < 1e-9
    P = [np.array(p, float) for p in ((0, 0), (40, 0), top[0], top[-1])]
    line = lambda a, b: dict(t="line", a=a, b=b)
    q = Loop([line(P[0], P[1]), line(P[1], P[2]), dict(t="spline", a=P[2], b=P[3], pts=top), line(P[3], P[0])], None)
    pl = dict(u=[1, 0, 0], v=[0, 1, 0], n=[0, 0, 1], o=[0, 0, 0], offset=0.0)
    f = dict(type="extrude", op="new", body=0, plane=pl, loops=[q], dir=1, distance=10.0)
    b = verify.simulate([f], 1)[0]
    assert faces.of_solid(b) == 6, faces.of_solid(b)
    box = [np.array(p, float) for p in ((18, 5), (22, 5), (22, 30), (18, 30))]
    slot = dict(type="extrude", op="cut", body=0, plane=pl, loops=[Loop([line(a, c) for a, c in zip(box, box[1:] + box[:1])], None)], dir=1, distance=10.0)
    assert faces.of_solid(verify.simulate([f, slot], 1)[0]) == 10         # the spline is in two pieces now
    turn = dict(type="revolve", op="new", body=0, loops=[q], axis2d=[[0, 0], [0, 1]], point=[0, 0, 0], angle=360,
                plane=dict(u=[1, 0, 0], v=[0, 0, 1], n=[0, -1, 0], o=[0, 0, 0], offset=0.0))
    b = verify.simulate([turn], 1)[0]
    assert faces.of_solid(b) == 3 and b.num_tri() < 20000, (faces.of_solid(b), b.num_tri())


def test_steps_weighed_from_where_they_are():
    """Weighing a history step by step from the bodies in between says the same as working all of it out every time"""
    import time
    from stl2f3d import verify, worth
    from stl2f3d.loops import Loop

    def block(op, x0, y0, x1, y1, z, h):
        P = [np.array(p, float) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        return dict(type="extrude", op=op, body=0, loops=[Loop([dict(t="line", a=a, b=b) for a, b in zip(P, P[1:] + P[:1])], None)], dir=1, distance=float(h),
                    plane=dict(u=[1, 0, 0], v=[0, 1, 0], n=[0, 0, 1], o=[0, 0, z], offset=float(z)))
    good = [block("new", 0, 0, 40, 30, 0, 10), block("join", 5, 5, 15, 25, 10, 8), block("cut", 20, 5, 35, 25, 4, 6)]
    g = verify.simulate(good, 1)[0].to_mesh64()
    m = mesh.Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))
    combs = [block("cut", 22 + 0.9 * k, 26, 22.3 + 0.9 * k, 29.9, 9.9, 0.1) for k in range(14)]       # faces, and nothing for them
    kept = worth.earned(good[:2] + combs[:7] + good[2:] + combs[7:], m, time.time() + 60)
    assert all(any(f is q for q in kept) for f in good)
    assert len(kept) < 12, len(kept)


def test_the_sheet_without_what_is_on_it():
    """A bent sheet with a ring, a block and holes on it: the sheet alone, smooth where they stood. A flat part of it is no detail"""
    from stl2f3d import islands
    of = lambda b: mesh.Mesh(np.asarray(b.to_mesh64().vert_properties)[:, :3], np.asarray(b.to_mesh64().tri_verts).astype(int))
    tube = lambda r, h: md.Manifold.cylinder(h, r, r, 180)
    sheet = (tube(60, 80) - tube(57, 90).translate([0, 0, -5])) ^ md.Manifold.cube([50, 70, 80]).translate([-25, 0, 0])
    ring = (tube(9, 12) - tube(6, 14).translate([0, 0, 3])).rotate([90, 0, 0]).translate([0, 58, 40])
    block = md.Manifold.cube([8, 12, 6]).translate([-18, 46, 8])
    b = sheet + ring + block - tube(2, 30).rotate([90, 0, 0]).translate([14, 70, 66])
    got, gone = islands.bare(of(b))
    c = md.Manifold(md.Mesh64(vert_properties=got.V, tri_verts=got.F.astype(np.uint64)))
    assert len(gone) >= 3 and abs(c.volume() - sheet.volume()) < 2e-3 * sheet.volume(), (len(gone), c.volume(), sheet.volume())
    assert (c - sheet).volume() + (sheet - c).volume() < 2e-3 * sheet.volume()
    assert islands.bare(of(sheet)) is None
    # nothing that lies smoothly in the surface round it, and no hole that leads to the rest of the part
    lump = md.Manifold.hull_points(np.vstack([np.asarray(md.Manifold.sphere(10, 64).to_mesh64().vert_properties)[:, :3] * [1, 1, 0.999], [[3, 3, 9.0]]]))
    assert islands.bare(of(lump)) is None


def test_details_come_back_as_steps():
    """A bent sheet with a post, a stepped hole and a row of slots: lofted without them, and every one of them is there in the end"""
    from stl2f3d import convert, islands, verify
    of = lambda b: mesh.Mesh(np.asarray(b.to_mesh64().vert_properties)[:, :3], np.asarray(b.to_mesh64().tri_verts).astype(int))
    tube = lambda r, h: md.Manifold.cylinder(h, r, r, 180)
    sheet = (tube(60, 80) - tube(54, 90).translate([0, 0, -5])) ^ md.Manifold.cube([60, 70, 80]).translate([-30, 0, 0])
    flat = lambda r, h, x, z, y: tube(r, h).rotate([90, 0, 0]).translate([x, y, z])
    post = flat(4, 12, 0, 20, 56)
    holes = flat(2, 30, 0, 60, 70) + flat(4, 12, 0, 60, 70)
    slots = [md.Manifold.cube([3, 30, 10]).translate([x, 45, 36]) for x in (-15, -8, 8, 15)]
    b = sheet + post - holes
    for q in slots:
        b = b - q
    m = of(b)
    convert.bare_of_details(m)
    assert m.sheet is not None and len(m.details) >= 6, [(f["op"], f["lo"], f["hi"]) for f in m.details]
    fs = islands.drawn(m.details, m, 1e-3)
    assert min(len(f["loops"]) for f in fs if f["op"] == "cut") >= 1 and any(len(f["loops"]) == 4 for f in fs), [(f["op"], len(f["loops"])) for f in fs]
    H = md.Manifold(md.Mesh64(vert_properties=m.sheet.V, tri_verts=m.sheet.F.astype(np.uint64)))
    for f in fs:
        H = verify.simulate([f], 1, start=[H])[0]
    assert (H - b).volume() + (b - H).volume() < 0.004 * b.volume(), ((H - b).volume(), (b - H).volume())
    rec, _, feats = convert.attempt(m, "x.stl", "mm", 31.0, 0.1, None, [], "shell", 3, None, lambda s: None)[:3]
    kinds = [f["type"] for f in rec["features"]]
    assert rec["deviation"]["within"] > 0.97 and len(kinds) < 16, (rec["deviation"]["within"], kinds)
    assert len(islands.added(feats, m.details, m, 1e-3)) == len(feats)         # nothing of it is missing any more


def test_a_hole_in_the_mirror_plane():
    """Half of a hole is none: it is drilled after the Mirror, as one hole"""
    from stl2f3d import convert, halves
    box = lambda a, b: md.Manifold.cube([float(y - x) for x, y in zip(a, b)]).translate([float(x) for x in a])
    hole = lambda x, y, r: md.Manifold.cylinder(20, r, r, 96).translate([x, y, -5])
    b = box((0, 0, 0), (40, 30, 6)) + box((0, 0, 5), (6, 30, 20)) + box((34, 0, 5), (40, 30, 20)) - hole(11, 8, 1.5) - hole(29, 8, 1.5)
    of = lambda b: mesh.Mesh(np.asarray(b.to_mesh64().vert_properties)[:, :3], np.asarray(b.to_mesh64().tri_verts).astype(int))
    m = of(b - hole(20, 15, 4))
    plane = halves.plane(m)
    half = convert.attempt(halves.half(of(b), *plane), "x.stl", "mm", 31.0, 0.1, None, [], "first", 0, None, lambda s: None)
    got = halves.whole(half, m, *plane, 0.1)
    kinds = [f["type"] for f in got[0]["features"]]
    assert kinds.index("mirror") < len(kinds) - 1 and got[0]["features"][-1]["type"] == "hole" and abs(got[0]["features"][-1]["diameter"] - 8) < 0.02, kinds
    assert [f["id"] for f in got[0]["features"]] == list(range(len(kinds))) and got[0]["deviation"]["max"] < 0.1, got[0]["deviation"]


def test_one_half_and_a_mirror():
    """A part that is the same on both sides of a plane, a tilted one too, is told as one half and a Mirror of it"""
    import json
    from stl2f3d import convert, halves, shells
    box = lambda a, b: md.Manifold.cube([float(y - x) for x, y in zip(a, b)]).translate([float(x) for x in a])
    b = box((0, 0, 0), (40, 30, 6)) + box((4, 3, 5), (10, 27, 20)) + box((30, 3, 5), (36, 27, 20)) - box((15, -1, 3), (25, 12, 7)) - box((33, 8, 10), (41, 14, 15)) - box((-1, 8, 10), (7, 14, 15))
    of = lambda b: mesh.Mesh(np.asarray(b.to_mesh64().vert_properties)[:, :3], np.asarray(b.to_mesh64().tri_verts).astype(int))
    n, off = halves.plane(of(b))
    assert np.allclose(n, [1, 0, 0]) and abs(off - 20) < 1e-9, (n, off)
    turn = b.rotate([0, 17, 31]).translate([3, 4, 5])
    n, off = halves.plane(of(turn))
    x = np.array(turn.bounding_box()).reshape(2, 3)
    want = np.asarray(md.Manifold.cube([1, 1e-3, 1e-3]).rotate([0, 17, 31]).to_mesh64().vert_properties)[:, :3]
    want = want[np.argmax(np.linalg.norm(want, axis=1))] / np.linalg.norm(want, axis=1).max()
    assert abs(abs(n @ want) - 1) < 1e-5 and halves.share(of(turn).V, of(turn), n, off, 1e-3) > 0.999
    assert halves.plane(of(b - box((3, 2, -1), (12, 20, 30)))) is None     # a large piece of one side is gone
    m = of(b)
    m.mirror = halves.plane(m)
    rec, _, feats = convert.attempt(m, "x.stl", "mm", 31.0, 0.1, None, [], "|first", 0, None, lambda s: None)[:3]
    assert rec["complete"] and rec["way"] == "|first" and halves.doubled(feats) and rec["features"][-1]["type"] == "mirror" and rec["features"][-1]["whole"]
    assert rec["features"][-1]["of"] == list(range(len(feats) - 1)) and abs(rec["deviation"]["volume"] - b.volume()) < 3e-3 * b.volume()
    json.dumps(rec)
    assert not halves.doubled(halves.single(feats)) and "Mirror" in convert.describe(rec)
    # a body in two pieces is not the part, however much of its surface is right
    both = dict(rec["faces"], lumps=2)
    assert shells.lumps(box((0, 0, 0), (5, 5, 5)) + box((9, 0, 0), (12, 5, 5))) == 2
    assert convert.absurd(dict(rec, faces=both)) >= convert.absurd(rec) + 15


def test_thin_wall_keeps_its_skin():
    """A stretch of an outer wall is not left out because its hollow is not cut yet"""
    from stl2f3d import shells
    from stl2f3d.loops import Loop

    def ring(r, op, z, h):
        pl = dict(u=[1, 0, 0], v=[0, 1, 0], n=[0, 0, 1], o=[0, 0, z], offset=float(z))
        c = lambda: [Loop([dict(t="circle", c=np.zeros(2), r=float(r), ccw=True)], None)]
        return dict(type="extrude", op=op, body=0, loops=c(), dir=1, distance=float(h), plane=pl)
    tube = md.Manifold.cylinder(60, 20, 20, 120) - md.Manifold.cylinder(62, 19, 19, 120).translate([0, 0, -1])
    m = mesh.Mesh(np.asarray(tube.to_mesh64().vert_properties)[:, :3], np.asarray(tube.to_mesh64().tri_verts).astype(int))
    fs = [ring(20, "join", 0, 20), ring(20, "join", 19.99, 20.02), ring(20, "join", 40, 20), ring(19, "cut", -1, 21), ring(19, "cut", 40, 21)]
    kept = shells.weed(list(fs), tube, time.time() + 60, shells.Gauge(m, tube))
    assert sum(f["op"] == "join" for f in kept[0]) == 3 and shells.lumps(kept[1]) == 1
    assert sum(f["op"] == "join" for f in shells.weed(list(fs), tube, time.time() + 60)[0]) < 3          # by volume the middle would go
    idle = ring(3, "cut", 70, 5)                  # a cut beside the part changes nothing, and is no step
    assert len(shells.weed(fs + [idle], tube, time.time() + 60, shells.Gauge(m, tube))[0]) == len(kept[0])


def test_fast_cubic_is_the_same():
    """The quick spline is the one scipy makes, open, closed and through three points"""
    from scipy.interpolate import CubicSpline
    from stl2f3d.loops import Cubic, cubic
    rng = np.random.default_rng(2)
    for n in (3, 4, 5, 12, 40):
        for closed in (False, True)[:1 + (n > 3)]:
            s, P = np.r_[0, np.cumsum(rng.uniform(0.05, 2, n - 1))], rng.normal(size=(n, 2))
            if closed:
                P[-1] = P[0]
            x = np.linspace(0, s[-1], 300)
            want = CubicSpline(s, P, bc_type="periodic" if closed else "not-a-knot" if n > 3 else "natural")(x)
            got = cubic(s, P, closed)
            assert isinstance(got, Cubic) and np.abs(got(x) - want).max() < 1e-9 * max(1, np.abs(want).max()), (n, closed)


def strip(y, bend=0.0, shift=0.0):
    """A thin sheet, bent to an L, as a section of a loft at the height y"""
    from stl2f3d.loops import Loop
    t = np.linspace(0, 1, 9)
    out = np.c_[40 * t, 14 * (1 - t) ** 2 + bend * t * (1 - t) + 0.02 * y]
    inn = (out + [0.3, 1.2])[::-1]
    out = out + shift * np.sin(9 * t)[:, None] * [0, 1]
    q = Loop([dict(t="spline", a=out[0], b=out[-1], pts=out), dict(t="line", a=out[-1], b=inn[0]),
              dict(t="spline", a=inn[0], b=inn[-1], pts=inn), dict(t="line", a=inn[-1], b=out[0])], None)
    q.raw = q.polygon(0.05)
    return q


def sheet(y0, y1, op, first, last):
    """A loft between two such sections"""
    pl = lambda y: dict(u=[1, 0, 0], v=[0, 0, 1], n=[0, -1, 0], o=[0, -y, 0], offset=float(y))
    return dict(type="loft", op=op, body=0, plane=pl(y0), loops=[first], plane2=pl(y1), loops2=[last], dir=1, distance=float(y1 - y0))


def test_lofts_that_meet_share_their_outline():
    """Two lofts, one after the other, each right to a few hundredths: no slivers where they meet"""
    from stl2f3d import faces, hand, shells, verify

    def count(fs):
        b = verify.simulate([dict(f, op="join" if k else "new") for k, f in enumerate(fs)], 1)[0]
        A, real = faces.sized(hand.mesh(b), b)
        return len(A[real]), len(A)
    f, g = sheet(0, 20, "join", strip(0), strip(20, 3)), sheet(20 - shells.LAP, 50, "join", strip(20, 3, 0.05), strip(50, 8))
    before, after = count([f, g]), count([x for _, x in shells.Stack.handed([(0, dict(f)), (0, dict(g))])])
    assert after == (6, 6) and before[1] > 6, (before, after)


def test_rough_is_right_enough():
    """A rough loft has far fewer triangles, and runs beside the fine one by a few hundredths at most; what was made once is not made again"""
    from stl2f3d import verify
    f = dict(sheet(0, 50, "new", strip(0), strip(50, 8)), mids=[dict(plane=sheet(25, 50, "new", strip(0), strip(0))["plane"], loops=[strip(25, 9)])])
    fine, rough = verify.simulate([f], 1)[0], verify.simulate([f], 1, rough=True)[0]
    assert rough.num_tri() < 0.3 * fine.num_tri(), (rough.num_tri(), fine.num_tri())
    assert ((fine - rough).volume() + (rough - fine).volume()) / fine.surface_area() < 0.01
    key = len(verify.MADE.kept)
    verify.simulate([dict(f, name="another name")], 1)
    assert len(verify.MADE.kept) == key
    verify.simulate([dict(f, distance=49.0, loops2=[strip(50, 7)])], 1)
    assert len(verify.MADE.kept) == key + 1


def test_sliced_along_its_walls():
    """A bent sheet is one loft across its bend, whatever the block looks like that it fits into"""
    from stl2f3d import shells, verify
    f = dict(sheet(0, 60, "new", strip(0), strip(60, 8)), mids=[dict(plane=sheet(30, 50, "new", strip(0), strip(0))["plane"], loops=[strip(30, 6)])])
    b = verify.simulate([f], 1)[0]
    g = b.to_mesh64()
    m = mesh.Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))
    found = []
    ds = shells.along_first(b, list(np.eye(3)), time.time() + 60, 0.0, shells.Gauge(m, b), found)
    assert abs(ds[0][1]) > 0.999 and len(found[0]) == 1, (ds[0], [len(q) for q in found])


if __name__ == "__main__":
    bad = 0
    for n, f in list(globals().items()):
        if n.startswith("test_") and (len(sys.argv) < 2 or n[5:] in sys.argv[1:]):
            try:
                f()
                print("ok  ", n[5:])
            except Exception as e:
                import traceback
                bad += 1
                print("FAIL", n[5:], type(e).__name__, str(e)[:300], "at line", traceback.extract_tb(e.__traceback__)[-1].lineno)
    sys.exit(bool(bad))
