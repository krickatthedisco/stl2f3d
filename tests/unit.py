"""Quick checks of what needs neither CAD nor Fusion: reading files, meshes, handing meshes to workers, gears, the order
in which histories are tried. Run: python tests/unit.py"""
import argparse, io, os, pickle, subprocess, sys, tempfile, zipfile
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
