"""End-to-end tests, run in parallel. Needs numpy, scipy, manifold3d, build123d.

python tests/make_parts.py && python tests/unseen_parts.py && python tests/feature_parts.py    (once, makes the STLs)
python tests/run_tests.py [part ...]

Solid parts are rebuilt in OpenCascade, fillets included, and compared with the original CAD."""
import json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
# part: (feature types that must appear, sketches fully constrained, expected 'complete')
WANT = dict(
    plate="extrude hole:counterbore fillet chamfer", bracket="extrude hole fillet", flange="extrude hole fillet",
    shaft="revolve", pocket_box="extrude hole fillet", cross_tube="extrude hole", drafted="extrude:taper", hopper="loft",
    grooves="extrude", tilted="extrude hole:counterbore fillet chamfer", slots="extrude hole:countersink", wedge_mount="extrude hole",
    shell_box="shell fillet", ribbed="extrude:rib", pipe="sweep", elbow="extrude", heatsink="pattern_rect", vent="pattern_circ",
    turned_handle="revolve", spring="coil", stator="pattern_circ fillet", fan_slots="pattern_circ:angle pattern_rect", curvy="extrude fillet", oval_window="extrude:ellipse fillet",
    rim_hole="hole fillet", jaws="chamfer", tongue="extrude fillet", side_arm="extrude hole",
    bolt="thread:M10", inch_bolt="thread:3/8-16", nut="thread:M10 hole", enclosure="shell pattern_rect hole",
    pulley="revolve hole", gear_like="extrude", clevis="extrude hole", knob="extrude fillet|revolve pattern_circ",
    # one part for each other Fusion feature (feature_parts.py); "~": shape found, blending differs by a hair; "%": a usable start, 95% right
    partial_revolve="extrude", sweep_rect="extrude", sweep_up="extrude", sweep_spline="extrude", hose="sweep",
    moulding="sweep|loft", loft_round="~loft", loft_three="loft", mirrored="extrude hole", coil_square="coil:rect", web="extrude",
    lettering="extrude", sloped_lid="hole", nut_recess="hole:counterbore", tabbed_disc="extrude chamfer", four_posts="extrude hole", cut_posts="loft extrude:ellipse", side_boss="extrude fillet", bevel_boss="extrude chamfer hole", wide_bevel="extrude chamfer|loft", half_holes="extrude fillet",
    pair="copy extrude hole fillet", finned_plate="extrude fillet:variable", notched_disc="extrude pattern_circ", trimmed_bend="extrude", turned_cone="revolve", slanted_boss="extrude hole", hull="~loft", open_hull="&loft extrude", roll_bar="%sweep extrude", rod_end="extrude hole fillet", ribbed_knob="extrude pattern_circ", spoked_ring="extrude pattern_circ", impeller="~loft revolve",
    torus_ring="revolve", path_holes="hole", drafted_sides="extrude hole", full_round="extrude", twisted="twist",
    bearing_block="extrude hole", y_pipe="extrude hole", dome="revolve", wave="~extrude|loft", blob="!",
    # what repeats all the way round (relief_parts.py)
    knurl_straight="revolve pattern_circ", knurl_diamond="revolve twist pattern_circ", tyre_blocks="revolve extrude pattern_circ",
    tyre_chevron="revolve extrude pattern_circ")
EXACT = "plate bracket flange shaft pocket_box cross_tube drafted hopper grooves tilted slots wedge_mount shell_box ribbed " \
        "pipe elbow heatsink vent turned_handle spring stator fan_slots oval_window rim_hole jaws tongue side_arm".split()


def one(n):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
    run = lambda *a: subprocess.run([sys.executable, *a], cwd=os.path.join(HERE, ".."), env=env, capture_output=True, text=True)
    out = os.path.join(HERE, "parts", n + ".recipe.json")
    p = run("-m", "stl2f3d", os.path.join(HERE, "parts", n + ".stl"), "--recipe-only", "--think", os.environ.get("STL2F3D_THINK", "240"), "-r", out)
    if p.returncode not in (0, 1):
        return n, "crashed: " + (p.stderr.strip().splitlines() or ["?"])[-1]
    r = json.load(open(out))
    if WANT[n] == "!":                       # must be flagged, never passed off as finished
        # (blob: freeform)
        off = (r["deviation"] or {}).get("max", 9) > 0.1
        return n, "" if not r["complete"] and (r["unexplained"] or r["warnings"] or off) else "imperfect part was not flagged"
    if WANT[n][0] == "&":                    # not to be had exactly: then few pieces and about as many faces as the part has, not a stack of slices
        q = r["faces"]
        if r["deviation"]["within"] < 0.85 or q["pieces"] > 5 or q["made"] > 1.5 * q["part"]:
            return n, "not one shape with a few features: %.2f within, %s" % (r["deviation"]["within"], q)
    elif not r["complete"] and not (WANT[n][0] == "~" and r["deviation"]["max"] < 0.25 or WANT[n][0] == "%" and r["deviation"]["within"] > 0.95):
        return n, "incomplete: %s %s" % (r["deviation"], r["unexplained"][:2])
    have = json.dumps(r["features"])
    for w in WANT[n].strip("~%&").split():
        if not any(f["type"] == t and (not tag or tag in json.dumps(f)) for t, _, tag in (v.partition(":") for v in w.split("|")) for f in r["features"]):
            return n, "no %s feature" % w
    for f in r["features"]:                  # an arc whose ends miss its circle bends the sketch in Fusion
        s = f.get("sketch") or dict(curves=[])
        for c in s["curves"]:
            if c["t"] == "arc":
                m, *ends = (s["points"][c[k]] for k in ("c", "a", "b"))
                if max(abs(((q[0] - m[0]) ** 2 + (q[1] - m[1]) ** 2) ** 0.5 - c["r"]) for q in ends) > 2e-5:
                    return n, "an arc of %s misses its circle" % f["name"]
    curved = lambda f: any(c["t"] == "spline" for c in f["sketch"]["curves"])
    loose = [f["name"] for f in r["features"] if "sketch" in f and f["sketch"]["dof_left"] != 0 and not curved(f)]
    if loose:
        return n, "sketch not fully constrained: %s" % loose
    if n in EXACT:
        p = run("tests/check.py", n)
        line = (p.stdout.strip().splitlines() or [p.stderr[-200:]])[-1]
        if not line.startswith("OK"):
            return n, "CAD rebuild (exit code %d): %s" % (p.returncode, line[:200])
    if n == "side_boss":
        p = run("tests/variants.py")
        if p.stdout.strip() != "OK":
            return n, "other histories: " + (p.stdout + p.stderr).strip()[-200:]
    return n, ""


if __name__ == "__main__":
    names = sys.argv[1:] or list(WANT)
    bad = 0
    slips = os.environ.setdefault("STL2F3D_ERRORS", os.path.join(HERE, "slips.txt"))        # crashes of single variants, which the rest makes up for
    if os.path.exists(slips):
        os.remove(slips)
    with ThreadPoolExecutor(max(2, min(6, (os.cpu_count() or 4) // 2))) as ex:
        for n, e in ex.map(one, names):
            bad += bool(e)
            print("%-4s %-14s %s" % ("FAIL" if e else "ok", n, e), flush=True)
    print("%d passed, %d failed" % (len(names) - bad, bad))
    if os.path.exists(slips):
        said = [line.split(", variant ") for line in open(slips, encoding="utf-8").read().splitlines()]
        print("%d variants crashed on a slip in the program:" % len(said))
        for what in sorted({q[0] for q in said}):
            print("  %3d x %s" % (sum(q[0] == what for q in said), what))
        bad += 1
    sys.exit(bool(bad))
