"""Build the recipes of the test parts in Fusion itself and measure every body against its STL.

Fusion must be running with the add-in. First: python tests/run_tests.py (it writes the recipes).
python tests/run_in_fusion.py [part ...]"""
import collections
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from stl2f3d import verify
from stl2f3d.cli import send
from stl2f3d.convert import straightened
from stl2f3d.mesh import load

pick = sys.argv[1:]
tools, bad, thin, n = collections.Counter(), [], 0, 0
out = os.path.join(HERE, "parts", "fusion.stl")
for p in sorted(glob.glob(os.path.join(HERE, "parts", "*.recipe.json"))):
    name = os.path.basename(p)[:-len(".recipe.json")]
    with open(p, encoding="utf8") as fh:
        rec = json.load(fh)
    if pick and name not in pick or not rec["complete"]:
        continue
    if os.path.exists(out):
        os.remove(out)
    n += 1
    try:
        res = send(dict(rec, alternatives=[], strict=True), None, out, True, 180)
        if "error" in res:
            raise RuntimeError(res["error"].strip().splitlines()[-1])
        dev = verify.compare(straightened(p.replace(".recipe.json", ".stl"), "mm", rec["rotation"]), load(out, strict=False)[0],
                             verify.thread_zone(rec), limit=0.1, dense=True)
    except (RuntimeError, OSError, ValueError) as e:
        bad.append(name)
        print("FAIL %-16s %s" % (name, str(e)[:120]), flush=True)
        continue
    tools.update(res["construct"])
    thin += len(res["thin"])
    ok = dev["max"] <= 0.1 and not res["failed"]
    bad += [] if ok else [name]
    print("%-4s %-16s max %.3f mm  %d of %d features  thin faces %d  %s%s" % (
        "ok" if ok else "FAIL", name, dev["max"], res["built"], res["total"], len(res["thin"]),
        ", ".join("%s x%d" % x for x in res["construct"].items() if "origin" not in x[0]),
        "  " + "; ".join("%s: %s" % (f["name"], f["error"][:80]) for f in res["failed"])), flush=True)
if os.path.exists(out):
    os.remove(out)
print("%d of %d right, %d hair-thin faces" % (n - len(bad), n, thin))
print("construction: " + ", ".join("%s %d" % x for x in tools.most_common()))
sys.exit(bool(bad))
