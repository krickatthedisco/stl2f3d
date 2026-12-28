"""Does an outline of points come out as the lines and arcs a person would draw? python tests/outlines.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from stl2f3d import loops as L

arc = lambda c, r, s, e, n: [(c[0] + r * np.cos(t), c[1] + r * np.sin(t)) for t in np.radians(np.linspace(s, e, n))]
t = np.linspace(0, 1, 30)
CASES = {
    "slot": (arc((10, 0), 3, -90, 90, 13) + arc((-10, 0), 3, 90, 270, 13), "arc arc line line"),
    "rounded box": (arc((10, 5), 1, 0, 90, 5) + arc((-10, 5), 1, 90, 180, 5) + arc((-10, -5), 1, 180, 270, 5) + arc((10, -5), 1, 270, 360, 5),
                    "arc arc arc arc line line line line"),
    "shaft with a flat": (arc((0, 0), 3, 20, 340, 24), "arc line"),
    "eye with a bar": (arc((0, 0), 2.25, 60, 300, 20) + [(6, -1.95), (6, 1.95)], "arc line line line"),
    "hexagon": (arc((0, 0), 5, 0, 300, 6), "line line line line line line"),
    "box": ([(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (4, 2), (4, 3), (2, 3), (0, 3)], "line line line line"),
    "wavy top": ([(0, -3), (10, -3)] + [(10 - 10 * x, np.sin(9 * x)) for x in t], "line line line spline"),
    "one round corner": (arc((0, 0), 8, 0, 90, 9) + [(-5, 8), (-5, -4), (8, -4)], "arc line line line line"),
    "lens": (arc((0, -3), 5, 37, 143, 12) + arc((0, 3), 5, 217, 323, 12), "arc arc")}
bad = 0
for name, (P, want) in CASES.items():
    for noise in (0.0, 0.002):
        for shift in (0, 5):
            Q = np.roll(np.array(P, float), shift, 0) + np.random.default_rng(1).normal(0, noise, (len(P), 2))
            got = " ".join(sorted(e["t"] for e in L.plainest(Q, 0.01)))
            if got != want:
                bad += 1
                print("FAIL", name, "noise", noise, "start", shift, "->", got)
print("OK" if not bad else "%d wrong" % bad)
sys.exit(bool(bad))
