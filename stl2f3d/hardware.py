"""Bought parts leave their marks: screw holes, nut pockets, holes for threaded inserts, bearing seats, motor mounts. Features
that fit one get its name, so that the timeline says "M3 Hole" and "608 Bearing Seat" instead of "Hole D3.2". Only names
and a note change, never a dimension; where sizes of two standards meet, the plain name stays."""
import numpy as np

# ISO 273 clearance holes, close to free fit; a little more for printed ones
CLEAR = {"M1.6": (1.7, 2.0), "M2": (2.2, 2.5), "M2.5": (2.7, 3.05), "M3": (3.1, 3.7), "M4": (4.2, 4.85), "M5": (5.2, 5.85), "M6": (6.25, 7.05), "M8": (8.3, 10.05),
         "M10": (10.4, 12.05), "M12": (12.9, 14.55)}
# socket head cap screw ISO 4762: head diameter and height; countersunk ISO 10642: head diameter
HEAD = {"M1.6": (3.0, 1.6), "M2": (3.8, 2), "M2.5": (4.5, 2.5), "M3": (5.5, 3), "M4": (7, 4), "M5": (8.5, 5), "M6": (10, 6), "M8": (13, 8), "M10": (16, 10), "M12": (18, 12)}
CONE = {"M2": 4.0, "M2.5": 5.0, "M3": 6.0, "M4": 8.0, "M5": 10.0, "M6": 12.0, "M8": 16.0}
# hexagon nuts ISO 4032: across flats, height (M10 and M12: the older widths as well)
NUT = {"M1.6": ((3.2,), 1.3), "M2": ((4.0,), 1.6), "M2.5": ((5.0,), 2.0), "M3": ((5.5,), 2.4), "M4": ((7.0,), 3.2), "M5": ((8.0,), 4.7), "M6": ((10.0,), 5.2), "M8": ((13.0,), 6.8),
       "M10": ((16.0, 17.0), 8.4), "M12": ((18.0, 19.0), 10.8)}
# heat-set inserts: hole diameters makers ask for
INSERT = {"M2": (3.2,), "M3": (4.0, 4.2), "M4": (5.6, 5.7), "M5": (6.4,), "M6": (8.0,)}
# deep groove ball bearings: bore, outside, width; linear ball bearings
BEARING = {"623": (3, 10, 4), "624": (4, 13, 5), "625": (5, 16, 5), "626": (6, 19, 6), "608": (8, 22, 7), "688": (8, 16, 5), "683": (3, 7, 3), "684": (4, 9, 4), "685": (5, 11, 5),
           "686": (6, 13, 5), "687": (7, 14, 5), "693": (3, 8, 4), "694": (4, 11, 4), "695": (5, 13, 4), "696": (6, 15, 5), "698": (8, 19, 6), "MR52": (2, 5, 2.5), "MR63": (3, 6, 2.5),
           "MR74": (4, 7, 2.5), "MR83": (3, 8, 3), "MR84": (4, 8, 3), "MR85": (5, 8, 2.5), "MR95": (5, 9, 3), "MR105": (5, 10, 4), "MR106": (6, 10, 3), "MR115": (5, 11, 4), "MR117": (7, 11, 3),
           "MR126": (6, 12, 4), "MR128": (8, 12, 3.5), "6000": (10, 26, 8), "6001": (12, 28, 8), "6002": (15, 32, 9), "6003": (17, 35, 10), "6200": (10, 30, 9), "6201": (12, 32, 10),
           "6202": (15, 35, 11), "6800": (10, 19, 5), "6801": (12, 21, 5), "6802": (15, 24, 5), "6803": (17, 26, 5), "6804": (20, 32, 7), "6900": (10, 22, 6), "6901": (12, 24, 6), "6902": (15, 28, 7),
           "LM6UU": (6, 12, 19), "LM8UU": (8, 15, 24), "LM10UU": (10, 19, 29), "LM12UU": (12, 21, 30)}
# stepper motors: distance of the screws, diameter of the round shoulder
MOTOR = {"NEMA 8": (16.0, 15), "NEMA 11": (23.0, 22), "NEMA 14": (26.0, 22), "NEMA 17": (31.0, 22), "NEMA 23": (47.14, 38.1)}


def screw(d):
    return next((m for m, (a, b) in CLEAR.items() if a <= d <= b), None)


def hexagon(loop):
    """Distance across the flats of a regular hexagon, or None"""
    E = loop.ents
    if len(E) != 6 or any(e["t"] != "line" for e in E):
        return None
    P = np.array([e["a"] for e in E], float)
    c = P.mean(0)
    r, s = np.hypot(*(P - c).T), np.hypot(*(np.roll(P, -1, 0) - P).T)
    return float(np.sqrt(3) * r.mean()) if np.ptp(r) < 0.03 * r.mean() and np.ptp(s) < 0.03 * r.mean() else None


def nut(w):
    fits = {
        m for m, (widths, _) in NUT.items()
        for q in widths
        if -0.05 <= w - q <= 0.06 * q + 0.15
    }

    return next(iter(fits)) if len(fits) == 1 else None


def bearing(d, h, inside):
    """Name a bearing only when its dimensions distinguish it."""
    fits = []

    for name, (bore, outside, width) in BEARING.items():
        if not -0.06 <= d - outside <= 0.35:
            continue

        if not -0.6 <= h - width <= 0.5:
            continue

        if inside and min(inside) <= bore - 0.3:
            continue

        error = abs(d - outside) + 0.3 * abs(h - width)
        fits.append((error, name))

    if not fits:
        return None

    fits.sort()

    if len(fits) > 1 and fits[1][0] - fits[0][0] < 0.03:
        return None

    return fits[0][1]


def world(f, c):
    pl = f["plane"]
    return np.array(pl["o"], float) + c[0] * np.array(pl["u"], float) + c[1] * np.array(pl["v"], float)


def bores(feats):
    """Every round opening: (feature, axis, a point on it, diameter, depth or None if it goes through)"""
    out = []
    for f in feats:
        if f["type"] == "hole":
            for p in f["points"]:
                out.append((f, np.array(f["dir"], float), np.array(p, float), f["diameter"], None if f.get("through") else f.get("depth")))
        elif f["type"] == "extrude" and f.get("op") == "cut" and "taper" not in f and "until" not in f:
            for q in f["loops"]:
                if len(q.ents) == 1 and q.ents[0]["t"] == "circle":
                    out.append((f, np.array(f["plane"]["n"], float), world(f, q.ents[0]["c"]), 2 * q.ents[0]["r"], f["distance"]))
    return out


def label(feats):
    """Give the features that fit a standard part its name, and a note under "fits" """
    all_, beside = bores(feats), lambda a, p, q: np.linalg.norm(np.cross(q - p, a)) < 0.06
    for f in feats:
        k, name = f["type"], None
        if "wheel" in f or k not in ("hole", "extrude") or f.get("op") not in ("cut", None, "hole"):
            continue
        if k == "hole":
            d, m = f["diameter"], screw(f["diameter"])
            wide = f.get("cb_diameter")
            head = f["kind"] == "counterbore" and m and wide is not None and HEAD[m][0] - 0.05 <= wide <= HEAD[m][0] * 1.15 + 0.6
            seat = bearing(wide, f["cb_depth"], [d]) if f["kind"] == "counterbore" and not head and wide is not None and f.get("cb_depth") is not None else None
            if seat:
                name = "%s Bearing Seat" % seat
            elif f["kind"] == "counterbore" and m and wide and HEAD[m][0] - 0.05 <= wide <= HEAD[m][0] * 1.3 + 0.5:
                name = "%s Counterbore" % m
            elif f["kind"] == "counterbore" and m and wide and nut(wide * np.sqrt(3) / 2) is None and wide > HEAD[m][0]:
                name = "%s Counterbore" % m
            elif f["kind"] == "countersink" and m:
                name = "%s Countersink" % m
            elif f["kind"] == "simple":
                if m and f.get("through"):
                    name = "%s Hole" % m
                elif not f.get("through"):
                    name = next(("%s Insert Hole" % q for q, ds in INSERT.items() if any(abs(d - x) < 0.03 for x in ds) and 1.0 * float(q[1:]) <= (f.get("depth") or 0) <= 5 * float(q[1:])), None)
        else:
            loops = f["loops"]
            w = [hexagon(q) for q in loops]
            if w and all(w) and np.ptp(w) < 0.02:
                m = nut(w[0])
                if m and any(a is not f and screw(x) in (m, None) and x < w[0] and abs(np.dot(n, f["plane"]["n"])) > 0.999 and beside(n, p, world(f, np.mean([e["a"] for e in loops[0].ents], axis=0)))
                             for a, n, p, x, _ in all_):
                    name = "%s Nut Pocket" % m
            elif len(loops) == 1 and len(loops[0].ents) == 1 and loops[0].ents[0]["t"] == "circle":
                d, h, c = 2 * loops[0].ents[0]["r"], f["distance"], world(f, loops[0].ents[0]["c"])
                n = np.array(f["plane"]["n"], float)
                inside = [x for g, a, p, x, _ in all_ if g is not f and abs(a @ n) > 0.999 and x < d - 0.5 and beside(n, c, p)]
                seat = bearing(d, h, inside)
                if seat and inside:               # with something behind it: a shaft goes through
                    name = "%s Bearing Seat" % seat
        if name:
            f["fits"], f["name"] = name, name
    # four screws in a square, as a stepper motor has them
    for f in feats:
        P = np.array([p for g, a, p, d, _ in all_ if g is f and screw(d)])
        if len(P) == 4 and np.ptp(P @ next(a for g, a, *_ in all_ if g is f)) < 0.05:       # all four in one face
            D = np.sort(np.linalg.norm(P[:, None] - P[None], axis=2)[np.triu_indices(4, 1)])
            q = next((m for m, (s, _) in MOTOR.items() if np.abs(D[:4] - s).max() < 0.25 and np.abs(D[4:] - s * np.sqrt(2)).max() < 0.35), None)
            if q:
                f["fits"], f["name"] = q, "%s Mount" % q
    return feats
