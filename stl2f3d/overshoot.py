"""Cuts that end exactly on the edge of a block leave a fin a few hundredths thick behind, or not,
as the last digit decides. Where nothing lies beyond such an edge, let the cut run on into the air."""
import numpy as np
from . import loops as L2

STEPS = (1.0, 0.5, 0.2)


def corner(g, p, q, d):
    """Where the line through q along d meets the curve g, near its old end point p."""
    if g["t"] == "line":
        w = g["b"] - g["a"]
        det = d[0] * w[1] - d[1] * w[0]
        if abs(det) < 0.05 * np.hypot(*w):
            return None
        t = ((g["a"] - q)[0] * w[1] - (g["a"] - q)[1] * w[0]) / det
        return q + t * d
    if g["t"] == "arc":
        w = q - g["c"]
        b, c = w @ d, w @ w - g["r"] ** 2
        if b * b < c:
            return None
        s = np.sqrt(b * b - c)
        return min((q + t * d for t in (-b - s, -b + s)), key=lambda x: np.hypot(*(x - p)))
    return None


def push(loop, i, far, step=False):
    """The loop with its straight edge i moved outwards. The neighbours follow along their own
    direction, or with `step` short straight pieces join them to the moved edge."""
    E = [{k: v for k, v in e.items() if k not in ("_line", "_next")} for e in loop.ents]
    e, n = E[i], len(E)
    d = e["b"] - e["a"]
    d = d / np.hypot(*d)
    out = np.array([d[1], -d[0]]) * (1 if loop.area > 0 else -1)
    q = e["a"] + far * out
    if step:
        a, b = e["a"].copy(), e["b"].copy()
        E[i:i + 1] = [dict(t="line", a=a, b=a + far * out), dict(t="line", a=a + far * out, b=b + far * out), dict(t="line", a=b + far * out, b=b)]
        w = L2.Loop(E, None)
        w.raw = w.polygon(0.05)
        return w
    a, b = corner(E[i - 1], e["a"], q, d), corner(E[(i + 1) % n], e["b"], q, d)
    if a is None or b is None or (b - a) @ d < 0.05 or max(np.hypot(*(a - e["a"])), np.hypot(*(b - e["b"]))) > 6 * far:
        return None
    for g, k, p in ((E[i - 1], "b", a), (E[(i + 1) % n], "a", b)):
        if g["t"] == "line" and (p - g["a" if k == "b" else "b"]) @ (g["b"] - g["a"]) * (1 if k == "b" else -1) <= 0:
            return None                           # the neighbour would turn round
        g[k] = p
    e["a"], e["b"] = a, b
    w = L2.Loop(E, None)
    w.raw = w.polygon(0.05)
    return w


def overshoot(feats, full):
    """Only cuts found among leftovers: they start and end wherever the layers before them did."""
    import manifold3d as md
    todo = [f for f in feats if f.get("residual") and f["type"] == "extrude" and f.get("op") == "cut" and len(f["loops"]) == 1 and
            "taper" not in f and "until" not in f and len(f["loops"][0].ents) > 2]
    if not todo:
        return
    try:
        solid = md.Manifold(md.Mesh64(vert_properties=full.V, tri_verts=full.F.astype(np.uint64)))
        if solid.is_empty():
            return
    except (ValueError, RuntimeError):
        return

    def shape(q):
        P = q.polygon(0.05)
        return md.CrossSection([P if L2.area2(P) > 0 else P[::-1]])
    def clear(section, z, h, M):
        """Nothing of the finished part lies in this bit of space."""
        s = section.offset(-0.03, md.JoinType.Miter, 2.0)
        if s.is_empty() or h < 0.05:
            return False
        bar = md.Manifold.extrude(s, h - 0.02).translate([0, 0, z + 0.01]).transform(M)
        return not bar.is_empty() and (bar ^ solid).volume() < 1e-3 * bar.volume()

    for f in todo:
        pl = f["plane"]
        M = np.c_[pl["u"], pl["v"], pl["n"], pl["o"]].astype(float)
        lo, hi = sorted((0.0, f["dir"] * f["distance"]))
        whole = shape(f["loops"][0])
        for far in STEPS:                         # beyond both ends of the cut
            if clear(whole, hi, far, M):
                hi += far
                break
        for far in STEPS:
            if clear(whole, lo - far, far, M):
                lo -= far
                break
        if hi > max(0.0, f["dir"] * f["distance"]):    # it ends in the air: then at a round number
            hi = lo + np.ceil((hi - lo) * 10 - 1e-6) / 10
        elif lo < min(0.0, f["dir"] * f["distance"]):
            lo = hi - np.ceil((hi - lo) * 10 - 1e-6) / 10
        z = lo if f["dir"] > 0 else hi            # where the sketch goes
        if abs(z) > 1e-9:
            o = np.asarray(pl["o"], float) + z * np.asarray(pl["n"], float)
            f["plane"] = pl = dict(pl, o=[float(x) for x in o], offset=round(float(pl["offset"] + z), 7))
            f["on_face"] = False
            lo, hi = lo - z, hi - z
        f["distance"] = round(float(hi - lo), 6)
        M = np.c_[pl["u"], pl["v"], pl["n"], pl["o"]].astype(float)
        edges = [i for i, e in enumerate(f["loops"][0].ents) if e["t"] == "line" and np.hypot(*(e["b"] - e["a"])) > 0.2]
        for i in reversed(edges):                 # from the back: a step adds curves after its place
            old = f["loops"][0]
            for step, far in [(False, x) for x in STEPS] + [(True, x) for x in STEPS]:
                new = push(old, i, far, step)
                if new is None:
                    continue
                A, B = shape(old), shape(new)
                extra = B - A
                if (A - B).area() < 1e-3 and extra.area() > 0.02 * far and clear(extra, lo, hi - lo, M):
                    f["loops"] = [new]
                    break
