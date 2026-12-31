"""Check whether an outer boss stops at a source plane instead of a flat cap."""
import numpy as np
from . import verify
from .mesh import Mesh


def candidates(m, feats, rec):
    # Broad, outward, planar supports only. Do not infer slopes from small facets.
    facets = np.argsort(-m.area)[:64]
    supports = []
    for i in facets:
        n = m.N[i]
        d = float(n @ m.V[m.F[i,0]])
        if any(n @ a > .999999 and abs(d-b) < .01 for a,b,_ in supports):
            continue
        if (m.V @ n).max() > d + .015:
            continue
        supports.append((n, d, i))
    referenced = {id(q) for f in feats for q in f.get("of", ())}
    for j,f in enumerate(feats):
        if (f["type"] != "extrude" or f["op"] != "join" or id(f) in referenced
                or "until" in f or f.get("taper") or f["distance"] < .3):
            continue
        pl = f["plane"]
        axis = np.asarray(pl["n"]) * f["dir"]
        height = f["distance"]
        if abs((m.V @ axis).max() - (pl["offset"]*f["dir"]+height)) > .06:
            continue
        basis = np.asarray([pl["u"], pl["v"]])
        xy = np.vstack([loop.polygon(.02) for loop in f["loops"]])
        footprint = xy @ basis + pl["o"]
        for n,d,i in supports:
            cosine = n @ axis
            if not .5 < cosine < .999:
                continue
            z = (d-footprint@n)/cosine
            if z.min() < -.02 or z.max() > height+.35 or np.ptp(z) < .25:
                continue
            center = (m.V[m.F[i]].mean(0)-pl["o"]) @ basis.T
            if np.any(center < xy.min(0)-.01) or np.any(center > xy.max(0)+.01):
                continue
            # Avoid an exactly zero-height corner at the sketch plane.
            plane = rec.stop_at((n,d+max(0.,.005-z.min())*cosine))
            yield j,plane


def refine(m, feats, rec, whole, current, log):
    """Compare actual simulated geometry in both directions before replacing a cap."""
    from itertools import islice
    def score(mesh, volume):
        dev = verify.compare(m, mesh, dense=True)
        return dev["within"], dev["mean"], abs(volume-m.volume)
    best = None
    answer = feats,whole,current
    for j,plane in islice(candidates(m,feats,rec),4):
        if best is None:
            best = score(current,whole.volume())
        trial = feats.copy()
        trial[j] = dict(feats[j],until=plane)
        try:
            body = verify.simulate(trial,1)[0]
            g = body.to_mesh64()
            if not len(g.tri_verts):
                continue
            mesh = Mesh(g.vert_properties[:,:3],g.tri_verts)
            fit = score(mesh,body.volume())
            if fit[0] >= best[0] and fit[1] < best[1]-.001 and fit[2] < best[2]:
                best, answer = fit, (trial,body,mesh)
        except (ArithmeticError, ValueError, IndexError, RuntimeError):
            continue
    if answer[0] is not feats:
        log("Stopped a boss at its sloping support plane")
    return answer
