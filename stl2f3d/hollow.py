"""What Fusion's Shell does to any body: every face moved inwards by the same thickness, sharp corners kept."""
import numpy as np
from . import air
from .mesh import Mesh

FAR = 1.0                                         # mm by which the hollow sticks out of an open face


def facets(b, fine=0.02):
    """The solid with few flat faces"""
    g = b.simplify(fine).to_mesh64()
    return Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))


def within(b, t, opens=()):
    """The hollow a shell of thickness t leaves in the solid b. opens: [(point, outward normal)] of flat faces that go.
    -> solid that reaches a little way out of the open faces"""
    import manifold3d as md
    b0 = b
    for p, n in opens:                            # lengthen the body beyond an open face, so that the hollow runs out there
        n = np.asarray(n, float)
        o = float(np.asarray(p, float) @ n)
        u, v = air.frame(n)
        c = b0.transform(np.c_[np.array([u, v, n]), np.zeros(3)]).slice(o - 1e-3)
        b = b + air.prism(c, n, o - 2e-3, o + t + FAR)
    m = facets(b)
    tops = [(np.asarray(n, float), float(np.asarray(p, float) @ np.asarray(n, float)) + t + FAR) for p, n in opens]
    skip = np.zeros(len(m.F), bool)
    for n, o in tops:
        skip |= (m.N @ n > 1 - 1e-6) & (np.abs(m.V[m.F[:, 0]] @ n - o) < 1e-2)
    T, N = m.V[m.F], m.N
    slabs = []

    def add(points):
        q = md.Manifold.hull_points(points)
        if q.status() == md.Error.NoError and not q.is_empty() and q.volume() > 1e-9:
            slabs.append(q)
    for tri, n, s, a in zip(T, N, skip, m.area):
        if not s and a > 1e-9:
            add(np.vstack([tri + 0.02 * n, tri - t * n]))
    # where two faces meet in a hollow corner their slabs leave a wedge open; a shell fills it up to the mitre
    tw = m.twin
    for h in np.nonzero((tw > np.arange(len(tw))) & (tw >= 0))[0]:
        f, g = h // 3, tw[h] // 3
        c = float(N[f] @ N[g])
        if skip[f] or skip[g] or c > 1 - 1e-5 or c < -0.99:
            continue
        a, e = m.V[m.F[f][h % 3]], m.V[m.F[f][(h % 3 + 1) % 3]]
        if (np.cross(N[f], N[g]) @ (e - a)) > 0:  # bulges out: the slabs overlap by themselves
            continue
        w = -(N[f] + N[g]) / (1 + c) * t
        add(np.vstack([[a, e], [a, e] + w, [a, e] - t * N[f], [a, e] - t * N[g]]))
    wall = md.Manifold.batch_boolean(slabs, md.OpType.Add)
    c = [q for q in (b - wall).decompose() if q.volume() > 1e-6 * abs(b0.volume())]
    return md.Manifold.batch_boolean(c, md.OpType.Add) if c else md.Manifold()
