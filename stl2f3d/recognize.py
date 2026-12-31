"""Infer a CAD feature history from a segmented mesh.

1. cut the mesh along loops lying inside a face: bosses, pockets and holes fall
   out as separate solids sitting on (or in) that face;
2. explain each solid as holes, extrudes, tapers, lofts or a revolve;
3. fillets and chamfers are stripped first and re-applied as edge features;
4. whatever is still different from the mesh is processed again as cuts/joins.
All lengths are mm in model space."""
import time
from copy import copy
import numpy as np
from .mesh import Mesh, section, area2, frame
from .segment import Surf, Region, segment, unit, basis, nice
from . import loops as L2, air, helix, semantics, restripe, skins, straighten
from .overshoot import overshoot

PAR = 1 - 2e-6
CURVED = ("cone", "torus", "sphere", "free")


def tolist(x):
    return [round(float(v), 12) for v in x]


# ------------------------------------------------------------------ topology

def region_loops(m):
    """Boundary loops (half-edge lists, region on the left) for every region."""
    tw, lab = m.twin, m.label
    face = np.arange(len(tw)) // 3
    border = lab[face] != lab[tw // 3]
    out, seen = {}, np.zeros(len(tw), bool)
    for h0 in np.nonzero(border)[0]:
        if seen[h0]:
            continue
        loop, h = [], int(h0)
        while not seen[h]:
            seen[h] = True
            loop.append(h)
            n = h - 2 if h % 3 == 2 else h + 1
            while not border[n]:
                t = int(tw[n])
                n = t - 2 if t % 3 == 2 else t + 1
            h = n
        out.setdefault(int(lab[h0 // 3]), []).append(loop)
    return out


def cyl_coords(s, P):
    u, v = basis(s.a)
    d = P - s.c
    return np.arctan2(d @ v, d @ u), d @ s.a


def inner_loops(m, regs):
    """Loops enclosed by a planar or cylindrical face -> [(region, loop)]."""
    res = []
    start = m.F.reshape(-1)
    for r, loops in region_loops(m).items():
        s = regs[r].surf
        if s.kind not in ("plane", "cyl") or getattr(regs[r], "iface", None) is not None:
            continue
        n = m.N[m.label == r]
        if s.kind == "plane":
            nn = unit((n * m.area[m.label == r][:, None]).sum(0))
            u, v = frame(nn)
            for lp in loops:
                P = m.V[start[lp]]
                if area2(np.c_[P @ u, P @ v]) < 0:
                    res.append((r, lp))
        else:
            for lp in loops:
                th, z = cyl_coords(s, m.V[start[lp]])
                d = (np.diff(np.r_[th, th[0]]) + np.pi) % (2 * np.pi) - np.pi
                if abs(d.sum()) > 1:
                    continue
                t = np.cumsum(np.r_[0, d[:-1]])
                if area2(np.c_[t * s.r, z]) * regs[r].sign < 0:
                    res.append((r, lp))
    return res


def unify(m, regs):
    """Touching regions on one and the same cylinder are one region."""
    lab, other = np.repeat(m.label, 3), m.label[m.twin // 3]
    pairs = {(int(a), int(b)) for a, b in zip(lab[lab < other], other[lab < other])}
    for a, b in sorted(pairs):
        if a < 0 or b >= len(regs):
            continue
        s, t = regs[a].surf, regs[b].surf
        if s.kind == t.kind == "cyl" and abs(s.r - t.r) < 0.01 and abs(s.a @ t.a) > PAR and \
                np.linalg.norm(np.cross(s.c - t.c, s.a)) < 0.01 and getattr(regs[a], "sign", 1) == getattr(regs[b], "sign", 1):
            keep, drop = (a, b) if m.area[m.label == a].sum() >= m.area[m.label == b].sum() else (b, a)
            m.label = np.where(m.label == drop, keep, m.label)


def strays(m, regs, tol):
    """Narrow flats cut off from a fillet, e.g. by a hole, go back to the surface they lie on."""
    area = np.bincount(m.label, m.area, minlength=len(regs))
    round_ = [q for q in range(len(regs)) if regs[q].surf.kind in ("cyl", "cone", "torus", "sphere") and area[q] > 0]
    box, coarse = {}, {}

    def bulge(s, f):
        """How far the middles of these facets lie off the true surface."""
        T = m.V[m.F[f]]
        return np.abs(s.dist(np.vstack([(T + np.roll(T, -1, 1)).reshape(-1, 3) / 2, T.mean(1)]))).max()
    for q in round_:
        own = np.nonzero(m.label == q)[0]
        V = m.V[np.unique(m.F[own])]
        box[q], coarse[q] = (V.min(0), V.max(0)), bulge(regs[q].surf, own)
    for r in range(len(regs)):
        if regs[r].surf.kind != "plane" or area[r] == 0 or hasattr(regs[r], "iface"):
            continue
        f = np.nonzero(m.label == r)[0]
        beside = m.label[m.twin.reshape(-1, 3)[f].reshape(-1) // 3]
        if len(f) > 12 or not any(regs[q].surf.kind == "cyl" and getattr(regs[q], "sign", 1) < 0 for q in set(beside.tolist()) - {r}):
            continue                              # not cut off by a hole
        P, n = m.V[np.unique(m.F[f])], m.N[f[0]]
        best = None
        for q in round_:
            s, (lo, hi) = regs[q].surf, box[q]
            slack = 0.5 * getattr(s, "r", 1.0)
            if area[q] < 2 * area[r] or (P < lo - slack).any() or (P > hi + slack).any():
                continue
            d = np.abs(s.dist(P)).max()
            if bulge(s, f) > 1.2 * coarse[q] + tol:
                continue                          # a real flat, not a facet of this surface
            if d < 1.5 * tol and (s.normal(P) @ n * getattr(regs[q], "sign", 1)).min() > 0.94 and (best is None or d < best[0]):
                best = (d, q)
        if best:
            m.label[f] = best[1]


def line_up(m, regs, tol):
    """Round faces that were measured one by one but clearly share an axis get exactly the same one,
    specks between them join a neighbour, and pieces of one ring become one region."""
    area = np.bincount(m.label, m.area, minlength=len(regs))
    turned = [l for l in range(len(regs)) if area[l] > 0 and regs[l].surf.kind in ("cyl", "cone", "torus") and not hasattr(regs[l], "iface")]
    if len(turned) < 2:
        return
    done, main = set(), {}
    for l in sorted(turned, key=lambda l: -area[l]):
        s = regs[l].surf
        for q in main:
            t = regs[q].surf
            off = np.linalg.norm(np.cross(s.c - t.c, t.a))
            if abs(s.a @ t.a) > 1 - 2e-5 and off < (0.06 if s.kind == "cyl" else 0.06 + 0.01 * getattr(s, "R", 0)) and \
                    "torus" in (s.kind, t.kind):         # (the new fit below has the last word)
                if off > 1e-6 or abs(s.a @ t.a) < 1 - 1e-12:
                    V = m.V[np.unique(m.F[m.label == l])]
                    z = (V - t.c) @ t.a
                    rho = np.linalg.norm(V - t.c - z[:, None] * t.a, axis=1)
                    new = None
                    if s.kind == "torus":
                        M = np.c_[2 * rho, 2 * z, np.ones(len(z))]
                        (R, h, k), *_ = np.linalg.lstsq(M, rho ** 2 + z ** 2, rcond=None)
                        r = np.sqrt(max(k + R * R + h * h, 0))
                        x = nice(r, 0.03 * r)
                        if abs(np.hypot(rho - R, z - h) - x).max() < 3 * tol:
                            r = x
                        new = Surf("torus", a=t.a, c=t.c + h * t.a, R=R, r=r)
                    elif s.kind == "cyl":
                        new = Surf("cyl", a=t.a, c=t.c, r=s.r)
                    if new is not None and np.abs(new.dist(V)).max() < max(4 * tol, 2 * np.abs(s.dist(V)).max()):
                        regs[l] = copy(regs[l])
                        regs[l].surf = new
                main[q].append(l)
                break
        else:
            main[l] = [l]
    side = m.label[m.twin.reshape(-1, 3) // 3]
    for q, L in main.items():
        if len(L) < 2:
            continue
        for l in range(len(regs)):                # specks: a triangle or two, touching nothing else
            if area[l] == 0 or regs[l].surf.kind != "plane" or area[l] > 2e-3 * sum(area[k] for k in L) or hasattr(regs[l], "iface"):
                continue
            f = np.nonzero(m.label == l)[0]
            if len(f) > 2:
                continue
            V = m.V[np.unique(m.F[f])]
            near = [k for k in set(side[f].reshape(-1).tolist()) if k in L]
            off = {k: np.abs(regs[k].surf.dist(V)).max() for k in near}
            k = min(off, key=off.get, default=None)
            if k is not None and off[k] < 0.06:
                m.label[f] = k
        for i, k in enumerate(L):                 # one ring in pieces
            for l in L[i + 1:]:
                s, t = regs[k].surf, regs[l].surf
                if s.kind == t.kind == "torus" and np.any(m.label == l) and regs[k].sign == regs[l].sign and \
                        abs(s.R - t.R) < 0.1 and abs(s.r - t.r) < 0.02 and \
                        np.abs(s.dist(m.V[np.unique(m.F[m.label == l])])).max() < max(4 * tol, 0.02):
                    m.label[m.label == l] = k


def wide_loops(m, regs, taken):
    """Rims of round holes that run off their flat face onto the fillets beside it, down over
    a rounded edge or up into a hollow corner.
    -> [(plane region, loop, regions around the rim)], loops as in inner_loops."""
    res, start = [], m.F.reshape(-1)
    for r, loops in region_loops(m).items():
        s = regs[r].surf
        if s.kind != "cyl" or getattr(regs[r], "sign", 1) > 0 or hasattr(regs[r], "iface"):
            continue
        for lp in loops:
            lp = np.array(lp)
            tw = m.twin[lp][::-1]
            around = m.label[tw // 3]
            near = set(around.tolist())
            if len(near) < 2 or any(int(h) in taken for h in tw):
                continue
            flat = [q for q in near if regs[q].surf.kind == "plane" and abs(regs[q].surf.n @ s.a) > PAR and
                    not hasattr(regs[q], "iface")]
            if len({(*np.round(regs[q].surf.n, 4), round(float(regs[q].surf.d), 2)) for q in flat}) > 1:
                continue
            if not flat or any(regs[q].surf.kind == "plane" for q in near - set(flat)):
                continue
            hollow = any(getattr(regs[q], "sign", 1) < 0 for q in near - set(flat))
            n = unit((m.N[m.label == flat[0]] * m.area[m.label == flat[0]][:, None]).sum(0))
            P = m.V[start[tw]]
            th, _ = cyl_coords(s, P)
            d = (np.diff(np.r_[th, th[0]]) + np.pi) % (2 * np.pi) - np.pi
            deep = P @ n - (P @ n).min() if hollow else (P @ n).max() - P @ n
            if hollow:                            # then its walls must reach the flat face undivided
                W = m.V[np.unique(m.F[m.label == r])] @ n - (P @ n).min()
                if (W > 1e-3).sum() > (deep > 1e-3).sum() + 1:
                    continue
            on = deep < 1e-3 + 2e-5 * m.diag
            if abs(abs(d.sum()) - 2 * np.pi) > 0.1 or deep.max() > 0.6 * s.r or on.mean() < 0.3:
                continue
            for q in flat[1:]:                    # the hole cuts the face in two
                m.label[m.label == q] = flat[0]
            res.append((flat[0], [int(h) for h in tw], sorted(near - set(flat[1:]))))
    return res


class Builder:
    """Collects vertices/faces/labels for a closed sub-solid."""

    def __init__(self, m, faces):
        self.V, self.F, self.l = list(m.V), [m.F[faces]], [m.label[faces]]
        self.m = m

    def cap(self, ring, surf, label):
        """Close a hole whose boundary runs through vertex ids `ring` (cap on the left)."""
        P = np.array([self.V[i] for i in ring])
        tri, k = [], len(ring)
        if surf.kind == "cyl":
            th, z = cyl_coords(surf, P)
            d = (np.diff(np.r_[th, th[0]]) + np.pi) % (2 * np.pi) - np.pi
            th = th[0] + np.cumsum(np.r_[0, d[:-1]])
            u, v = basis(surf.a)
            at = lambda t, h: surf.c + surf.r * (np.cos(t) * u + np.sin(t) * v) + h * surf.a
            mt, mz = th.mean(), z.mean()
            prev = list(ring)
            for f in (0.75, 0.5, 0.25):
                cur = []
                for t, h in zip(th, z):
                    cur.append(len(self.V))
                    self.V.append(at(mt + f * (t - mt), mz + f * (h - mz)))
                for i in range(k):
                    j = (i + 1) % k
                    tri += [[prev[i], prev[j], cur[j]], [prev[i], cur[j], cur[i]]]
                prev = cur
            c = at(mt, mz)
        else:
            prev, c = list(ring), P.mean(0)
        self.V.append(c)
        tri += [[prev[i], prev[(i + 1) % k], len(self.V) - 1] for i in range(k)]
        self.F.append(np.array(tri))
        self.l.append(np.full(len(tri), label))

    def heal(self, ring, regs, near, flat, n):
        """Close a rim that lies partly on a flat face and partly on the fillets beside it."""
        P, k = self.m.V[ring], len(ring)
        ax = [np.cross(n, regs[q].surf.a) for q in near if regs[q].surf.kind == "cyl" and abs(regs[q].surf.a @ n) < 0.01]
        w = P @ (unit(ax[0]) if ax else frame(n)[0])
        lo, hi = int(np.argmin(w)), int(np.argmax(w))
        A = [(lo + i) % k for i in range((hi - lo) % k + 1)]          # both sides, swept from end to end
        B = [(lo - i) % k for i in range((lo - hi) % k + 1)]
        i = j = 0
        tri = []
        while i < len(A) - 1 or j < len(B) - 1:
            if j == len(B) - 1 or i < len(A) - 1 and w[A[i + 1]] <= w[B[j + 1]]:
                t, i = (A[i], A[i + 1], B[j]), i + 1
            else:
                t, j = (A[i], B[j + 1], B[j]), j + 1
            if len(set(t)) == 3:
                tri.append(t)
        labs = []
        for t in tri:
            Q = P[list(t)]
            Q = np.vstack([Q, Q.mean(0)])
            labs.append(min(near, key=lambda q: (round(float(np.abs(regs[q].surf.dist(Q)).max()), 5), q != flat)
                            if regs[q].surf.kind != "free" else (9.0, True)))
        self.F.append(np.array(ring)[np.array(tri)])
        self.l.append(np.array(labs))

    def raise_to(self, ring, n, wall):
        """Extend the walls of a hole up to the flat face -> the new, level rim."""
        P = self.m.V[ring]
        up = (P @ n).max() - P @ n
        new = []
        for v, p, h in zip(ring, P, up):
            if h < 1e-7:
                new.append(int(v))
            else:
                new.append(len(self.V))
                self.V.append(p + h * n)
        tri, k = [], len(ring)
        for i in range(k):
            j = (i + 1) % k
            for t in ((ring[i], ring[j], new[j]), (ring[i], new[j], new[i])):
                if len(set(map(int, t))) == 3:
                    tri.append([int(x) for x in t])
        if tri:
            self.F.append(np.array(tri))
            self.l.append(np.full(len(tri), wall))
        return np.array(new)

    def settle(self, ring, n, level):
        """Shorten the walls of a hole that run up a hollow corner to the flat face beside it."""
        ring = [int(v) for v in ring]
        to = {}
        for v in ring:
            p = np.asarray(self.V[v])
            if abs(p @ n - level) > 1e-7:
                to[v] = len(self.V)
                self.V.append(p + (level - p @ n) * n)
        if to:
            table = np.arange(len(self.V))
            table[list(to)] = list(to.values())
            self.F = [table[f] for f in self.F]
        return np.array([to.get(v, v) for v in ring])

    def mesh(self):
        F = np.vstack(self.F)
        used, inv = np.unique(F, return_inverse=True)
        return Mesh(np.array(self.V)[used], inv.reshape(-1, 3), np.concatenate(self.l))


class Piece:
    def __init__(self, mesh, regs, op, parents=(), axis=None):
        self.mesh, self.regs, self.op, self.parents, self.axis = mesh, regs, op, list(parents), axis


def coaxial(mesh, regs):
    """(axis, point) if every surface of the mesh shares one axis of revolution."""
    labs = np.unique(mesh.label)
    axes = [regs[l].surf for l in labs if regs[l].surf.kind in ("cyl", "cone", "torus")]
    sph = [regs[l].surf for l in labs if regs[l].surf.kind == "sphere"]
    planes = [regs[l].surf for l in labs if regs[l].surf.kind == "plane"]
    if any(regs[l].surf.kind == "free" for l in labs):
        return None
    if axes:
        a, c = axes[0].a, axes[0].c
    elif sph:
        a, c = (planes[0].n if planes else np.array([0, 0, 1.0])), sph[0].c
    else:
        return None
    tol = max(5e-3, 2e-5 * mesh.diag)
    for s in axes:
        if abs(s.a @ a) < PAR or np.linalg.norm(np.cross(s.c - c, a)) > tol:
            return None
    if any(np.linalg.norm(np.cross(s.c - c, a)) > tol for s in sph) or any(abs(p.n @ a) < PAR for p in planes):
        return None
    if a[int(np.argmax(np.abs(a)))] < 0:
        a = -a
    return a, c


def split(m, regs, op):
    """Cut a closed labelled mesh at its inner loops -> pieces, parents before children."""
    strays(m, regs, max(1e-3, 2e-5 * m.diag))
    line_up(m, regs, max(1e-3, 2e-5 * m.diag))
    unify(m, regs)
    found = inner_loops(m, regs)
    wide = {}
    for r, lp, near in wide_loops(m, regs, {h for _, q in found for h in q}):
        found.append((r, lp))
        wide[lp[0]] = near
    nh = len(m.F) * 3
    tw = m.twin
    while True:
        blocked = np.zeros(nh, bool)
        for _, lp in found:
            blocked[lp] = blocked[tw[lp]] = True
        comp = m.components(blocked)
        keep = [(r, lp) for r, lp in found if comp[lp[0] // 3] != comp[tw[lp[0]] // 3]]
        if len(keep) == len(found):
            break
        found = keep
    n = comp.max() + 1

    def close(i, loops):
        b = Builder(m, np.nonzero(comp == i)[0])
        R = list(regs)
        start = m.F.reshape(-1)
        parents = set()
        for r, lp in loops:
            a, c = comp[lp[0] // 3], comp[tw[lp[0]] // 3]
            ring = start[lp]
            near = wide.get(int(lp[0]))
            n = near and unit((m.N[m.label == r] * m.area[m.label == r][:, None]).sum(0))
            if a == i and near:
                b.heal(ring[::-1], regs, near, r, n)
            elif a == i:                     # fill my own face
                b.cap(ring[::-1], regs[r].surf, r)
            elif c == i:                     # close the child where it met the parent
                q = Region(regs[r].surf, None)
                q.iface = r
                q.sign = regs[r].sign
                q.area = float(m.area[m.label == r].sum())
                R.append(q)
                if near:
                    h, level = m.V[ring] @ n, regs[r].surf.d * np.sign(regs[r].surf.n @ n)
                    if h.max() - level > level - h.min():
                        ring = b.settle(ring, n, level)
                    else:
                        ring = b.raise_to(ring, n, int(m.label[tw[lp[0]] // 3]))
                b.cap(ring, regs[r].surf, len(R) - 1)
                parents.add(int(a))
        return b.mesh(), R, parents

    if found and any((close(i, found)[0].twin < 0).any() for i in range(n)):
        # faces touching at an edge or point: keep the solid in one piece
        return [Piece(m if m.volume > 0 else m.flipped(), regs, op)]

    # rejoin turned steps that share one axis, so shafts and stepped bores stay whole
    group = list(range(n))

    def root(i):
        while group[i] != i:
            i = group[i]
        return i
    if found:
        info = {}
        for i in range(n):
            cm, R, _ = close(i, found)
            info[i] = (coaxial(cm, R), np.sign(cm.volume))
        kept = []
        for r, lp in found:
            a, c = int(comp[lp[0] // 3]), int(comp[tw[lp[0]] // 3])
            (A, sa), (C, sc) = info[a], info[c]
            if A and C and sa == sc and abs(A[0] @ C[0]) > PAR and \
                    np.linalg.norm(np.cross(A[1] - C[1], A[0])) < 5e-3 + 2e-5 * m.diag:
                group[root(c)] = root(a)
            else:
                kept.append((r, lp))
        comp = np.array([root(i) for i in comp])
        found = [(r, lp) for r, lp in kept if comp[lp[0] // 3] != comp[tw[lp[0]] // 3]]
    ids = sorted(set(comp.tolist()))
    pieces = {}
    for i in ids:
        cm, R, par = close(i, found)
        o = op
        if cm.volume < 0:
            cm, o = cm.flipped(), ("cut" if op == "join" else "join")
        pieces[i] = Piece(cm, R, o, par)
    # topological order, biggest first among the ready ones
    order, left = [], dict(pieces)
    while left:
        ready = [i for i in left if not any(p in left for p in left[i].parents)] or list(left)
        # add material before cutting: a cut may run through several bosses
        k = max(ready, key=lambda i: (left[i].op == op, left[i].mesh.volume))
        order.append(left.pop(k))
    return order


# ------------------------------------------------------------------ slabs

class SlabPlan:
    """Explain a solid as extrusions along one axis."""

    def __init__(self, piece, axis, tol, even=False, least=False):
        self.p, self.tol, self.least = piece, tol, least      # least: what a curved side leaves out is cut later
        self.m, self.regs = piece.mesh, piece.regs
        self.a = np.asarray(axis, float)
        self.classify()
        self.make_frame()
        self.slabs()
        if even:
            self.evened()
        self.edges = []
        self.score()

    def refine(self):
        if self.bad and not self.edges:
            self.probe_edges()
            self.score()

    def classify(self):
        m, a, tol = self.m, self.a, self.tol
        H = m.V @ a
        total = m.area.sum()
        self.ext, self.cls = {}, {}
        lv = []
        zmid = (H.min() + H.max()) / 2
        self.iface_level, self.sideways = {}, False
        for l in np.unique(m.label):
            r = self.regs[l]
            s = r.surf
            if getattr(r, "iface", None) is not None:
                f = m.label == l                 # was the opening faced from the side?
                if abs(unit((m.N[f] * m.area[f][:, None]).sum(0)) @ a) < 0.7:
                    self.sideways = True
            h = H[np.unique(m.F[m.label == l])]
            self.ext[l] = (h.min(), h.max())
            iface = getattr(r, "iface", None) is not None
            if s.kind == "plane" and abs(s.n @ a) > PAR:
                self.cls[l] = "cap"
                z = s.d * np.sign(s.n @ a)
                if iface or m.area[m.label == l].sum() > 1e-4 * total:
                    lv.append(z)                 # specks where a blend levels out are no real faces
                if iface:
                    self.iface_level[l] = z
            elif iface and s.kind == "cyl" and abs(s.a @ a) > PAR:
                self.cls[l] = "wall"             # sideways opening: allowed, but not how it was drawn
            elif iface:
                self.cls[l] = "soft"
                z = h.max() if h.mean() > zmid else h.min()
                lv.append(z)
                self.iface_level[l] = z
            elif s.kind == "plane" and abs(s.n @ a) < 1e-4 or s.kind == "cyl" and abs(s.a @ a) > PAR:
                self.cls[l] = "wall"
            elif s.kind == "plane" or s.kind == "cone" and abs(s.a @ a) > PAR:
                self.cls[l] = "slant"
            elif s.kind == "free" and (abs(s.a @ a) > PAR if hasattr(s, "a") else np.abs(m.N[m.label == l] @ a).max() < 2e-3):
                self.cls[l] = "wall"             # a free curve pulled straight: drawn as a spline
            else:
                self.cls[l] = "other"
        # flat faces give the exact heights; raw extremes only count where no face is
        flat = sorted(lv[i] for i in range(len(lv)))
        self.levels = []
        for z in flat:
            if not self.levels or z - self.levels[-1] > 4 * tol:
                self.levels.append(z)
        for z in (H.min(), H.max()):
            if not self.levels or min(abs(z - q) for q in self.levels) > 4 * tol:
                self.levels.append(z)
        self.levels.sort()
        # a patchwork region only blocks the heights where it is really neither wall nor cap
        self.spans = {}
        for l, c in self.cls.items():
            f = m.label == l
            if c == "other" and self.regs[l].surf.kind in ("free", "cyl", "cone", "sphere", "torus"):
                f = f & (np.abs(m.N @ a) > 0.02)
            h = H[m.F[f]]
            sp = []
            for lo, hi in sorted(zip(h.min(1), h.max(1))) if len(h) else []:
                if sp and lo <= sp[-1][1] + tol:
                    sp[-1][1] = max(sp[-1][1], hi)
                else:
                    sp.append([lo, hi])
            self.spans[l] = sp
        self.blends()

    def level_at(self, z):
        k = int(np.argmin([abs(z - q) for q in self.levels]))
        return self.levels[k] if abs(z - self.levels[k]) < 4 * self.tol else None

    def blends(self):
        """Regions that are a fillet/chamfer between a wall and a cap level."""
        m = self.m
        tw, lab = m.twin, m.label
        A, B = lab[np.arange(len(tw)) // 3], lab[tw // 3]
        self.nb = {l: set(B[(A == l) & (B != l)].tolist()) for l in self.cls}
        self.blend, height = {}, self.levels[-1] - self.levels[0]
        side = basis(self.a)
        lateral = min(np.ptp(m.V @ side[0]), np.ptp(m.V @ side[1]))
        for l, c in self.cls.items():
            s = self.regs[l].surf
            if c not in ("slant", "other"):
                continue
            lo, hi = self.ext[l]
            top, bot = self.level_at(hi), self.level_at(lo)
            if (top is None) == (bot is None):
                continue
            lvl = top if top is not None else bot
            walls = self.far_walls(l, lvl)
            caps = [w for w in self.nb[l] if self.cls[w] in ("cap", "soft")]
            if not walls or not caps:
                continue
            h = hi - lo
            if c == "slant":
                t = s.t if s.kind == "cone" else np.arctan2(abs(s.n @ self.a), np.linalg.norm(np.cross(s.n, self.a)))
                w = h * np.tan(t)
                if h < 0.35 * height and w < 0.25 * lateral:
                    self.blend[l] = ("chamfer", w, h, lvl)
            elif s.kind == "cyl" and abs(s.a @ self.a) < 1e-3 or s.kind == "torus" and abs(s.a @ self.a) > PAR and s.R > 0:
                # tangent to the cap: the centre sits one radius away from it
                if abs(h - s.r) < 0.02 * s.r + 4 * self.tol and \
                        abs(abs(s.c @ self.a - lvl) - s.r) < 0.02 * s.r + 4 * self.tol:
                    self.blend[l] = ("fillet", s.r, s.r, lvl)
        # rounded or bevelled strips along a free curve
        for l, c in self.cls.items():
            if c != "other" or l in self.blend or self.regs[l].surf.kind != "free":
                continue
            lo, hi = self.ext[l]
            top, bot = self.level_at(hi), self.level_at(lo)
            if (top is None) == (bot is None) or hi - lo > 0.25 * height:
                continue
            f = m.label == l
            up = np.abs(m.N[f] @ self.a)
            h, lvl = hi - lo, top if top is not None else bot
            if not self.far_walls(l, lvl) or not any(self.cls[w] == "cap" for w in self.nb[l]):
                continue
            if np.ptp(up) < 0.06:                # constant slope: a chamfer
                t = np.arcsin(np.clip(np.average(up, weights=m.area[f]), 0, 1))
                self.blend[l] = ("chamfer", h * np.tan(t), h, lvl)
            elif up.min() < 0.45 and up.max() > 0.85:
                self.blend[l] = ("fillet", h, h, lvl)
        # a wide bevel round a curved outline: pieces of one slope, all between a flat face and one height
        band = {}
        for l, c in self.cls.items():
            if c not in ("slant", "other") or l in self.blend:
                continue
            lo, hi = self.ext[l]
            top, bot = self.level_at(hi), self.level_at(lo)
            up = np.abs(m.N[m.label == l] @ self.a)
            if (top is None) == (bot is None) or np.ptp(up) > 0.02 or not 0.2 < up.mean() < 0.98:
                continue
            lvl, end = (top, lo) if top is not None else (bot, hi)
            if self.far_walls(l, lvl) and any(self.cls[w] == "cap" for w in self.nb[l]):
                key = next((k for k in band if k[0] == lvl and abs(k[1] - end) < 0.02 + 4 * self.tol and abs(k[2] - up.mean()) < 0.02), (lvl, end, up.mean()))
                band.setdefault(key, []).append(l)
        for (lvl, end, up), ls in band.items():
            h = abs(lvl - end)
            w = h * np.tan(np.arcsin(up))
            if h < 0.95 * height and w < 0.2 * lateral and any(self.regs[l].surf.kind not in ("plane", "cone") for l in ls):
                more, z = list(ls), sorted((lvl, end))
                while more:                       # and the scraps of the same slope between them
                    ls, more = ls + [l for l in more if l not in ls], []
                    for l in {w for q in ls for w in self.nb[q]} - set(ls):
                        lean = np.abs(m.N[m.label == l] @ self.a)
                        if self.cls[l] in ("slant", "other") and l not in self.blend and abs(np.median(lean) - up) < 0.02 and np.ptp(lean) < 0.04 and \
                                self.ext[l][0] > z[0] - 0.02 and self.ext[l][1] < z[1] + 0.02:
                            more.append(l)
                self.blend.update({l: ("chamfer", w, h, lvl) for l in ls})
        # corner patches where blends run into each other
        grow = True
        while grow:
            grow = False
            for l, c in self.cls.items():
                if c in ("slant", "other") and l not in self.blend:
                    n = [w for w in self.nb[l] if w in self.blend]
                    if n and all(w in self.blend or self.cls[w] in ("wall", "cap", "soft") for w in self.nb[l]) and \
                            self.ext[l][1] - self.ext[l][0] < 1.1 * max(self.blend[w][2] for w in n):
                        k = self.blend[n[0]]
                        self.blend[l] = ("corner", k[1], k[2], k[3])
                        grow = True

    def far_walls(self, l, lvl):
        """Walls met along the edge opposite the cap. A groove's sloping side only touches
        walls at its ends, so it does not count as a bevel."""
        m = self.m
        lo, hi = self.ext[l]
        far = lo if abs(hi - lvl) < abs(lo - lvl) else hi
        hs = np.nonzero(m.label[np.arange(len(m.twin)) // 3] == l)[0]
        other = m.label[m.twin[hs] // 3]
        H = m.V @ self.a
        z0, z1 = H[m.F.reshape(-1)[hs]], H[np.roll(m.F, -1, 1).reshape(-1)[hs]]
        at = (np.abs(z0 - far) < 4 * self.tol) & (np.abs(z1 - far) < 4 * self.tol)
        return [w for w in set(other[at].tolist()) if w != l and self.cls[w] == "wall"]

    def make_frame(self):
        hint = None
        if max(abs(self.a)) < PAR:
            ws = [l for l, c in self.cls.items() if c == "wall" and self.regs[l].kind == "plane"]
            if ws:
                hint = self.regs[max(ws, key=lambda l: self.m.area[self.m.label == l].sum())].surf.n
        self.u, self.v = frame(self.a, hint)

    def curve(self, l, z):
        if l not in self.cls:
            return None
        s = self.regs[l].surf
        u, v, a = self.u, self.v, self.a
        if self.cls[l] == "soft":
            return None
        if s.kind == "plane" and self.cls[l] != "cap":
            return L2.line_curve([s.n @ u, s.n @ v], s.d - z * (s.n @ a))
        c = None if s.kind in ("plane", "free") else np.array([s.c @ u, s.c @ v])
        if s.kind == "cyl" and self.cls[l] == "wall":
            return ("circle", c, s.r)
        if s.kind == "cone" and self.cls[l] == "slant":
            return ("circle", c, abs(z - s.c @ a) * np.tan(s.t))
        if s.kind == "sphere" and s.r > abs(z - s.c @ a):
            return ("circle", c, np.sqrt(s.r ** 2 - (z - s.c @ a) ** 2))
        return None

    def wall_points(self, l):
        """Vertices of a free wall, seen along the axis."""
        c = self.__dict__.setdefault("_wall", {})
        if l not in c:
            c[l] = None
            if self.cls.get(l) == "wall" and self.regs[l].surf.kind == "free":
                V = self.m.V[np.unique(self.m.F[self.m.label == l])]
                c[l] = np.unique(np.round(np.c_[V @ self.u, V @ self.v], 5), axis=0)
        return c[l]

    def cut(self, z):
        return section(self.m, np.zeros(3), self.a, self.u, self.v, z)

    def loops_at(self, z, zc=None):
        out = []
        for pts, labs in self.cut(z):
            make = L2.build if zc is None else L2.build_exact
            lp = make(pts, labs, lambda l: self.curve(l, z if zc is None else zc), self.tol,
                      wall=self.wall_points if zc is None else None)
            if lp is not None:
                out.append(lp)
        return out

    def envelope(self, zs):
        """The outline a slab had before its edges were rounded: the union of cuts at several
        heights, for when one rounding fades out at the top and another at the bottom."""
        import manifold3d as md
        cuts = [c for z in zs for c in self.cut(z)]
        if not cuts:
            return []
        per = [md.CrossSection([p for p, _ in self.cut(z)]) for z in zs]
        per.sort(key=lambda c: -c.area())
        found = []
        for k in range(min(4, len(per))):         # start from one of the most complete cuts ...
            if per[k].area() < 0.95 * per[0].area():
                break
            whole = per[k]
            for q in per[:k] + per[k + 1:]:
                for extra in (q - whole).decompose():
                    if not extra.offset(-0.015, md.JoinType.Miter, 2.0).is_empty():
                        whole = whole + extra     # ... and add what it lacks, but no facet slivers
            found.append((whole.area(), self.trace(whole, cuts, zs[0])))
        top = max(x for x, _ in found)
        plain = lambda ls: (sum(e["t"] == "spline" for q in ls for e in q.ents), sum(len(q.ents) for q in ls))
        return min((ls for x, ls in found if x > 0.9995 * top and ls), key=plain, default=[])

    def trace(self, whole, cuts, z):
        """Clean loops for a merged outline; every stretch keeps the wall it came from."""
        A = np.vstack([p for p, _ in cuts])
        B = np.vstack([np.roll(p, -1, 0) for p, _ in cuts])
        L = np.concatenate([np.asarray(l) for _, l in cuts])
        flat = np.array([self.cls[int(l)] == "wall" for l in L])
        d, out = B - A, []
        n2 = np.maximum((d * d).sum(1), 1e-18)
        for P in whole.simplify(self.tol / 20).to_polygons():
            P = np.asarray(P)
            if len(P) < 3 or abs(area2(P)) < 1e-4:
                continue
            labs = []
            for a, b in zip(P, np.roll(P, -1, 0)):
                m = (a + b) / 2
                t = np.clip(((m - A) * d).sum(1) / n2, 0, 1)
                gap = np.hypot(*(A + t[:, None] * d - m).T)
                turn = np.abs(d[:, 0] * (b - a)[1] - d[:, 1] * (b - a)[0]) / np.sqrt(n2) / max(np.hypot(*(b - a)), 1e-12)
                labs.append(int(L[int(np.argmin(gap + 0.02 * turn - 1e-4 * flat))]))
            lp = L2.build(P, labs, lambda l: self.curve(l, z), self.tol, wall=self.wall_points)
            if lp is not None:
                out.append(lp)
        return out

    def slabs(self):
        self.out, self.bad, self.probed = [], set(), set()
        H = self.m.V @ self.a
        for z0, z1 in zip(self.levels, self.levels[1:]):
            block = []
            for l, c in self.cls.items():
                if c in ("wall", "cap"):
                    continue
                for a0, a1 in self.spans[l]:
                    lo, hi = max(a0, z0), min(a1, z1)
                    if hi - lo > 2 * self.tol:
                        block.append((lo, hi, l))
            free, z = [], z0
            for lo, hi, _ in sorted(block):
                if lo - z > 4 * self.tol:
                    free.append((z, lo))
                z = max(z, hi)
            if z1 - z > 4 * self.tol:
                free.append((z, z1))
            if free:
                best = None
                for lo, hi in free:
                    ls = self.loops_at(lo + 0.4871 * (hi - lo))
                    k = (round(sum(area2(q.raw) for q in ls), 2), hi - lo)
                    if best is None or k > best[0]:
                        best = (k, ls)
                self.out.append(dict(z0=z0, z1=z1, loops=best[1]))
                self.bad |= {l for _, _, l in block if l not in self.blend and self.cls[l] != "soft"}
                continue
            zm = z0 + 0.4871 * (z1 - z0)
            span = [l for lo, hi, l in block if self.cls[l] == "slant" and hi - lo > (z1 - z0) * 0.98]
            inside = {l for _, labs in self.cut(zm) for l in labs}
            lean = [abs(float(self.regs[l].surf.n @ self.a)) if self.regs[l].surf.kind == "plane" else 0 for l in span]
            bevel = span and all(abs(x - np.sqrt(0.5)) < 1e-3 for x in lean) and \
                len([l for l in inside if self.cls[l] == "wall"]) >= 3 * len(span)     # chamfers over the full thickness
            if span and not bevel and all(self.cls[l] == "wall" or l in span for l in inside):
                A, B = self.loops_at(zm, z0), self.loops_at(zm, z1)
                full = lambda p, q: min(abs(p.area), abs(q.area)) > 0.03 * max(abs(p.area), abs(q.area))
                if len(A) == len(B) and all(len(p.ents) == len(q.ents) and full(p, q) for p, q in zip(A, B)):
                    ang = []
                    for l in inside:
                        N = self.m.N[self.m.label == l]
                        ang.append(np.degrees(np.arcsin(np.clip(N @ self.a, -1, 1))).mean())
                    d = dict(z0=z0, z1=z1, loops=A, top=B)
                    if np.ptp(ang) < 0.05:
                        d["taper"] = round(float(np.mean(ang)), 3)
                    self.out.append(d)
                    self.bad |= {l for _, _, l in block if l not in span and l not in self.blend}
                    continue
            if any(l not in self.blend and self.cls[l] != "soft" for _, _, l in block):
                r = skins.rims(self, z0, z1)      # one profile led all the way round the outline
                if r:
                    self.out.append(dict(z0=z0, z1=z1, loops=r[1], rims=r[2], rim_at=r[0]))
                    continue
            e = max(4 * self.tol, 0.002 * (z1 - z0))
            tries = [self.loops_at(z) for z in (zm, z0 + e, z1 - e)]
            size = [sum(area2(q.raw) for q in ls) for ls in tries]
            if self.least and any(l not in self.blend and self.cls[l] != "soft" for _, _, l in block):
                self.out.append(dict(z0=z0, z1=z1, loops=tries[int(np.argmin(size))]))
                self.bad |= {l for _, _, l in block if self.cls[l] != "soft"}
                continue
            k = int(np.argmax(np.array(size) * [1.002, 1, 1]))
            marks = {round(z, 3) for lo, hi, _ in block for z in (lo, hi) if z0 + 2 * e < z < z1 - 2 * e}
            marks = sorted(marks, key=lambda z: -sum(abs(lo - z) < 1e-2 or abs(hi - z) < 1e-2 for lo, hi, _ in block))[:4]
            whole = self.envelope([z0 + e, zm, z1 - e] + [z + d for z in marks for d in (1e-3, -1e-3)])
            if sum(area2(q.raw) for q in whole) > 1.0005 * size[k]:
                tries, k = [whole], 0
            self.out.append(dict(z0=z0, z1=z1, loops=tries[k]))
            self.bad |= {l for _, _, l in block if self.cls[l] != "soft"}

    def exact_radius(self, x):
        """The radius of a rounding from the corners of the mesh. In a file from CAD they lie on the true surface, while its
        triangles cut across; and a circle through them does not mind an outline that is a little off. None if too few are there."""
        e, s = x["ent"], x["size"]
        if e["t"] not in ("line", "arc", "circle"):
            return None
        if getattr(self, "_corners", None) is None:
            V = np.unique(np.round(self.m.V, 6), axis=0)
            self._corners = np.c_[V @ self.u, V @ self.v, V @ self.a]
        y = x["up"] * (x["level"] - self._corners[:, 2])
        W = self._corners[(y > 0.02 * s) & (y < 1.1 * s)]
        y = x["up"] * (x["level"] - W[:, 2])
        if e["t"] == "line":
            a, b = np.asarray(e["a"], float), np.asarray(e["b"], float)
            d, long = (b - a) / np.linalg.norm(b - a), np.linalg.norm(b - a)
            out, along = (W[:, :2] - a) @ np.array([d[1], -d[0]]), (W[:, :2] - a) @ d
            inner = min(s, 0.25 * long)
            spans = [(along > inner) & (along < long - inner), (along > -s) & (along < long + s)]   # the corners often stand only at the ends
        else:
            c = np.asarray(e["c"], float)
            r = float(e["r"]) if "r" in e else float(np.linalg.norm(np.asarray(e["a"], float) - c))
            Q, D = edge_points(e)
            way = 1 if ((Q - c) * D).sum() > 0 else -1
            out = way * (np.linalg.norm(W[:, :2] - c, axis=1) - r)
            reach = 1.1 * s + (np.linalg.norm(np.diff(Q, axis=0), axis=1).max() if len(Q) > 1 else 0)
            spans = [np.linalg.norm(W[:, None, :2] - Q[None], axis=2).min(1) < reach]
        h = x["side"] * out
        near = (h > 0.02 * s) & (h < 1.1 * s) & (np.abs(np.hypot(s - h, s - y) - s) < 0.1 * s + 0.02)
        ok = next((k & near for k in spans if (k & near).sum() >= 6), near & False)
        h, y = h[ok], y[ok]
        if len(h) < 6:
            return None
        A = np.c_[2 * h, 2 * y, np.ones(len(h))]
        for _ in range(3):                        # a circle through the points, twice without those that belong to something else
            (p, q, k), rank = np.linalg.lstsq(A, h * h + y * y, rcond=None)[::2]
            if rank < 3 or p * p + q * q + k <= 0:
                return None
            r = float(np.sqrt(p * p + q * q + k))
            off = np.abs(np.hypot(h - p, y - q) - r)
            keep = off < max(0.004, 3 * np.median(off))
            if keep.all() or keep.sum() < 6:
                break
            A, h, y = A[keep], h[keep], y[keep]
        turn = np.degrees(np.ptp(np.arctan2(q - y, p - h)))
        good = np.median(off) < 0.005 and turn > 40 and abs(r - s) < 0.15 * s + 0.02 and max(abs(p - r), abs(q - r)) < 0.1 * s + 0.03
        return r if good else None

    def evened(self):
        """A face shaped from another side can run across several slabs and shorten each of them
        by a different amount. Draw them all as long as the longest: one cut trims them later."""
        import manifold3d as md
        cs = lambda q: md.CrossSection([q.polygon(0.05)])
        for _ in self.out:
            changed = False
            for s, o in [(a, b) for a, b in zip(self.out, self.out[1:])] + [(b, a) for a, b in zip(self.out, self.out[1:])]:
                level = o["z0"] if abs(o["z0"] - s["z1"]) < self.tol else o["z1"]
                over = {l for l in self.bad if self.ext[l][0] < level - 0.05 and self.ext[l][1] > level + 0.05}
                if not over or any(k in w for w in (s, o) for k in ("top", "rims", "taper")) or len(s["loops"]) != len(o["loops"]):
                    continue
                k, j = (int(np.argmax([abs(q.area) for q in w["loops"]])) for w in (s, o))
                p, q = s["loops"][k], o["loops"][j]
                if min(p.area, q.area) <= 0 or q.area < p.area * 1.0005:
                    continue
                small, big = cs(p), cs(q)
                if (small - big).offset(-0.02, md.JoinType.Miter, 2.0).area() > 0:
                    continue                      # it sticks out somewhere else
                rim = np.vstack([q.polygon(0.05), q.polygon(0.05)[:1]])
                A, B = rim[:-1], np.diff(rim, axis=0)
                good = seen = 0
                for P, labs in self.cut(s["z0"] + 0.4871 * (s["z1"] - s["z0"])):
                    mid, L = (P + np.roll(P, -1, 0)) / 2, np.hypot(*(np.roll(P, -1, 0) - P).T)
                    for x, w, l in zip(mid, L, labs):
                        u = np.clip(((x - A) * B).sum(1) / np.maximum((B * B).sum(1), 1e-30), 0, 1)
                        if np.hypot(*(A + u[:, None] * B - x).T).min() > 0.03:
                            seen, good = seen + w, good + w * (int(l) in over)
                if seen and good > 0.98 * seen:
                    s["loops"] = [L2.Loop([dict(e) for e in q.ents], q.raw) if i == k else x for i, x in enumerate(s["loops"])]
                    changed = True
            if not changed:
                break

    def probe_edges(self):
        """Test every outline edge at both ends of its height: does the mesh follow a fillet
        or a chamfer there? Works the same for lines, arcs and splines."""
        from .verify import closest
        m, todo = self.m, []
        for r in self.nested():
            if "top" in r["slab"] or "rims" in r["slab"]:
                continue
            ring = L2.strip_corners(r["loop"], self.tol)[0].ents
            for j, e in enumerate(ring):
                e["_next"] = (ring[j - 1], ring[(j + 1) % len(ring)])
                Q, D = edge_points(e)             # points and outward directions
                if r["loop"].area < 0:
                    pass                          # solid is always on the left: outward is right
                for L, up in ((r["z1"], 1), (r["z0"], -1)):
                    todo.append((e, Q, D, L, up, r))
        if not todo:
            return
        lids = [l for l in self.cls if getattr(self.regs[l], "iface", None) is not None]
        if lids:                                  # openings were closed artificially: look past the lid
            m = Mesh(m.V, m.F[~np.isin(m.label, lids)])
        to3 = lambda q, z: q[:, :1] * self.u + q[:, 1:] * self.v + np.reshape(z, (-1, 1)) * self.a
        P = np.vstack([to3(Q, np.full(len(Q), L)) for _, Q, _, L, _, _ in todo])
        d0 = closest(P, m)[0].reshape(len(todo), -1)
        hyp, pts, mid = [], [], {}
        # sharp: the mesh passes through the edge *and* really turns there (a joint flush with
        # the next layer passes through it too, but both sides continue straight)
        turn = np.vstack([to3(Q - 0.05 * D, np.full(len(Q), L + 0.05 * up)) for _, Q, D, L, up, _ in todo])
        tri = closest(turn, m)[1]                 # just beyond the end cap: empty space or more part?
        gone = (((turn - m.V[m.F[tri, 0]]) * m.N[tri]).sum(1) > 0).reshape(len(todo), -1)
        low = max(0.02, 4 * self.tol)
        sharp = {(id(e), round(float(L), 3)): tuple(bool(d[k] < low and h[k] and (d < low).sum() >= 3) for k in (0, -1))
                 for (e, _, _, L, _, _), d, h in zip(todo, d0, gone)}     # at the start and end of each edge
        corner = {}                               # corners that a vertical fillet will make smooth
        for r in self.nested():
            for _, _, c in L2.strip_corners(r["loop"], self.tol)[1]:
                corner.setdefault(id(r["loop"]), []).append(c)
        ang = np.radians([15, 45, 75])
        for i, (e, Q, D, L, up, r) in enumerate(todo):
            # part of the edge may be covered by a neighbour or run into another rounding:
            # go by the samples that agree
            off = d0[i][d0[i] > max(0.02, 4 * self.tol)]
            if len(off) < 2:
                continue
            med = float(np.median(off))
            ok = np.nonzero(np.abs(d0[i] - med) < 0.08 * med + 0.03)[0]
            if len(ok) < 2:
                continue
            ok = np.resize(ok, len(Q))
            room = r["z1"] - r["z0"]
            mid[i] = Q[ok[len(set(ok.tolist())) // 2]]
            for kind, size in (("fillet", med / (np.sqrt(2) - 1)), ("chamfer", med * np.sqrt(2))):
                full = size > 0.75 * room and size > 0.5 * room + 4 * self.tol
                if full and (size > 1.02 * room + 4 * self.tol or kind == "fillet" and
                             not any(abs(getattr(self.regs[l].surf, "r", 0) - size) < 0.02 * size for l in self.cls)):
                    continue                      # may use up the whole thickness, but only if it is really there
                for side in (-1, 1):              # -1 convex: material removed inside; +1: added outside
                    X = []
                    for q, d in zip(Q[ok], D[ok]):
                        for t in ang:
                            x, y = (1 - np.sin(t), 1 - np.cos(t)) if kind == "fillet" else (t / 1.5708, 1 - t / 1.5708)
                            X.append(to3((q + side * d * x * size)[None], L - up * y * size)[0])
                    hyp.append((i, kind, size, side, full))
                    pts.append(X)
        if not hyp:
            return
        n = len(pts[0])
        dd = closest(np.vstack(pts), m)[0].reshape(len(hyp), n)
        best = {}
        for (i, kind, size, side, full), d in zip(hyp, dd):
            err = float(np.median(d.reshape(-1, len(ang)).max(1)))   # typical sample: ends may hit a corner
            most = 0.04 if full else min(0.03 + 0.03 * size, 0.12)
            if size > 0.15 and err < most and (i not in best or err < best[i][0]):
                best[i] = (err, kind, size, side, d.reshape(-1, len(ang)).max(1) < most)
        for i, (err, kind, size, side, fine) in best.items():
            e, Q, D, L, up, r = todo[i]
            far = np.nonzero(np.abs(d0[i] - np.median(d0[i][d0[i] > low])) < 0.08 * med_of(d0[i], low) + 0.03)[0]
            seen = Q[np.unique(np.resize(far, len(Q))[fine])]
            self.edges.append(dict(kind=kind, size=size, side=side, level=L, up=up, loop=r["loop"], ent=e,
                                   p=to3(mid[i][None], [L])[0], r=r, along=to3(seen, np.full(len(seen), L)),
                                   stop=self.stops(e, L, sharp, corner.get(id(r["loop"]), []))))
        for x in self.edges:
            if x["kind"] == "fillet":
                r = self.exact_radius(x)
                x["size"], x["exact"] = r or x["size"], r is not None
        # one value per size: average neighbouring measurements
        self.edges.sort(key=lambda x: (x["kind"], x["size"]))
        i = 0
        while i < len(self.edges):
            j = i
            while j + 1 < len(self.edges) and self.edges[j + 1]["kind"] == self.edges[i]["kind"] and \
                    self.edges[j + 1]["size"] - self.edges[i]["size"] < 0.06 * self.edges[i]["size"] + 0.02:
                j += 1
            same = self.edges[i:j + 1]
            sure = [x["size"] for x in same if x.get("exact")]
            if sure:
                v = nice(float(np.median(sure)), 0.012)
            else:                                 # a short piece beside a bevel tells less than the long edges
                long = np.array([np.linalg.norm(np.ptp(edge_points(x["ent"])[0], axis=0)) + 1e-6 for x in same])
                order = np.argsort([x["size"] for x in same], kind="stable")
                v = same[order[np.searchsorted(np.cumsum(long[order]), 0.5 * long.sum())]]["size"]
                v = nice(float(v), 0.03 * same[0]["size"] + 0.005)
            for x in self.edges[i:j + 1]:
                x["size"] = v
            i = j + 1
        self.explain_by_edges()

    def stops(self, e, L, sharp, corners):
        """The edge runs round a rounded corner into one that stays sharp: do not follow it."""
        if e["t"] != "line":
            return False
        for k, (n, p) in enumerate(zip(e["_next"], (e["a"], e["b"]))):
            if sharp.get((id(n), round(float(L), 3)), (False, False))[1 - k] and any(np.hypot(*(p - c)) < 0.02 for c in corners):
                return True
        return False

    def explain_by_edges(self):
        """Regions whose vertices all lie on a probed fillet/chamfer are accounted for."""
        m = self.m
        lab = sorted(self.bad)
        if not self.edges:
            return
        specks, total = {}, m.area.sum()
        for l in lab:
            f = (m.label == l) & (np.abs(m.N @ self.a) > 0.02) & (np.abs(m.N @ self.a) < 0.9999)
            if not f.any():
                self.bad.discard(l)
                continue
            T = m.F[f]
            hit = self.on_edges(m.V[T].reshape(-1, 3)).reshape(-1, 3).all(1)
            left = m.area[f][~hit].sum()
            if self.regs[l].kind == "plane" and left > 0.02 * m.area[f].sum() and left > 1e-5 * total:
                continue                         # small flat faces are real features, not noise
            if left < 0.25 * m.area[f].sum() or left < 2e-4 * total:
                self.bad.discard(l)              # the final deviation check still covers the rest
                self.probed.add(l)
            elif left < 4e-3 * total:
                specks[l] = left
        if sum(specks.values()) < 0.015 * total:
            self.bad -= set(specks)
            self.probed |= set(specks)

    def on_loop(self, p, loop, level):
        """Move a marker from the rough outline onto the finished sketch curve."""
        P = loop.polygon(0.004)
        q = np.array([p @ self.u, p @ self.v])
        A, B = P, np.roll(P, -1, 0) - P
        t = np.clip(((q - A) * B).sum(1) / np.maximum((B * B).sum(1), 1e-30), 0, 1)
        X = A + t[:, None] * B
        x = X[np.argmin(np.hypot(*(X - q).T))]
        return p if np.hypot(*(x - q)) > 0.5 else x[0] * self.u + x[1] * self.v + level * self.a

    def on_edges(self, V, slack=0.03, corner=False):
        """Which points lie on a probed blend (or, with corner, on the sharp edge it replaces)?"""
        ok = np.zeros(len(V), bool)
        z, X = V @ self.a, np.c_[V @ self.u, V @ self.v]
        cache = {}

        def test(x, i, h, d):
            s = x["size"]
            d = d * x["side"]                      # depth from the outline into the blend
            if corner:
                e = np.minimum(np.abs(d), np.abs(h))        # on the wall or cap, within the blend's reach
            elif x["kind"] == "fillet":
                e = np.abs(np.hypot(s - np.clip(d, 0, s), s - h) - s)
            else:
                e = np.abs(d + h - s) / np.sqrt(2)
            hit = (e < slack + (0 if corner else 0.05 * s)) & (d > -slack) & (d < s + slack)
            ok[i[hit]] = True

        done = set()
        for x in self.edges:                      # whole outlines first: covers rounded corners
            key = (id(x["loop"]), x["kind"], x["size"], x["side"], round(float(x["level"]), 4), x["up"])
            if key in done:
                continue
            done.add(key)
            h = (x["level"] - z) * x["up"]
            i = np.nonzero((h > -slack) & (h < x["size"] + slack) & ~ok)[0]
            if len(i):
                full = cache.setdefault(id(x["loop"]), np.full(len(V), np.nan))
                new = i[np.isnan(full[i])]
                if len(new):
                    full[new] = poly_dist(X[new], x["loop"])
                test(x, i, np.clip(h[i], 0, x["size"]), full[i])
        for x in self.edges:                      # then single edges, for the ends next to sharp ones
            s = x["size"]
            L = edge_line(x["ent"])
            lo, hi = L.min(0) - s - slack, L.max(0) + s + slack
            h = (x["level"] - z) * x["up"]
            i = np.nonzero((h > -slack) & (h < s + slack) & ~ok & ((X > lo) & (X < hi)).all(1))[0]
            if len(i):
                full, near = poly_dist(X[i], x["loop"]), np.abs(poly_dist(X[i], x["loop"], x["ent"]))
                # a point right on the border counts as being on the blend's side
                test(x, i, np.clip(h[i], 0, s), np.where(np.abs(full) < slack, near * x["side"], np.sign(full) * near))
        return ok

    def score(self):
        tot = self.m.area.sum()
        ents = sum(len(q.ents) for s in self.out for q in s["loops"])
        bad = sum(5 + 25 * self.m.area[self.m.label == l].sum() / tot for l in self.bad)
        loft = sum(0.5 for s in self.out if "top" in s)
        loft += sum(0.3 + 0.7 * len(s["rims"]) for s in self.out if "rims" in s)
        self.cost = 4 * self.sideways + bad + sum(len(s["loops"]) for s in self.out) + loft + 0.04 * ents
        if any(self.cls[l] == "cap" for l in self.iface_level):
            self.cost -= 0.8
        elif self.iface_level:
            self.cost -= 0.4
        self.straight = sum(self.m.area[self.m.label == l].sum() for l, c in self.cls.items() if c in ("wall", "cap")) / tot
        self.cost += 0.03 * len(self.blend) - 0.1 * abs(self.a[2])
        # designers usually sketch on the broad face
        self.cost -= 0.8 * sum(self.m.area[self.m.label == l].sum() for l, c in self.cls.items() if c == "cap") / tot

    def fair(self):
        """The cost with faces that touch each other counted as one problem, not as many: a window
        that runs into a corner is a single feature to deal with later, whatever it is made of."""
        left, groups = set(self.bad), 0
        while left:
            todo, groups = [left.pop()], groups + 1
            while todo:
                near = self.nb.get(todo.pop(), set()) & left
                left -= near
                todo += near
        return self.cost - 4.9 * (len(self.bad) - groups)

    def nested(self):
        """Loop x maximal height interval -> [(depth, z0, z1, loop, slab)]"""
        res = []
        for s in self.out:
            for q in s["loops"]:
                depth = sum(inside(q.raw[0], o.raw) for o in s["loops"] if o is not q)
                hit = next((r for r in res if abs(r["z1"] - s["z0"]) < self.tol and r["depth"] == depth and
                            "top" not in r["slab"] and "top" not in s and "rims" not in r["slab"] and "rims" not in s and r["loop"].same(q, 8 * self.tol)), None)
                if hit:
                    hit["z1"] = s["z1"]
                else:
                    res.append(dict(depth=depth, z0=s["z0"], z1=s["z1"], loop=q, slab=s))
        return res


def med_of(d, low):
    return float(np.median(d[d > low]))


def edge_points(e, k=5):
    """k points along a sketch curve and the outward (right-hand) normals there."""
    t = np.linspace(0.12, 0.88, k)
    if e["t"] == "line":
        d = e["b"] - e["a"]
        Q = e["a"] + t[:, None] * d
        T = np.repeat(d[None], k, 0)
    elif e["t"] in ("spline", "ellipse"):
        C = np.vstack([L2.Loop([e], None).polygon(0.05)] * 2)[:len(L2.Loop([e], None).polygon(0.05)) + 1] if e["t"] == "ellipse" else np.asarray(e["pts"]) if e.get("raw") else L2.spline_curve(np.asarray(e["pts"]), 8, e.get("closed", False))
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(C, axis=0).T))]
        f = lambda x: np.c_[np.interp(x, s, C[:, 0]), np.interp(x, s, C[:, 1])]
        Q = f(t * s[-1])
        T = f(t * s[-1] + 1e-3 * s[-1]) - f(t * s[-1] - 1e-3 * s[-1])
    else:
        a0, sw = (0.0, 2 * np.pi * (1 if e.get("ccw", True) else -1)) if e["t"] == "circle" else L2.arc_angles(e)
        g = a0 + sw * t
        Q = e["c"] + e["r"] * np.c_[np.cos(g), np.sin(g)]
        T = np.c_[-np.sin(g), np.cos(g)] * np.sign(sw)
    T = T / np.maximum(np.hypot(*T.T), 1e-12)[:, None]
    return Q, np.c_[T[:, 1], -T[:, 0]]


def edge_line(ent):
    """A sketch curve as a polyline including both ends (cached)."""
    if "_line" not in ent:
        if ent["t"] == "line":
            ent["_line"] = np.array([ent["a"], ent["b"]])
        elif ent["t"] in ("circle", "ellipse"):
            q = L2.Loop([ent], None).polygon(0.05)
            ent["_line"] = np.vstack([q, q[:1]])
        else:
            end = ent["b"] if "b" in ent else np.asarray(ent["pts"])[-1]
            ent["_line"] = np.vstack([L2.Loop([ent], None).polygon(0.05), end])
    return ent["_line"]


def poly_dist(X, loop, ent=None):
    """Distance to a loop (or one of its curves), positive on the loop's outer side."""
    if "_poly" not in loop.__dict__:
        loop._poly = loop.polygon(0.05)
    P = loop._poly
    out = np.empty(len(X))
    L = np.vstack([P, P[:1]]) if ent is None else edge_line(ent)
    A, B = L[:-1], np.diff(L, axis=0)
    BB = np.maximum((B * B).sum(1), 1e-30)
    y1, y2 = P[:, 1], np.roll(P[:, 1], -1)
    x1, x2 = P[:, 0], np.roll(P[:, 0], -1)
    flip = area2(P) > 0
    for k in range(0, len(X), 2000):
        Y = X[k:k + 2000]
        wx, wy = Y[:, :1] - A[:, 0], Y[:, 1:] - A[:, 1]
        t = np.clip((wx * B[:, 0] + wy * B[:, 1]) / BB, 0, 1)
        d = np.sqrt(((wx - t * B[:, 0]) ** 2 + (wy - t * B[:, 1]) ** 2).min(1))
        c = (y1 > Y[:, 1:]) != (y2 > Y[:, 1:])
        with np.errstate(divide="ignore", invalid="ignore"):
            ins = (c & (Y[:, :1] < (x2 - x1) * (Y[:, 1:] - y1) / (y2 - y1) + x1)).sum(1) % 2 == 1
        out[k:k + 2000] = np.where(ins == flip, -d, d)
    return out


def inside(p, poly):
    x, y = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    c = (y > p[1]) != (y2 > p[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        return bool((c & (p[0] < (x2 - x) * (p[1] - y) / (y2 - y) + x)).sum() % 2)


# ------------------------------------------------------------------ recogniser

class ProbedBlends:
    """Lets the final check accept surface that a probed fillet or chamfer will produce."""
    kind = "patch"

    def __init__(self, plan):
        self.plan = plan

    def dist(self, P):
        return np.where(self.plan.on_edges(np.asarray(P)), 0.0, 1e3)

    def corner(self, P):
        return self.plan.on_edges(np.asarray(P), corner=True)


class FreePatch:
    """Stands in for a surface formula where a blend follows a free curve."""
    kind = "patch"

    def __init__(self, mesh):
        self.mesh = mesh

    def dist(self, P):
        from .verify import closest
        return closest(np.asarray(P), self.mesh)[0]


# Files saved on a coarse grid, or scaled after that, have points that lie off the surfaces they were taken
# from. A mode may end in one or two "~": how far off is still taken for the same surface (mm).
SLACK = {0: None, 1: 0.004, 2: 0.01}


class Recognizer:
    def __init__(self, mesh, max_angle=31.0, log=lambda s: None, mode="first", pick=0):
        self.full, self.max_angle, self.log = mesh, max_angle, log
        self.slack = SLACK[mode.count("~")]
        mode = mode.rstrip("~")
        self.mode, self.doubt = mode, False       # what to do when two build directions look alike
        self.pick, self.choices = pick, 1         # which build direction the main solid starts from
        self.features, self.unexplained, self.pieces, self.blend_surfs = [], [], 0, []
        self.windows = []                         # openings that run into other cuts
        self.solids, self.started = 0, time.time()
        self.only = None                          # draw along this direction (see retell.py)

    def run(self):
        comp = self.full.components()
        shells = []
        for i in range(comp.max() + 1):
            used, inv = np.unique(self.full.F[comp == i], return_inverse=True)
            shells.append(Mesh(self.full.V[used], inv.reshape(-1, 3)))
        solids = [s for s in shells if s.volume > 0]
        voids = [s for s in shells if s.volume < 0]
        solids.sort(key=lambda s: -s.volume)
        self.bodies = len(solids)
        for b, s in enumerate(solids):
            self.body = b
            s, k = straighten.straighten(s, max(1e-3, 1e-5 * s.diag))
            if k:
                self.log("straightened %d walls with uneven rims" % k)
            late = self.openings(s) if self.mode == "air" else []
            feats = self.solid(s, "join")
            if late:
                feats += air.needed(feats, late)
            top = getattr(self, "top", None)
            if not any(f["type"] == "thread" for f in feats):
                feats = self.repair(s, feats)
                if top:
                    feats = self.missed_bores(*top, feats)
            lo, hi = s.V.min(0), s.V.max(0)
            for v in list(voids):
                if (v.V.min(0) > lo).all() and (v.V.max(0) < hi).all():
                    voids.remove(v)
                    feats += self.solid(v.flipped(), "cut")
            overshoot(feats, self.full)
            first = next((f for f in feats if f["type"] in ("extrude", "revolve", "loft", "sweep", "twist")), None)
            if first:
                first["op"] = "new"
            for f in feats:
                f["body"] = b
            self.features += feats
        self.name()
        return self.features

    def openings(self, m):
        """Holes that run into other cuts, one list of features each."""
        self.tol = max(1e-3, 2e-5 * m.diag)
        r = Mesh(m.V, m.F, m.label.copy()) if m.label is not None else Mesh(m.V, m.F)
        regs, _ = segment(r, self.max_angle)
        self.windows, late = air.windows(r, regs, self.tol), []
        for w in self.windows:
            a, u, v, P = w.a, w.u, w.v, w.P
            t = lambda w: [float(x) for x in w]
            q = L2.build(P if area2(P) > 0 else P[::-1], [0] * len(P), lambda l: None, self.tol).tidy()
            late.append([dict(type="extrude", op="cut", plane=dict(n=t(a), u=t(u), v=t(v), o=t(a * w.lo), offset=round(float(w.lo), 10)),
                              loops=[q], dir=1, distance=round(float(w.hi - w.lo), 6), on_face=False)])
        return late

    def repair(self, m, feats):
        """Closed loop: rebuild, compare with the mesh, and model solid leftovers as further
        cuts and joins. Each round is kept only if it clearly improves the match."""
        import manifold3d as md
        from .verify import simulate
        if not feats or feats[0]["type"] == "coil":
            return feats
        try:
            ref = md.Manifold(md.Mesh64(vert_properties=m.V, tri_verts=m.F.astype(np.uint64)))
        except md.ManifoldError:
            return feats

        # round shapes are simulated with other facets than the mesh has, which leaves thicker skins
        skin = 0.4 if any(f["type"] in ("revolve", "sweep", "loft") for f in feats) else 0.08

        def leftovers(fs):
            out = []
            first = next(i for i, f in enumerate(fs) if f["type"] not in ("fillet", "chamfer"))
            sim = simulate([dict(f, body=0, **({"op": "new"} if i == first else {})) for i, f in enumerate(fs)], 1, raw=True)
            if not sim:
                return out
            for d, o in ((sim[0] - ref, "cut"), (ref - sim[0], "join")):
                for q in d.decompose() if not d.is_empty() else ():
                    v = q.volume()
                    if v < 3e-5 * m.volume or 2 * v / q.surface_area() < skin:
                        continue                  # facet-thin skins
                    g = q.to_mesh64()
                    r = clean(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int), self.tol)
                    if r is None:
                        continue
                    P = r.V[r.F].reshape(-1, 3)
                    on = np.zeros(len(P), bool)
                    for s, lo, hi in self.blend_surfs:
                        on |= (np.abs(s.dist(P)) < 0.05) & ((P > lo - .1) & (P < hi + .1)).all(1)
                    if r.area[on.reshape(-1, 3).all(1)].sum() > 0.12 * r.area.sum():
                        continue                  # will be removed by a fillet or chamfer
                    out.append((v, o, r))
            return sorted(out, key=lambda x: -x[0])

        self.started, self.solids = time.time() + 10, 0
        size = lambda L: sum(x[0] for x in L)
        left = leftovers(feats)
        for _ in range(3):
            if not left or time.time() - self.started > 30:
                break
            keep = (list(self.unexplained), list(self.blend_surfs))
            new = []
            for v, o, r in left[:14]:
                fs = self.solid(r, o, 1)
                for f in fs:
                    f["residual"] = f["repair"] = True
                    if f["type"] in ("extrude", "loft"):       # drop hair-thin corrections
                        w = abs(f["loops"][0].area) * f["distance"]
                        edge = np.hypot(*np.diff(np.vstack([f["loops"][0].raw, f["loops"][0].raw[:1]]), axis=0).T).sum()
                        thin = min(f["distance"], 2 * abs(f["loops"][0].area) / max(edge, 1e-9))
                        if w < 0.04 * v or thin < 0.12:
                            continue
                    elif f["type"] in ("fillet", "chamfer"):
                        continue
                    new.append(f)
            sharp = [f for f in feats if f["type"] not in ("fillet", "chamfer")]
            trial = sharp + new + [f for f in feats if f["type"] in ("fillet", "chamfer")]
            after = leftovers(trial)
            self.log("repair: %d leftover solids, %.4g -> %.4g mm3" % (len(left), size(left), size(after)))
            if not new or size(after) > 0.75 * size(left):
                self.unexplained, self.blend_surfs = keep
                break
            feats, left = trial, after
        if not left:                              # nothing is missing, whatever a time limit left undone before
            self.unexplained = [u for u in self.unexplained if u["kind"] != "leftover"]
        for v, o, r in left:
            self.unexplained.append(dict(area=float(r.area.sum()), kind="missing" if o == "join" else "extra",
                                         center=tolist(r.V.mean(0)), V=r.V[:200]))
        return feats

    def missed_bores(self, m, regs, feats):
        """Round holes of the mesh that the features so far leave filled, e.g. slanted ones through
        a curved wall: drill them, and round or bevel their rims."""
        from .verify import simulate, closest
        try:
            B = simulate([dict(f, body=0, **({"op": "new"} if i == 0 else {})) for i, f in enumerate(feats)], 1)
        except (ValueError, RuntimeError, KeyError):
            return feats
        if not B or not feats:
            return feats
        g = B[0].to_mesh64()
        N = Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))

        def within(P, M):
            P = np.atleast_2d(P)
            d, t = closest(P, M)
            return (((P - M.V[M.F[t, 0]]) * M.N[t]).sum(1) < 0) & (d > 0.02)
        rings = region_loops(m)
        cuts, blends = [], []
        used = set()
        for l in np.unique(m.label):
            s = regs[l].surf
            hollow = lambda q: regs[q].surf.kind == "cyl" and getattr(regs[q], "sign", 1) <= 0 and not hasattr(regs[q], "iface")
            if l in used or not hollow(l) or s.r > 0.1 * m.diag:
                continue
            # what stands in the way may have parted the wall of one bore
            same = [q for q in np.unique(m.label) if q == l or q not in used and hollow(q) and abs(regs[q].surf.a @ s.a) > PAR and
                    abs(regs[q].surf.r - s.r) < 0.005 and np.linalg.norm(np.cross(regs[q].surf.c - s.c, s.a)) < 0.01]
            used.update(same)
            f = np.isin(m.label, same)
            C = m.V[m.F[f]].mean(1)
            if (closest(C, N)[0] > 0.1).mean() < 0.5:
                continue                          # it is there already
            th, z = cyl_coords(s, m.V[np.unique(m.F[f])])
            if np.diff(np.sort(np.r_[th, th.min() + 2 * np.pi])).max() > np.radians(60) or np.ptp(z) < 0.5:
                continue                          # not all the way round
            u = basis(s.a)[0]
            v = np.cross(s.a, u)
            k = np.arange(12) * np.pi / 6
            ring = lambda h, r: s.c + h * s.a + r * (np.cos(k)[:, None] * u + np.sin(k)[:, None] * v)
            ends = []
            for h, way in ((z.min(), -1), (z.max(), 1)):
                step = max(0.25, 0.05 * s.r)
                far = 0.0                         # go on until out of the rebuilt part, through air only
                while far < 4 * s.r + 5 and not within(ring(h + way * (far + step), 0.97 * s.r), m).any():
                    far += step
                    if not within(ring(h + way * far, s.r), N).any():
                        break
                ends.append(h + way * far)
            a = s.a
            o = s.c + ends[0] * a
            loop = L2.Loop([dict(t="circle", c=np.array([o @ u, o @ v]), r=float(s.r), ccw=True)], None)
            loop.raw = loop.polygon(0.05)
            t = lambda w: [float(x) for x in w]
            off = float(o @ a)
            cuts.append(dict(type="extrude", op="cut", plane=dict(n=t(a), u=t(u), v=t(v), o=t(a * off), offset=round(off, 10)),
                             loops=[loop], dir=1, distance=float(ends[1] - ends[0]), on_face=False, piece=None))
            for lp in [w for q in same for w in rings.get(int(q), [])]:      # rims that a rounding or bevel joins to the wall
                tw = m.twin[np.array(lp)] // 3
                q = int(np.bincount(m.label[tw]).argmax())
                if regs[q].surf.kind not in ("free", "torus", "cone"):
                    continue
                P = m.V[m.F.reshape(-1)[lp]]
                beyond = m.label[m.twin.reshape(-1, 3)[m.label == q].reshape(-1) // 3]
                walls = [int(w) for w in np.unique(beyond) if w not in (q, l) and regs[w].surf.kind in ("plane", "cyl")]
                if not walls:
                    continue
                w = max(walls, key=lambda w: (beyond == w).sum())
                size = float(np.median(np.abs(regs[w].surf.dist(P))))
                W = m.V[np.unique(m.F[m.label == q])]
                x, y = np.abs(s.dist(W)), np.abs(regs[w].surf.dist(W))
                if not 0.1 < size < 0.9 * s.r:
                    continue
                round_ = np.abs(np.hypot(np.maximum(size - x, 0), np.maximum(size - y, 0)) - size)
                flat = np.abs(x + y - size) / np.sqrt(2)
                kind = "fillet" if np.median(round_) < np.median(flat) + 0.02 * size else "chamfer"
                e, way = P[0], 1 if (P.mean(0) - s.c) @ a > z.mean() else -1
                lo, hi = 0.0, 3 * size            # slide along the bore to the sharp edge
                sg = np.sign(regs[w].surf.dist(e[None])[0])
                for _ in range(50):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if np.sign(regs[w].surf.dist((e + way * mid * a)[None])[0]) == sg else (lo, mid)
                p = e + way * lo * a
                blends.append((kind, nice(size, 0.06), nice(size, 0.06), p, p, None))
                self.blend_surfs.append((FreePatch(Mesh(m.V, m.F[m.label == q])), W.min(0), W.max(0)))
        if not cuts:
            return feats
        self.log("found %d bore%s that were still filled" % (len(cuts), "s" * (len(cuts) > 1)))
        sharp = [f for f in feats if f["type"] not in ("fillet", "chamfer")]
        return sharp + cuts + [f for f in feats if f["type"] in ("fillet", "chamfer")] + blend_features(blends)

    def solid(self, m, op, depth=0):
        self.log("fitting surfaces to %d triangles" % len(m.F))
        tail = []
        if depth == 0:
            self.tol = max(self.slack or 1e-3, 2e-5 * m.diag)
            todo, done = helix.find(m, self.tol), 0
            while todo:
                h = todo.pop(0)
                if m.area[h["faces"]].sum() > 0.85 * m.area.sum():
                    c = helix.as_coil(m, h, self.tol)
                    if c:
                        return [c]
                t = helix.as_thread(m, h, self.tol)
                if not t["standard"] and (t["pitch"] > 0.4 * t["major"] or t["length"] < 1.5 * t["pitch"] or t["pitch"] < 0.2 or
                                          t["major"] - t["minor"] < 0.1):
                    continue                      # a curved wall that happens to climb, not a thread
                self.log("found a thread: %s" % (t["standard"] or "D%g x %g" % (t["major"], t["pitch"])))
                r = clean(*helix.smooth_thread(m, t), self.tol)
                if r is not None:
                    m = r
                    tail.append(t)
                    done += 1                     # the faces have new numbers now
                    todo = helix.find(m, self.tol) if todo and done < 12 else []
        self.solids += 1
        if depth == 0:
            self.solid_volume = m.volume
        regs, tol = segment(m, self.max_angle, self.slack)
        m = restripe.restripe(m, regs)
        if depth == 0:
            self.top = Mesh(m.V, m.F, m.label.copy()), list(regs)
        holes, rest = [], []
        if depth == 0 and op == "join" and self.only is None and not tail and self.mode == "first" and getattr(self, "graph_enabled", False):
            from .facegraph import peel
            m, replay = peel(self, m, regs)
            if replay:
                self.graph_used = True
            holes = [f for f in replay if f["type"] == "hole"]
            restored = [f for f in replay if f["type"] != "hole"]
        else:
            restored = []
        for p in split(m, regs, op):
            self.pieces += 1
            fs = self.piece(p, depth)
            for f in fs:
                f.setdefault("piece", self.pieces)
            for f in fs:
                (holes if f["type"] == "hole" or f.get("after") == "hole" else rest).append(f)
        if depth == 0:
            rest += restored
            rest = semantics.patterns(semantics.ribs(semantics.shells(semantics.corner_rounds(rest))))
            holes = semantics.patterns(group_holes(holes, self.clear))
        return rest + (holes if depth == 0 else group_holes(holes, self.clear)) + tail

    def piece(self, p, depth):
        m = p.mesh
        if self.only is not None:                 # drawn along a given direction or not at all
            plan = SlabPlan(p, self.only, self.tol)
            if plan.bad or "slant" in plan.cls.values():
                self.flag(plan)
                return []
            return self.follow(p, plan, depth)
        ax = coaxial(m, p.regs)
        if ax and p.op == "cut":
            h = self.hole(p, *ax)
            if h:
                return h
        t = self.tube(p) if not ax else None
        if t:
            return t
        plans = [SlabPlan(p, a, self.tol, self.mode == "even", self.mode == "air" and p.op == "cut") for a in self.axes(p)]
        main = depth == 0 and p.op == "join" and m.volume > 0.3 * self.solid_volume
        if plans and min(q.cost for q in plans) > 8:   # blends along free curves: look closer
            for q in sorted(plans, key=lambda q: -q.straight)[:3]:
                q.refine()
        price = (lambda q: q.fair()) if self.mode == "fair" else (lambda q: q.cost)
        best = min(plans, key=price) if plans else None
        if main and plans:
            rank = sorted((q for q in plans if price(q) < 4 * price(best) + 10), key=price)
            self.choices = max(self.choices, len(rank))
            best = rank[min(self.pick, len(rank) - 1)]
        if (best is None or best.bad or "slant" in best.cls.values()) and depth < 3:
            loft = best is not None and any("top" in s and "taper" not in s and all(
                abs(abs(x.area) - abs(y.area)) < 0.01 * abs(x.area) for x, y in zip(s["loops"], s["top"])) for s in best.out)
            got = self.sloped(p, depth, 1e9 if best is None else best.fair() + 2.0 * loft)     # nobody lofts a straight wall
            if got:
                return got
        if ax:
            kinds = [p.regs[l].surf for l in np.unique(m.label) if not hasattr(p.regs[l], "iface")]
            radii = {round(s.r, 3) for s in kinds if s.kind == "cyl"}
            if best is None or best.bad or len(radii) >= 3 or any("rims" in s for s in best.out):
                r = self.revolve(p, *ax)
                if r:
                    return r
        if self.mode == "air" and depth and p.op == "cut" and (best is None or best.bad):
            for m_ in air.spaces(self, p):
                got = air.shadow(self, p, m_, depth) or air.sections(self, p, m_)
                if got:
                    return got
        if best is None or best.bad or any("top" in s for s in best.out):
            rough = lambda P, L: L2.build(P, L, lambda l: None, self.tol)
            for way in (skins.stacked_sections, skins.curved_bar):
                got = way(p, self.tol, rough)
                if got and self.fits(p, got):
                    for q in got[0].get("loops", []) + got[0].get("loops2", []) + [w for k in got[0].get("mids", []) for w in k["loops"]]:
                        q.tidy()
                    return got
        if best is None:
            self.unexplained.append(dict(area=float(m.area.sum()), center=tolist(m.V.mean(0)), kind="freeform"))
            return []
        if sum(m.area[m.label == l].sum() for l in best.bad) > 0.6 * m.area.sum():
            self.flag(best)                      # sculpted: no sketch-based history to find
            return []
        close = sorted((q for q in plans if q is not best and q.cost < 1.6 * best.cost + 1), key=lambda q: q.cost)[:1]
        if not (best.bad and close and 1 <= depth < 3 and len(m.F) < 400):
            return self.follow(p, best, depth)
        self.doubt = True                         # another way of working may give a better history
        if self.mode in ("first", "fair", "even"):
            return self.follow(p, best, depth)
        if self.mode == "repair" and depth == 1:  # leave it to the repair step at the end
            self.unexplained.append(dict(area=float(m.area.sum()), kind="leftover", center=tolist(m.V.mean(0)), V=m.V[:200]))
            return []
        state, found = (self.unexplained, self.blend_surfs), []
        for q in [best] + close:                  # too close to call: work both out, keep the simpler
            self.unexplained, self.blend_surfs = list(state[0]), list(state[1])
            fs = self.follow(p, q, depth)
            area = sum(u["area"] for u in self.unexplained[len(state[0]):])
            found.append((len(fs) + 20 * area / m.area.sum(), fs, self.unexplained, self.blend_surfs))
        _, fs, self.unexplained, self.blend_surfs = min(found, key=lambda x: x[0])
        return fs

    def sloped(self, p, depth, cost):
        """Straight walls that end at a sloping face: extrude the outline up to that face. Works on a
        copy whose sloping ends are pulled out flat, then notes where each extrusion has to stop."""
        m, best = p.mesh, None
        size = m.area.sum()
        labs = [int(l) for l in np.unique(m.label)]
        around = {}
        for l in labs:
            for v in np.unique(m.F[m.label == l]):
                around.setdefault(int(v), set()).add(l)
        for a in self.axes(p):
            ends = {}
            for l in labs:
                s = p.regs[l].surf
                if s.kind != "plane" or not 0.17 < abs(s.n @ a) < PAR:
                    continue
                f = m.label == l
                n = unit((m.N[f] * m.area[f][:, None]).sum(0))
                d = float(s.d * np.sign(s.n @ n))
                if m.area[f].sum() > 0.02 * size and (m.V @ n).max() < d + 4 * self.tol:
                    ends[l] = (n, d)              # everything lies on the inner side of this face
            up = [l for l in ends if ends[l][0] @ a > 0]
            low = [l for l in ends if l not in up]
            open_ = {l for l in ends if hasattr(p.regs[l], "iface")}      # an opening: may run on beyond it
            up, low = [l for l in up if l not in open_], [l for l in low if l not in open_]
            if not ends or len(up) + len(low) > (1 if p.op == "cut" else 2):
                continue                          # sloping all round: that is a taper or a loft
            wall = {l for l in labs if (p.regs[l].surf.kind == "plane" and abs(p.regs[l].surf.n @ a) < 1e-4 or
                                        p.regs[l].surf.kind == "cyl" and abs(p.regs[l].surf.a @ a) > PAR)}
            on = {l: np.unique(m.F[m.label == l]) for l in ends}
            if any(not around[int(v)] <= wall | set(ends) for l in ends for v in on[l]):
                continue
            z = m.V @ a
            top, bot = z.max(), z.min()
            if up:                                # flat ends well clear of the slope where a sketch goes there
                top = max(z[on[l]].max() for l in up)
                top = float(np.ceil(top + 1)) if len(up) > 1 else top
            if low:
                bot = min(z[on[l]].min() for l in low)
                bot = float(np.floor(bot - 1)) if len(low) > 1 or up else bot
            V, regs = m.V.copy(), list(p.regs)
            for l in ends:
                h, sg = (top, 1) if ends[l][0] @ a > 0 else (bot, -1)
                V[on[l]] += (h - z[on[l]])[:, None] * a
                regs[l] = copy(regs[l])
                regs[l].surf = Surf("plane", n=sg * a, d=sg * h)
            q = Piece(Mesh(V, m.F, m.label), regs, p.op, p.parents)
            if open_ and not self.harmless(p, q, up + low, on, V):
                continue
            try:
                plan = SlabPlan(q, a, self.tol)
            except (ValueError, IndexError):
                continue
            if plan.cost > 8:
                plan.refine()
            c = plan.fair() + 0.8 * (len(up) + len(low))
            if c < cost and (best is None or c < best[0]):
                best = (c, q, plan, ends, up, low, top, bot)
        if best is None:
            return None
        _, q, plan, ends, up, low, top, bot = best
        a, keep = plan.a, (list(self.unexplained), list(self.blend_surfs))
        feats, extra = self.follow(q, plan, depth) if plan.bad else self.extrudes(plan), []
        for f in feats:
            if f["type"] != "extrude" or f["op"] != p.op and p.op == "join" or abs(np.dot(f["plane"]["n"], a)) < PAR or \
                    abs(f["plane"]["offset"]) > 1e6:
                continue                          # what is cut away may run on through the air
            z0, way = f["plane"]["offset"] * np.sign(np.dot(f["plane"]["n"], a)), f["dir"] * np.sign(np.dot(f["plane"]["n"], a))
            z0, z1 = sorted((z0, z0 + way * f["distance"]))
            at_top, at_bot = up and abs(z1 - top) < 1e-6, low and abs(z0 - bot) < 1e-6
            if not at_top and not at_bot:
                continue
            if at_top:
                f.update(plane=self.plane(plan, z0), dir=1, until=self.stop_at(ends[up[0]]))
            else:
                f.update(plane=self.plane(plan, z1), dir=-1, until=self.stop_at(ends[low[0]]))
            f["on_face"] = False
            if p.op == "join":
                other = {"join": "cut", "cut": "join"}[f["op"]]
                more = [(l, top, -1) for l in up[1:]] + [(l, bot, 1) for l in (low if at_top else low[1:])]
                for l, h, way in more if at_top or not up else []:
                    extra.append(dict(type="extrude", op=other, plane=self.plane(plan, h), dir=way,
                                      loops=self.frame_round(plan, ends[l], h, way, depth == 0 and not p.parents) or f["loops"],
                                      distance=float(top - bot), until=self.stop_at(ends[l]), on_face=False))
        k = next((i for i, f in enumerate(feats) if f["type"] != "extrude" or f["op"] != p.op), len(feats))
        feats = feats[:k] + extra + feats[k:]
        if not plan.bad and not open_ends(ends, q) and not self.fits(p, feats, 0.02):
            self.unexplained, self.blend_surfs = keep
            return None
        return feats

    def harmless(self, p, q, closed, on, V):
        """Pulling an opening out beyond its sloping face: a cut must only meet air there, a boss
        only the solid it stands on."""
        import manifold3d as md
        W = V.copy()
        for l in closed:                          # look at the openings alone
            W[on[l]] = p.mesh.V[on[l]]
        make = lambda V, F: md.Manifold(md.Mesh64(vert_properties=V, tri_verts=F.astype(np.uint64)))
        try:
            wedge = make(W, q.mesh.F) - make(p.mesh.V, p.mesh.F)
            full = make(self.full.V, self.full.F)
            v = (wedge ^ full).volume() if p.op == "cut" else (wedge - full).volume()
        except (ValueError, RuntimeError):
            return False
        return v < 1e-4 * abs(p.mesh.volume) + 1e-3 * p.mesh.area.sum()

    def frame_round(self, plan, end, h, way, first):
        """A plain rectangle for the cut up to a second sloping face, if the space beyond that face is
        empty all round, or this is the first block and everything else is added later. The outline
        is then drawn only once and can be edited in one place."""
        import manifold3d as md
        V = np.c_[plan.m.V @ plan.u, plan.m.V @ plan.v]
        room = 0.5 * np.ptp(V, 0).max() if first else 2      # so that the outline can grow later
        (x0, y0), (x1, y1) = np.floor((V.min(0) - room) / 5) * 5, np.ceil((V.max(0) + room) / 5) * 5
        P = [np.array(p, float) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        L = float(np.ptp(plan.m.V @ plan.a)) + 1
        n, d = end
        try:
            bar = md.Manifold.extrude(md.CrossSection([np.array(P)]), L).translate([0, 0, 0 if way > 0 else -L])
            bar = bar.transform(np.c_[plan.u, plan.v, plan.a, plan.a * h].astype(float))
            bar = bar.trim_by_plane([float(x) for x in n], float(d) + 0.01)      # the side the part is not on
            full = md.Manifold(md.Mesh64(vert_properties=self.full.V, tri_verts=self.full.F.astype(np.uint64)))
            if bar.is_empty() or not first and (bar ^ full).volume() > 1e-6 * full.volume():
                return None
        except (ValueError, RuntimeError):
            return None
        q = L2.Loop([dict(t="line", a=a, b=b) for a, b in zip(P, P[1:] + P[:1])], None)
        q.raw = q.polygon(0.05)
        return [q]

    def stop_at(self, end):
        """The sloping face as a plane to extrude up to."""
        n, d = end
        n = n if n[int(np.argmax(np.abs(n)))] > 0 else -n
        d = d if n @ end[0] > 0 else -d
        u, v = frame(n)
        return dict(n=tolist(n), u=tolist(u), v=tolist(v), o=tolist(n * d), offset=round(float(d), 10))

    def divide(self, p, plan):
        """Slabs that hold everything this direction cannot explain are often a block of their
        own, drawn from another side. Cut the solid at the flat faces around them."""
        import manifold3d as md
        lv, a = [float(z) for z in plan.levels], plan.a
        if len(lv) < 3:
            return None
        spoilt = []
        for z0, z1 in zip(lv, lv[1:]):
            hit = sum(plan.m.area[plan.m.label == l].sum() * min(1.0, max(0.0, min(hi, z1) - max(lo, z0)) / max(hi - lo, 1e-9))
                      for l in plan.bad for lo, hi in [plan.ext[l]])
            spoilt.append(hit > 0.002 * plan.m.area.sum())
        if not any(spoilt):
            return None
        if all(spoilt):                          # no clean slab: part them at the biggest step instead
            cap = lambda z: sum(plan.m.area[plan.m.label == l].sum() for l, c in plan.cls.items()
                                if c == "cap" and abs(plan.ext[l][0] - z) < 1e-2)
            cuts = [max(lv[1:-1], key=cap)]
        else:
            cuts = [z for z, x, y in zip(lv[1:-1], spoilt, spoilt[1:]) if x != y]
        try:
            rest = md.Manifold(md.Mesh64(vert_properties=p.mesh.V, tri_verts=p.mesh.F.astype(np.uint64)))
            out = []
            for z in cuts:
                above, below = rest.split_by_plane(list(map(float, a)), z)
                out.append(below)
                rest = above
            out.append(rest)
        except (ValueError, RuntimeError):
            return None
        parts = []
        for b in out:
            for q in b.decompose() if not b.is_empty() else ():
                if q.volume() < 1e-4 * p.mesh.volume:
                    continue
                g = q.to_mesh64()
                r = clean(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int), self.tol)
                if r is None:
                    return None
                parts.append(r)
        return sorted(parts, key=lambda q: -q.volume) if len(parts) > 1 else None

    def follow(self, p, best, depth):
        """Features for one build direction, then for whatever that leaves over."""
        if self.mode == "divide" and best.bad and depth < 3:
            parts = self.divide(p, best)
            if parts:
                feats = []
                for q in parts:
                    feats += self.solid(q, p.op, depth + 1)
                return feats
        self.remember(p, best.blend)
        feats = self.extrudes(best)
        if not best.bad and len([f for f in feats if f["type"] == "extrude"]) > 2 and depth < 2:
            alt = self.through(best, depth)
            if alt and len(alt) < len(feats):
                return alt
        if best.bad and depth < 3:
            feats += self.residual(best, depth)
        elif best.bad:
            self.flag(best)
        return feats

    def fits(self, p, feats, limit=0.15):
        """Does this rebuild the piece? Compares surfaces both ways."""
        from .verify import simulate, closest
        try:
            B = simulate([dict(f, body=0, op="new" if i == 0 else "join" if f["op"] == p.op else "cut") for i, f in enumerate(feats)], 1)
        except (ValueError, RuntimeError, KeyError):
            return False
        if not B or B[0].is_empty():
            return False
        g = B[0].to_mesh64()
        N = Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))
        if abs(N.volume - p.mesh.volume) > 0.03 * p.mesh.volume:
            return False
        lim = limit + 0.004 * p.mesh.diag
        return bool(closest(p.mesh.V, N)[0].max() < lim and closest(N.V, p.mesh)[0].max() < lim)

    def tube(self, p):
        """Round section swept along straight runs and circular bends."""
        m, regs = p.mesh, p.regs
        labs = [int(l) for l in np.unique(m.label)]
        run = [l for l in labs if regs[l].surf.kind in ("cyl", "torus") and not hasattr(regs[l], "iface")]
        caps = [l for l in labs if l not in run]
        if len(run) < 2 or len(caps) != 2 or any(regs[l].surf.kind != "plane" for l in caps):
            return None
        r = np.mean([regs[l].surf.r for l in run])
        if any(abs(regs[l].surf.r - r) > 0.01 for l in run):
            return None
        tw, lab = m.twin, m.label
        A, B = lab[np.arange(len(tw)) // 3], lab[tw // 3]
        nb = {l: set(B[(A == l) & (B != l)].tolist()) for l in labs}
        order = [caps[0]]
        while order[-1] != caps[1]:
            nx = [q for q in nb[order[-1]] if q not in order]
            if len(nx) != 1:
                return None
            order.append(nx[0])
        if len(order) != len(labs):
            return None
        pts = []
        for i, j in zip(order, order[1:]):       # joints of the centre line
            edge = np.nonzero((A == i) & (B == j))[0]
            P = m.V[m.F.reshape(-1)[edge]]
            c = P.mean(0)
            for l in (i, j):
                s = regs[l].surf
                if s.kind == "cyl":
                    c = s.c + s.a * ((c - s.c) @ s.a)
            for l in (i, j):
                s = regs[l].surf
                if s.kind == "torus":
                    d = c - s.c
                    d = d - s.a * (d @ s.a)
                    c = s.c + s.R * unit(d)
                elif s.kind == "plane" and l in caps and all(regs[q].surf.kind != "torus" for q in (i, j)):
                    k = [q for q in (i, j) if q != l][0]
                    ax = regs[k].surf.a
                    c = c + ax * (s.d - c @ s.n) / (ax @ s.n)
            pts.append(c)
        path = []
        for l, a, b in zip(order[1:-1], pts, pts[1:]):
            s = regs[l].surf
            e = dict(t="line", a=tolist(a), b=tolist(b))
            if s.kind == "torus":
                n = s.c + s.R * unit((a + b) / 2 - s.c)
                P = m.V[np.unique(m.F[m.label == l])]
                if np.linalg.norm(P - n, axis=1).min() > np.linalg.norm(P - (2 * s.c - n), axis=1).min():
                    n = 2 * s.c - n
                e = dict(t="arc", a=e["a"], b=e["b"], mid=tolist(n), c=tolist(s.c), r=float(s.R))
            path.append(e)
        return [dict(type="sweep", op=p.op, diameter=round(2 * float(r), 4), path=path)]

    def remember(self, p, labels):
        """Keep blend surfaces with their extent for the final deviation check."""
        for l in labels:
            F = p.mesh.F[p.mesh.label == l]
            V, s = p.mesh.V[np.unique(F)], p.regs[l].surf
            if s.kind == "free":
                s = FreePatch(Mesh(p.mesh.V, F))
            elif s.kind == "cyl":                 # how far the sharp corner stood out, from the angle it turns
                N = s.normal(p.mesh.V[np.unique(F)])     # exact, also at its borders
                turn = np.arccos(np.clip((N @ N[:: max(1, len(N) // 40)].T).min(), -0.98, 1))
                s.reach = float(s.r * (1 / np.cos(turn / 2) - 1))
            self.blend_surfs.append((s, V.min(0), V.max(0)))

    def flag(self, plan):
        for l in plan.bad:
            f = plan.m.label == l
            self.unexplained.append(dict(area=float(plan.m.area[f].sum()), kind=plan.regs[l].surf.kind,
                                         center=tolist(plan.m.V[np.unique(plan.m.F[f])].mean(0)),
                                         V=plan.m.V[np.unique(plan.m.F[f])][:200]))

    def axes(self, p):
        """Candidate extrusion axes, pointing from the parent face into the solid."""
        m, w = p.mesh, []
        labs = np.unique(m.label)
        for l in labs:
            s = p.regs[l].surf
            d = s.n if s.kind == "plane" else getattr(s, "a", None)
            if d is None:
                continue
            ar = m.area[m.label == l].sum()
            for q in w:
                if abs(q[0] @ d) > PAR:
                    q[1] += ar
                    break
            else:
                w.append([d, ar])
        w.sort(key=lambda q: -q[1])
        out = []
        ifs = [l for l in labs if hasattr(p.regs[l], "iface")]
        w = w[:8]
        extra = []
        if ifs:                                  # the way the opening faces
            l = max(ifs, key=lambda l: p.regs[l].area)
            extra.append((m.N[m.label == l] * m.area[m.label == l][:, None]).sum(0))
        for i in range(min(3, len(w))):          # and across pairs of walls
            extra += [np.cross(w[i][0], w[j][0]) for j in range(i)]
        for d in extra:
            if np.linalg.norm(d) < 1e-6:
                continue
            d = unit(d)
            k = int(np.argmax(np.abs(d)))
            if abs(d[k]) > np.cos(np.radians(0.2)):
                d = np.eye(3)[k]
            if not any(abs(q[0] @ d) > PAR for q in w):
                w.append([d, 0.0])
        for d, _ in w:
            d = d + 0.0
            if d[int(np.argmax(np.abs(d)))] < 0:
                d = -d
            if ifs:
                l = max(ifs, key=lambda l: (p.regs[l].surf.kind == "plane", p.regs[l].area))
                c = m.V[np.unique(m.F[m.label == l])].mean(0) - m.V.mean(0)
                if c @ d > 1e-6:
                    d = -d
            out.append(d + 0.0)
        return out

    # -- extrude family
    def extrudes(self, plan):
        p, op = plan.p, plan.p.op
        flip = {"join": "cut", "cut": "join"}
        items = plan.nested()
        outer = [r for r in items if r["depth"] == 0]
        if not outer:
            return []
        if plan.iface_level:
            pivot = plan.levels[0]
        else:
            big = max(outer, key=lambda r: abs(r["loop"].area) * (r["z1"] - r["z0"]))
            pivot = big["z0"]
        items.sort(key=lambda r: (r["depth"], abs((r["z0"] + r["z1"]) / 2 - pivot) if r["z0"] < pivot else
                                  r["z0"] - pivot, -abs(r["loop"].area)))
        if not plan.iface_level:
            items.sort(key=lambda r: (r["depth"], r is not big))
        feats, edges = [], []
        for r in items:
            up = r["z0"] >= pivot - plan.tol
            if r["depth"] % 2:                       # cut from the open end
                up = abs(r["z1"] - plan.levels[-1]) > plan.tol
            z = r["z0"] if up else r["z1"]
            r["loop"].tidy()
            for q in r["slab"].get("top", []):
                q.tidy()
            o = op if r["depth"] % 2 == 0 else flip[op]
            if r["depth"] == 0 and area2(r["loop"].raw) < 0 and len(outer) > 1:
                o = flip[op]                         # the far end of a bore that runs on into the parent
            loop, found = (r["loop"], []) if "top" in r["slab"] or "rims" in r["slab"] else L2.strip_corners(r["loop"], plan.tol)
            zm = (r["z0"] + r["z1"]) / 2
            if found and not self.room_for_corners(plan, r, found, o, zm):
                loop, found = r["loop"], []          # keep the roundings in the sketch
            for kind, size, c in found:
                if kind == "fillet":             # remembered for the final deviation check
                    self.remember(p, [l for l, k in plan.cls.items() if k == "wall" and
                                      plan.regs[l].surf.kind == "cyl" and abs(plan.regs[l].surf.r - size) < 1e-6])
                edges.append((kind, size, size, c[0] * plan.u + c[1] * plan.v + zm * plan.a, None, len(feats)))
            f = dict(type="extrude", op=o, plane=self.plane(plan, z), loops=[loop], dir=1 if up else -1,
                     distance=float(r["z1"] - r["z0"]))
            f["on_face"] = bool(feats or p.parents)
            s = r["slab"]
            if "taper" in s:
                f["taper"] = s["taper"] * (1 if up else -1)
                if not up:
                    f["loops"] = [s["top"][s["loops"].index(r["loop"])]]
            elif "top" in s:
                f.update(type="loft", loops=[r["loop"]], loops2=[s["top"][s["loops"].index(r["loop"])]],
                         plane=self.plane(plan, r["z0"]), plane2=self.plane(plan, r["z1"]), dir=1)
            feats.append(f)
            k = next((i for i, q in enumerate(s["loops"]) if q is r["loop"]), None)
            if k in s.get("rims", {}):
                feats.append(skins.rim_sweep(plan, r["loop"], s["rims"][k], z, o, self.plane))
        feats = stacked(feats)
        done = []
        for k in self.cap_edges(plan):            # markers sit exactly on the finished outlines
            lv = float(k[3] @ plan.a)
            near = [plan.on_loop(k[3], r["loop"], lv) for r in items]
            best = min(near, key=lambda q: np.linalg.norm(q - k[3]) if np.linalg.norm(q - k[3]) > 0 else 9.0)
            more = [min((plan.on_loop(x, r["loop"], lv) for r in items), key=lambda q: np.linalg.norm(q - x) or 9.0) for x in k[6]]
            done.append((*k[:3], best if np.linalg.norm(best - k[3]) < 0.5 else k[3], *k[4:6], more))
        reach = {}
        for x in plan.edges:                     # a line cut into pieces is still one edge
            if x["ent"]["t"] == "line":
                d = x["ent"]["b"] - x["ent"]["a"]
                d = d / np.hypot(*d)
                key = (x["kind"], x["size"], round(float(x["level"]), 3), x["side"])
                if any(abs(d[0] * e[1] - d[1] * e[0]) < 1e-3 and abs((x["ent"]["a"] - p) @ np.array([-e[1], e[0]])) < 0.01 and
                       min(np.hypot(*(x["ent"]["a"] - q)), np.hypot(*(x["ent"]["b"] - q))) < 0.01
                       for e, p, q in reach.get(key, [])):
                    x["skip"] = True
                for q in (x["ent"]["a"], x["ent"]["b"]):
                    reach.setdefault(key, []).append((d, x["ent"]["a"], q))
        for x in [x for x in plan.edges if not x.get("skip")]:
            # blends found by probing, unless already listed; marked on the final, clean curve
            x["p"] = plan.on_loop(x["p"], x["loop"], x["level"])
            twin = lambda k: k[0] == x["kind"] and abs(k[1] - x["size"]) < 0.03 * x["size"] + 0.01 and \
                np.linalg.norm(k[3] - x["p"]) < (1.0 if x["ent"]["t"] == "line" else 0.02)
            done = [k for k in done if not twin(k)]
            done.append((x["kind"], x["size"], x["size"], x["p"], x["p"], "stop" if x["stop"] else None,
                         [plan.on_loop(q, x["loop"], x["level"]) for q in x["along"]]))
        done = self.one_per_curve(plan, items, done)
        if plan.edges:
            self.blend_surfs.append((ProbedBlends(plan), plan.m.V.min(0), plan.m.V.max(0)))
        return feats + blend_features(edges + done)

    def room_for_corners(self, plan, r, found, op, zm):
        """May this outline be drawn with sharp corners and be rounded later? Not if a corner would
        cut through a wall into the open or into the next pocket, or run into another part."""
        from .verify import closest
        Q, want = [], []
        for kind, size, c in found:
            P = r["loop"].polygon(0.2)
            solid = (op == "cut") != bool(inside(c, P))     # what belongs at the sharp corner: material or air
            near = P[int(np.argmin(np.hypot(*(P - c).T)))]
            if np.hypot(*(near - c)) < 0.3:
                continue
            for z in (zm, 0.9 * r["z0"] + 0.1 * r["z1"], 0.1 * r["z0"] + 0.9 * r["z1"]):
                for t in (0.35, 0.65, 0.95):
                    q = near + t * (c - near)
                    Q.append(q[0] * plan.u + q[1] * plan.v + z * plan.a)
                    want.append(solid)
        if not Q:
            return True
        Q, m = np.array(Q), self.full
        d, tri = closest(Q, m)[:2]
        there = ((Q - m.V[m.F[tri, 0]]) * m.N[tri]).sum(1) < 0
        wrong = (there != np.array(want)) & (d > 0.05)
        return wrong.mean() < 0.1

    def one_per_curve(self, plan, items, marks):
        """Several markers on the same sketch curve describe one edge: keep the most central."""
        best, out = {}, []
        for k in marks:
            q = np.array([k[3] @ plan.u, k[3] @ plan.v])
            hit = None
            for i, r in enumerate(items):
                for j, e in enumerate(r["loop"].ents):
                    e = {a: b for a, b in e.items() if a != "_line"}
                    if e["t"] == "spline" and not e.get("raw"):
                        L = L2.spline_curve(np.asarray(e["pts"]), 16, e.get("closed", False))
                    else:
                        L = edge_line(e)
                    A, B = L[:-1], np.diff(L, axis=0)
                    t = np.clip(((q - A) * B).sum(1) / np.maximum((B * B).sum(1), 1e-30), 0, 1)
                    d = np.hypot(*(A + t[:, None] * B - q).T)
                    n = int(np.argmin(d))
                    if d[n] < 0.02 and (hit is None or d[n] < hit[0] - 1e-6):
                        s = np.r_[0, np.cumsum(np.hypot(*B.T))]
                        hit = (d[n], i, j, abs((s[n] + t[n] * (s[n + 1] - s[n])) / max(s[-1], 1e-9) - 0.45))
            if hit is None or items[hit[1]]["loop"].ents[hit[2]]["t"] == "line":
                out.append(k)                     # one line can carry two separate edges
                continue
            key = (k[0], round(float(k[1]), 2), hit[1], hit[2], round(float(k[3] @ plan.a), 3))
            if key not in best or hit[3] < best[key][0]:
                best[key] = (hit[3], k)
        return [k for _, k in best.values()] + out

    def plane(self, plan, z):
        return dict(n=tolist(plan.a), u=tolist(plan.u), v=tolist(plan.v), o=tolist(plan.a * z), offset=round(float(z), 10))

    def cap_edges(self, plan):
        """One sample point on the sharp edge under every wall/cap blend."""
        m, out = plan.m, []
        tw, lab = m.twin, m.label
        for l, (kind, a, b, z) in plan.blend.items():
            if kind == "corner":
                continue
            hs = np.nonzero((lab[np.arange(len(tw)) // 3] == l) & (lab[tw // 3] != l))[0]
            other = lab[tw[hs] // 3]
            fs = m.F.reshape(-1)[hs], np.roll(m.F, -1, 1).reshape(-1)[hs]
            mid = (m.V[fs[0]] + m.V[fs[1]]) / 2
            face = m.V[m.F[lab == l]].mean(1)
            for w in plan.far_walls(l, z):
                M = mid[other == w]
                q = M[np.argmin(np.linalg.norm(M - M.mean(0), axis=1))]
                s = plan.regs[w].surf
                if s.kind != "free":
                    q = q - s.normal(q[None])[0] * s.dist(q[None])[0]
                q = q + plan.a * (z - q @ plan.a)
                chk = face[np.argmin(np.linalg.norm(face - q, axis=1))]
                more = []                         # and some along it: a feature may cut the edge in two
                for _ in range(min(4, len(M) - 1)):
                    near = np.min([np.linalg.norm(M - x, axis=1) for x in [q] + more], axis=0)
                    if near.max() < 2 * max(a, b):
                        break
                    more.append(M[int(np.argmax(near))])
                more = [x if s.kind == "free" else x - s.normal(x[None])[0] * s.dist(x[None])[0] for x in more]
                out.append((kind, a, b, q, chk, None, [x + plan.a * (z - x @ plan.a) for x in more]))
        return out

    # -- half profile about an axis
    def profile(self, p, a, c):
        m = p.mesh
        e, _ = frame(a)
        mm = np.cross(e, a)
        k = 0.12345
        es = np.cos(k) * e + np.sin(k) * mm
        ms = np.cross(es, a)
        zmid = (m.V @ a).mean()

        def curve(l):
            if l == L2.AXIS:
                return ("line", np.array([1.0, 0]), 0.0)
            r = p.regs[l]
            s = r.surf
            if hasattr(r, "iface") and (s.kind != "plane" or abs(s.n @ a) < PAR):
                h = m.V[np.unique(m.F[m.label == l])] @ a
                return ("line", np.array([0, 1.0]), h.max() if h.mean() > zmid else h.min())
            if s.kind == "plane":
                return ("line", np.array([0, 1.0]), s.d * np.sign(s.n @ a))
            if s.kind == "cyl":
                return ("line", np.array([1.0, 0]), s.r)
            z0 = s.c @ a
            if s.kind == "cone":
                g = np.sign(s.a @ a) * np.tan(s.t)      # rho = g (z - z0)
                return L2.line_curve([1.0, -g], -g * z0)
            return ("circle", np.array([getattr(s, "R", 0.0), z0]), s.r)

        out = []
        for pts, labs in section(m, c, ms, es, a, 0.0):
            # section() measures height from c; shift to absolute height
            pts = pts + [0, c @ a]
            pos = pts[:, 0] > 0
            if not pos.any():
                continue
            if not pos.all():
                n = len(pts)
                starts = [i for i in range(n) if not pos[i] and pos[(i + 1) % n]]
                for i in starts:
                    P, Q = [], []
                    x0, x1 = pts[i], pts[(i + 1) % n]
                    t = x0[0] / (x0[0] - x1[0])
                    P.append(x0 + t * (x1 - x0))
                    Q.append(labs[i])
                    j = (i + 1) % n
                    while pos[j]:
                        P.append(pts[j])
                        Q.append(labs[j])
                        j = (j + 1) % n
                    x0, x1 = pts[j - 1], pts[j]
                    t = x0[0] / (x0[0] - x1[0])
                    P.append(x0 + t * (x1 - x0))
                    Q.append(L2.AXIS)
                    out.append(L2.build(np.array(P), Q, curve, self.tol, far=True))
            else:
                out.append(L2.build(pts, labs, curve, self.tol, far=True))
        return [q for q in out if q is not None], e, mm

    def revolve(self, p, a, c):
        prof, e, mm = self.profile(p, a, c)
        if not prof:
            return None
        c0 = float(c @ e)
        move = lambda P: np.asarray(P) + [c0, 0]
        for q in prof:
            for s in q.ents:
                for k in ("a", "b", "c", "pts"):
                    if k in s:
                        s[k] = move(s[k])
        off = float(c @ mm)
        # u x v = e x a = mm: right-handed sketch frame
        plane = dict(n=tolist(mm), u=tolist(e), v=tolist(a), o=tolist(mm * off), offset=round(off, 10))
        z = [float(v) for v in ((p.mesh.V @ a).min(), (p.mesh.V @ a).max())]
        make = lambda op, loops: dict(type="revolve", op=op, plane=plane, loops=loops, axis2d=[[c0, z[0]], [c0, z[1]]],
                                      axis=tolist(a), point=tolist(c), on_face=False)
        parts = [w for q in prof for w in unfold(q)]
        if len(parts) > len(prof):               # a lip that stands out beyond the face it is cut into
            big = np.sign(max((w.area for w in parts), key=abs))
            flip = {"join": "cut", "cut": "join"}[p.op]
            same, back = [w for w in parts if np.sign(w.area) == big], [w for w in parts if np.sign(w.area) != big]
            fs = [make(p.op, [w]) for w in same], [make(flip, [w]) for w in back]
            return fs[1] + fs[0] if p.op == "cut" else fs[0] + fs[1]
        return [make(p.op, prof)]

    # -- holes
    def hole(self, p, a, c):
        m = p.mesh
        labs = np.unique(m.label)
        ifs = [l for l in labs if hasattr(p.regs[l], "iface")]
        flat = [l for l in ifs if p.regs[l].surf.kind == "plane"]
        if not flat or len(flat) != len(ifs) or len(ifs) > 2:
            return None
        prof, _, _ = self.profile(p, a, c)
        if len(prof) != 1 or any(s["t"] != "line" for s in prof[0].ents):
            return None
        zlev = [p.regs[l].surf.d * np.sign(p.regs[l].surf.n @ a) for l in flat]
        opts = []
        for z in zlev:
            mid = (m.V @ a).mean()
            d = 1 if z < mid else -1                 # drilling direction along a
            h = self.parse_hole(prof[0], z, d, len(ifs) == 2)
            if h:
                down = -d * a[int(np.argmax(np.abs(a)))]
                opts.append((h["rank"], down, z, d, h))
        if not opts:
            return None
        _, _, z, d, h = max(opts, key=lambda o: o[:2])
        h.pop("rank")
        q = c - a * (c @ a) + a * z
        far = h.pop("far_chamfer")
        h.update(type="hole", op="cut", points=[tolist(q)], dir=tolist(a * d))
        h["through_all"] = bool(h["through"] and self.clear(q + a * d * (h["depth"] - 1e-3), a * d, h["diameter"] / 2))
        out = [h]
        if far:
            e, _ = frame(a)
            zf = z + d * h["depth"]
            pt = c - a * (c @ a) + a * zf + e * h["diameter"] / 2
            for f in blend_features([("chamfer", far[0], far[1], pt, pt + e * far[0] / 2 - a * d * far[1] / 2, None)]):
                f["after"] = "hole"
                out.append(f)
            self.remember(p, [l for l in labs if p.regs[l].surf.kind == "cone"])
        return out

    def parse_hole(self, prof, z, d, through):
        """Read [mouth cone] bore [step] bore [tip] from a half profile."""
        seg = []
        for s in prof.ents:
            (r0, z0), (r1, z1) = s["a"], s["b"]
            h0, h1 = (z0 - z) * d, (z1 - z) * d
            if h0 > h1:
                r0, h0, r1, h1 = r1, h1, r0, h0
            if h1 - h0 > 4 * self.tol and max(r0, r1) > 4 * self.tol:
                seg.append((h0, h1, r0, r1))
        seg.sort()
        if not seg or abs(seg[0][0]) > 4 * self.tol:
            return None
        res = dict(kind="simple", rank=0, far_chamfer=None, through=through, tip_angle=180.0)
        if abs(seg[0][2] - seg[0][3]) > 4 * self.tol:
            h0, h1, r0, r1 = seg.pop(0)
            if r1 > r0 or not seg:
                return None
            res.update(kind="countersink", rank=2, cs_diameter=2 * float(r0),
                       cs_angle=round(2 * float(np.degrees(np.arctan2(r0 - r1, h1 - h0))), 2))
        if not through and abs(seg[-1][2] - seg[-1][3]) > 4 * self.tol:
            h0, h1, r0, r1 = seg.pop()
            if r1 > 4 * self.tol or not seg:
                return None
            res["tip_angle"] = round(2 * float(np.degrees(np.arctan2(r0, h1 - h0))), 2)
        if through and len(seg) > 1 and seg[-1][3] - seg[-1][2] > 4 * self.tol:
            h0, h1, r0, r1 = seg.pop()
            res["far_chamfer"] = (float(r1 - r0), float(h1 - h0))
        if any(abs(s[2] - s[3]) > 4 * self.tol for s in seg):
            return None
        if len(seg) == 2 and seg[0][2] > seg[1][2] and res["kind"] == "simple":
            res.update(kind="counterbore", rank=3, cb_diameter=2 * float(seg[0][2]), cb_depth=float(seg[0][1]))
        elif len(seg) != 1:
            return None
        end = seg[-1][1] + (res["far_chamfer"][1] if res["far_chamfer"] else 0)
        res.update(diameter=round(2 * float(seg[-1][2]), 6), depth=round(nice(float(end), 5e-3), 6))
        return res

    def clear(self, q, d, r):
        """True if nothing of the model lies ahead of the hole exit."""
        u, v = basis(d)
        T = self.full.V[self.full.F]
        e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
        h = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, h)
        ok = np.abs(det) > 1e-12
        T0, e1, e2, h, det = T[ok, 0], e1[ok], e2[ok], h[ok], det[ok]
        for w in (0 * u, 0.93 * r * u, -0.93 * r * u, 0.93 * r * v, -0.93 * r * v):
            s = q + w - T0
            x = np.einsum("ij,ij->i", s, h) / det
            g = np.cross(s, e1)
            y = g @ d / det
            t = np.einsum("ij,ij->i", e2, g) / det
            if ((x >= 0) & (y >= 0) & (x + y <= 1) & (t > 0.05)).any():
                return False
        return True

    # -- second pass on what the extrusions did not explain
    def residual(self, plan, depth):
        import manifold3d as md
        acc = None                               # not Manifold(): see verify.simulate
        for s in plan.out:
            polys = [q.raw for q in s["loops"]]
            if "top" in s or not polys:
                continue
            h = s["z1"] - s["z0"]
            ex = md.Manifold.extrude(md.CrossSection([np.asarray(q) for q in polys]), h)
            M = np.c_[plan.u, plan.v, plan.a, plan.a * s["z0"]]
            acc = ex.transform(M) if acc is None else acc + ex.transform(M)
        if acc is None:
            self.flag(plan)
            return []
        try:
            ref = md.Manifold(md.Mesh64(vert_properties=plan.m.V, tri_verts=plan.m.F.astype(np.uint64)))
        except md.ManifoldError:
            self.flag(plan)
            return []
        op, flip = plan.p.op, {"join": "cut", "cut": "join"}
        feats, vol, left = [], plan.m.volume, False
        blends = [plan.regs[l].surf for l in plan.blend if plan.regs[l].surf.kind != "free"]
        mark = len(self.unexplained)
        for d, o in ((acc - ref, flip[op]), (ref - acc, op)):
            if o == "cut":
                for w in self.windows:
                    d = d - w.closed
            if d.is_empty():
                continue
            for q in air.apart(d, plan.m, plan.regs) if self.mode == "air" else d.decompose():
                if q.volume() < 2e-5 * vol:
                    continue
                g = q.to_mesh64()
                V, F = np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int)
                r = clean(V, F, self.tol)
                if r is None or r.volume < 2e-5 * vol:
                    continue
                if blends and self.blend_share(r, blends) > 0.2:
                    continue
                if plan.edges:                    # slivers under a probed fillet or chamfer
                    on = plan.on_edges(r.V[r.F].reshape(-1, 3)).reshape(-1, 3).all(1)
                    if r.area[on].sum() > 0.15 * r.area.sum():
                        continue
                if self.solids > 60 or time.time() - self.started > 40:
                    self.unexplained.append(dict(area=float(r.area.sum()), kind="leftover", center=tolist(r.V.mean(0)), V=r.V[:200]))
                    continue
                left = True
                new = self.solid(r, o, depth + 1)
                for f in new:
                    f["residual"] = True
                feats += new
        if (not left and plan.bad) or len(feats) > 12:
            # nothing sensible, or a heap of slivers: say so instead of guessing
            del self.unexplained[mark:]
            self.flag(plan)
            return [] if len(feats) > 12 else feats
        return feats

    def through(self, plan, depth):
        """Try one full-length extrude plus joins/cuts instead of a stack of slices."""
        if any("top" in s or "rims" in s or len(s["loops"]) != 1 for s in plan.out) or plan.blend:
            return None
        uniq = []
        for s in plan.out:
            if not any(s["loops"][0].same(q, 8 * plan.tol) for q in uniq):
                uniq.append(s["loops"][0])
        if len(uniq) == len(plan.out):
            return None
        best, keep = None, (plan.out, self.unexplained)
        for q in uniq:
            plan.out = [dict(z0=plan.levels[0], z1=plan.levels[-1], loops=[q])]
            self.unexplained = []
            base = self.extrudes(plan)
            fs = base + self.residual(plan, depth + 1)
            if not self.unexplained and (best is None or len(fs) < len(best)):
                best = fs
        plan.out, self.unexplained = keep
        return best

    def blend_share(self, m, surfs):
        T = m.V[m.F]
        hit = np.zeros(len(T), bool)
        for s in surfs:
            hit |= (np.abs(s.dist(T.reshape(-1, 3))).reshape(-1, 3) < 2 * self.tol).all(1)
        return m.area[hit].sum() / m.area.sum()

    # -- names
    def name(self):
        n = {}
        for i, f in enumerate(self.features):
            t = f["type"]
            if t in ("mirror", "shell", "sweep", "twist", "coil", "pattern_rect", "pattern_circ", "thread"):
                base = {"shell": "Shell", "sweep": "Sweep", "twist": "Twisted Extrusion", "mirror": "Mirror", "coil": "Coil", "pattern_rect": "Rectangular Pattern",
                        "pattern_circ": "Circular Pattern", "thread": "Thread"}[t]
                if t == "thread":
                    base += " " + (f["standard"] or "D%g x %g" % (f["major"], f["pitch"])) + (" LH" if f["left_hand"] else "")
            elif t == "hole":
                base = {"simple": "Hole", "counterbore": "Counterbore", "countersink": "Countersink"}[f["kind"]]
                base += " D%g" % round(f["diameter"], 3)
            elif t in ("fillet", "chamfer"):
                base = "%s %g" % (t.capitalize(), round(f["size"], 3))
            elif f["op"] == "new":
                base = "Base"
            else:
                base = "Rib" if f.get("role") == "rib" else {"join": "Boss", "cut": "Pocket"}[f["op"]]
                if t == "revolve":
                    base = {"join": "Revolve", "cut": "Revolve Cut"}[f["op"]]
            base = f.get("title") or base         # what it is, where that is known
            n[base] = n.get(base, 0) + 1
            f["name"] = base if n[base] == 1 else "%s (%d)" % (base, n[base])


def open_ends(ends, q):
    """Is one of these faces an opening?"""
    return any(hasattr(q.regs[l], "iface") for l in ends)


def unfold(loop, depth=0):
    """An outline that crosses its own opening line: the part beyond the line is the opposite kind
    of volume (a lip round a hole, say). Split it there -> loops of opposite orientation."""
    E = loop.ents
    if len(E) < 5 or depth > 6 or any(e["t"] not in ("line", "arc") for e in E):
        return [loop]
    for i, e in enumerate(E):
        if e["t"] != "line":
            continue
        d = e["b"] - e["a"]
        L = np.hypot(*d)
        if L < 0.1:
            continue
        d = d / L
        for j, g in enumerate(E):
            if j in (i, (i - 1) % len(E), (i + 1) % len(E)):
                continue
            P = edge_line(g)
            h = (P - e["a"]) @ np.array([-d[1], d[0]])
            for k in np.nonzero(h[:-1] * h[1:] < 0)[0]:
                x = P[k] + h[k] / (h[k] - h[k + 1]) * (P[k + 1] - P[k])
                t = (x - e["a"]) @ d
                if not 0.05 < t < L - 0.05 or min(np.hypot(*(x - g["a"])), np.hypot(*(x - g["b"]))) < 0.05:
                    continue
                if g["t"] == "arc":              # exactly onto the arc
                    off = (g["c"] - e["a"]) @ np.array([-d[1], d[0]])
                    s = np.sqrt(max(g["r"] ** 2 - off ** 2, 0))
                    t = min(((g["c"] - e["a"]) @ d + q for q in (s, -s)), key=lambda q: abs(q - t))
                    x = e["a"] + t * d
                cut = lambda c, **w: {**{a: b for a, b in c.items() if a not in ("_line", "_next")}, **w}
                n = len(E)
                run = lambda p, q: [E[(p + w) % n] for w in range(1, (q - p) % n)]
                one = [cut(e, b=x), cut(g, a=x)] + run(j, i)
                two = [cut(e, a=x)] + run(i, j) + [cut(g, b=x)]
                out = []
                for ents in (one, two):
                    w = L2.Loop(ents, None)
                    w.raw = w.polygon(0.05)
                    out += unfold(w, depth + 1)
                return out if abs(sum(abs(w.area) for w in out)) > 0 and np.sign(out[0].area) != np.sign(out[-1].area) else [loop]
    return [loop]


def clean(V, F, tol):
    """Weld boolean output; None if it does not stay closed."""
    from .mesh import _weld, _drop_degenerate, _fix_t_junctions
    for eps in (tol / 10, tol / 100, 0):
        W, G = _weld(V[F], eps)
        G = _drop_degenerate(G)
        m = Mesh(W, G)
        if len(G) and (m.twin >= 0).all():
            return m
    G = _fix_t_junctions(W, G, tol)
    m = Mesh(W, G)
    return m if (m.twin >= 0).all() else None


def stacked(feats):
    """Straight pieces of one outline that sit end to end are one extrusion."""
    def span(f):
        a = f["plane"]["offset"]
        return sorted((a, a + f["dir"] * f["distance"]))
    out = []
    for f in feats:
        plain = f["type"] == "extrude" and "taper" not in f and "until" not in f
        for g in out if plain and f["op"] == "cut" else ():
            if g["type"] == "extrude" and "taper" not in g and "until" not in g and g["op"] == f["op"] and g["loops"][0].same(f["loops"][0], 0.01):
                (a, b), (c, d) = span(g), span(f)
                if min(abs(b - c), abs(a - d)) < 1e-3:
                    k = g if abs(b - c) < 1e-3 and g["dir"] > 0 or abs(a - d) < 1e-3 and g["dir"] < 0 else f
                    keep = dict(k, distance=float(max(b, d) - min(a, c)))
                    if abs(span(keep)[0] - min(a, c)) < 1e-3:
                        out = [q for q in out if q is not g] + [keep]   # after whatever it runs through
                        break
        else:
            out.append(f)
    return out


def blend_features(edges):
    """Group edge blends of equal size into one feature each."""
    out = []
    for kind, a, b, p, chk, stop, *more in edges:
        if min(a, b) < 0.1:                       # nobody designs that: noise of the mesh
            continue
        a, b = round(float(a), 3), round(float(b), 3)
        hit = next((f for f in out if f["type"] == kind and abs(f["size"] - a) < 2e-3 + 0.01 * a and abs(f["size2"] - b) < 2e-3 + 0.01 * b
                    and (chk is None) == f["vertical"] and f.get("first", False) == (stop == "stop")), None)
        if not hit:
            hit = dict(type=kind, size=a, size2=b, vertical=chk is None, edges=[])
            if stop == "stop":                   # must be made before the corner it ends at is rounded
                hit["first"] = True
            out.append(hit)
        e = dict(p=tolist(p), check=None if chk is None else tolist(chk))
        along = [tolist(q) for q in (more[0] if more else []) if np.linalg.norm(q - p) > max(0.5, a)]
        if along:                                # other places on the same edge
            e["along"] = along
        hit["edges"].append(e)
    return out


def group_holes(feats, clear=None):
    """Identical holes drilled from the same plane become one multi-point feature."""
    out, tail = [], []
    keys = ("kind", "diameter", "depth", "tip_angle", "through", "through_all", "cs_diameter", "cs_angle",
            "cb_diameter", "cb_depth")
    for f in feats:
        if f["type"] != "hole":
            hit = next((g for g in tail if (g["type"], g["size"], g["size2"]) == (f["type"], f["size"], f["size2"])), None)
            if hit:
                hit["edges"] += f["edges"]
            else:
                tail.append(f)
            continue
        d = np.array(f["dir"])
        for g in out:
            same = all(g.get(k) == f.get(k) or isinstance(f.get(k), float) and isinstance(g.get(k), float)
                       and abs(g[k] - f[k]) < 3e-3 for k in keys)
            if not same or f.get("body") != g.get("body"):
                continue
            axis = np.asarray(g["dir"])
            points = np.asarray(f["points"])
            opposite = axis @ d < -PAR
            if opposite:
                # A plain through bore has two equivalent mouths. Check the new exit
                # against the original solid before extending a cut in reverse.
                if (clear is None or f.get("kind") != "simple" or not f.get("through_all")
                        or not f.get("through") or f.get("tip_angle", 180) != 180
                        or any(k in h for h in (f, g) for k in ("thread", "tap", "cs_diameter", "cb_diameter"))):
                    continue
                points = points + d * f["depth"]
            elif axis @ d <= PAR:
                continue
            if np.max(abs((points - g["points"][0]) @ axis)) >= .005:
                continue
            if opposite:
                exits = points + axis * g["depth"]
                if (np.max(np.linalg.norm(exits - f["points"], axis=1)) > .005 or
                        not all(clear(p - .001 * axis, axis, g["diameter"] / 2) for p in exits)):
                    continue
            g["points"].extend(points.tolist())
            g.pop("layout", None)
            break
        else:
            out.append(f)
    return out + tail
