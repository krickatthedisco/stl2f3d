"""Close narrow planar printing slits and recover them as final cuts.

All dimensions are in mm.

Public entry points
-------------------
closed(m, tol)
    Return (repaired_mesh, slits), or None.

features(slits, body=0)
    Return recipe features for the final cuts.
    body may be an integer body index or the repaired Mesh.

check(m, body, feats, raw=False)
    Return (maximum_wall_error, maximum_other_error), in mm.
    body is the repaired Mesh or a manifold3d.Manifold.

The objects returned in slits are private working records. They are
not recipe dictionaries and need not be serialised.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import manifold3d as md
from scipy.spatial import cKDTree

from . import air, loops, verify
from .mesh import Mesh, area2, frame


MIN_WIDTH = 0.020
MAX_WIDTH = 0.160
OUTLINE_TOL = 0.020
OVERRUN = 0.300

# These are geometric recognition tolerances, not dimensions of a
# particular part. STL coordinates are normally single precision.
ANGLE = 3.0e-4
MIN_AREA = 0.15
MIN_ASPECT = 3.0


def _unit(a):
    return a / max(float(np.linalg.norm(a)), 1.e-30)


def _dot_rows(a, b):
    return np.einsum("ij,ij->i", a, b)


def _canonical(n):
    j = int(np.argmax(np.abs(n)))
    return n if n[j] >= 0 else -n


def _eps(m, tol):
    scale = max(1., float(np.abs(m.V).max()))
    return max(1.5e-5, 5.e-7 * scale,
               min(1.e-4, 0.001 * float(tol)))


def _mesh(b):
    """Keep the actual manifold vertices. Do not run the recogniser."""
    if b is None or b.is_empty():
        return None
    if b.status() != md.Error.NoError:
        return None
    g = b.to_mesh64()
    V = np.asarray(g.vert_properties, float)[:, :3].copy()
    F = np.asarray(g.tri_verts, int).copy()
    if not len(F):
        return None
    return Mesh(V, F)


def _solid(x):
    return air.solid_of(x) if isinstance(x, Mesh) else x


def _section(polys):
    pp = []
    for p in polys:
        p = np.asarray(p, float)
        if len(p) >= 3 and abs(area2(p)) > 1.e-12:
            pp.append(p)
    if not pp:
        return md.CrossSection()
    if sum(area2(np.asarray(q)) for q in pp) < 0:                              # the whole of it runs the other way round
        pp = [np.asarray(q)[::-1] for q in pp]
    return md.CrossSection(pp)


def _positive(P):
    P = np.asarray(P, float)
    return P if area2(P) >= 0 else P[::-1].copy()


def _move(cs, d):
    return cs.translate(np.asarray(d, float).tolist())


def _project(b, n, u, v, lo, hi, inset=0.):
    """Shadow of actual material in an open plane slab."""
    lo = float(lo + inset)
    hi = float(hi - inset)
    if hi <= lo:
        return md.CrossSection()

    t = b.trim_by_plane(n.tolist(), lo)
    t = t.trim_by_plane((-n).tolist(), -hi)

    if t.status() != md.Error.NoError:
        raise ValueError("slab intersection failed")
    if t.is_empty():
        return md.CrossSection()

    M = np.c_[np.array([u, v, n]), np.zeros(3)]
    return t.transform(M.astype(float)).project()


@dataclass
class _Slit:
    n: np.ndarray
    u: np.ndarray
    v: np.ndarray
    lo: float
    hi: float
    walls: np.ndarray
    removed: np.ndarray
    bridges: np.ndarray
    footprint: object
    rooted: bool
    eps: float
    source: object = None
    repaired: object = None
    allowed: object = None
    forbidden: object = None

    @property
    def width(self):
        return float(self.hi - self.lo)


# ----------------------------------------------------------------------
# Plane pairs
# ----------------------------------------------------------------------

def _patches(m):
    """Grow nearly planar connected patches, then refit their planes.

    Large triangles establish planes. The final classification uses
    vertex distances, so narrow STL triangles with noisy normals can
    rejoin the patch they belong to.
    """
    tw = m.twin
    h = np.flatnonzero(tw >= 0)
    if not len(h):
        return None

    a = h // 3
    b = tw[h] // 3
    blocked = np.ones(len(tw), bool)
    blocked[h] = _dot_rows(m.N[a], m.N[b]) < 1. - 0.5 * ANGLE**2

    label = m.components(blocked)
    size = int(label.max()) + 1
    ar = np.bincount(label, weights=m.area, minlength=size)

    ids = np.flatnonzero(ar >= MIN_AREA)
    if len(ids) < 2:
        return None

    # Area-weighted normal and centre, without Python per-face loops.
    an = np.column_stack([
        np.bincount(label, weights=m.N[:, k] * m.area,
                    minlength=size)
        for k in range(3)
    ])[ids]

    mag = np.linalg.norm(an, axis=1)
    good = mag > 0.9999 * ar[ids]
    ids = ids[good]
    an = an[good]
    mag = mag[good]

    if len(ids) < 2:
        return None

    N = an / mag[:, None]
    C = m.V[m.F].mean(axis=1)
    C = np.column_stack([
        np.bincount(label, weights=C[:, k] * m.area,
                    minlength=size)
        for k in range(3)
    ])[ids] / ar[ids, None]

    return label, ids, N, C, ar[ids]


def _seeds(m, eps):
    p = _patches(m)
    if p is None:
        return []

    label, ids, N, C, A = p
    centre = (m.V.min(0) + m.V.max(0)) * 0.5
    D = _dot_rows(N, C - centre)

    # Search near the opposite oriented plane. Including the offset
    # keeps a stack of parallel faces from producing a dense all-pairs
    # search.
    scale = MAX_WIDTH + 2. * eps + ANGLE * m.diag
    X = np.column_stack([N / ANGLE, D / scale])
    tree = cKDTree(X)

    rows = tree.query_ball_point(-X, 1.45)
    out = []

    for i, js in enumerate(rows):
        for j in js:
            if j <= i:
                continue
            if np.dot(N[i], N[j]) > -1. + ANGLE**2:
                continue

            n = _unit(N[i] - N[j])
            w = float(np.dot(C[j] - C[i], n))

            # N[i] must point into the gap. A thin solid web has
            # the opposite sign.
            if not MIN_WIDTH - 4 * eps <= w <= MAX_WIDTH + 4 * eps:
                continue

            if np.dot(_canonical(n), n) < 0:
                n = -n
                ii, jj = j, i
            else:
                ii, jj = i, j

            lo = float(C[ii] @ n)
            hi = float(C[jj] @ n)

            out.append((float(min(A[i], A[j])),
                        n, lo, hi, int(ids[ii]), int(ids[jj])))

    out.sort(key=lambda x: -x[0])
    return [(label, x) for x in out]


def _refit(m, label, seed, eps):
    """Fit one shared normal with independent offsets for the walls."""
    _, n, lo, hi, i, j = seed

    ia = np.flatnonzero(label == i)
    ib = np.flatnonzero(label == j)

    def fit(a, b, old):
        P = m.V[np.unique(m.F[a])]
        Q = m.V[np.unique(m.F[b])]
        if min(len(P), len(Q)) < 3:
            raise ValueError("degenerate wall")

        p = P.mean(0)
        q = Q.mean(0)

        X = P - p
        Y = Q - q
        S = X.T @ X + Y.T @ Y
        eig, vec = np.linalg.eigh(S)

        if eig[1] < 1.e-10:
            raise ValueError("line rather than plane")

        k = vec[:, 0]
        if k @ old < 0:
            k = -k

        return k, float(p @ k), float(q @ k)

    n, lo, hi = fit(ia, ib, n)

    for _ in range(2):
        z = m.V @ n
        t = z[m.F]

        # Classification is by all three vertices. Normals are
        # required only to distinguish the two orientations.
        a = (np.max(np.abs(t - lo), axis=1) <= 3 * eps)
        b = (np.max(np.abs(t - hi), axis=1) <= 3 * eps)
        a &= m.N @ n > 0.5
        b &= m.N @ n < -0.5

        ia = np.flatnonzero(a)
        ib = np.flatnonzero(b)
        if not len(ia) or not len(ib):
            return None

        n, lo, hi = fit(ia, ib, n)

    w = hi - lo
    if not MIN_WIDTH - 2 * eps <= w <= MAX_WIDTH + 2 * eps:
        return None

    # A small round-off error is useful to remove here. In particular
    # it avoids a pattern acquiring different widths from STL noise.
    rounded = round(w, 4)
    if abs(w - rounded) <= 2 * eps:
        mid = (lo + hi) / 2
        lo = mid - rounded / 2
        hi = mid + rounded / 2

    return n, lo, hi, ia, ib


# ----------------------------------------------------------------------
# Boundary extraction and skin reconstruction
# ----------------------------------------------------------------------

def _boundary(m, faces):
    """Directed boundary cycles of a selected set of triangles."""
    take = np.zeros(len(m.F), bool)
    take[faces] = True

    h = (3 * np.asarray(faces)[:, None] + np.arange(3)).ravel()
    t = m.twin[h]

    if np.any(t < 0):
        raise ValueError("open source mesh at slit")

    h = h[~take[t // 3]]
    if not len(h):
        return [], {}

    F = m.F
    start = F[h // 3, h % 3]
    end = F[h // 3, (h + 1) % 3]

    nxt = {}
    outer = {}

    for x, y, e in zip(start, end, h):
        x, y = int(x), int(y)
        if x in nxt:
            raise ValueError("branched slit boundary")
        nxt[x] = y
        outer[x, y] = int(m.twin[e] // 3)

    cycles = []
    while nxt:
        first = next(iter(nxt))
        a = first
        ring = []
        while True:
            ring.append(a)
            if a not in nxt:
                raise ValueError("broken slit boundary")
            a = nxt.pop(a)
            if a == first:
                break
        if len(ring) < 3:
            raise ValueError("short boundary")
        cycles.append(ring)

    return cycles, outer


def _wall_section(m, faces, u, v, reverse=False):
    rings, _ = _boundary(m, faces)
    pp = []
    for r in rings:
        P = m.V[r] @ np.column_stack([u, v])
        if reverse:
            P = P[::-1]
        pp.append(P)
    return _section(pp)


def _slab_patch(m, n, lo, hi, ia, ib, eps):
    """Walls and all their connected closing strips.

    A strip can contain a vertex strictly between the two wall planes.
    Requiring every vertex to be on one of the two planes drops such
    corners and leaves a little fin at a runout.
    """
    z = m.V @ n
    Z = z[m.F]
    inside = ((Z.min(1) >= lo - 3 * eps) &
              (Z.max(1) <= hi + 3 * eps))

    tw = m.twin
    valid = tw >= 0
    h = np.flatnonzero(valid)
    block = np.ones(len(tw), bool)
    block[h] = ~(inside[h // 3] & inside[tw[h] // 3])

    lab = m.components(block)
    left = np.unique(lab[ia])
    right = np.unique(lab[ib])

    # Keep connected blind-ended patches. Also retain separate wall
    # islands here. A tube-to-skin slit can have no end strip at all.
    keep = np.union1d(left, right)
    ids = np.flatnonzero(inside & np.isin(lab, keep))

    wall = np.zeros(len(m.F), bool)
    wall[ia] = True
    wall[ib] = True
    cap = ids[~wall[ids]]

    # Root evidence must be a connected closing strip spanning the
    # wall planes. Merely touching a common component is insufficient.
    rooted = False
    both = np.intersect1d(left, right)
    for k in both:
        r = cap[lab[cap] == k]
        if len(r) and m.area[r].sum() > (hi - lo)**2:
            rooted = True
            break

    return ids, rooted, z


def _edge_normal(m, outer, x, y):
    f = outer.get((int(x), int(y)))
    if f is None:
        f = outer.get((int(y), int(x)))
    if f is None:
        return np.zeros(3)
    return m.N[f]


def _strip(m, A, B, outer, width):
    """Triangulate two equally directed boundary chains.

    The new triangle uses a boundary edge in the direction in which
    it occurred in the removed surface.

    The dynamic programme prefers bridges continuing the existing
    adjacent facet planes. This matters at a tube and at a sharp
    end-face corner, where nearest-vertex stitching can cut corners.
    """
    A = list(A)
    B = list(B)
    na, nb = len(A), len(B)

    if not na or not nb:
        raise ValueError("empty bridge chain")

    V = m.V
    X, Y = V[A], V[B]

    if na * nb > 2000000:
        raise ValueError("unreasonably large bridge")

    D = np.full((na, nb), np.inf)
    parent = np.zeros((na, nb), np.int8)
    D[0, 0] = 0.

    def cost(p, q, R, normal):
        # Distance of the opposite vertex from the continued plane
        # plus a weak preference for short inter-wall diagonals.
        gap = np.abs((R - p) @ normal)
        length = np.linalg.norm(R - q, axis=1)
        edge = np.linalg.norm(q - p)
        return ((gap / max(width, 1.e-8))**2 *
                max(edge, width) +
                0.002 * length**2 / max(width, 1.e-8))

    ca = []
    for i in range(na - 1):
        normal = _edge_normal(m, outer, A[i], A[i + 1])
        ca.append(cost(X[i], X[i + 1], Y, normal))

    cb = []
    for j in range(nb - 1):
        normal = _edge_normal(m, outer, B[j + 1], B[j])
        cb.append(cost(Y[j], Y[j + 1], X, normal))

    for i in range(na):
        for j in range(nb):
            if i == 0 and j == 0:
                continue

            x = D[i - 1, j] + ca[i - 1][j] if i else np.inf
            y = D[i, j - 1] + cb[j - 1][i] if j else np.inf

            if x <= y:
                D[i, j] = x
                parent[i, j] = 1
            else:
                D[i, j] = y
                parent[i, j] = 2

    i, j = na - 1, nb - 1
    F = []

    while i or j:
        if parent[i, j] == 1:
            f = (A[i - 1], A[i], B[j])
            i -= 1
        else:
            f = (A[i], B[j], B[j - 1])
            j -= 1

        if len(set(f)) == 3:
            F.append(f)

    return F


def _closed_strip(m, a, b, outer, width):
    # The original two cycles have opposite winding.
    a = list(a)
    b = list(reversed(b))

    X = m.V[a]
    Y = m.V[b]
    dist, idx = cKDTree(Y).query(X)

    # Start at a corresponding corner where possible.
    prev = X - np.roll(X, 1, axis=0)
    nxt = np.roll(X, -1, axis=0) - X
    prev /= np.maximum(np.linalg.norm(prev, axis=1), 1.e-20)[:, None]
    nxt /= np.maximum(np.linalg.norm(nxt, axis=1), 1.e-20)[:, None]
    turn = 1. - _dot_rows(prev, nxt)

    score = dist / max(width, 1.e-9) - 0.25 * turn
    i = int(np.argmin(score))
    j = int(idx[i])

    a = a[i:] + a[:i]
    b = b[j:] + b[:j]

    return _strip(m, a + a[:1], b + b[:1], outer, width)


def _bridges(m, ids, z, lo, hi):
    rings, outer = _boundary(m, ids)
    mid = (lo + hi) / 2
    width = hi - lo

    F = []
    low = []
    high = []

    for r in rings:
        side = z[r] >= mid
        changes = np.flatnonzero(side != np.roll(side, -1))

        if len(changes) == 0:
            (high if side[0] else low).append(r)
            continue

        if len(changes) != 2:
            raise ValueError("ambiguous slit runout")

        # Cut the ring at its two crossings of the mid-plane.
        i = (int(changes[0]) + 1) % len(r)
        q = r[i:] + r[:i]
        s = z[q] >= mid
        j = int(np.flatnonzero(s != s[0])[0])

        A = q[:j]
        B = q[j:][::-1]
        F.extend(_strip(m, A, B, outer, width))

    if len(low) != len(high):
        raise ValueError("unpaired open slit boundary")

    if low:
        from scipy.optimize import linear_sum_assignment

        C = np.empty((len(low), len(high)))
        for i, a in enumerate(low):
            X = m.V[a]
            for j, b in enumerate(high):
                Y = m.V[b]
                d1 = cKDTree(Y).query(X)[0]
                d2 = cKDTree(X).query(Y)[0]
                C[i, j] = max(np.median(d1), np.median(d2))

        rows, cols = linear_sum_assignment(C)
        for i, j in zip(rows, cols):
            if C[i, j] > max(2., 12. * width):
                raise ValueError("unrelated boundary loops")
            F.extend(_closed_strip(m, low[i], high[j], outer, width))

    return np.asarray(F, dtype=int).reshape(-1, 3)


def _repair_volume(m, s):
    """Signed volume of the local change made by one repair.

    The removed surface is reversed. Its boundary is cancelled by
    the new bridge surface. No unaffected triangle is needed.
    """
    F = np.vstack([
        m.F[s.removed][:, ::-1],
        np.asarray(s.bridges, int).reshape(-1, 3),
    ])

    used, inverse = np.unique(F, return_inverse=True)
    q = Mesh(m.V[used], inverse.reshape(-1, 3))

    if np.any(q.twin < 0):
        raise ValueError("open local repair")

    if np.any(q.area < 1.e-16):
        raise ValueError("degenerate local repair")

    dv = float(q.volume)

    if not np.isfinite(dv) or dv <= 0.:
        raise ValueError("repair does not add material")

    expected = s.width * s.footprint.area()

    if not 0.45 * expected <= dv <= 1.60 * expected:
        raise ValueError("unexpected local repair volume")

    return dv


def _rebuilt(m, records):
    """Build the complete repaired mesh once for a batch."""
    drop = np.zeros(len(m.F), bool)
    extra = []

    for s in records:
        if np.any(drop[s.removed]):
            raise ValueError("intersecting repairs")

        drop[s.removed] = True

        if len(s.bridges):
            extra.append(np.asarray(s.bridges, int).reshape(-1, 3))

    F = np.vstack([m.F[~drop]] + extra)

    # A dense old-to-new vertex map avoids sorting all three
    # vertices of every triangle with np.unique.
    used = np.zeros(len(m.V), bool)
    used[F.ravel()] = True

    number = np.cumsum(used, dtype=np.int64) - 1

    q = Mesh(m.V[used], number[F])

    if np.any(q.twin < 0):
        raise ValueError("repair did not close")

    if np.any(q.area < 1.e-16):
        raise ValueError("degenerate bridge")

    b = air.solid_of(q)

    if b.status() != md.Error.NoError or b.is_empty():
        raise ValueError("invalid repaired manifold")

    return b


def _repair_batch(m, accepted, current, batch):
    """Validate an entire group, bisecting only on failure.

    accepted is modified in place. current is the manifold
    corresponding to accepted on entry.
    """
    if not batch:
        return current

    try:
        active = np.zeros(len(m.F), bool)

        for s in accepted:
            active[s.removed] = True

        volume = 0.
        allowances = []

        for s in batch:
            if np.any(active[s.removed]):
                raise ValueError("overlapping repairs")

            active[s.removed] = True
            volume += _repair_volume(m, s)

            allowances.append(
                max(2.e-5, 0.002 * s.width * s.footprint.area())
            )

        trial = _rebuilt(m, accepted + batch)

        measured = float(trial.volume() - current.volume())

        if abs(measured - volume) > max(2.e-5, 1.e-6 * volume):
            raise ValueError("batch volume mismatch")

        # Use the strictest individual allowance. This prevents
        # losses at a small repair hiding in the combined tolerance
        # of a large batch.
        lost = current - trial

        if lost.status() != md.Error.NoError:
            raise ValueError("batch difference failed")

        if abs(float(lost.volume())) > min(allowances):
            raise ValueError("batch removed existing material")

        if len(batch) == 1 and not batch[0].rooted:
            if not _connector(m, batch[0], current, trial):
                raise ValueError("unconfirmed tube connector")

        accepted.extend(batch)
        return trial

    except (ValueError, RuntimeError, IndexError,
            np.linalg.LinAlgError):

        if len(batch) == 1:
            return current

        middle = len(batch) // 2

        current = _repair_batch(
            m, accepted, current, batch[:middle]
        )

        return _repair_batch(
            m, accepted, current, batch[middle:]
        )


def _connector(m, s, old, new):
    """Additional evidence for a rootless bore-to-skin connector.

    Take transverse sections before and after the proposed repair.
    A bore should become an interior contour. An arbitrary close pair
    of exterior surfaces should not.
    """
    P = m.V[np.unique(m.F[s.walls])]
    Q = (P - P.mean(0)) @ np.column_stack([s.u, s.v])
    _, _, vh = np.linalg.svd(Q, full_matrices=False)
    a = _unit(vh[0, 0] * s.u + vh[0, 1] * s.v)

    # The long axis of the connector is normally the bore axis.
    t = P @ a
    if np.ptp(t) < 4. * s.width:
        return False

    x, y = frame(a)
    M = np.c_[np.array([x, y, a]), np.zeros(3)]
    before = old.transform(M)
    after = new.transform(M)

    def holes(b, h):
        return [
            np.asarray(p) for p in b.slice(float(h)).to_polygons()
            if len(p) >= 3 and area2(np.asarray(p)) < -s.width**2
        ]

    votes = 0
    for frac in (0.23, 0.5, 0.77):
        h = t.min() + frac * np.ptp(t)
        p = holes(before, h)
        q = holes(after, h)

        if len(q) <= len(p):
            continue

        # The new inner outline must actually meet the slit plane.
        for R in q:
            W = (R[:, :1] * x + R[:, 1:] * y + h * a)
            d = W @ s.n
            if d.min() <= s.hi + s.eps and d.max() >= s.lo - s.eps:
                votes += 1
                break

    return votes >= 2


def _candidate(m, fit, eps, component):
    n, lo, hi, ia, ib = fit
    w = hi - lo

    # Distinct disconnected solids are deliberately excluded.
    common = np.intersect1d(component[ia], component[ib])
    if not len(common):
        return None

    ia = ia[np.isin(component[ia], common)]
    ib = ib[np.isin(component[ib], common)]

    u, v = frame(n)
    A = _wall_section(m, ia, u, v)
    B = _wall_section(m, ib, u, v, reverse=True)

    small = min(A.area(), B.area())
    if small < max(MIN_AREA, MIN_ASPECT * w * w):
        return None

    overlap = (A ^ B).area()
    if overlap < 0.65 * small:
        return None

    ids, rooted, z = _slab_patch(m, n, lo, hi, ia, ib, eps)
    bridge = _bridges(m, ids, z, lo, hi)

    # A completely enclosed slit has no exposed runout to stitch.
    if not len(bridge) and not rooted:
        return None

    return _Slit(n=n, u=u, v=v, lo=lo, hi=hi,
                 walls=np.union1d(ia, ib),
                 removed=ids, bridges=bridge,
                 footprint=A + B, rooted=rooted, eps=eps)


def closed(m, tol):
    """Return a flush repaired mesh and its slit records, or None."""
    if m is None or len(m.F) < 4:
        return None

    eps = _eps(m, tol)
    seeds = _seeds(m, eps)
    if not seeds:
        return None

    component = m.components()
    seen = []
    candidates = []

    for label, seed in seeds:
        _, n, lo, hi, _, _ = seed

        if any(abs(n @ a - 1.) < 2.e-7 and
               abs(lo - l) < 6 * eps and
               abs(hi - r) < 6 * eps
               for a, l, r in seen):
            continue

        try:
            fit = _refit(m, label, seed, eps)
            if fit is None:
                continue

            n, lo, hi, ia, ib = fit

            if any(abs(n @ a - 1.) < 2.e-8 and
                   abs(lo - l) < 6 * eps and
                   abs(hi - r) < 6 * eps
                   for a, l, r in seen):
                continue

            seen.append((n, lo, hi))
            s = _candidate(m, fit, eps, component)
            if s is not None:
                candidates.append(s)

        except (ValueError, RuntimeError, IndexError,
                np.linalg.LinAlgError):
            continue

    if not candidates:
        return None

    source = air.solid_of(m)
    if source.status() != md.Error.NoError or source.is_empty():
        return None

    # Establish ordinary blind slits first. Reconstructing these may
    # make the transverse section of a bore unambiguous.
    candidates.sort(key=lambda s: (not s.rooted, -s.footprint.area()))

    accepted = []
    current = source

    rooted = [s for s in candidates if s.rooted]
    connectors = [s for s in candidates if not s.rooted]

    # Normal case: one full reconstruction and one full difference
    # for all ordinary slits.
    current = _repair_batch(m, accepted, current, rooted)

    # A rootless connector must still produce a real interior
    # contour when it alone is restored.
    for s in connectors:
        current = _repair_batch(m, accepted, current, [s])

    # What did not pass in the batch is looked at one by one, with the whole body made anew each time.
    for s in candidates:
        if any(s is t for t in accepted):
            continue

        try:
            if any(np.intersect1d(s.removed, t.removed).size
                   for t in accepted):
                continue

            trial = _rebuilt(m, accepted + [s])

            dv = float(trial.volume() - current.volume())
            expected = s.width * s.footprint.area()

            if dv < 0.45 * expected or dv > 1.60 * expected:
                continue

            # The slit must contain air. A repair must not erase an
            # existing piece of the source part.
            lost = current - trial
            if lost.status() != md.Error.NoError:
                continue

            if abs(lost.volume()) > max(2.e-5, 0.002 * expected):
                continue

            if not s.rooted and not _connector(m, s, current, trial):
                continue

            accepted.append(s)
            current = trial

        except (ValueError, RuntimeError, IndexError,
                np.linalg.LinAlgError):
            continue

    if not accepted:
        return None

    result = _mesh(current)
    if result is None:
        return None

    for s in accepted:
        s.source = source
        s.repaired = current

    return result, accepted


# ----------------------------------------------------------------------
# Cutting outlines
# ----------------------------------------------------------------------

def _prepare(s):
    if s.allowed is not None:
        return

    # The source is the part WITH its air gaps.
    # Its shadow inside this slit is material that the cutter must
    # leave alone. Looking through the whole slab catches a thin wall
    # on the far side that a centre-plane test would miss.
    inset = min(0.05 * s.width, 2.5 * s.eps)

    bad = _project(s.source, s.n, s.u, s.v, s.lo, s.hi, inset)
    full = _project(s.repaired, s.n, s.u, s.v, s.lo, s.hi, inset)

    # Limit the search to this particular group of wall islands.
    vicinity = s.footprint.offset(OVERRUN, md.JoinType.Miter, 2.)
    wanted = (full - bad) ^ vicinity

    if wanted.is_empty():
        raise ValueError("no accessible cutting outline")

    s.forbidden = bad
    s.allowed = wanted


def _poly(cs):
    return [np.asarray(p, float) for p in cs.to_polygons()
            if len(p) >= 3 and abs(area2(np.asarray(p))) > 1.e-9]


def _safe(cs, s, shift=None, strict=True):
    """Validate a prospective profile against one actual slit."""
    _prepare(s)

    if shift is not None:
        cs = _move(cs, shift)

    if cs.is_empty():
        return False

    # Numerical allowance is an area allowance along the boundary.
    # Do not use a relative volume allowance for a narrow far wall.
    p = _poly(cs)
    perimeter = sum(float(np.linalg.norm(
        np.roll(q, -1, axis=0) - q, axis=1).sum()) for q in p)

    epsilon = max(1.e-7, 2. * s.eps * perimeter)

    if (cs ^ s.forbidden).area() > epsilon:
        return False

    missing = s.allowed - cs
    if missing.is_empty():
        return True

    if strict:
        # Missing material is permitted only within the requested
        # outline tolerance of an existing cut edge.
        beyond = s.allowed - cs.offset(OUTLINE_TOL)
        if beyond.area() > epsilon:
            return False

    return missing.area() <= max(epsilon,
                                 OUTLINE_TOL * perimeter)


def _box(P):
    lo = P.min(0)
    hi = P.max(0)
    return np.array([[lo[0], lo[1]],
                     [hi[0], lo[1]],
                     [hi[0], hi[1]],
                     [lo[0], hi[1]]])


def _simple_shapes(cs):
    """Candidate single-loop profiles, simplest first."""
    pp = _poly(cs)
    if not pp:
        return

    P = np.vstack(pp)

    yield _section([_box(P)])

    # Use the longest outline edges as possible sketch directions.
    Q = max(pp, key=lambda q: abs(area2(q)))
    d = np.roll(Q, -1, axis=0) - Q
    order = np.argsort(-np.linalg.norm(d, axis=1))
    axes = []

    for k in order[:12]:
        e = _unit(d[k])
        if np.linalg.norm(e) < 0.9:
            continue
        if any(abs(e @ a) > 0.99999 for a in axes):
            continue
        axes.append(e)
        R = np.column_stack([e, [-e[1], e[0]]])
        yield _section([_box(P @ R) @ R.T])

    # A convex outline often spans a tube or an open pocket without
    # touching any material inside it.
    try:
        from scipy.spatial import ConvexHull
        hull = ConvexHull(P)
        yield _section([P[hull.vertices]])
    except (ValueError, RuntimeError):
        pass

    yield cs


def _line_loop(P):
    P = _positive(P)
    E = [dict(t="line", a=p.copy(), b=q.copy())
         for p, q in zip(P, np.roll(P, -1, axis=0))]
    return loops.Loop(E, P.copy())


def _fit_loop(P, err):
    P = _positive(P)
    if len(P) <= 4:
        return _line_loop(P)

    if len(P) <= 160:
        E = loops.plainest(P.copy(), err, shut=True)
    else:
        E = loops.free_ents(np.vstack([P, P[:1]]), err, True)

    if not E:
        return _line_loop(P)

    return loops.Loop(E, P.copy()).tidy()


def _without_holes(cs):
    """verify.prism unions loops, so a negative inner loop is unsafe.

    Split such a polygon into adjoining positive polygons. Ordinary
    slit walls almost never need this path.
    """
    pp = _poly(cs)
    holes = [p for p in pp if area2(p) < 0]

    if not holes:
        return [_positive(p) for p in pp]

    pieces = [cs]
    for hole in holes:
        x = float((hole[:, 0].min() + hole[:, 0].max()) / 2)
        new = []
        for c in pieces:
            q = _poly(c)
            if not q:
                continue
            P = np.vstack(q)
            lo = P.min(0) - 1.
            hi = P.max(0) + 1.

            if not lo[0] < x < hi[0]:
                new.append(c)
                continue

            L = _section([np.array([
                [lo[0], lo[1]], [x, lo[1]],
                [x, hi[1]], [lo[0], hi[1]]
            ])])
            a, b = c ^ L, c - L
            if not a.is_empty():
                new.append(a)
            if not b.is_empty():
                new.append(b)
        pieces = new

    out = []
    for c in pieces:
        for p in _poly(c):
            if area2(p) < 0:
                raise ValueError("unresolved island in slit outline")
            out.append(_positive(p))
    return out


def _loop_section(L):
    cs = None
    for q in L:
        p = _positive(q.polygon(0.025))
        a = _section([p])
        cs = a if cs is None else cs + a
    return cs if cs is not None else md.CrossSection()


def _profiles(cs, tests):
    """Fit the fewest entities that pass the actual material tests."""
    def valid(c):
        return all(_safe(c, s, shift) for s, shift in tests)

    for candidate in _simple_shapes(cs):
        if not valid(candidate):
            continue

        for err in (0.009, 0.004, 0.0015, 0.0003):
            try:
                simplified = candidate.simplify(err * 0.45)
                pp = _without_holes(simplified)
                if not pp:
                    continue

                L = [_fit_loop(p, err) for p in pp]
                if valid(_loop_section(L)):
                    return L

            except (ValueError, RuntimeError, IndexError,
                    np.linalg.LinAlgError):
                continue

        # Explicit segments are preferable to a smooth curve that
        # crosses an internal stop.
        try:
            L = [_line_loop(p) for p in _without_holes(candidate)]
            if L and valid(_loop_section(L)):
                return L
        except (ValueError, RuntimeError):
            pass

    return None


def _cut(s, L, body):
    return dict(
        type="extrude",
        op="cut",
        plane=dict(
            n=s.n.tolist(),
            u=s.u.tolist(),
            v=s.v.tolist(),
            o=(s.lo * s.n).tolist(),
            offset=float(s.lo),
        ),
        loops=L,
        dir=1,
        distance=float(s.width),
        body=int(body),
        piece=0,
        name="Slit",
    )


# ----------------------------------------------------------------------
# Rectangular patterns
# ----------------------------------------------------------------------

def _same_family(a, b):
    return (float(a.n @ b.n) > 1. - 2.e-9 and
            abs(a.width - b.width) <= max(0.0003,
                                          4 * a.eps,
                                          4 * b.eps))


def _centre(cs):
    pp = _poly(cs)
    P = np.vstack(pp)
    return 0.5 * (P.min(0) + P.max(0))


def _directions(group):
    """Possible translations between neighbouring plane pairs.

    There is no reason for the pattern direction to be perpendicular
    to the slit walls. A leaning rib is often repeated along a world
    or construction axis.
    """
    a = group[0]
    pitch = (group[-1].lo - a.lo) / (len(group) - 1)
    moves = [pitch * a.n]

    for axis in np.eye(3):
        cos = float(a.n @ axis)
        if abs(cos) > 0.08:
            moves.append(axis * (pitch / cos))

    # Also try a translation inferred from the profile centres.
    C = np.array([_centre(s.allowed) for s in group])
    i = np.arange(len(group), dtype=float)
    i -= i.mean()
    d = i @ C / (i @ i)
    moves.append(pitch * a.n + d[0] * a.u + d[1] * a.v)

    # A common straight stop supplies another possible translation.
    # Move parallel to its direction in the sketch plane.
    for P in _poly(a.allowed):
        d = np.roll(P, -1, axis=0) - P
        length = np.linalg.norm(d, axis=1)
        for k in np.argsort(-length)[:3]:
            if length[k] <= 1.e-8:
                continue
            e = d[k] / length[k]
            delta = (_centre(group[-1].allowed) -
                     _centre(a.allowed)) / (len(group) - 1)
            q = e * (delta @ e)
            moves.append(pitch * a.n + q[0] * a.u + q[1] * a.v)

    seen = []
    for move in moves:
        if any(np.linalg.norm(move - q) < 1.e-4 for q in seen):
            continue
        seen.append(move)
        yield move


def _common(group):
    """Try one translated cutter for all the members of a run."""
    seed = group[0]

    for move in _directions(group):
        shifts = []
        ok = True

        for i, s in enumerate(group):
            # Use the seed plane and the actual proposed translation
            # when checking the position of each copy.
            err = abs(seed.lo + i * (move @ seed.n) - s.lo)
            if err > max(0.0005, 5 * s.eps):
                ok = False
                break

            shifts.append(np.array([i * (move @ seed.u),
                                    i * (move @ seed.v)]))

        if not ok:
            continue

        # Work in the sketch coordinates of the first cut.
        outlines = [_move(s.allowed, -q)
                    for s, q in zip(group, shifts)]

        common = outlines[0]
        for c in outlines[1:]:
            common = common + c

        tests = list(zip(group, shifts))

        # A union may overrun the skin of a smaller tapered section.
        # That is safe only if no copy removes real source material.
        if all(_safe(common, s, q) for s, q in tests):
            L = _profiles(common, tests)
            if L:
                return L, move

        # A small disagreement at an internal stop may still admit
        # a common outline within OUTLINE_TOL.
        clipped = common
        for s, q in tests:
            clipped = clipped - _move(s.forbidden, -q)

        if clipped.is_empty():
            continue

        if all(_safe(clipped, s, q) for s, q in tests):
            L = _profiles(clipped, tests)
            if L:
                return L, move

    return None


def _runs(family):
    """Arithmetic runs, longer first. Allow interleaved families."""
    family = sorted(family, key=lambda s: s.lo)
    z = np.array([s.lo for s in family])
    found = set()

    for i, j in combinations(range(len(family)), 2):
        step = z[j] - z[i]
        if step < MIN_WIDTH:
            continue

        ids = [i, j]
        next_z = z[j] + step

        while next_z <= z[-1] + OUTLINE_TOL:
            k = int(np.argmin(np.abs(z - next_z)))
            if k <= ids[-1] or abs(z[k] - next_z) > OUTLINE_TOL:
                break
            ids.append(k)
            next_z += step

        if len(ids) >= 2:
            # Try prefixes too. A tapered final section sometimes
            # needs its own cut after a long regular run.
            for size in range(len(ids), 1, -1):
                found.add(tuple(ids[:size]))

    for ids in sorted(found, key=lambda q: (-len(q), q)):
        yield [family[i] for i in ids]


def features(slits, body=0):
    """Make slit cuts and rectangular patterns.

    A Mesh as the second argument means body zero. Passing an integer
    selects the corresponding recipe body.
    """
    if not slits:
        return []

    body_id = int(body) if isinstance(body, (int, np.integer)) else 0

    for s in slits:
        _prepare(s)

    remaining = list(slits)
    families = []

    while remaining:
        a = remaining.pop(0)
        group = [a]
        other = []
        for b in remaining:
            if _same_family(a, b):
                group.append(b)
            else:
                other.append(b)
        families.append(group)
        remaining = other

    out = []

    for family in families:
        used = set()

        # One cut plus a pattern is useful even for two copies when
        # the design intent is repetition. Longer runs get priority.
        for run in _runs(family):
            if any(id(s) in used for s in run):
                continue

            result = _common(run)
            if result is None:
                continue

            L, move = result
            length = float(np.linalg.norm(move))
            if length <= 1.e-9:
                continue

            seed = _cut(run[0], L, body_id)
            pat = dict(
                type="pattern_rect",
                op="pattern",
                directions=[dict(
                    dir=(move / length).tolist(),
                    spacing=length,
                    count=len(run),
                )],
                of=[seed],
                body=body_id,
                piece=0,
                name="Slit pattern",
            )

            out.extend([seed, pat])
            used.update(id(s) for s in run)

        for s in sorted(family, key=lambda q: q.lo):
            if id(s) in used:
                continue

            L = _profiles(s.allowed, [(s, np.zeros(2))])
            if not L:
                # Never silently omit a slit that has already been
                # filled in the returned base.
                raise ValueError(
                    "Could not make a safe cutting outline at "
                    f"plane offset {s.lo:.6f}"
                )

            out.append(_cut(s, L, body_id))

    return out


# ----------------------------------------------------------------------
# Independent verification
# ----------------------------------------------------------------------

def _planes(feats):
    """Expand just the plane positions of the slit cuts."""
    planes = []

    def add(f, delta):
        if f.get("type") != "extrude" or f.get("op") != "cut":
            return
        p = f["plane"]
        n = np.asarray(p["n"], float)
        lo = float(np.asarray(p["o"], float) @ n + delta @ n)
        hi = lo + f["dir"] * float(f["distance"])
        planes.append((n, min(lo, hi), max(lo, hi)))

    for f in feats:
        if f["type"] == "extrude":
            add(f, np.zeros(3))

        elif f["type"] == "pattern_rect":
            d = f["directions"]
            a = np.asarray(d[0]["dir"]) * d[0]["spacing"]
            na = d[0]["count"]

            if len(d) > 1:
                b = np.asarray(d[1]["dir"]) * d[1]["spacing"]
                nb = d[1]["count"]
            else:
                b = np.zeros(3)
                nb = 1

            for i in range(na):
                for j in range(nb):
                    if i or j:
                        for seed in f["of"]:
                            add(seed, i * a + j * b)

    return planes


def _wall_faces(m, planes, allowance):
    mask = np.zeros(len(m.F), bool)

    for n, lo, hi in planes:
        z = (m.V @ n)[m.F]
        d = np.minimum(
            np.max(np.abs(z - lo), axis=1),
            np.max(np.abs(z - hi), axis=1),
        )
        mask |= (d < allowance) & (np.abs(m.N @ n) > 0.90)

    return mask


def _one_way(a, b, wall, rng):
    """Maximum over a deterministic set of surface probes.

    Include every triangle centre, all its vertices and all three
    edge midpoints. Additional area samples catch errors in the
    interior of a large triangle.
    """
    maxima = np.zeros(2)

    def measure(P, ids):
        for i in range(0, len(P), 8192):
            Q = P[i:i + 8192]
            own = ids[i:i + 8192]
            d, _ = verify.closest(Q, b)

            for j, keep in enumerate((wall[own], ~wall[own])):
                if np.any(keep):
                    maxima[j] = max(maxima[j],
                                    float(np.max(d[keep])))

    # Bound temporary memory on large STL files.
    for start in range(0, len(a.F), 4096):
        ids = np.arange(start, min(start + 4096, len(a.F)))
        T = a.V[a.F[ids]]
        M = (T + np.roll(T, -1, axis=1)) / 2

        measure(T.mean(axis=1), ids)
        measure(T.reshape(-1, 3), np.repeat(ids, 3))
        measure(M.reshape(-1, 3), np.repeat(ids, 3))

        # Near-edge probes discriminate between a true wall error
        # and a coincident corner on a neighbouring face.
        C = T.mean(axis=1)
        for k in range(3):
            measure(0.90 * T[:, k] + 0.10 * C, ids)

    P, ids = verify.sample(a, min(100000, max(12000, 5 * len(a.F))),
                           rng)
    measure(P, ids)

    return maxima


def check(m, body, feats, raw=False):
    """Bidirectional sampled maximum errors in mm.

    Return (slit_walls, elsewhere).

    raw=False uses the recogniser's ordinary simulation, including
    its intentional cutter overlaps.
    """
    b = _solid(body)
    if b is None or b.is_empty():
        raise ValueError("empty base")

    index = int(feats[0]["body"]) if feats else 0
    start = [None] * (index + 1)
    start[index] = b

    result = verify.simulate(feats, index + 1,
                             raw=raw, start=start)[index]
    q = _mesh(result)
    if q is None:
        raise ValueError("simulation produced an invalid mesh")

    planes = _planes(feats)
    original_wall = _wall_faces(m, planes, 0.0005)
    rebuilt_wall = _wall_faces(q, planes, 0.012)

    rng = np.random.default_rng(137)
    a = _one_way(m, q, original_wall, rng)
    b = _one_way(q, m, rebuilt_wall, rng)
    d = np.maximum(a, b)

    return float(d[0]), float(d[1])


# ----------------------------------------------------------------------
# Slits that cross each other: filled as slabs
# ----------------------------------------------------------------------

FLAT = 0.03                                       # mm; crossing slits come in pieces whose planes differ by as much as that


def gaps(m, least=0.4):
    """Thin plane gaps of a mesh: [(normal, where it begins, where it ends, footprint in frame(normal))]. A gap that another
    one crosses comes in pieces a hair apart; they are put together."""
    big = np.nonzero(m.area > 0.15)[0]
    if len(big) < 2:
        return []
    o = m.V.mean(0)
    C, N = m.V[m.F[big]].mean(1) - o, m.N[big]
    d = (C * N).sum(1)
    # a wall and the one across from it: the same plane but for a hair, seen from the other side
    tree = cKDTree(np.c_[-N * 400, -d])
    first = []
    for k, near in enumerate(tree.query_ball_point(np.c_[N * 400, d], 0.6)):
        a = C[k] @ N[k]
        if any(N[g] @ N[k] < -0.99999 and 0.02 < C[g] @ N[k] - a < 0.16 for g in near):
            first.append(k)
    if not first:
        return []
    T = m.V[m.F] - o
    left, out = set(first), []
    component = m.components()
    for k in sorted(first, key=lambda k: -m.area[big[k]]):
        if k not in left:
            continue
        n = N[k]
        h = T @ n
        lo, hi = h.min(1), h.max(1)
        a = float(C[k] @ n)
        side = m.N @ n
        same = component == component[big[k]]      # two parts a hair apart are no slit
        A = same & (side > 0.9995) & (lo > a - FLAT) & (hi < a + FLAT)
        left -= set(np.nonzero(A[big])[0])
        far = same & (side < -0.9995) & (lo > a + 0.015) & (hi < a + 0.17 + FLAT) & (hi - lo < 2 * FLAT)
        if not far.any():
            continue
        b = float(np.average(h[far].mean(1), weights=m.area[far]))
        B = far & (np.abs(h.mean(1) - b) < FLAT)
        a = float(np.average(h[A].mean(1), weights=m.area[A]))
        if not B.any() or not 0.02 < b - a < 0.16:
            continue
        left -= set(np.nonzero(B[big])[0])
        u, v = frame(n)
        flat = lambda w: md.CrossSection.batch_boolean([md.CrossSection([t if area2(t) > 0 else t[::-1]]) for t in m.V[m.F[w]] @ np.c_[u, v] if abs(area2(t)) > 1e-9] or [md.CrossSection()], md.OpType.Add)
        P, Q = flat(A), flat(B)
        both = P.offset(0.02, md.JoinType.Miter) ^ Q.offset(0.02, md.JoinType.Miter)
        if both.offset(-0.12, md.JoinType.Miter).area() < 0.5 * least:
            continue
        whole = (P + Q).offset(0.15, md.JoinType.Miter).offset(-0.15, md.JoinType.Miter)
        keep = [c for c in whole.decompose() if (c ^ both).area() > 0.3 * c.area()]
        if keep:
            z = float(o @ n)
            out.append((n, a + z, b + z, md.CrossSection.batch_boolean(keep, md.OpType.Add)))
    return out


def together(found, play=0.08):
    """Gaps that lie in one plane, give or take, belong in one sketch: a rib that others cross falls into a dozen pieces, each
    with a plane of its own that is a hair off. play: how far the plane they share may be from where each of them is"""
    if len(found) < 2:
        return found
    rows = []
    for n, lo, hi, c in found:
        n = np.asarray(n, float)
        P = np.vstack([np.asarray(p, float) for p in c.to_polygons()])
        rows.append((n, lo, hi, c, P @ np.array(frame(n)) + n * (lo + hi) / 2))
    left, out = sorted(range(len(rows)), key=lambda i: -rows[i][3].area()), []

    def plane(ids):
        """The plane they share, or None if one of them is too far from it"""
        X = np.vstack([rows[i][4] for i in ids])
        o = X.mean(0)
        n = np.linalg.eigh((X - o).T @ (X - o))[1][:, 0]
        n = n if n @ rows[ids[0]][0] > 0 else -n
        return (n, float(o @ n)) if abs((X - o) @ n).max() < play and all(abs(n @ rows[i][0]) > 0.999 for i in ids) else None
    while left:
        ids, at = [left.pop(0)], None
        wide = lambda i: rows[i][2] - rows[i][1]
        for i in list(left):
            if abs(rows[i][0] @ rows[ids[0]][0]) < 0.99 or abs(wide(i) - wide(ids[0])) > play:
                continue
            got = plane(ids + [i])
            if got:
                ids, at = ids + [i], got
                left.remove(i)
        if at is None:
            out.append(found[ids[0]])
            continue
        n, z = at
        u, v = frame(n)
        flat = []
        for i in ids:
            a, b = frame(rows[i][0])
            mid = rows[i][0] * (rows[i][1] + rows[i][2]) / 2
            P = [(np.asarray(p, float) @ np.array([a, b]) + mid) @ np.c_[u, v] for p in rows[i][3].to_polygons()]
            turned = np.dot(rows[i][0], n) < 0    # seen from the other side
            flat.append(md.CrossSection([p[::-1] if turned else p for p in P]))
        half = float(np.median([wide(i) for i in ids])) / 2
        out.append((n, z - half, z + half, md.CrossSection.batch_boolean(flat, md.OpType.Add)))
    return out


def slabs(m, tol, found=None):
    """The body with all its thin plane gaps filled, and the cuts that make them again; or None"""
    found = gaps(m) if found is None else found
    if not found:
        return None
    b = air.solid_of(m)
    volume = b.volume()
    fill = [air.prism(c, n, lo - FLAT, hi + FLAT) for n, lo, hi, c in found]
    b = md.Manifold.batch_boolean([b, *fill], md.OpType.Add)
    if b.status() != md.Error.NoError or abs(b.volume() - volume) > 8 * sum((hi - lo) * c.area() for _, lo, hi, c in found) + 0.01 * volume:
        return None
    # what is left where two of them met, and the hair-thin steps at the skin
    body = None
    for rough in (3e-3, 1e-2, 2e-2):
        q = max(b.simplify(rough).decompose(), key=lambda q: q.volume(), default=None)
        if q is None or abs(q.volume() - b.volume()) > 1e-3 * volume:
            continue
        body = air.mesh_of(q, tol)
        if body is None:                          # as it is, if nothing but its shortest edges is wrong with it
            g = q.to_mesh64()
            body = Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))
            body = body if (body.twin >= 0).all() else None
        if body is not None:
            b = q
            break
    if body is None:
        return None
    cuts = []
    for n, lo, hi, c in together(found):
        u, v = frame(n)
        # out through the skin a little further, but into nothing else
        t = b.transform(np.c_[np.array([u, v, n]), np.zeros(3)].astype(float)).slice((lo + hi) / 2)
        c = c + (c.offset(0.3, md.JoinType.Miter) - t.offset(0.01, md.JoinType.Miter))
        L = []
        for p in c.simplify(0.01).to_polygons():
            p = np.asarray(p, float)
            if area2(p) < 0.05:
                continue
            E = loops.plainest(p, 0.03) if len(p) > 4 else None
            L.append(loops.Loop(E, p).tidy() if E else loops.Loop([dict(t="line", a=q, b=w) for q, w in zip(p, np.roll(p, -1, 0))], p))
        if L:
            cuts.append(dict(type="extrude", op="cut", plane=dict(n=n.tolist(), u=u.tolist(), v=v.tolist(), o=(n * lo).tolist(), offset=round(float(lo), 7)),
                             loops=L, dir=1, distance=round(float(hi - lo), 4), body=0, piece=0, name="Slit"))
    return body, cuts


def _crossing_gaps(found):
    """Two genuinely intersecting, non-parallel gap volumes."""
    if len(found) < 2:
        return False

    solids = {}

    def slab(i):
        if i not in solids:
            n, lo, hi, c = found[i]
            solids[i] = air.prism(c, n, lo, hi)
        return solids[i]

    for i in range(len(found)):
        a = found[i][0]

        for j in range(i):
            b = found[j][0]

            if abs(float(a @ b)) > 0.9999:
                continue

            A, B = slab(i), slab(j)

            x = np.asarray(A.bounding_box()).reshape(2, 3)
            y = np.asarray(B.bounding_box()).reshape(2, 3)

            if np.any(x[1] <= y[0]) or np.any(y[1] <= x[0]):
                continue

            q = A ^ B

            if (q.status() == md.Error.NoError and
                    not q.is_empty() and q.volume() > 1.e-8):
                return True

    return False


def _whole(body, m):
    """Without the scraps that stay where two filled slits meet: shells next to nothing in size that the part as it is
    does not have. With them it would no longer count as one body."""
    c = body.components()
    if c.max() == 0:
        return body
    T = body.V[body.F]
    v = np.bincount(c, np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])) / 6)
    least = (1e-3 if m.components().max() == 0 else 1e-7) * np.abs(v).max()
    keep = np.abs(v) > least
    if keep.all():
        return body
    F = body.F[keep[c]]
    used, F = np.unique(F, return_inverse=True)
    return Mesh(body.V[used], F.reshape(-1, 3))


def all_closed(m, tol):
    """The body with its slits filled in, and the cuts that make them again; None if there are none."""
    got = _all_closed(m, tol)
    return got and (_whole(got[0], m), got[1])


def _all_closed(m, tol):
    """Prefer exact repairs. Reserve slab repair for crossings."""
    found = gaps(m)

    if not found:
        return None

    got = closed(m, tol)

    if got is not None:
        body, records = got

        if body.volume >= m.volume - 1.e-6 * abs(m.volume):
            remaining = gaps(body)

            if not remaining or not _crossing_gaps(found):
                return body, features(records, body)

    if _crossing_gaps(found):
        return slabs(m, tol, found)

    return None


