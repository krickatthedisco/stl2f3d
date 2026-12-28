"""A short history for thin, approximately symmetric hull sections.

Find the uninterrupted parent skin before looking for the openings in it.
The two sides share one set of corresponding sketch corners.

pick 0: outer loft and an inward-offset copy cut from it
pick 1: outer loft and a native Shell

All dimensions are in millimetres.
"""

import copy
import threading
import time

import numpy as np

from . import hand, hollow, skins, verify
from .loops import Loop
from .mesh import area2, frame
from .overshoot import overshoot


trace = lambda *args: None

# Do not accumulate searches if a native geometry operation runs past
# the caller's deadline.
_worker = threading.BoundedSemaphore(1)


class _Expired(Exception):
    pass


def _check(end):
    if time.monotonic() >= end:
        raise _Expired()


def _unit(a):
    a = np.asarray(a, float)
    return a / max(float(np.linalg.norm(a)), 1e-12)


def _axes(m, only=None):
    """Choose an end-face axis and the transverse symmetry frame.

    Hull sections tend to have substantial planar mating faces near
    the two ends. The most frequent transverse face direction gives
    the vertical direction in the sketch.
    """
    N = np.asarray(m.N, float)
    W = np.asarray(m.area, float)
    V = np.asarray(m.V, float)
    F = np.asarray(m.F, int)
    C = V[F].mean(axis=1)

    # Include the world axes and strong measured plane directions.
    candidates = list(np.eye(3))

    j = np.argmax(np.abs(N), axis=1)
    signs = np.where(N[np.arange(len(N)), j] < 0, -1., 1.)
    Q = N * signs[:, None]

    keys, inv = np.unique(
        np.round(Q, 2), axis=0, return_inverse=True
    )
    weight = np.bincount(inv, weights=W)

    for k in np.argsort(-weight)[:18]:
        mask = inv == k
        a = _unit((Q[mask] * W[mask, None]).sum(axis=0))
        if not any(abs(float(a @ b)) > 0.99995 for b in candidates):
            candidates.append(a)

    if only is not None:
        candidates = [np.asarray(only, float)]

    best = None
    for a in candidates:
        z = V @ a
        lo, hi = float(z.min()), float(z.max())
        span = hi - lo
        if span < 1.0:
            continue

        q = C @ a
        parallel = np.abs(N @ a) > 0.99998
        left = float(W[parallel & (q < lo + 0.055 * span)].sum())
        right = float(W[parallel & (q > hi - 0.055 * span)].sum())

        # The forked end of a hull can have very little cap area.
        score = max(left, right) + 1.8 * min(left, right)

        # Prefer an exact world axis when supported by the same planes.
        if np.max(np.abs(a)) > 0.999999:
            score *= 1.04

        if best is None or score > best[0]:
            best = score, a

    if best is None:
        return None

    a = best[1].copy()
    if a[np.argmax(np.abs(a))] < 0:
        a = -a

    x, y = frame(a)
    transverse = np.abs(N @ a) < 0.035
    if transverse.sum() < 8:
        return None

    P = N[transverse]
    w = W[transverse]
    angle = np.arctan2(P @ y, P @ x) % np.pi
    bins = 360
    k = np.rint(angle * bins / np.pi).astype(int) % bins
    h = np.bincount(k, weights=w, minlength=bins)
    b = int(np.argmax(h + np.roll(h, 1) + np.roll(h, -1)))

    near = np.minimum((k - b) % bins, (b - k) % bins) <= 1
    g = 0.5 * np.arctan2(
        np.sum(w[near] * np.sin(2 * angle[near])),
        np.sum(w[near] * np.cos(2 * angle[near])),
    )

    v = _unit(np.cos(g) * x + np.sin(g) * y)
    u = _unit(np.cross(v, a))

    # Choose the wider of the two transverse dimensions as u.
    if np.ptp(V @ u) < np.ptp(V @ v):
        u, v = v, -u

    # Put the widest chine below the middle of the sketch.
    xx, yy = V @ u, V @ v
    mid = 0.5 * (xx.min() + xx.max())
    wide = np.abs(xx - mid) > 0.985 * np.max(np.abs(xx - mid))
    if np.median(yy[wide]) > 0.5 * (yy.min() + yy.max()):
        u, v = -u, -v
        xx = -xx

    centre = 0.5 * (xx.min() + xx.max())
    return a, u, v, float(centre)


def _ends(m, a):
    """The end of the main skin can precede a tongue or a locating boss."""
    V, F = m.V, m.F
    z = V @ a
    lo, hi = float(z.min()), float(z.max())
    span = hi - lo

    parallel = np.abs(m.N @ a) > 0.99998
    if not parallel.any():
        return lo, hi

    levels = V[F[parallel]].mean(axis=1) @ a
    weights = m.area[parallel]
    result = []

    for end, sign in ((lo, 1), (hi, -1)):
        depth = sign * (levels - end)
        take = (depth >= -0.005) & (depth < min(5.0, 0.04 * span))
        if not take.any():
            result.append(end)
            continue

        zz, ww = levels[take], weights[take]
        keys, inverse = np.unique(
            np.round(zz, 2), return_inverse=True
        )
        areas = np.bincount(inverse, weights=ww)
        score = areas * np.exp(-np.abs(keys - end) / 6.0)
        i = int(np.argmax(score))
        g = inverse == i
        candidate = float(np.average(zz[g], weights=ww[g]))

        # A tiny tip face is insufficient evidence for moving the end.
        if areas[i] > 0.0008 * m.diag ** 2:
            result.append(candidate)
        else:
            result.append(end)

    return tuple(result)


def _slice(T, z, centre):
    """All section segments, expressed in the centred sketch frame."""
    polys = T.slice(float(z)).to_polygons()
    starts, ends = [], []

    for p in polys:
        p = np.asarray(p, float).copy()
        if len(p) < 3:
            continue
        p[:, 0] -= centre
        starts.append(p)
        ends.append(np.roll(p, -1, axis=0))

    if not starts:
        return None
    A, B = np.vstack(starts), np.vstack(ends)
    keep = np.linalg.norm(B - A, axis=1) > 1e-7
    return A[keep], B[keep]


def _rays(section, heights, axis=1):
    """Intersections of transverse lines with all the section boundaries."""
    A, B = section
    heights = np.atleast_1d(np.asarray(heights, float))
    other = 1 - axis

    a = A[:, axis]
    b = B[:, axis]
    d = b - a
    r, j = np.nonzero(
        (a[None, :] > heights[:, None]) !=
        (b[None, :] > heights[:, None])
    )
    X = np.full((len(heights), len(A)), -np.inf)
    X[r, j] = (
        A[j, other]
        + (heights[r] - a[j]) / d[j] * (B[j, other] - A[j, other])
    )
    return X


def _outside(section, ys):
    """Average the two sides, ignoring apertures on just one side."""
    X = _rays(section, ys)
    right = X.max(axis=1)
    left = -np.where(np.isfinite(X), X, np.inf).min(axis=1)
    return np.where(
        np.isfinite(right) & np.isfinite(left),
        0.5 * (right + left),
        np.nan,
    )


def _roof(section, xs):
    xs = np.asarray(xs, float)
    top = _rays(section, np.r_[xs, -xs], axis=0).max(axis=1)
    top[~np.isfinite(top)] = np.nan
    n = len(xs)
    return 0.5 * (top[:n] + top[n:])


def _measure(section):
    """Locate the chine and upper ledge, independent of the lower cutout."""
    A, B = section
    x, y = A.T
    r = int(np.argmax(x))
    l = int(np.argmin(x))
    width = float((x[r] - x[l]) / 2)
    chine = float((y[r] + y[l]) / 2)

    if width < 5 or np.ptp(y) < 0.15 * width:
        return None

    D = B - A
    U = np.abs(A[:, 0])
    V = np.abs(B[:, 0])

    horizontal = (
        (np.minimum(U, V) > 0.55 * width)
        & (np.maximum(U, V) < 0.96 * width)
        & (y > chine + 0.22 * width)
        & (np.abs(D[:, 1]) < 0.025 * np.abs(D[:, 0]))
        & (np.abs(D[:, 0]) > 0.08)
    )

    if not horizontal.any():
        return None

    # The uppermost horizontal ledge is the outside of the shoulder.
    level = float(np.max(y[horizontal]))
    ledge = horizontal & (np.abs(y - level) < 0.16)
    if np.sum(np.abs(D[ledge, 0])) < 0.012 * width:
        return None

    level = float(np.average(
        0.5 * (A[ledge, 1] + B[ledge, 1]),
        weights=np.abs(D[ledge, 0]),
    ))

    if not 0.25 * width < level - chine < 0.85 * width:
        return None

    # A wide region of the roof survives the central sloping cut.
    xroof = width * np.array([0.24, 0.33, 0.43, 0.53, 0.61])
    yroof = _roof(section, xroof)
    if not np.isfinite(yroof).all():
        return None
    if yroof[-1] <= level + 0.1:
        return None

    # Find the true sharp corner behind small edge rounds.
    s = np.array([0.65, 1.2, 2.0, 3.0])
    q = _outside(section, level - s)
    if not np.isfinite(q).all():
        return None

    shoulder = float(np.polyval(np.polyfit(s, q, 2), 0.0))
    slope, intercept = np.polyfit(xroof[-3:], yroof[-3:], 1)
    if slope > -0.035:
        return None

    roof_end = float((level - intercept) / slope)
    if not 0.48 * width < roof_end < shoulder - 0.4:
        return None

    lower = float(y.min())
    return dict(
        width=width, chine=chine, level=level,
        shoulder=shoulder, roof_end=roof_end,
        lower=lower, roof_x=xroof, roof_y=yroof,
    )


def _thickness(sections, measurements, zs):
    """Measure normal thickness, with the slope along z included."""
    found = []
    for k in range(1, len(zs) - 1):
        q = measurements[k]
        if q is None or any(
            sections[j] is None for j in (k - 1, k, k + 1)
        ):
            continue

        v = q["chine"] + (
            q["level"] - q["chine"]
        ) * np.linspace(0.48, 0.84, 14)

        X = _rays(sections[k], v)
        if X.shape[1] < 2:
            continue

        pair = np.partition(X, -2, axis=1)[:, -2:]
        pair.sort(axis=1)
        with np.errstate(invalid="ignore"):
            gap = pair[:, 1] - pair[:, 0]

        dv = (
            _outside(sections[k], v + 0.3)
            - _outside(sections[k], v - 0.3)
        ) / 0.6
        dz = (
            _outside(sections[k + 1], v)
            - _outside(sections[k - 1], v)
        ) / (zs[k + 1] - zs[k - 1])

        d = gap / np.sqrt(1 + dv * dv + dz * dz)
        found.extend(d[
            np.isfinite(d) & (d > 0.35) & (d < 0.10 * q["width"])
        ].tolist())

    if len(found) < 20:
        return None

    d = np.asarray(found)
    edges = np.arange(0.3, float(d.max()) + 0.081, 0.04)
    hist, edges = np.histogram(d, edges)
    if not len(hist):
        return None

    k = int(np.argmax(hist))
    centre = edges[k] + 0.02
    good = d[np.abs(d - centre) < 0.075]
    if len(good) < max(12, 0.12 * len(d)):
        return None

    t = float(np.median(good))
    for digits, delta in ((1, 0.03), (2, 0.006)):
        if abs(t - round(t, digits)) < delta:
            return round(t, digits)
    return round(t, 4)


def _profile(section, q, floor):
    """One half of the uninterrupted parent, from the bottom to the crown.

    The same five chains are present in every section. The first two
    chains are straight, followed by the side, ledge and roof.
    """
    w, c = q["width"], q["chine"]
    top, shoulder = q["level"], q["shoulder"]
    toe = q["roof_end"]

    # Fit the lower flank above any interruption of the lower rail.
    ys = c - np.array([1., 2., 3.5, 5.])
    xs = _outside(section, ys)
    if not np.isfinite(xs).all():
        return None

    slope = float(np.median((w - xs) / (c - ys)))
    if not 0.05 < slope < 2.0:
        return None

    bottom = w - slope * (c - floor)

    # Nine fit points on the changing side, irrespective of how many
    # STL facets the exporter happened to use there.
    ys = np.linspace(c, top, 9)
    xs = _outside(section, ys[1:-1])
    if not np.isfinite(xs).all():
        return None
    side = np.c_[np.r_[w, xs, shoulder], ys]

    # Reconstruct the parent apex behind a sloping crown cut.
    rx, ry = q["roof_x"], q["roof_y"]
    apex = float(np.polyval(np.polyfit(rx[:3], ry[:3], 1), 0.0))
    actual = _roof(section, np.array([0.01 * w]))[0]

    # With an intact crown the measured side near its centre is better
    # evidence than extrapolating the outer half of a curved roof.
    if np.isfinite(actual) and abs(actual - apex) < 0.35:
        gradient = float((ry[1] - ry[0]) / (rx[1] - rx[0]))
        apex = float(actual - gradient * 0.01 * w)

    roof = np.vstack([
        [toe, top],
        np.c_[rx[::-1], ry[::-1]],
        [0., apex],
    ])

    return [
        np.array([[0., floor], [bottom, floor]]),
        np.array([[bottom, floor], [w, c]]),
        side,
        np.array([[shoulder, top], [toe, top]]),
        roof,
    ]


def _mirror(half):
    return half + [
        p[::-1] * np.array([-1., 1.]) for p in reversed(half)
    ]


def _loop(chains, centre):
    """Build corresponding Loop entities in the actual world sketch frame."""
    shift = np.array([centre, 0.])
    ents = []
    for chain in chains:
        P = np.asarray(chain, float) + shift
        if len(P) == 2:
            e = dict(t="line", a=P[0].copy(), b=P[-1].copy())
        else:
            e = dict(
                t="spline", a=P[0].copy(), b=P[-1].copy(),
                pts=P.copy(),
            )
        ents.append(e)

    # Merge the two halves of the bottom into one line. The seam is
    # then at a real corner, identical on every section.
    ents[0]["a"] = ents[-1]["a"].copy()
    ents.pop()

    q = Loop(ents, None)
    q.raw = q.polygon(0.05)
    if not np.isfinite(q.raw).all() or area2(q.raw) <= 0:
        raise ValueError("invalid hull outline")
    return q


def _offset(chains, t):
    """Inward copy of the sketch, with mitred corresponding corners.

    Each spline keeps the same number of fit points. Offset its smooth
    samples along their local normals and intersect adjacent supports at
    the corners.
    """
    result, tangents = [], []

    for P in chains:
        P = np.asarray(P, float)
        s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(P, axis=0),
                                              axis=1))]
        if np.min(np.diff(s)) < 1e-7:
            raise ValueError("collapsed sketch edge")

        if len(P) == 2:
            D = np.tile(_unit(P[1] - P[0]), (2, 1))
        else:
            from scipy.interpolate import CubicSpline
            D = CubicSpline(s, P, axis=0)(s, 1)
            D /= np.maximum(np.linalg.norm(D, axis=1), 1e-12)[:, None]

        normal = np.c_[-D[:, 1], D[:, 0]]
        result.append(P + t * normal)
        tangents.append(D)

    for i in range(len(result)):
        j = (i + 1) % len(result)
        p, q = result[i][-1], result[j][0]
        a, b = tangents[i][-1], tangents[j][0]
        M = np.column_stack((a, -b))

        if abs(np.linalg.det(M)) < 1e-5:
            corner = (p + q) / 2
        else:
            corner = p + a * np.linalg.solve(M, q - p)[0]

        if np.linalg.norm(corner - chains[i][-1]) > 5 * t:
            raise ValueError("offset corner runs away")

        result[i][-1] = corner
        result[j][0] = corner

    return result


def _choose(zs, loops, end):
    """Start at three sections. Add the worst free station, at most five.

    Measure against the sketch the verifier will actually use, including
    its spline reconstruction and corner correspondence.
    """
    M = skins.in_step(loops)
    if M is None or not np.isfinite(M).all():
        return None

    indices = [0, len(zs) // 2, len(zs) - 1]
    best = None
    span = zs[-1] - zs[0]

    while True:
        _check(end)
        B = skins.blend(zs[indices], M[indices], zs)

        # Symmetric outline distance. Tangential motion along a line
        # must not be mistaken for a new shape.
        err = np.maximum(skins.drift(B, M), skins.drift(M, B))
        worst = float(np.max(err))

        trace("hull sections", len(indices),
              [round(float(zs[k]), 3) for k in indices],
              "maximum outline error", round(worst, 4))

        if best is None or worst < best[0]:
            best = worst, indices.copy()

        if worst <= 0.095 or len(indices) >= 5:
            break

        free = (
            np.min(np.abs(zs[:, None] - zs[indices]), axis=1)
            > max(0.4, 0.07 * span)
        )
        if not free.any():
            break

        k = int(np.argmax(np.where(free, err, -1.)))
        indices = sorted(indices + [k])

    return best


def _loft(zs, loops, a, u, v, op):
    def plane(z):
        return dict(
            n=a.tolist(), u=u.tolist(), v=v.tolist(),
            o=(a * z).tolist(), offset=float(z),
        )

    f = dict(
        type="loft", op=op, body=0, piece=0, dir=1,
        distance=float(zs[-1] - zs[0]),
        plane=plane(zs[0]), loops=[loops[0]],
        plane2=plane(zs[-1]), loops2=[loops[-1]],
        mids=[
            dict(plane=plane(z), loops=[q])
            for z, q in zip(zs[1:-1], loops[1:-1])
        ],
    )
    return f


def _find_axes(h, end):
    """The frame in which most slices look like a hull. The biggest flat faces alone can point the wrong way."""
    best = None
    for only in [None] + list(np.eye(3)):
        _check(end)
        got = _axes(h.m, only)
        if got is None:
            continue
        a, u, v, centre = got
        lo, hi = _ends(h.m, a)
        T = h.b.transform(np.c_[np.array([u, v, a]), np.zeros(3)].astype(float))
        n = 0
        for z in lo + (hi - lo) * np.linspace(0.08, 0.92, 13):
            s = _slice(T, z, centre)
            n += s is not None and _measure(s) is not None
        trace("  axis", a.round(3).tolist(), "slices that fit", n)
        if best is None or n > best[0]:
            best = n, got
    return best[1] if best and best[0] >= 4 else None


def _skin(h, end):
    m = h.m
    axes = _find_axes(h, end)
    if axes is None:
        return None
    a, u, v, centre = axes
    lo, hi = _ends(m, a)
    span = hi - lo

    if span < 5.0:
        return None

    T = h.b.transform(
        np.c_[np.array([u, v, a]), np.zeros(3)].astype(float)
    )
    eps = min(0.04, 0.001 * span)
    zs = np.linspace(lo + eps, hi - eps, 51)

    sections, measurements = [], []
    for z in zs:
        _check(end)
        s = _slice(T, z, centre)
        sections.append(s)
        measurements.append(None if s is None else _measure(s))

    valid = [i for i, q in enumerate(measurements) if q is not None]
    if len(valid) < 12:
        return None

    t = _thickness(sections, measurements, zs)
    if t is None or t < 0.35:
        return None

    # The widest point normally stays at nearly the same level even
    # when the width itself changes. A split arm loses that chine.
    chine = float(np.median([measurements[i]["chine"] for i in valid]))
    width = float(np.median([measurements[i]["width"] for i in valid]))
    valid = [
        i for i in valid
        if abs(measurements[i]["chine"] - chine) < 0.04 * width
    ]
    if len(valid) < 12 or t > 0.10 * width:
        return None

    # Reject a disappearing shoulder in the forked portion.
    shoulder_levels = np.array([
        measurements[i]["level"] for i in valid
    ])
    top = float(np.percentile(shoulder_levels, 75))
    changing = np.ptp(shoulder_levels) > 0.10 * width
    if changing:
        valid = [
            i for i in valid
            if measurements[i]["level"] > top - 0.065 * width
        ]

    floors = np.array([measurements[i]["lower"] for i in valid])
    low = float(np.percentile(floors, 10))

    observed = {}
    for i in valid:
        _check(end)
        q = measurements[i]
        floor = q["lower"]
        if floor > low + 0.025 * width:
            floor = low

        half = _profile(sections[i], q, floor)
        if half is not None:
            observed[i] = half

    if len(observed) < 12:
        return None

    good = np.array(sorted(observed), int)

    # One end may be forked. Extend the continuous parent through
    # that portion; the missing material belongs to subsequent cuts.
    if good[-1] - good[0] < 0.32 * (len(zs) - 1):
        return None

    # Fit each corresponding point through the observations. Fill
    # internal omissions by interpolation. At the fork use the last
    # intact section, with a small translation measured on the
    # surviving outer side.
    full = []
    for i in range(len(zs)):
        if i in observed:
            half = [p.copy() for p in observed[i]]
        elif good[0] < i < good[-1]:
            j = int(np.searchsorted(good, i))
            l, r = good[j - 1], good[j]
            w = (zs[i] - zs[l]) / (zs[r] - zs[l])
            half = [
                (1 - w) * p + w * q
                for p, q in zip(observed[l], observed[r])
            ]
        else:
            k = int(good[0] if i < good[0] else good[-1])
            half = [p.copy() for p in observed[k]]
            if sections[i] is not None:
                levels = chine + width * np.array(
                    [0.21, 0.24, 0.27, 0.30]
                )
                delta = (
                    _outside(sections[i], levels)
                    - _outside(sections[k], levels)
                )
                delta = delta[np.isfinite(delta)]
                delta = delta[np.abs(delta) < 0.01 * width]

                if len(delta) >= 2:
                    dx = float(np.median(delta))
                    for P in half:
                        P[:, 0] += dx * np.clip(
                            P[:, 0] / (0.65 * width), 0, 1
                        )

        full.append(_mirror(half))

    loops = [_loop(P, centre) for P in full]
    got = _choose(zs, loops, end)
    if got is None:
        return None

    err, chosen = got
    heights = zs[chosen].copy()
    heights[0], heights[-1] = lo, hi

    trace("hull axis", a.tolist(), "wall", t,
          "span", round(span, 3), "observed", len(observed),
          "sections", len(chosen), "drift", round(err, 4))

    outer = _loft(
        heights, [loops[i] for i in chosen], a, u, v, "new"
    )
    return (
        outer, heights, [full[i] for i in chosen],
        centre, t, a, u, v,
    )


class _HullHand(hand.Hand):
    """Grow an already hollow base, without shelling it a second time."""

    def shell(self, H, hit, base):
        return None

    def lofted(self, a, gap, b=None):
        # The parent is the only loft fitted by the skin search.
        # Leave residuals to the straight-bar and hole search.
        return None

    def steps(self, H, hit, only=None):
        if time.time() >= self.until:
            return None
        return super().steps(H, hit, only)


def _base(h, skin, pick, end):
    outer, heights, profiles, centre, t, a, u, v = skin
    _check(end)
    bodies = verify.simulate([outer], 1)
    if not bodies or bodies[0].is_empty():
        return None

    H = bodies[0]
    _check(end)
    opens = h.open_ends(H, [outer], t)
    if not opens:
        return None

    if pick == 1:
        n = np.asarray(opens[0][1], float)
        if any(abs(abs(q @ n) - 1) > 1e-6 for _, q in opens):
            return None

        wall = dict(
            type="shell", op="shell", thickness=float(t),
            open_faces=[np.asarray(p, float).tolist() for p, _ in opens],
            normal=n.tolist(),
            general=[int(round(q @ n)) for _, q in opens],
            body=0, piece=0,
        )

        _check(end)
        G = H - hollow.within(H, t, opens)

    else:
        inner = [_loop(_offset(P, t), centre) for P in profiles]
        cut_z = heights.copy()

        low_open = any(float(q @ a) < -0.9 for _, q in opens)
        high_open = any(float(q @ a) > 0.9 for _, q in opens)

        # A slight overrun prevents coincident end faces.
        cut_z[0] += -0.04 if low_open else t
        cut_z[-1] += 0.04 if high_open else -t
        if np.any(np.diff(cut_z) <= 0):
            return None

        wall = _loft(cut_z, inner, a, u, v, "cut")
        _check(end)
        bodies = verify.simulate([outer, wall], 1)
        if not bodies:
            return None
        G = bodies[0]

    _check(end)
    if G.is_empty() or G.volume() <= 0:
        return None

    ratio = G.volume() / max(H.volume(), 1e-9)
    if not 0.005 < ratio < 0.80:
        return None

    hit = h.far(h.P, G, hand.NEAR) < hand.NEAR
    trace("hull base", pick, "right", round(100 * hit.mean(), 2),
          "open ends", len(opens))
    return [outer, wall], G, hit


# ----------------------------------------------------------------------
# Direct recognition of deck structures and end fittings.
#
# Insert before _finish() in tube_hull.py.
#
# Uses imports already present in tube_hull.py, plus local imports below.
#
# flanges_and_deck(h, skin, H, hit) -> (additional features, H, hit)
# ----------------------------------------------------------------------


def _fd_plane(n, u, v, z):
    n = np.asarray(n, float)
    return dict(
        n=n.tolist(),
        u=np.asarray(u, float).tolist(),
        v=np.asarray(v, float).tolist(),
        o=(float(z) * n).tolist(),
        offset=float(z),
    )


def _fd_polygon(P):
    """An ordinary straight-sided Loop, with positive sketch winding."""
    P = np.asarray(P, float)
    if len(P) > 1 and np.linalg.norm(P[0] - P[-1]) < 1e-7:
        P = P[:-1]

    if len(P) < 3:
        raise ValueError("short outline")

    keep = np.linalg.norm(P - np.roll(P, 1, axis=0), axis=1) > 1e-6
    P = P[keep]

    if len(P) < 3 or abs(area2(P)) < 1e-5:
        raise ValueError("empty outline")

    if area2(P) < 0:
        P = P[::-1].copy()

    return Loop([
        dict(t="line", a=p.copy(), b=q.copy())
        for p, q in zip(P, np.roll(P, -1, axis=0))
    ], P.copy())


def _fd_clean_loop(P, err=0.035):
    """Fit a measured section without turning each STL edge into a line."""
    from . import loops as L2

    P = np.asarray(P, float)
    P = P[np.linalg.norm(P - np.roll(P, 1, axis=0), axis=1) > 1e-6]

    if len(P) < 3:
        raise ValueError("short outline")

    if area2(P) < 0:
        P = P[::-1].copy()

    try:
        if len(P) <= 125:
            E = L2.plainest(P, err)
        else:
            d = np.roll(P, -1, axis=0) - P
            angle = np.arctan2(d[:, 1], d[:, 0])
            turn = np.abs(
                (angle - np.roll(angle, 1) + np.pi)
                % (2 * np.pi) - np.pi
            )
            k = int(np.argmax(turn))
            Q = np.roll(P, -k, axis=0)
            E = L2.free_ents(np.vstack([Q, Q[:1]]), err / 3, True)

        if E:
            q = Loop(E, P.copy()).tidy()
            R = q.polygon(0.05)

            if (
                len(R) >= 3
                and area2(R) > 0
                and np.isfinite(R).all()
                and skins.gap(P, R).max() < max(0.085, 2.5 * err)
                and skins.gap(R, P).max() < max(0.085, 2.5 * err)
            ):
                return q
    except Exception:
        pass

    return _fd_polygon(P)


def _fd_extrude(q, n, u, v, z0, z1, op):
    if abs(z1 - z0) < 0.015:
        raise ValueError("short extrusion")

    return dict(
        type="extrude",
        op=op,
        loops=[q],
        plane=_fd_plane(n, u, v, z0),
        dir=1 if z1 > z0 else -1,
        distance=float(abs(z1 - z0)),
        body=0,
        piece=0,
    )


def _fd_loft(q0, q1, n, u, v, z0, z1, op):
    if z1 < z0:
        q0, q1 = q1, q0
        z0, z1 = z1, z0

    if z1 - z0 < 0.015:
        raise ValueError("short loft")

    # Keeping mids, even when empty, makes verify use blended().
    # Its end faces are triangulated instead of closed by a fan.
    return _loft(
        np.array([z0, z1], float),
        [q0, q1],
        n, u, v, op,
    )


def _fd_section_body(b, n, u, v):
    return b.transform(
        np.c_[np.array([u, v, n]), np.zeros(3)].astype(float)
    )


def _fd_loops(cs, minimum=1.0):
    """Signed boundaries, in descending order of enclosed area."""
    out = []
    for P in cs.to_polygons():
        P = np.asarray(P, float)
        if len(P) < 3:
            continue
        a = area2(P)
        if abs(a) >= minimum:
            out.append((float(a), P))

    return sorted(out, key=lambda x: -abs(x[0]))


def _fd_disk(P):
    import manifold3d as md

    P = np.asarray(P, float)
    return md.CrossSection([P if area2(P) > 0 else P[::-1]])


def _fd_largest(cs):
    rings = _fd_loops(cs)
    return next((P for a, P in rings if a > 0), None)


def _fd_cavity(cs):
    """Opening behind a flange, excluding a concentric gasket groove."""
    rings = _fd_loops(cs)

    if not rings:
        return None

    scale = abs(rings[0][0])
    holes = [
        P for a, P in rings
        if a < 0 and abs(a) > 0.24 * scale
    ]

    if not holes:
        return None

    # On a grooved end, the large outer negative loop is the outside
    # of the gasket recess. The smaller large hole is the actual bore.
    P = min(holes, key=lambda p: abs(area2(p)))
    return P[::-1].copy() if area2(P) < 0 else P.copy()


def _fd_apply(h, H, hit, features, label, min_gain=0.001):
    """Score one complete construction, including any temporary fill."""
    if not features or time.time() >= h.until:
        return None

    try:
        bodies = verify.simulate(features, 1, start=[H])
        if not bodies:
            return None

        G = bodies[0]
        if G.is_empty():
            return None

        volume = float(G.volume())
        if not np.isfinite(volume) or volume <= 0:
            return None

        if time.time() >= h.until:
            return None

        d = h.far(h.P, G)
        now = d < hand.NEAR

        gained = int((now & ~hit).sum())
        lost = int((hit & ~now).sum())
        gain = float(now.mean() - hit.mean())

        trace(
            "  direct", label,
            "features", len(features),
            "gained", gained, "lost", lost,
            "right", round(100 * float(now.mean()), 2),
            "volume", round(volume, 2)
        )

        if gain < min_gain:
            return None

        # Reject a construction that gains points by adding a large
        # amount of unrelated material, e.g. a failed opening cut.
        if volume > 2.5 * max(abs(float(h.m.volume)), H.volume()):
            return None

        return features, G, now

    except Exception as exc:
        trace("  direct failed", label, type(exc).__name__, str(exc))
        return None


def _fd_planes(m, a, u, v, centre):
    """Large plane patches in centred local coordinates.

    Each result is (area, normal, plane offset, lower box, upper box).
    Coordinates of the local frame are (u - centre, v, z).
    """
    M = np.array([u, v, a], float)
    V = np.asarray(m.V, float) @ M.T
    V[:, 0] -= centre
    F = np.asarray(m.F, int)
    N = np.asarray(m.N, float) @ M.T
    C = V[F].mean(axis=1)
    W = np.asarray(m.area, float)

    result = []
    direction = np.round(N, 3)
    keys, inverse = np.unique(direction, axis=0, return_inverse=True)
    weight = np.bincount(inverse, weights=W)

    for k in np.argsort(-weight)[:100]:
        if weight[k] < max(5.0, 0.00015 * W.sum()):
            break

        indices = np.nonzero(inverse == k)[0]
        n = _unit((N[indices] * W[indices, None]).sum(axis=0))
        d = C[indices] @ n

        levels = np.rint(d / 0.04).astype(int)
        unique, bins = np.unique(levels, return_inverse=True)

        for j in range(len(unique)):
            idx = indices[bins == j]
            area = float(W[idx].sum())
            if area < max(4.0, 0.00012 * W.sum()):
                continue

            P = V[F[idx]].reshape(-1, 3)
            offset = float(np.average(C[idx] @ n, weights=W[idx]))

            result.append((
                area, n, offset, P.min(axis=0), P.max(axis=0)
            ))

    return sorted(result, key=lambda p: -p[0])


def _fd_deck(h, skin, planes):
    """Find a broad plate followed by two webs and an inclined wall.

    The proposed join includes its interior. The proposed cut opens it
    to the underside. They must be evaluated together.
    """
    outer, heights, profiles, centre, wall, a, u, v = skin
    lo, hi = float(heights[0]), float(heights[-1])
    length = hi - lo
    width = float(np.ptp(h.m.V @ u))

    upper = [
        p for p in planes
        if p[1][1] > 0.99995
        and p[4][0] - p[3][0] > 0.45 * width
        and p[4][2] - p[3][2] > 0.25 * length
    ]
    lower = [
        p for p in planes
        if p[1][1] < -0.99995
        and p[4][0] - p[3][0] > 0.45 * width
        and p[4][2] - p[3][2] > 0.25 * length
    ]

    pairs = []
    for p in upper:
        for q in lower:
            top = p[2] / p[1][1]
            bottom = q[2] / q[1][1]
            thick = top - bottom
            overlap = min(p[4][2], q[4][2]) - max(p[3][2], q[3][2])

            if (
                0.5 * wall < thick < 3.0 * wall
                and overlap > 0.20 * length
            ):
                pairs.append((min(p[0], q[0]), top, bottom, p, q))

    if not pairs:
        return None

    _, top, bottom, p, q = max(pairs, key=lambda x: x[0])
    thick = top - bottom

    # Snap a well-established plate thickness to a human dimension.
    if abs(thick - round(thick, 2)) < 0.008:
        thick = round(thick, 2)
        bottom = top - thick

    trace("  deck levels", round(bottom, 4), round(top, 4))

    # Find the positive-side outer and inner limits of the two webs.
    # Both signs of the normal are important. A mirrored pair should
    # give the same positive half-width.
    straight = []
    inclined = []

    for area, n, d, low, high in planes:
        if (
            abs(n[1]) > 0.002
            or abs(n[0]) < 0.80
            or high[1] - low[1] < 2 * wall
            or area < 0.001 * width * length
        ):
            continue

        side = 1.0 if (low[0] + high[0]) > 0 else -1.0
        if min(abs(low[0]), abs(high[0])) < 0.22 * width:
            continue

        intercept = side * d / n[0]
        slope = -side * n[2] / n[0]
        outward = side * n[0] > 0

        row = (
            area, outward, intercept, slope,
            float(low[2]), float(high[2])
        )

        if abs(slope) < 0.006:
            straight.append(row)
        elif 0.035 < slope < 0.75:
            inclined.append(row)

    def pair(rows, angled):
        best = None
        for x in rows:
            for y in rows:
                if not x[1] or y[1]:
                    continue
                if abs(x[3] - y[3]) > 0.012:
                    continue

                s = 0.5 * (x[3] + y[3])
                t = (x[2] - y[2]) / np.hypot(1.0, s)

                if not 0.55 * thick < t < 1.65 * thick:
                    continue

                share = min(x[5], y[5]) - max(x[4], y[4])
                if share < 0.08 * length:
                    continue

                score = min(x[0], y[0]) / (
                    1 + abs(t - thick) + 10 * abs(x[3] - y[3])
                )

                if best is None or score > best[0]:
                    best = score, x, y

        return best

    flat = pair(straight, False)
    lean = pair(inclined, True)

    if flat is None or lean is None:
        return None

    xo, xi = flat[1][2], flat[2][2]
    bo, bi = lean[1][2], lean[2][2]
    slope = 0.5 * (lean[1][3] + lean[2][3])

    zo = (xo - bo) / slope
    zi = (xi - bi) / slope

    if not (
        lo < zo < hi and lo < zi < hi
        and 0.20 * width < xi < xo < 0.50 * width
    ):
        return None

    # The sloping bulkhead has two opposing measured planes.
    candidates = []
    for x in planes:
        n = x[1]
        if (
            abs(n[0]) > 0.01 or n[1] < 0.12 or n[2] < 0.5
            or x[4][0] - x[3][0] < 0.35 * width
        ):
            continue

        for y in planes:
            if float(n @ y[1]) > -0.9998:
                continue
            separation = x[2] + y[2]
            if not 0.5 * thick < separation < 2.2 * thick:
                continue

            candidates.append((
                min(x[0], y[0]), n,
                float(-y[2]), float(x[2])
            ))

    if not candidates:
        return None

    _, normal, back, front = max(candidates, key=lambda x: x[0])
    if front <= back:
        return None

    floor = float((h.m.V @ v).min())
    start_join = floor + min(0.5 * wall, 0.4 * thick)
    start_cut = floor - max(wall, 1.0)

    def outline(y, b, x, bend, level, far):
        z = (level - normal[1] * y) / normal[2]
        if not lo - 0.1 * length < z < bend - 0.1:
            raise ValueError("bulkhead beyond web shoulder")

        at = b + slope * z
        if not 0 < at <= x:
            raise ValueError("bad web intersection")

        # The plane normal is v. Since u cross (-a) = v, the
        # second coordinate of this sketch is minus world z.
        P = np.array([
            [-at, z],
            [at, z],
            [x, bend],
            [x, far],
            [-x, far],
            [-x, bend],
        ], float)
        P[:, 0] += centre
        P[:, 1] *= -1
        return _fd_polygon(P)

    join = _fd_loft(
        outline(start_join, bo, xo, zo, back, hi),
        outline(top, bo, xo, zo, back, hi),
        v, u, -a, start_join, top, "join",
    )

    cut = _fd_loft(
        outline(start_cut, bi, xi, zi, front, hi + 0.5),
        outline(bottom, bi, xi, zi, front, hi + 0.5),
        v, u, -a, start_cut, bottom, "cut",
    )

    trace(
        "  deck web",
        "outside", round(bo, 3), round(slope, 6), round(xo, 3),
        "inside", round(bi, 3), round(slope, 6), round(xi, 3),
        "bulkhead", round(back, 3), round(front, 3),
    )

    return [join, cut]


def _fd_plate(h, skin, H, planes):
    """Fallback for a broad simple plate without a recessed surround.

    Intersect sections just inside both faces and at the middle. Only
    material consistently present at all three stations may be added.
    """
    import manifold3d as md
    from .mesh import frame

    _, heights, profiles, centre, wall, a, u, v = skin
    length = float(heights[-1] - heights[0])
    width = float(np.ptp(h.m.V @ u))

    candidates = []
    for axis, local_index in ((v, 1), (a, 2)):
        positive = [
            p for p in planes if p[1][local_index] > 0.99997
        ]
        negative = [
            p for p in planes if p[1][local_index] < -0.99997
        ]

        for p in positive:
            for q in negative:
                hi = p[2] / p[1][local_index]
                lo = q[2] / q[1][local_index]

                if not 0.5 * wall < hi - lo < 3.0 * wall:
                    continue
                if min(p[0], q[0]) < 0.025 * width * length:
                    continue

                candidates.append((min(p[0], q[0]), axis, lo, hi))

    for _, axis, lo, hi in sorted(
        candidates, key=lambda x: -x[0]
    )[:3]:
        if time.time() >= h.until:
            return None

        x, y = frame(axis)
        T = _fd_section_body(h.b, axis, x, y)
        U = _fd_section_body(H, axis, x, y)
        eps = min(0.08, 0.08 * (hi - lo))
        mid = 0.5 * (lo + hi)

        common = (
            T.slice(float(lo + eps))
            ^ T.slice(float(mid))
            ^ T.slice(float(hi - eps))
        )
        if common.is_empty():
            continue

        missing = common - U.slice(float(mid))
        if missing.is_empty():
            continue

        pieces = [
            p for p in missing.decompose()
            if p.area() > 0.01 * width * length
        ]
        if not pieces:
            continue

        p = max(pieces, key=lambda x: x.area())
        grown = p.offset(0.15, md.JoinType.Miter, 3.0)
        p = (grown ^ common).simplify(0.035)
        rings = _fd_loops(p)

        if not rings or len(rings) > 4:
            continue

        fs = []
        for area, P in rings:
            op = "join" if area > 0 else "cut"
            fs.append(_fd_extrude(
                _fd_clean_loop(P), axis, x, y, lo, hi, op
            ))

        if fs:
            return fs

    return None


def _fd_corresponding(P, Q, err=0.065):
    """Two closed outlines with the same ordered straight entities.

    Match the extreme chine on each side, then share normalised
    arclength within each of the two half-perimeters. Keep a vertex
    wherever either outline needs it.
    """
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)

    def halves(X):
        X = X[
            np.linalg.norm(X - np.roll(X, 1, axis=0), axis=1) > 1e-6
        ]
        if area2(X) < 0:
            X = X[::-1]

        X = np.roll(X, -int(np.argmax(X[:, 0])), axis=0)
        k = int(np.argmin(X[:, 0]))
        if k < 2 or len(X) - k < 2:
            raise ValueError("cannot match opposite chines")

        return X[:k + 1], np.vstack([X[k:], X[:1]])

    def parametrise(X):
        s = np.r_[0., np.cumsum(np.linalg.norm(
            np.diff(X, axis=0), axis=1
        ))]
        if s[-1] < 1e-5:
            raise ValueError("short perimeter")
        return s / s[-1]

    pairs = []
    for A, B in zip(halves(P), halves(Q)):
        sa, sb = parametrise(A), parametrise(B)
        t = np.unique(np.r_[sa, sb])

        def interpolate(X, s):
            return np.column_stack([
                np.interp(t, s, X[:, j]) for j in range(2)
            ])

        a = interpolate(A, sa)
        b = interpolate(B, sb)

        keep = {0, len(t) - 1}
        todo = [(0, len(t) - 1)]

        while todo:
            i, j = todo.pop()
            if j <= i + 1:
                continue

            errors = []
            for X in (a, b):
                d = X[j] - X[i]
                w = X[i + 1:j] - X[i]
                f = np.clip(
                    (w @ d) / max(float(d @ d), 1e-15), 0, 1
                )
                errors.append(np.linalg.norm(
                    w - f[:, None] * d, axis=1
                ))

            e = np.maximum(errors[0], errors[1])
            k = int(np.argmax(e))
            if e[k] > err:
                k += i + 1
                keep.add(k)
                todo.extend([(i, k), (k, j)])

        indices = sorted(keep)[:-1]
        pairs.append((a[indices], b[indices]))

    A = np.vstack([p[0] for p in pairs])
    B = np.vstack([p[1] for p in pairs])

    # Avoid a microscopic edge in just one of the two sketches.
    good = (
        (np.linalg.norm(A - np.roll(A, 1, axis=0), axis=1) > 0.01)
        & (np.linalg.norm(B - np.roll(B, 1, axis=0), axis=1) > 0.01)
    )
    A, B = A[good], B[good]

    if not 4 <= len(A) <= 150:
        return None

    return _fd_polygon(A), _fd_polygon(B)


def _fd_ring_extrusions(cs, centre, n, u, v, z0, z1, op):
    """An annulus as two C-shaped profiles.

    verify.prism unions all loops in one extrusion. Splitting the
    profile keeps the hole open in both verify and Fusion.
    """
    import manifold3d as md

    rings = _fd_loops(cs, 0.2)
    if not rings:
        return []

    P = np.vstack([p for _, p in rings])
    x0, y0 = P.min(axis=0) - 1
    x1, y1 = P.max(axis=0) + 1

    result = []
    for l, r in ((x0, centre + 0.015), (centre - 0.015, x1)):
        box = md.CrossSection([np.array([
            [l, y0], [r, y0], [r, y1], [l, y1]
        ], float)])
        half = (cs ^ box).simplify(0.025)

        for c in half.decompose():
            if c.area() < 0.5:
                continue

            loops = _fd_loops(c, 0.05)
            if len(loops) != 1 or loops[0][0] <= 0:
                return []

            q = _fd_clean_loop(loops[0][1], 0.025)
            result.append(_fd_extrude(q, n, u, v, z0, z1, op))

    if len(result) > 6:
        return []

    return result


def _fd_end_measure(T, end, sign, wall, centre):
    """Measure a flange by the opening seen at successive depths.

    sign points into the body. Samples are taken on the side above
    the deck, clear of the bottom and the crown.
    """
    samples = []

    first = T.slice(float(end + sign * 0.08))
    rings = _fd_loops(first)
    if not rings:
        return None

    outer = rings[0][1]
    v0, v1 = outer[:, 1].min(), outer[:, 1].max()
    levels = v0 + (v1 - v0) * np.array([0.53, 0.59, 0.65])

    def measure(depth):
        cs = T.slice(float(end + sign * depth))
        P = _fd_cavity(cs)
        if P is None:
            return None

        s = (P.copy(), np.roll(P, -1, axis=0).copy())
        ys = _rays(s, levels)
        right = ys.max(axis=1) - centre
        left = centre - np.where(
            np.isfinite(ys), ys, np.inf
        ).min(axis=1)

        values = 0.5 * (right + left)
        if not np.isfinite(values).all():
            return None
        return P, values

    # Fine enough to distinguish a short end land from the taper.
    depths = np.r_[0.08, np.arange(0.25, 3.8 * wall, 0.25)]
    for d in depths:
        got = measure(float(d))
        if got is None:
            break
        samples.append((float(d), got[0], got[1]))

    if len(samples) < 12:
        return None

    depths = np.array([x[0] for x in samples])
    X = np.array([x[2] for x in samples])
    # Follow the movement of the cavity relative to the first section.
    dx = np.median(X - X[0], axis=1)

    # Fit a line to the final normal wall, including natural hull taper.
    tail = depths > max(2.9 * wall, 0.75 * depths[-1])
    if tail.sum() < 3:
        tail = np.arange(len(depths)) >= len(depths) - 4

    base_slope = float(np.polyfit(depths[tail], dx[tail], 1)[0])
    base_slope = float(np.clip(base_slope, -0.4, 0.4))

    # A flat bore, a straight transition, then the normal skin.
    # The first segment is constant, the last follows the natural
    # longitudinal change in the hull.
    best = None
    for i in range(1, len(depths) - 6):
        for j in range(i + 3, len(depths) - 2):
            d0, d1 = depths[i], depths[j]
            if d1 - d0 < 0.5 or d1 > 3.5 * wall:
                continue

            t = np.clip((depths - d0) / (d1 - d0), 0., 1.)
            drift = np.maximum(depths - d1, 0.) * base_slope
            A = np.c_[np.ones(len(t)), t]
            c = np.linalg.lstsq(A, dx - drift, rcond=None)[0]
            err = dx - drift - A @ c

            if c[1] < 0.45 * wall or c[1] > 4.0 * wall:
                continue

            score = float(np.mean(np.minimum(err * err, 0.25)))
            if best is None or score < best[0]:
                best = score, d0, d1, float(c[1])

    if best is None:
        return None

    score, land, reach, opening = best
    if score > 0.10:
        return None

    # Keep the actual opening at the end and at the inner shoulder.
    # The 0.08 sample also avoids coincident cap triangulation.
    P = samples[0][1]
    last = measure(float(reach))
    if last is None:
        return None
    Q = last[0]

    trace(
        "  flange", round(end, 3),
        "land", round(land, 3),
        "reach", round(reach, 3),
        "opening increase", round(opening, 3),
        "fit", round(score ** 0.5, 4)
    )

    return dict(
        first=first,
        outer=outer,
        bore=P,
        far=Q,
        land=float(land),
        reach=float(reach),
        opening=opening,
    )


def _fd_flange(T, skin, end, sign):
    """A plug, a straight opening and its tapered continuation.

    The three features form one candidate. Never accept the temporary
    filled plug by itself.
    """
    import manifold3d as md

    _, heights, profiles, centre, wall, a, u, v = skin

    data = _fd_end_measure(T, end, sign, wall, centre)
    if data is None:
        return None

    P, Q = data["bore"], data["far"]
    d0, d1 = data["land"], data["reach"]

    if abs(area2(Q)) < 1.015 * abs(area2(P)):
        return None

    end_outer = _fd_disk(data["outer"])
    bore = _fd_disk(P)
    far = _fd_disk(Q)

    # The plug must overlap the existing shell, while staying inside
    # the end outline. It must also reach the taper's outer boundary.
    limit = end_outer.offset(-0.15, md.JoinType.Miter, 3.0)
    plug = (
        far.offset(0.55, md.JoinType.Miter, 3.0) ^ limit
    ).simplify(0.04)

    if plug.is_empty():
        return None

    R = _fd_largest(plug)
    if R is None or abs(area2(R)) < 1.015 * abs(area2(P)):
        return None

    pair = _fd_corresponding(P, Q, 0.065)
    if pair is None:
        return None

    q0, q1 = pair
    qplug = _fd_clean_loop(R, 0.04)

    f0 = _fd_extrude(
        qplug, a, u, v,
        end, end + sign * d1, "join"
    )
    f1 = _fd_extrude(
        q0, a, u, v,
        end - sign * 0.04,
        end + sign * (d0 + 0.015), "cut"
    )
    f2 = _fd_loft(
        q0, q1, a, u, v,
        end + sign * d0,
        end + sign * (d1 + 0.025), "cut"
    )

    return [f0, f1, f2]


def _fd_gasket(T, skin, end, sign):
    """Find a groove just inside the flange or a tongue beyond it."""
    _, heights, profiles, centre, wall, a, u, v = skin

    first = T.slice(float(end + sign * 0.12))
    rings = _fd_loops(first)
    if not rings:
        return None

    scale = abs(rings[0][0])

    def groove(depth):
        c = T.slice(float(end + sign * depth))
        L = [
            (s, P) for s, P in _fd_loops(c)
            if abs(s) > 0.20 * scale
        ]

        if len(L) < 4:
            return None

        # Alternating solid, groove, solid, open interior.
        if not (
            L[0][0] > 0 and L[1][0] < 0
            and L[2][0] > 0 and L[3][0] < 0
        ):
            return None

        ring = _fd_disk(L[1][1]) - _fd_disk(L[2][1])
        if ring.is_empty():
            return None
        if not 0.005 * scale < ring.area() < 0.3 * scale:
            return None
        return ring

    def tongue(depth):
        c = T.slice(float(end - sign * depth))
        if c.is_empty():
            return None

        L = _fd_loops(c)
        if len(L) < 2:
            return None

        if not (
            L[0][0] > 0 and L[1][0] < 0
            and abs(L[1][0]) > 0.22 * scale
        ):
            return None

        if not 0.005 * scale < c.area() < 0.3 * scale:
            return None

        return c

    for fn, op, label in (
        (groove, "cut", "groove"),
        (tongue, "join", "tongue"),
    ):
        ring = fn(0.15)
        if ring is None:
            continue

        lo, hi = 0.15, 1.5 * wall
        if fn(hi) is not None:
            continue

        for _ in range(12):
            d = 0.5 * (lo + hi)
            if fn(d) is None:
                hi = d
            else:
                lo = d

        depth = float(lo)
        if depth < 0.15 * wall:
            continue

        if abs(depth - round(depth, 1)) < 0.035:
            depth = round(depth, 1)

        # Sample the straight walls close to the mouth. End rounds
        # can subsequently be recognised as finishing operations.
        if op == "cut":
            z0 = end - sign * 0.04
            z1 = end + sign * depth
        else:
            z0 = end + sign * 0.035
            z1 = end - sign * depth

        fs = _fd_ring_extrusions(
            ring, centre, a, u, v, z0, z1, op
        )
        if fs:
            trace(
                "  gasket", label, round(end, 3),
                "depth", round(depth, 3),
                "section area", round(ring.area(), 2),
                "features", len(fs)
            )
            return fs

    return None


def hull_leftovers(h, H, skin, most=12):
    """Optional diagnostic. Exact manifold residuals in hull coordinates.

    This can be expensive. Do not call it in the timed search unless
    collecting diagnostics.
    """
    _, heights, profiles, centre, wall, a, u, v = skin
    M = np.array([u, v, a], float)
    transform = np.c_[M, np.array([-centre, 0., 0.])]

    result = []
    for op, b in (("join", h.b - H), ("cut", H - h.b)):
        for q in b.decompose():
            vol = float(q.volume())
            if vol < 0.01:
                continue
            box = np.asarray(
                q.transform(transform).bounding_box(), float
            ).reshape(2, 3)
            result.append(dict(
                op=op,
                volume=round(vol, 3),
                bbox=np.round(box, 3).tolist(),
                triangles=int(q.num_tri()),
            ))

    result.sort(key=lambda x: -x["volume"])
    for row in result[:most]:
        trace("  leftover", row)
    return result[:most]


def _finish(fs, m):
    fs = list(fs)
    if not fs:
        return None

    fs[0]["op"] = "new"
    extrusions = [f for f in fs[1:] if f["type"] == "extrude"]
    if extrusions:
        overshoot(extrusions, m)

    for f in fs:
        f["body"] = 0
        f.setdefault("piece", 0)
    return fs


# ----------------------------------------------------------------------
# Partly observed hulls, forked ends and openings in an existing floor.
#
# Replace flanges_and_deck() and _run() with this block.
# Keep the existing _skin(), _base(), _fd_* helpers and _finish().
# ----------------------------------------------------------------------


def _fx_local(h, skin):
    """Mesh quantities in (distance from symmetry, height, station)."""
    _, _, _, centre, _, a, u, v = skin
    M = np.array([u, v, a], float)
    V = np.asarray(h.m.V, float) @ M.T
    V[:, 0] -= centre
    F = np.asarray(h.m.F, int)
    return (
        V, F, np.asarray(h.m.N, float) @ M.T,
        np.asarray(h.m.area, float), V[F].mean(axis=1)
    )


def _fx_levels(local, axis, sign, mask=None, resolution=0.025):
    """Largest parallel plane patches, separately by position."""
    V, F, N, W, C = local
    use = sign * N[:, axis] > 0.99997
    if mask is not None:
        use &= mask

    idx = np.nonzero(use)[0]
    if not len(idx):
        return []

    keys = np.rint(C[idx, axis] / resolution).astype(np.int64)
    _, inv = np.unique(keys, return_inverse=True)
    weights = np.bincount(inv, weights=W[idx])

    out = []
    for k in np.argsort(-weights)[:32]:
        j = idx[inv == k]
        if not len(j) or weights[k] < 0.01:
            continue
        P = V[F[j]].reshape(-1, 3)
        level = float(np.average(C[j, axis], weights=W[j]))
        out.append((
            float(weights[k]), level,
            P.min(axis=0), P.max(axis=0), j
        ))

    return out


def _fx_bulkhead(h, skin, local, T, end):
    """An internal transverse plate followed by a persistent central gap.

    A ring on an ordinary open end must not trigger this detector.
    """
    _, heights, profiles, centre, t, a, u, v = skin
    lo, hi = map(float, (heights[0], heights[-1]))
    length = hi - lo
    V, F, N, W, C = local
    width = float(np.ptp(V[:, 0]))
    height = float(np.ptp(V[:, 1]))

    if length < 6 * t or width < 10 * t:
        return None

    internal = (
        (C[:, 2] > lo + 0.18 * length)
        & (C[:, 2] < hi - 0.18 * length)
    )

    plus = _fx_levels(local, 2, 1, internal)
    minus = _fx_levels(local, 2, -1, internal)

    candidates = []

    for p in plus:
        if (
            p[0] < 0.025 * width * height
            or p[3][0] - p[2][0] < 0.45 * width
        ):
            continue

        for q in minus:
            thickness = p[1] - q[1]
            if not 0.45 * t < thickness < 2.5 * t:
                continue

            if (
                q[0] < 0.012 * width * height
                or q[3][0] - q[2][0] < 0.35 * width
            ):
                continue

            candidates.append((
                min(p[0], q[0]) / (1 + abs(thickness - t)), p, q
            ))

    for score, p, q in sorted(
        candidates, key=lambda x: -x[0]
    )[:4]:
        _check(end)

        front, back = p[1], q[1]
        gap, balanced = [], []

        for z in front + (hi - front) * np.linspace(0.16, 0.88, 9):
            _check(end)
            s = _slice(T, z, centre)
            if s is None:
                continue

            A, B = s
            x = A[:, 0]
            left, right = float(-x.min()), float(x.max())

            if min(left, right) < 0.22 * width:
                continue

            cross = A[:, 0] * B[:, 0] <= 0
            g = 0.0 if cross.any() else float(np.abs(x).min())

            gap.append(g)
            balanced.append(abs(left - right) < 0.04 * width)

        if (
            len(gap) < 6
            or np.mean(np.asarray(gap) > 0.22 * width) < 0.6
            or np.mean(balanced) < 0.7
        ):
            continue

        # There must be a real difference across the bulkhead.
        before = []
        for z in np.linspace(
            lo + 0.15 * (back - lo), back - 0.1 * (back - lo), 7
        ):
            s = _slice(T, z, centre)
            if s is None:
                continue
            A, B = s
            before.append(
                0.0 if (A[:, 0] * B[:, 0] <= 0).any()
                else float(np.abs(A[:, 0]).min())
            )

        if len(before) < 3 or np.median(before) > 0.18 * width:
            continue

        trace(
            "  fork bulkhead", round(back, 4), round(front, 4),
            "tail gap", round(2 * float(np.median(gap)), 3)
        )

        return dict(
            back=float(back), front=float(front),
            lo=lo, hi=hi, width=width, height=height,
            local=local, T=T
        )

    return None


def _fx_observations(section, ref, ys, width):
    """Return only portions that have the parent's position and tangent."""
    if section is None:
        return np.full(len(ys), np.nan)

    delta = max(0.15, 0.0025 * width)
    query = np.r_[ys, ys - delta, ys + delta]
    X = _rays(section, query)

    xp = X.max(axis=1)
    xn = -np.where(np.isfinite(X), X, np.inf).min(axis=1)

    xp[~np.isfinite(xp)] = np.nan
    xn[~np.isfinite(xn)] = np.nan

    n = len(ys)
    base, left, right = np.split(ref, 3)
    expected = (right - left) / (2 * delta)

    def one(X):
        q, l, r = np.split(X, 3)
        slope = (r - l) / (2 * delta)
        ok = (
            np.isfinite(q) & np.isfinite(l) & np.isfinite(r)
            & np.isfinite(base) & np.isfinite(expected)
            & (np.abs(q - base) < 0.009 * width)
            & (np.abs(slope - expected) < 0.05)
        )
        return np.where(ok, q, np.nan)

    p, q = one(xp), one(xn)
    both = np.isfinite(p) & np.isfinite(q)

    return np.where(
        both,
        0.5 * (p + q),
        np.where(np.isfinite(p), p, q)
    )


def _fx_basis(zs, selected, z):
    """Natural parameter for the same interpolant used by skins."""
    from scipy.interpolate import CubicSpline

    knots = np.asarray(zs, float)[selected]
    return CubicSpline(
        knots, np.eye(len(knots)), axis=0
    )(np.asarray(z, float))


def _fx_fit_sides(zs, Y, observed, reference, selected):
    """Fit displacement and change of slope along each side.

    Missing observations contribute no residual. A lightly regularised
    slope keeps the last partly observed station from rotating wildly.
    """
    B = _fx_basis(zs, selected, zs)
    row, col = np.nonzero(np.isfinite(observed))

    if len(row) < 8 * len(selected):
        return None

    M = np.c_[B[row], B[row] * Y[col, None]]
    target = observed[row, col] - reference[col]

    count = len(selected)
    reg = np.zeros((count, 2 * count))
    reg[:, count:] = 0.08 * np.eye(count)

    weights = np.ones(len(row))
    coef = None

    for _ in range(4):
        root = np.sqrt(weights)
        coef = np.linalg.lstsq(
            np.vstack([M * root[:, None], reg]),
            np.r_[target * root, np.zeros(count)],
            rcond=None,
        )[0]

        e = np.abs(M @ coef - target)
        scale = max(0.025, 2.5 * float(np.median(e)))
        weights = np.minimum(1., scale / np.maximum(e, 1e-10))

    displacement = B @ coef[:count]
    slope = B @ coef[count:]

    predicted = (
        reference[None, :]
        + displacement[:, None]
        + slope[:, None] * Y[None, :]
    )

    errors = np.abs(predicted - observed)
    known = np.isfinite(errors)
    maximum = np.max(np.where(known, errors, 0.), axis=1)

    return displacement, slope, maximum


def partial_sections(h, skin, end):
    """Replace a whole-slice loft by a masked fit on a forked hull.

    Ordinary hulls return their original skin object unchanged.
    """
    h.fork_data = None

    try:
        outer, heights, profiles, centre, t, a, u, v = skin
        lo, hi = map(float, (heights[0], heights[-1]))
        length = hi - lo

        _check(end)
        local = _fx_local(h, skin)

        # Cheap rejection before doing another stack of slices.
        C = local[4]
        internal = (
            (C[:, 2] > lo + 0.18 * length)
            & (C[:, 2] < hi - 0.18 * length)
        )
        possible = _fx_levels(local, 2, 1, internal)
        scale = np.ptp(local[0][:, 0]) * np.ptp(local[0][:, 1])

        if not possible or possible[0][0] < 0.025 * scale:
            return skin

        T = _fd_section_body(h.b, a, u, v)
        data = _fx_bulkhead(h, skin, local, T, end)
        if data is None:
            return skin

        eps = min(0.04, 0.001 * length)
        zs = np.linspace(lo + eps, hi - eps, 51)
        sections, measured = [], []

        for z in zs:
            _check(end)
            s = _slice(T, z, centre)
            sections.append(s)
            measured.append(None if s is None else _measure(s))

        intact = [
            i for i, q in enumerate(measured)
            if q is not None and zs[i] < data["back"] - 0.5 * t
        ]
        if len(intact) < 6:
            return skin

        # A lower edge which progressively rises is the boundary of a
        # later cut. Estimate the parent floor only from its stable band.
        floors = np.array([measured[i]["lower"] for i in intact])
        low = float(np.percentile(floors, 15))
        stable = [
            i for i in intact
            if abs(measured[i]["lower"] - low) < max(0.12, 0.08 * t)
        ]
        if len(stable) < 3:
            return skin

        floor = float(np.median([measured[i]["lower"] for i in stable]))
        chine = float(np.median([measured[i]["chine"] for i in intact]))
        ledge = float(np.median([measured[i]["level"] for i in intact]))

        if ledge - chine < 3 * t or chine - floor < t:
            return skin

        # Pick a real section before the rising trim reaches its flank.
        k = int(stable[-1])
        proto = _profile(sections[k], measured[k], floor)
        if proto is None:
            return skin

        # Common roof and ledge dimensions from the uncut sections.
        originals = []
        for i in intact:
            P = _profile(sections[i], measured[i], floor)
            if P is not None:
                originals.append(P)

        if len(originals) < 4:
            return skin

        proto[4] = np.median(
            np.asarray([p[4] for p in originals]), axis=0
        )
        proto[3][-1] = proto[4][0].copy()

        width = data["width"]
        Y = np.arange(1, 32, dtype=float) / 32
        ys = chine + (ledge - chine) * Y
        delta = max(0.15, 0.0025 * width)

        ref = _outside(
            sections[k], np.r_[ys, ys - delta, ys + delta]
        )
        reference = ref[:len(ys)]

        if not np.isfinite(ref).all():
            return skin

        observed = []
        for s in sections:
            _check(end)
            observed.append(_fx_observations(s, ref, ys, width))
        observed = np.asarray(observed)

        support = np.isfinite(observed).sum(axis=1)
        if np.sum(support >= 6) < 0.45 * len(zs):
            return skin

        # The lower chine-to-floor flank is fitted independently from
        # observations on its surviving straight stretches.
        lower_y = np.linspace(
            floor + 0.12 * (chine - floor),
            chine - 0.10 * (chine - floor), 13
        )
        lower_ref = _outside(sections[k], lower_y)

        lower_rows = []
        for j, s in enumerate(sections):
            if s is None:
                continue

            x = _outside(s, lower_y)
            ok = (
                np.isfinite(x) & np.isfinite(lower_ref)
                & (np.abs(x - lower_ref) < 0.009 * width)
            )

            if ok.sum() >= 4:
                slope, intercept = np.polyfit(lower_y[ok], x[ok], 1)
                residual = np.abs(
                    x[ok] - slope * lower_y[ok] - intercept
                )
                if residual.max() < 0.12:
                    lower_rows.append((
                        j, float(intercept + slope * floor)
                    ))

        selected = [0, len(zs) // 2, len(zs) - 1]
        best = None
        while True:
            _check(end)
            fit = _fx_fit_sides(zs, Y, observed, reference, selected)
            if fit is None:
                return skin

            displacement, slope, raw_error = fit

            # Keep the parent bottom independent of a disappearing
            # flank. A constant bottom is preferable to extrapolation.
            bottom = np.full(len(zs), proto[0][-1, 0])
            if len(lower_rows) >= 4:
                ii = np.array([r[0] for r in lower_rows], int)
                xx = np.array([r[1] for r in lower_rows], float)
                if np.ptp(xx) < 0.15:
                    bottom[:] = float(np.median(xx))
                else:
                    zfit = (zs[ii] - lo) / length
                    line = np.polyfit(zfit, xx, 1)
                    bottom = np.polyval(
                        line,
                        np.clip((zs - lo) / length,
                                zfit.min(), zfit.max())
                    )

            def make(i):
                P = [p.copy() for p in proto]
                side = P[2]
                y = (side[:, 1] - chine) / (ledge - chine)
                side[:, 0] += displacement[i] + slope[i] * y

                P[0][-1, 0] = bottom[i]
                P[1][0] = P[0][-1].copy()
                P[1][-1] = side[0].copy()
                P[3][0] = side[-1].copy()
                P[3][-1] = P[4][0].copy()

                return _mirror(P)

            profiles2 = [make(i) for i in selected]
            loops = [_loop(P, centre) for P in profiles2]
            knots = zs[selected].copy()
            knots[0], knots[-1] = lo, hi

            # Evaluate the actual sketch interpolant only where there
            # is a measured surviving piece of outer side.
            M = skins.in_step(loops)
            if M is None:
                return skin

            B = skins.blend(knots, M, zs)
            error = np.zeros(len(zs))

            for i, Q in enumerate(B):
                _check(end)
                ok = np.isfinite(observed[i])
                if not ok.any():
                    continue
                X = np.c_[observed[i, ok] + centre, ys[ok]]
                error[i] = float(skins.gap(X, Q).max())

            worst = float(error.max())
            trace(
                "  partial parent",
                len(selected), "sections",
                "observations", int(support.sum()),
                "raw fit", round(float(raw_error.max()), 4),
                "sketch drift", round(worst, 4),
                "at", round(float(zs[np.argmax(error)]), 3)
            )

            if best is None or worst < best[0] - 0.002:
                best = worst, knots.copy(), profiles2, loops

            if worst <= 0.095 or len(selected) >= 5:
                break

            free = (
                (np.min(np.abs(
                    zs[:, None] - zs[selected]
                ), axis=1) > 0.075 * length)
                & (support >= 5)
            )
            if not free.any():
                break

            j = int(np.argmax(np.where(free, error, -1.)))
            selected = sorted(selected + [j])

        if best is None or best[0] > 0.40:
            return skin

        drift, knots, profiles2, loops = best
        outer = _loft(knots, loops, a, u, v, "new")

        data.update(
            floor=floor, chine=chine, ledge=ledge,
            zs=zs, sections=sections,
            measured=measured, support=support,
            drift=drift
        )
        h.fork_data = data

        trace(
            "  accepted partial parent",
            len(knots), "sections",
            "drift", round(drift, 4),
            "floor", round(floor, 4)
        )

        return outer, knots, profiles2, centre, t, a, u, v

    except _Expired:
        raise
    except Exception as exc:
        trace("  partial parent failed", type(exc).__name__, str(exc))
        h.fork_data = None
        return skin


def _fx_fork_base(h, skin, end):
    """The inner offset terminates at the inside face of the bulkhead."""
    data = h.fork_data
    outer, zs, profiles, centre, t, a, u, v = skin
    lo, stop = float(zs[0]), data["back"]

    if stop - lo < 3 * t:
        return None

    _check(end)

    # The inside uses the same interpolation as the chosen outside.
    # Resample it at the actual termination height.
    new_z = [lo]
    new_z += [
        float(z) for z in zs[1:-1]
        if lo + 0.15 * (stop - lo) < z < stop - 0.15 * (stop - lo)
    ]
    new_z += [stop]

    if len(new_z) < 3:
        new_z.insert(1, 0.5 * (lo + stop))

    new_z = np.asarray(new_z, float)
    sizes = [len(p) for p in profiles[0]]
    offsets = np.cumsum(sizes)[:-1]

    M = np.array([np.vstack(P) for P in profiles])
    interp = skins.blend(np.asarray(zs), M, new_z)

    inner = []
    for P in interp:
        chains = [q.copy() for q in np.split(P, offsets)]
        inner.append(_loop(_offset(chains, t), centre))

    cut_z = new_z.copy()
    cut_z[0] -= 0.04
    wall = _loft(cut_z, inner, a, u, v, "cut")

    _check(end)
    bodies = verify.simulate([outer, wall], 1)
    if not bodies or bodies[0].is_empty():
        return None

    H = bodies[0]
    _check(end)
    hit = h.far(h.P, H, hand.NEAR) < hand.NEAR

    trace(
        "  fork blank",
        "inside stops", round(stop, 4),
        "right", round(100 * float(hit.mean()), 2)
    )
    return [outer, wall], H, hit


def _fx_mirrored(seed, u, centre):
    """Same dictionary identity convention as semantics.mirrors()."""
    from .semantics import _plane_of

    mirror = dict(
        type="mirror",
        op="pattern",
        plane=_plane_of(u, float(centre)),
        of=[seed],
        piece=None,
        body=seed.get("body", 0),
    )
    return [seed, mirror]


def _fx_path(commands, centre=0.0):
    """Closed sketch of lines and circular arcs in the u-z plane.

    Each command gives the next point, and optionally centre and sense.
    """
    E = []
    shift = np.array([centre, 0.])

    first = np.asarray(commands[0], float) + shift
    last = first.copy()

    for command in commands[1:]:
        if len(command) == 2:
            q = np.asarray(command, float) + shift
            if np.linalg.norm(q - last) > 1e-6:
                E.append(dict(t="line", a=last.copy(), b=q.copy()))
        else:
            endpoint, c, ccw = command
            q = np.asarray(endpoint, float) + shift
            c = np.asarray(c, float) + shift
            r = float(np.linalg.norm(last - c))
            if abs(np.linalg.norm(q - c) - r) > 1e-4:
                raise ValueError("inconsistent arc endpoints")
            E.append(dict(
                t="arc", a=last.copy(), b=q.copy(),
                c=c.copy(), r=r, ccw=bool(ccw)
            ))
        last = q

    if np.linalg.norm(last - first) > 1e-6:
        E.append(dict(t="line", a=last.copy(), b=first.copy()))

    q = Loop(E, None)
    q.raw = q.polygon(0.05)
    if area2(q.raw) <= 0:
        raise ValueError("wrong path winding")
    return q


def _fx_fork_measure(h, skin):
    """Recover the central ledge, opening tangent points and web planes."""
    data = h.fork_data
    _, heights, profiles, centre, t, a, u, v = skin
    V, F, N, W, C = data["local"]
    z0, hi = data["front"], data["hi"]
    length = hi - z0

    tail = C[:, 2] > z0 + 0.005 * length
    top = _fx_levels(data["local"], 1, 1, tail)
    bottom = _fx_levels(data["local"], 1, -1, tail)

    candidates = []
    for p in top:
        for q in bottom:
            thickness = p[1] - q[1]
            if not 0.4 * t < thickness < 4 * t:
                continue

            if (
                p[3][2] - p[2][2] < 0.25 * length
                or q[3][2] - q[2][2] < 0.25 * length
            ):
                continue

            candidates.append((min(p[0], q[0]), p, q))

    if not candidates:
        return None

    _, top, bottom = max(candidates, key=lambda x: x[0])
    high, low = top[1], bottom[1]

    # Find the long inside rectangular face of the positive arm.
    right = _fx_levels(
        data["local"], 0, -1,
        tail & (C[:, 0] > 0)
        & (C[:, 1] > low - 0.1 * t)
        & (C[:, 1] < high + 0.1 * t)
    )
    right = [
        p for p in right
        if p[3][2] - p[2][2] > 0.22 * length
        and 0.20 * data["width"] < p[1] < 0.48 * data["width"]
    ]
    if not right:
        return None

    edge = max(right, key=lambda x: x[0])
    x = float(edge[1])
    tangent = float(edge[3][2])
    shoulder = float(top[3][2])
    radius = shoulder - tangent

    if not 0.15 * t < radius < 0.22 * length:
        return None

    if abs(radius - round(radius, 1)) < 0.04:
        radius = round(radius, 1)
        tangent = shoulder - radius

    # Verify that the arc actually exists at the measured ledge.
    mid = 0.5 * (low + high)
    T = _fd_section_body(h.b, -v, u, a)
    section = _slice(T, -mid, centre)
    if section is None:
        return None

    sample_z = tangent + radius * np.linspace(0.1, 0.98, 12)
    cross = _rays(section, sample_z)
    positive = np.where(cross > 0.75 * x, cross, np.inf).min(axis=1)
    expect = x + radius - np.sqrt(np.maximum(
        radius ** 2 - (sample_z - tangent) ** 2, 0.
    ))
    err = np.abs(positive - expect)

    if np.median(err) > 0.12:
        return None

    # Fit the actual inward-facing web planes, including any small
    # longitudinal component of the individual triangulated facets.
    side = np.sign(C[:, 0])
    nx = N[:, 0] * side
    mask = (
        tail & (nx < -0.70)
        & (N[:, 1] < -0.08)
        & (np.abs(N[:, 2]) < 0.025)
        & (np.abs(C[:, 0]) > 0.25 * data["width"])
    )
    if mask.sum() < 3:
        return None

    slope = -N[mask, 1] / nx[mask]
    weights = W[mask]

    keys = np.rint(slope / 0.01).astype(int)
    levels, inv = np.unique(keys, return_inverse=True)
    k = int(np.argmax(np.bincount(inv, weights=weights)))

    ids = np.nonzero(mask)[0][inv == k]
    n = np.c_[nx[ids], N[ids, 1]]
    n = _unit((n * W[ids, None]).sum(axis=0))
    s = float(-n[1] / n[0])

    intercept = np.abs(C[ids, 0]) - s * C[ids, 1]
    b = float(np.average(intercept, weights=W[ids]))

    # Estimate the actual normal thickness from surviving wall sections.
    thickness = []
    levels = np.linspace(low - 0.2 * (high - low),
                         high + 0.2 * (high - low), 9)

    for z, sec in zip(data["zs"], data["sections"]):
        if sec is None or not z0 < z < hi - 0.10 * length:
            continue
        outside = _outside(sec, levels)
        d = (outside - (b + s * levels)) / np.hypot(1., s)
        thickness.extend(d[np.isfinite(d) & (d > 0)].tolist())

    if not thickness:
        return None

    web = float(np.median(thickness))
    if not 1.2 * t < web < 8 * t:
        return None

    # The small lower inclined flank has the opposite sign of slope.
    low_ids = np.nonzero(
        tail & (nx < -0.70)
        & (N[:, 1] > 0.10)
        & (np.abs(N[:, 2]) < 0.04)
        & (C[:, 1] < data["chine"] + t)
        & (np.abs(C[:, 0]) > 0.30 * data["width"])
    )[0]

    lower = None
    if len(low_ids) >= 2:
        ss = -N[low_ids, 1] / nx[low_ids]
        sl = float(np.average(ss, weights=W[low_ids]))
        bl = float(np.average(
            np.abs(C[low_ids, 0]) - sl * C[low_ids, 1],
            weights=W[low_ids]
        ))
        if sl > 0 and abs(sl - s) > 0.1:
            joint = (b - bl) / (sl - s)
            if abs(joint - data["chine"]) < 3 * t:
                lower = bl, sl, joint

    data.update(
        rib_low=low, rib_high=high, opening=x,
        tangent=tangent, shoulder=shoulder,
        radius=radius, web_slope=s, web_intercept=b,
        web_thickness=web, lower_web=lower,
        mid_section=section,
    )

    trace(
        "  fork opening", round(x, 4),
        "rib", round(low, 4), round(high, 4),
        "tangent", round(tangent, 4),
        "shoulder", round(shoulder, 4),
        "radius", round(radius, 4),
        "web", round(web, 4),
        "inside x =", round(b, 4), "+", round(s, 6), "* v"
    )

    return data


def _fx_open_fork(skin, D):
    """The big opening. Retain material for the inclined arm walls."""
    _, heights, profiles, centre, t, a, u, v = skin
    x = D["opening"]
    z0, z1 = D["front"], D["tangent"]
    r, shoulder = D["radius"], D["shoulder"]
    far = D["hi"] + t

    # Let the arc finish tangentially before leaving its ledge.
    # The wider end of the opening is finished by the web relief.
    w = x + r + max(0.03, 0.02 * t)

    path = [
        (-x, z0), (x, z0), (x, z1),
        ((x + r, shoulder), (x + r, z1), False),
        (w, shoulder), (w, far), (-w, far),
        (-w, shoulder), (-x - r, shoulder),
        ((-x, z1), (-x - r, z1), False),
    ]

    q = _fx_path(path, centre)
    V = D["local"][0]
    return [_fd_extrude(
        q, -v, u, a,
        -float(V[:, 1].max()) - 2 * t,
        -float(V[:, 1].min()) + 2 * t,
        "cut"
    )]


def _fx_envelope(skin, D):
    """Upper and lower arm boundaries as one through-width cut."""
    _, heights, profiles, centre, t, a, u, v = skin
    V, F, N, W, C = D["local"]
    z0, hi = D["front"], D["hi"]
    length = hi - z0

    def slopes(sign):
        mask = (
            (C[:, 2] > z0)
            & (np.abs(N[:, 0]) < 0.015)
            & (N[:, 1] * sign > 0.65)
            & (np.abs(N[:, 2]) > 0.06)
        )
        ids = np.nonzero(mask)[0]
        if not len(ids):
            return []

        slopes = -N[ids, 2] / N[ids, 1]
        intercepts = C[ids, 1] - slopes * C[ids, 2]
        keys = np.c_[
            np.rint(slopes / 0.008),
            np.rint(intercepts / max(0.3, 0.15 * t))
        ].astype(int)
        _, inverse = np.unique(keys, axis=0, return_inverse=True)

        out = []
        for k in np.unique(inverse):
            j = ids[inverse == k]
            area = float(W[j].sum())
            P = V[F[j]].reshape(-1, 3)

            if (
                area < 0.0006 * D["width"] * length
                or np.ptp(P[:, 2]) < 0.10 * length
            ):
                continue

            normals = _unit((N[j] * W[j, None]).sum(axis=0))
            m = float(-normals[2] / normals[1])
            b = float(np.average(
                C[j, 1] - m * C[j, 2], weights=W[j]
            ))
            out.append((area, m, b))

        return sorted(out, reverse=True)

    def outline(sign):
        lines = slopes(sign)
        if not lines:
            return None

        valid = []
        for area, m, b in lines[:8]:
            support = []
            for z, sec in zip(D["zs"], D["sections"]):
                if sec is None or not z0 < z < hi - t:
                    continue
                y = sec[0][:, 1]
                target = y.max() if sign > 0 else y.min()
                support.append(abs(m * z + b - target) < 0.18)

            if sum(support) >= 3:
                valid.append((m, b))

        if not valid:
            return None

        # These are supporting planes of the remaining arm. The
        # envelope is the lower of the ceilings and upper of the floors.
        z_end = hi + 0.2 * t
        zz = [z0, z_end]

        for i, (m, b) in enumerate(valid):
            for n, c in valid[i + 1:]:
                if abs(m - n) > 1e-6:
                    z = (c - b) / (m - n)
                    if z0 + 0.01 < z < z_end - 0.01:
                        zz.append(z)

        choose = min if sign > 0 else max

        P = np.array([
            [choose(m * z + b for m, b in valid), z]
            for z in sorted(set(zz))
        ])

        # Drop internal intersections that do not change the envelope.
        points = [P[0]]
        for i in range(1, len(P) - 1):
            x, y, z = points[-1], P[i], P[i + 1]
            d = z - x
            off = abs(
                (y[0] - x[0]) * d[1] - (y[1] - x[1]) * d[0]
            ) / max(np.linalg.norm(d), 1e-12)
            if off > 0.015:
                points.append(y)
        points.append(P[-1])

        far = (
            float(V[:, 1].max()) + 5 * t
            if sign > 0 else float(V[:, 1].min()) - 5 * t
        )
        return _fd_polygon(np.vstack([
            points,
            [far, z_end],
            [far, z0],
        ]))

    loops = [q for q in (outline(1), outline(-1)) if q is not None]
    if not loops:
        return None

    x = 0.5 * D["width"] + 2 * t
    f = _fd_extrude(
        loops[0], u, v, a, centre - x, centre + x, "cut"
    )
    f["loops"] = loops
    return [f]


def _fx_webs(skin, D):
    """Relieve both sides, preserving the middle mounting ledge."""
    _, heights, profiles, centre, t, a, u, v = skin
    b, s = D["web_intercept"], D["web_slope"]
    low, high = D["rib_low"], D["rib_high"]
    z0, z1 = D["front"], D["hi"] + t
    x0 = 0.65 * D["opening"]
    ymin = D["floor"] - t
    ymax = D["ledge"] + t

    def wall(y):
        return b + s * y

    lower = [(x0, ymin)]
    if D["lower_web"] is not None:
        bl, sl, joint = D["lower_web"]
        lower.extend([
            (bl + sl * ymin, ymin),
            (wall(joint), joint)
        ])
    else:
        lower.append((wall(ymin), ymin))

    lower.extend([(wall(low), low), (x0, low)])
    upper = [
        (x0, high), (wall(high), high),
        (wall(ymax), ymax), (x0, ymax)
    ]

    q1, q2 = [
        _fd_polygon(np.asarray(P, float) + [centre, 0.])
        for P in (lower, upper)
    ]

    seed = _fd_extrude(q1, a, u, v, z0, z1, "cut")
    seed["loops"] = [q1, q2]
    return _fx_mirrored(seed, u, centre)


def _fx_tail(skin, D):
    """Remove the ledge after its rounded termination."""
    _, heights, profiles, centre, t, a, u, v = skin
    b, s = D["web_intercept"], D["web_slope"]
    y0 = D["rib_low"] - 0.02
    y1 = D["rib_high"] + 0.02
    x0, x1 = b + s * y0, b + s * y1

    P = np.array([
        [-x0, y0], [x0, y0], [x1, y1], [-x1, y1]
    ]) + [centre, 0.]

    return [_fd_extrude(
        _fd_polygon(P), a, u, v,
        D["shoulder"], D["hi"] + t, "cut"
    )]


def _fx_lugs(skin, D):
    """A short rectangular lug with measured round top corners."""
    _, heights, profiles, centre, t, a, u, v = skin
    low, high = D["rib_low"], D["rib_high"]
    front = D["front"]
    A, B = D["mid_section"]
    limit = 0.85 * D["opening"]

    X = _rays(
        (A, B), np.array([front + min(0.15 * t, 0.4)])
    )[0]

    x = np.sort(X[(X > 0) & (X < limit)])
    if len(x) < 2:
        return None

    # The outer boundary of the lug crosses the line twice. Inner
    # openings may contribute other crossings at greater heights.
    x0, x1 = float(x[0]), float(x[-1])
    if not 1.5 * t < x1 - x0 < 0.3 * D["width"]:
        return None

    around = (
        (A[:, 0] >= x0 - 0.1)
        & (A[:, 0] <= x1 + 0.1)
        & (A[:, 1] > front + 0.02)
    )
    if not around.any():
        return None

    top = float(A[around, 1].max())
    if not 0.6 * t < top - front < 0.35 * (D["hi"] - front):
        return None

    flat = (
        around
        & (np.abs(A[:, 1] - top) < 0.03)
        & (np.abs(B[:, 1] - top) < 0.03)
    )
    if not flat.any():
        return None

    Xtop = np.r_[A[flat, 0], B[flat, 0]]
    r = float(0.5 * (
        Xtop.min() - x0 + x1 - Xtop.max()
    ))

    if not 0.1 * t < r < min(0.49 * (x1 - x0), top - front):
        return None

    if abs(r - D["radius"]) < 0.08:
        r = D["radius"]
    elif abs(r - round(r, 1)) < 0.035:
        r = round(r, 1)

    z = top - r
    path = [
        (x0, front - 0.025),
        (x1, front - 0.025),
        (x1, z),
        ((x1 - r, top), (x1 - r, z), True),
        (x0 + r, top),
        ((x0, z), (x0 + r, z), True),
    ]

    trace(
        "  lug", round(x0, 3), round(x1, 3),
        "top", round(top, 3), "radius", round(r, 3)
    )

    q = _fx_path(path, centre)
    seed = _fd_extrude(q, -v, u, a, -high, -low, "join")
    return _fx_mirrored(seed, u, centre)


def _fx_attempt(h, H, hit, make, label, remaining, gain=0.001):
    """An atomic construction must improve the measured target surface."""
    if time.time() >= h.until or remaining <= 0:
        return None

    try:
        fs = make()
        if not fs or len(fs) > remaining:
            return None

        # Charge every actual recipe feature, including pattern steps.
        threshold = max(gain, 0.0006 * len(fs))
        got = _fd_apply(h, H, hit, fs, label, threshold)
        if got is None:
            return None

        fs, G, now = got
        if np.count_nonzero(now) <= np.count_nonzero(hit):
            return None

        return fs, G, now

    except Exception as exc:
        trace("  rejected", label, type(exc).__name__, str(exc))
        return None


def fork(h, skin, H, hit):
    """Direct fork features on a parent whose bore ends at the bulkhead."""
    if getattr(h, "fork_data", None) is None:
        return [], H, hit

    try:
        D = _fx_fork_measure(h, skin)
    except Exception as exc:
        trace("  fork measurement failed", type(exc).__name__, str(exc))
        return [], H, hit

    if D is None:
        return [], H, hit

    extra = []

    def take(label, make, gain=0.001):
        nonlocal H, hit
        budget = getattr(h, "hull_remaining", 43) - len(extra)
        got = _fx_attempt(h, H, hit, make, label, budget, gain)
        if got is None:
            return False
        fs, H, hit = got
        extra.extend(fs)
        checkpoint = getattr(h, "hull_checkpoint", None)
        if checkpoint:
            checkpoint(list(extra), H, hit)
        return True

    if not take(
        "fork opening", lambda: _fx_open_fork(skin, D), 0.0015
    ):
        return extra, H, hit

    take("arm envelope", lambda: _fx_envelope(skin, D))
    take("inclined web pair", lambda: _fx_webs(skin, D))
    take("ledge termination", lambda: _fx_tail(skin, D), 0.0006)
    take("lug pair", lambda: _fx_lugs(skin, D), 0.0008)

    return extra, H, hit


# ----------------------------------------------------------------------
# A surface pair already represented by the base is frequently a floor
# with openings in it. Search for those openings before adding plates.
# ----------------------------------------------------------------------


def _fx_rectangle(x0, x1, y0, y1):
    import manifold3d as md

    return md.CrossSection([np.array([
        [x0, y0], [x1, y0], [x1, y1], [x0, y1]
    ], float)])


def _fx_floor_gaps(h, skin, H):
    """Long centre openings in a thin floor, including open-ended ones."""
    _, heights, profiles, centre, t, a, u, v = skin
    lo, hi = float(heights[0]), float(heights[-1])
    length = hi - lo

    # Derive the parent floor from the original sketches. The fork's
    # later angled trims must not change this reference.
    floor = float(np.median([P[0][0, 1] for P in profiles]))
    level = floor + 0.5 * t
    width = float(np.ptp(h.m.V @ u))

    target = _fd_section_body(h.b, -v, u, a)
    parent = _fd_section_body(H, -v, u, a)

    tt = _slice(target, -level, centre)
    pp = _slice(parent, -level, centre)
    if tt is None or pp is None:
        return floor, []

    probe = np.array([0.07, 0.10, 0.13]) * width
    Z = _rays(tt, probe, axis=0)
    limits = [lo, hi]

    for row in Z:
        limits.extend(row[
            np.isfinite(row) & (row > lo) & (row < hi)
        ].tolist())

    # Merge several observations of the same end face.
    groups = []
    for z in sorted(limits):
        if groups and z - groups[-1][-1] < max(0.1, 0.05 * t):
            groups[-1].append(z)
        else:
            groups.append([z])

    stops = [float(np.median(g)) for g in groups]
    result = []

    for z0, z1 in zip(stops, stops[1:]):
        if z1 - z0 < max(3 * t, 0.075 * length):
            continue

        zs = np.linspace(z0, z1, 13)[1:-1]
        X = _rays(tt, zs)
        Y = _rays(pp, zs)
        widths = []

        for x, y in zip(X, Y):
            x = np.sort(x[np.isfinite(x)])
            y = np.sort(y[np.isfinite(y)])
            if len(x) < 2 or len(y) < 2:
                continue

            # Odd number of crossings to the right means the centre
            # lies in material. It must be solid only in the parent.
            if np.count_nonzero(x > 0) % 2:
                continue
            if not np.count_nonzero(y > 0) % 2:
                continue

            pos, neg = x[x > 0], -x[x < 0]
            if not len(pos) or not len(neg):
                continue

            l, r = float(neg.min()), float(pos.min())
            if (
                min(l, r) > 0.18 * width
                and abs(l - r) < max(0.3, 0.02 * width)
            ):
                widths.append((l + r) / 2)

        if len(widths) < 6:
            continue

        half = float(np.median(widths))
        spread = float(np.percentile(
            np.abs(np.array(widths) - half), 75
        ))

        if spread > max(0.15, 0.15 * t):
            continue

        result.append(dict(
            z0=z0, z1=z1, half=half, floor=floor,
            first=abs(z0 - lo) < 0.15 * t,
            last=abs(z1 - hi) < 0.15 * t,
        ))

    result.sort(key=lambda g: -(g["z1"] - g["z0"]) * g["half"])
    for g in result:
        trace(
            "  floor gap", round(g["z0"], 3), round(g["z1"], 3),
            "half width", round(g["half"], 3)
        )

    return floor, result


def _fx_floor_cut(skin, gap):
    _, heights, profiles, centre, t, a, u, v = skin
    x = gap["half"]
    z0 = gap["z0"] - (t if gap["first"] else 0.)
    z1 = gap["z1"] + (t if gap["last"] else 0.)
    floor = gap["floor"]

    q = _fd_polygon(np.array([
        [centre - x, z0], [centre + x, z0],
        [centre + x, z1], [centre - x, z1],
    ]))

    return [_fd_extrude(
        q, -v, u, a,
        -(floor + 1.25 * t), -(floor - t), "cut"
    )]


def _fx_rails(h, skin, gap):
    """The constant return at each side of a long floor opening."""
    import manifold3d as md

    _, heights, profiles, centre, t, a, u, v = skin
    x = gap["half"]
    z0, z1 = gap["z0"], gap["z1"]
    floor = gap["floor"]

    if z1 - z0 < 5 * t:
        return None

    T = _fd_section_body(h.b, a, u, v)

    clip = _fx_rectangle(
        centre + x - 5 * t,
        centre + x + 2.5 * t,
        floor + 0.45 * t,
        floor + 4 * t,
    )

    # The rail need only be consistent over the middle of its run.
    # Avoid the changing roots of the flanges at either end.
    sections = []
    for f in (0.32, 0.50, 0.72):
        if time.time() >= h.until:
            return None
        cs = T.slice(float(z0 + f * (z1 - z0))) ^ clip
        if cs.is_empty():
            return None
        sections.append(cs)

    common = sections[0] ^ sections[1] ^ sections[2]
    if common.is_empty():
        return None

    pieces = common.decompose()
    if not pieces:
        return None

    piece = max(pieces, key=lambda p: p.area())
    if piece.area() < 0.5 * t * t:
        return None

    # Require evidence of a lip projecting into the opening.
    P = _fd_largest(piece.simplify(0.035))
    if (
        P is None
        or P[:, 0].min() > centre + x - 0.4 * t
        or P[:, 1].max() < floor + 1.3 * t
    ):
        return None

    q = _fd_clean_loop(P, 0.035)
    seed = _fd_extrude(q, a, u, v, z0, z1, "join")
    return _fx_mirrored(seed, u, centre)


def _fx_ramp(h, skin, floor, z0, z1, half):
    """A transverse plate that rises or falls along the hull.

    Read its actual section normal to u. Fill down to the parent
    floor, then open it from underneath, preserving the complete
    inclined profile and any substantial changes of slope.
    """
    _, heights, profiles, centre, t, a, u, v = skin
    width = float(np.ptp(h.m.V @ u))
    height = float(np.ptp(h.m.V @ v))

    if z1 - z0 < 3 * t:
        return None

    T = _fd_section_body(h.b, u, v, a)
    bottom = floor - 0.6 * t
    top = floor + 0.60 * height
    box = _fx_rectangle(bottom, top, z0, z1)

    # Choose a section near the centre but clear of a central rib.
    candidates = []
    for fraction in (0.105, 0.14, 0.18):
        if time.time() >= h.until:
            return None

        cs = T.slice(float(centre + fraction * width)) ^ box
        for piece in cs.decompose():
            if piece.area() < 0.5 * t * (z1 - z0):
                continue

            P = _fd_largest(piece)
            if P is None:
                continue

            travel = np.ptp(P[:, 1])
            rise = np.ptp(P[:, 0])
            if travel < 0.75 * (z1 - z0) or rise < 2 * t:
                continue

            candidates.append((travel, piece))

    if not candidates:
        return None

    # Prefer the lowest-complexity full-length section.
    piece = max(candidates, key=lambda p: p[0])[1]

    # The empty component that touches the bottom of the crop
    # describes the desired underside of the inclined plate.
    spaces = []
    for part in (box - piece).decompose():
        P = _fd_largest(part)
        if P is None:
            continue
        if (
            P[:, 0].min() <= bottom + 0.03
            and P[:, 0].max() > floor + 0.4 * t
        ):
            spaces.append(part)

    if not spaces:
        return None

    under = max(spaces, key=lambda p: p.area())
    fill = (piece + under) ^ _fx_rectangle(
        floor + 0.3 * t, top, z0, z1
    )

    P = _fd_largest(fill.simplify(0.045))
    Q = _fd_largest(under.simplify(0.045))

    if P is None or Q is None:
        return None

    if max(len(P), len(Q)) > 160:
        return None

    # The plate and the opening must attach to the remaining wall.
    outer_half = min(half + t, 0.465 * width)

    join = _fd_extrude(
        _fd_clean_loop(P, 0.04), u, v, a,
        centre - outer_half, centre + outer_half, "join"
    )
    cut = _fd_extrude(
        _fd_clean_loop(Q, 0.04), u, v, a,
        centre - half, centre + half, "cut"
    )
    return [join, cut]


def flanges_and_deck(h, skin, H, hit):
    """Recessed plates, existing floor openings, rails and end fittings."""
    accepted = []

    def attempt(label, make, gain=0.001):
        nonlocal H, hit
        budget = getattr(h, "hull_remaining", 43) - len(accepted)
        got = _fx_attempt(h, H, hit, make, label, budget, gain)
        if got is None:
            return False

        fs, H, hit = got
        accepted.extend(fs)
        checkpoint = getattr(h, "hull_checkpoint", None)
        if checkpoint:
            checkpoint(list(accepted), H, hit)
        return True

    try:
        outer, heights, profiles, centre, wall, a, u, v = skin
        lo, hi = map(float, (heights[0], heights[-1]))
        T = _fd_section_body(h.b, a, u, v)
        fork_data = getattr(h, "fork_data", None)

        if time.time() >= h.until:
            return accepted, H, hit

        planes = _fd_planes(h.m, a, u, v, centre)

        # Keep the proven deck pair first on ordinary recessed hulls.
        recessed = False
        if fork_data is None:
            recessed = attempt(
                "recessed deck",
                lambda: _fd_deck(h, skin, planes),
                0.004
            )

        if not recessed and time.time() < h.until:
            floor, gaps = _fx_floor_gaps(h, skin, H)

            # A forward mouth with a short run generally leads to
            # the inclined transverse plate. Do this before removing
            # the floor that anchors its additive construction.
            front = next((
                g for g in gaps
                if g["first"]
                and g["z1"] - g["z0"] < 0.45 * (hi - lo)
            ), None)

            ramp_done = False

            if fork_data is not None:
                D = fork_data
                stable = [
                    i for i, q in enumerate(D["measured"])
                    if q is not None
                    and D["zs"][i] < D["back"]
                    and abs(q["lower"] - floor) < 0.10 * wall
                ]

                if stable:
                    start = float(D["zs"][max(stable)])
                    start = max(lo, start - wall)

                    ramp_done = attempt(
                        "bulkhead ramp",
                        lambda: _fx_ramp(
                            h, skin, floor, start, D["front"],
                            min(
                                D.get("opening", 0.36 * D["width"])
                                + 4 * wall,
                                0.43 * D["width"]
                            )
                        ),
                        0.002
                    )

            elif front is not None:
                start = lo
                finish = min(
                    hi, front["z1"] + 2.5 * wall
                )
                ramp_done = attempt(
                    "forward inclined plate",
                    lambda: _fx_ramp(
                        h, skin, floor, start, finish, front["half"]
                    ),
                    0.002
                )

            supported_floor = bool(gaps)

            for gap in gaps[:3]:
                if time.time() >= h.until:
                    break

                if gap is front and ramp_done and fork_data is None:
                    continue

                if fork_data is not None and gap["last"]:
                    continue

                # First try the opening alone. If the opening has little
                # original surface of its own, evaluate its rail pair
                # with it as one construction.
                made = attempt(
                    "floor opening",
                    lambda gap=gap: _fx_floor_cut(skin, gap),
                    0.0008
                )

                if made:
                    attempt(
                        "return rail pair",
                        lambda gap=gap: _fx_rails(h, skin, gap),
                        0.001
                    )
                else:
                    def together(gap=gap):
                        rails = _fx_rails(h, skin, gap)
                        if not rails:
                            return None
                        return _fx_floor_cut(skin, gap) + rails

                    attempt("opening with rails", together, 0.002)

            # Do not re-create a normal parent floor as an independent
            # plate. A genuine additional bulkhead is still eligible.
            if not supported_floor and fork_data is None:
                attempt(
                    "plate",
                    lambda: _fd_plate(h, skin, H, planes),
                    0.003
                )

        # On a fork the high end is two arms, not a mating flange.
        ends = [(lo, 1.)]
        if fork_data is None:
            ends.append((hi, -1.))

        for z, s in ends:
            if time.time() >= h.until:
                break
            attempt(
                "flange %.3f" % z,
                lambda z=z, s=s: _fd_flange(T, skin, z, s),
                0.001
            )

        for z, s in ends:
            if time.time() >= h.until:
                break
            attempt(
                "gasket %.3f" % z,
                lambda z=z, s=s: _fd_gasket(T, skin, z, s),
                0.0006
            )

    except Exception as exc:
        trace("  direct hull failed", type(exc).__name__, str(exc))

    return accepted, H, hit


def _run(rec, m, tol, pick, end, publish):
    """Build and checkpoint the direct history before handing off to Hand."""
    _check(end)

    start = time.monotonic()
    wall_clock = time.time()
    overall_until = wall_clock + max(0., end - start)

    # Budget includes the original parent search, the partial fit
    # and the direct constructions. Leave the rest to Hand.grow.
    direct_end = min(end, start + 58.0)
    direct_until = wall_clock + max(0., direct_end - start)

    local = copy.copy(rec)
    for key in ("unexplained", "blend_surfs", "windows"):
        if hasattr(local, key):
            setattr(local, key, list(getattr(local, key) or []))

    h = _HullHand(local, m, tol, overall_until)
    h.teller.rounds, h.teller.rough = True, 0.02
    h.fork_data = None

    # Preserve the ordinary hull path. Only confirmed forks have
    # their profiles and knot selection replaced.
    ordinary = _skin(h, end)
    if ordinary is None:
        return

    skin = ordinary
    if time.monotonic() < direct_end:
        try:
            skin = partial_sections(h, ordinary, direct_end)
        except _Expired:
            h.fork_data = None
            skin = ordinary

    _check(end)
    base = None

    if h.fork_data is not None:
        try:
            base = _fx_fork_base(h, skin, end)
        except _Expired:
            raise
        except Exception as exc:
            trace("  fork base failed", type(exc).__name__, str(exc))

    if base is None:
        h.fork_data = None
        skin = ordinary
        base = _base(h, skin, pick, end)

    if base is None:
        return

    fs, H, hit = base
    if hit.mean() < 0.12:
        return

    def save(features):
        if features and len(features) <= 45:
            # Deep-copy the entire graph at once. A separate copy of
            # each feature would break mirror["of"] references.
            publish(copy.deepcopy(features))

    save(fs)

    a, u, v = skin[-3:]
    h.ds = [a, u, v] + [
        d for d in h.ds
        if not any(abs(float(d @ q)) > 0.9999 for q in (a, u, v))
    ]

    h.until = direct_until

    def direct(fn):
        nonlocal fs, H, hit

        if time.time() >= h.until or len(fs) >= 45:
            return

        previous = list(fs)
        h.hull_remaining = 45 - len(previous)

        def checkpoint(extra, G, now):
            if len(previous) + len(extra) <= 45:
                trace(
                    "hull checkpoint",
                    len(previous) + len(extra), "features",
                    round(100 * float(now.mean()), 2), "percent"
                )
                save(previous + extra)

        h.hull_checkpoint = checkpoint

        extra, G, now = fn(h, skin, H, hit)

        if (
            len(previous) + len(extra) <= 45
            and now.mean() >= hit.mean() - 1e-10
        ):
            fs, H, hit = previous + extra, G, now
            save(fs)

    if h.fork_data is not None:
        direct(fork)

        # A stopped bore leaves a deliberately solid tail. If the
        # opening did not succeed, prefer the ordinary hollow base.
        if len(fs) == 2 and time.monotonic() < end:
            try:
                alternative = _base(h, ordinary, 0, end)
                if alternative is not None:
                    af, ag, ah = alternative
                    if ah.mean() >= hit.mean():
                        fs, H, hit = af, ag, ah
                        skin = ordinary
                        h.fork_data = None
                        save(fs)
            except _Expired:
                raise
            except Exception as exc:
                trace("  fallback failed", type(exc).__name__, str(exc))

    direct(flanges_and_deck)

    trace(
        "hull before growth",
        len(fs), "features",
        round(100 * float(hit.mean()), 2), "percent",
        "direct seconds", round(time.monotonic() - start, 2)
    )

    h.until = overall_until
    h.hull_checkpoint = None

    if len(fs) >= 45 or time.monotonic() >= end:
        return

    # Hand.grow's limit counts groups. Its base can already contain
    # many features. Enforce the requested limit on real recipe steps.
    used = [len(fs)]
    original_steps = h.steps

    def bounded_steps(body, points, only=None):
        if used[0] >= 45:
            return None

        got = original_steps(body, points, only)
        if got is None:
            return None

        value, features, op, bar = got
        if used[0] + len(features) > 45:
            return None

        # _HullHand.shell returns None. Each successful steps call
        # therefore corresponds to the next committed growth group.
        used[0] += len(features)
        return got

    h.steps = bounded_steps

    # Never publish a history that exceeds the feature limit.
    def keep(features):
        if len(features) <= 45:
            publish(_finish(copy.deepcopy(features), m))

    h.keep = keep

    _check(end)
    lost, grown, right = h.grow(fs, H, hit)

    trace(
        "hull grown", len(grown), "features",
        "right", round(100 * right, 2),
        "lost", round(lost, 2)
    )

    if len(grown) <= 45 and right >= float(hit.mean()) - 0.002:
        publish(_finish(grown, m))


def tube_hull(rec, m, tol, pick=0, patience=120):
    """Return a hand-style feature list or None.

    The caller waits only for the allotted budget. A native operation
    already in progress cannot be cancelled safely from Python. The
    worker semaphore prevents additional overdue searches accumulating.
    """
    try:
        start = time.monotonic()
        patience = float(patience)
        if pick not in (0, 1):
            return None
        if not np.isfinite(patience) or patience <= 0.05:
            return None

        if not _worker.acquire(blocking=False):
            return None

        end = start + patience - min(0.05, 0.02 * patience)
        done = threading.Event()
        lock = threading.Lock()
        result = [None]

        def publish(fs):
            if fs is not None and time.monotonic() < end:
                with lock:
                    result[0] = fs

        def work():
            try:
                _run(rec, m, tol, pick, end, publish)
            except _Expired:
                pass
            except Exception as exc:
                try:
                    trace("tube_hull failed",
                          type(exc).__name__, str(exc))
                except Exception:
                    pass
            finally:
                _worker.release()
                done.set()

        try:
            thread = threading.Thread(
                target=work, name="stl2f3d-tube-hull", daemon=True
            )
            thread.start()
        except Exception:
            _worker.release()
            return None

        done.wait(max(0., end - time.monotonic()))
        with lock:
            return result[0]

    except Exception:
        return None
