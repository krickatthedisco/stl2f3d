"""Recognition of solid airfoil-like lofts.

The input is the ordinary body, preferably after closing printing
slits. Internal spanwise bores are recognised separately.

Public entry point:
    wing(rec, m, tol, pick=0, patience=120)

pick=0  Recover the common skin from partially observed sections.
pick=1  Carry the largest observed section between the end planes.
"""

import copy
import itertools
import threading
import time

import numpy as np
import manifold3d as md

from scipy.spatial import ConvexHull, cKDTree
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import linear_sum_assignment

from . import air, hand, loops, skins, verify
from .mesh import area2, frame
from .overshoot import overshoot


trace = lambda *args: None

_worker = threading.BoundedSemaphore(1)


class _Expired(Exception):
    pass


def _check(end):
    if time.monotonic() >= end:
        raise _Expired()


def _unit(x):
    return x / max(float(np.linalg.norm(x)), 1.e-30)


def _canonical(x):
    x = _unit(np.asarray(x, float))
    j = int(np.argmax(np.abs(x)))
    return x if x[j] > 0 else -x


def _plane(a, u, v, z):
    return dict(
        n=a.tolist(),
        u=u.tolist(),
        v=v.tolist(),
        o=(float(z) * a).tolist(),
        offset=float(z),
    )


def _section_body(b, a, u, v):
    M = np.c_[np.array([u, v, a]), np.zeros(3)]
    return b.transform(M.astype(float))


def _polys(T, z):
    out = []

    # what is left of a slit is a hair wide: grown and shrunk again, the outline closes over it. Miter joins keep its corners.
    cut = T.slice(float(z))
    shut = cut.offset(0.11, md.JoinType.Miter, 6.0).offset(-0.11, md.JoinType.Miter, 6.0)
    if not shut.is_empty() and shut.num_contour() <= cut.num_contour() and abs(shut.area() - cut.area()) > 2e-3 * cut.area() ** 0.5:
        cut = shut.simplify(1.e-3)

    for q in cut.to_polygons():
        P = np.asarray(q, float)

        if len(P) < 3:
            continue

        d = np.linalg.norm(P - np.roll(P, 1, axis=0), axis=1)
        P = P[d > 1.e-7]

        if len(P) >= 3 and abs(area2(P)) > 1.e-6:
            out.append(P)

    return out


def _outer(pp):
    positive = [p for p in pp if area2(p) > 0]
    if positive:
        return max(positive, key=area2)

    if not pp:
        return None

    q = max(pp, key=lambda p: abs(area2(p)))
    return q if area2(q) > 0 else q[::-1].copy()


def _diameter(P):
    """Long axis of a 2D section, insensitive to vertex density."""
    if len(P) < 3:
        raise ValueError("short section")

    Q = P[ConvexHull(P).vertices]

    if len(Q) > 256:
        j = np.linspace(0, len(Q), 256, endpoint=False).astype(int)
        Q = Q[j]

    d = Q[:, None] - Q[None, :]
    D = np.einsum("ijk,ijk->ij", d, d)
    i, j = np.unravel_index(int(np.argmax(D)), D.shape)

    return _unit(Q[j] - Q[i])


# ----------------------------------------------------------------------
# Cheap axis test
# ----------------------------------------------------------------------

def _directions(m):
    """Area-weighted clusters of potential end face normals."""
    N = m.N.copy()
    k = np.argmax(np.abs(N), axis=1)
    sign = np.sign(N[np.arange(len(N)), k])
    N *= np.where(sign < 0, -1., 1.)[:, None]

    # Quantisation is only for generating candidates. The retained
    # normals are subsequently refined using the actual facets.
    key = np.rint(N * 150.).astype(np.int64)
    key = ((key[:, 0] + 151) * 303 +
           key[:, 1] + 151) * 303 + key[:, 2] + 151

    _, label = np.unique(key, return_inverse=True)
    area = np.bincount(label, weights=m.area)

    out = []

    for j in np.argsort(-area)[:24]:
        take = label == j

        n = _canonical((N[take] * m.area[take, None]).sum(0))

        if any(abs(n @ q) > 0.99996 for q in out):
            continue

        out.append(n)

    return out


def _cap(m, a, z, side, eps):
    """Area of a near-planar supporting end, and its mean normal."""
    t = m.V @ a
    D = np.abs(t[m.F] - z).max(axis=1)
    ok = ((D <= eps) &
          ((m.N @ a) * side > 0.9985))

    if not np.any(ok):
        return 0., None

    ar = float(m.area[ok].sum())
    n = _unit((m.N[ok] * m.area[ok, None]).sum(0))
    return ar, n


def _cross_points(m, a, z, u, v):
    """Unordered edge intersections for the quick rejection test."""
    height = m.V @ a
    tri = height[m.F]

    use = (tri.min(axis=1) < z) & (tri.max(axis=1) > z)
    F = m.F[use]

    if not len(F):
        return None

    i = F.ravel()
    j = F[:, [1, 2, 0]].ravel()

    ok = (height[i] < z) & (height[j] >= z)
    i, j = i[ok], j[ok]

    if len(i) < 6:
        return None

    t = (z - height[i]) / (height[j] - height[i])
    P = m.V[i] + t[:, None] * (m.V[j] - m.V[i])

    return P @ np.column_stack([u, v])


def _axis(m, end, pick=0):
    if len(m.F) < 20 or not len(m.V):
        return None

    total = float(m.area.sum())
    diag = m.diag

    if diag < 1.e-5:
        return None

    candidates = []

    for a in _directions(m):
        _check(end)

        z = m.V @ a
        z0, z1 = float(z.min()), float(z.max())
        L = z1 - z0

        if L < 0.075 * diag:
            continue

        eps = max(0.015, 0.00075 * diag)

        A, n0 = _cap(m, a, z0, -1, eps)
        B, n1 = _cap(m, a, z1, +1, eps)

        if max(A, B) < 0.0015 * total:
            continue

        if min(A, B) < max(0.0015 * total, 0.055 * max(A, B)) or n0 @ n1 > -0.9985:
            n0, n1 = (n0, -n0) if A >= B else (-n1, n1)                # a tip that is rounded off: one flat end is enough
            A = B = 0.5 * max(A, B)

        a = _canonical(n1 - n0)
        z = m.V @ a
        z0, z1 = float(z.min()), float(z.max())
        L = z1 - z0

        u0, v0 = frame(a)
        axes, chords, thicknesses = [], [], []

        for t in (0.12, 0.48, 0.88):
            P = _cross_points(m, a, z0 + L * t, u0, v0)

            if P is None:
                break

            try:
                e = _diameter(P)
            except (ValueError, RuntimeError):
                break

            if axes and e @ axes[0] < 0:
                e = -e

            f = np.array([-e[1], e[0]])
            c = float(np.ptp(P @ e))
            h = float(np.ptp(P @ f))

            axes.append(e)
            chords.append(c)
            thicknesses.append(h)

        if len(axes) != 3:
            continue

        chord = float(np.median(chords))
        thick = float(np.median(thicknesses))

        if chord <= 0. or thick <= 0.:
            continue

        if pick == 2:
            if not 0.06 <= thick / chord <= 1.12:
                continue
        elif not 0.012 <= thick / chord <= 0.58:
            continue

        if L < 0.45 * thick:
            continue

        if min(chords) < 0.12 * max(chords):
            continue

        # Near-circular sections need not have a stable diameter
        # direction. Their corner tracks establish correspondence.
        if pick != 2 or thick / chord < 0.65:
            if min(abs(e @ axes[0]) for e in axes) < 0.85:
                continue

        # Both end areas should be consistent with the section
        # dimensions. This rejects coincidental small support faces.
        envelope = chord * thick
        if max(A, B) < (0.018 if pick == 2 else 0.12) * envelope:
            continue

        if pick == 2:
            # A nearly circular outline can have several equally
            # good diameters. Use a fixed world-aligned frame.
            u, v = frame(a)
            score = np.sqrt(A * B) / envelope * min(1., L / chord) * min(1., 2.0 * thick / chord)
        else:
            e = _unit(np.sum(axes, axis=0))
            u = _canonical(e[0] * u0 + e[1] * v0)
            v = np.cross(a, u)
            # A long, thin, slowly changing section with substantial end
            # faces is the useful case.
            score = np.sqrt(A * B) / envelope * min(1., L / chord) * min(1., chord / (3. * thick))

        candidates.append((score, a, u, v, z0, z1))

    if not candidates:
        return None

    candidates.sort(key=lambda q: -q[0])
    return candidates[0][1:]


# ----------------------------------------------------------------------
# Section measurements
# ----------------------------------------------------------------------

def _rays(pp, xs):
    """Outermost intersections of vertical lines with material.

    A bore does not change either envelope. A pocket can change one
    without changing the other.
    """
    low = np.full(len(xs), np.inf)
    high = np.full(len(xs), -np.inf)

    for P in pp:
        if area2(P) <= 0:
            continue

        A = P
        B = np.roll(P, -1, axis=0)

        for i in range(0, len(A), 384):
            p = A[i:i + 384]
            q = B[i:i + 384]
            x = xs[:, None]

            use = ((p[None, :, 0] <= x) !=
                   (q[None, :, 0] <= x))

            dx = q[:, 0] - p[:, 0]
            dx = np.where(np.abs(dx) < 1.e-15, 1., dx)

            y = p[None, :, 1] + (
                (x - p[None, :, 0]) / dx[None, :] *
                (q[:, 1] - p[:, 1])[None, :]
            )

            low = np.minimum(
                low, np.where(use, y, np.inf).min(axis=1)
            )
            high = np.maximum(
                high, np.where(use, y, -np.inf).max(axis=1)
            )

    low[~np.isfinite(low)] = np.nan
    high[~np.isfinite(high)] = np.nan

    return low, high


def _without_tip(T, z0, z1, end):
    """How far along the span there is a profile worth the name. A tip that is rounded off as seen from above runs out
    into nothing: the loft goes as far as the profile keeps some size, and the rest is added to it."""
    data = _stations(T, z0, z1, end, False)

    if len(data) < 9:
        return z0, z1

    chord = np.array([s["right"] - s["left"] for s in data])
    tall = np.array([s["top"] - s["bottom"] for s in data])
    ok = (chord > 0.45 * np.median(chord)) & (tall > 0.25 * np.median(tall))
    k = len(data) // 2

    if not ok[k]:
        return z0, z1

    i, j = k, k
    while i > 0 and ok[i - 1]:
        i -= 1
    while j < len(data) - 1 and ok[j + 1]:
        j += 1

    lo = z0 if i == 0 and data[0]["t"] <= 0.035 else data[i]["z"]
    hi = z1 if j == len(data) - 1 and data[-1]["t"] >= 0.965 else data[j]["z"]

    return (lo, hi) if hi - lo > 0.6 * (z1 - z0) else (z0, z1)


def _stations(T, z0, z1, end, strict=True):
    """More stations than loft sketches, including near both ends."""
    L = z1 - z0

    t = np.unique(np.r_[
        0., 0.015, 0.035,
        np.linspace(0.06, 0.94, 23),
        0.965, 0.985, 1.
    ])

    inset = min(0.003, L * 1.e-5)
    data = []

    for x in t:
        _check(end)

        z = z0 + x * L
        actual = float(np.clip(z, z0 + inset, z1 - inset))

        pp = _polys(T, actual)
        P = _outer(pp)

        if P is None or len(P) < 5:
            continue

        positive = [q for q in pp if area2(q) > 0]
        Q = np.vstack(positive) if positive else P

        data.append(dict(
            t=float(x),
            z=float(z),
            actual=actual,
            pp=pp,
            P=P,
            left=float(Q[:, 0].min()),
            right=float(Q[:, 0].max()),
            bottom=float(Q[:, 1].min()),
            top=float(Q[:, 1].max()),
            area=float(sum(area2(q) for q in pp)),
        ))

    if not strict:
        return data

    if len(data) < 11:
        return None

    if data[0]["t"] > 0.035 or data[-1]["t"] < 0.965:
        return None

    return data


# ----------------------------------------------------------------------
# Robust spanwise fitting
# ----------------------------------------------------------------------

def _mat(t, degree):
    return np.vander(2. * np.asarray(t) - 1.,
                     degree + 1, increasing=True)


def _models(t, degree):
    """Well-spaced minimal samples for deterministic consensus."""
    n = len(t)
    k = degree + 1
    grid = np.unique(np.linspace(0, n - 1, min(n, 13))
                     .round().astype(int))

    choices = []
    for ids in itertools.combinations(grid, k):
        if t[ids[-1]] - t[ids[0]] < 0.40:
            continue
        if np.min(np.diff(t[list(ids)])) < 0.055:
            continue
        choices.append(ids)

    if len(choices) > 100:
        idx = np.linspace(0, len(choices) - 1, 100).astype(int)
        choices = [choices[i] for i in idx]

    return choices


def _robust(t, Y, err, outward=0, max_degree=3):
    """Fit each column independently.

    outward=+1 for upper/right, -1 for lower/left.
    Missing material usually displaces an observation inwards.

    Return fitted values and a mask of observations supported by
    the selected model.
    """
    Y = np.asarray(Y, float)
    single = Y.ndim == 1
    if single:
        Y = Y[:, None]

    n, k = Y.shape
    finite = np.isfinite(Y)
    count = finite.sum(axis=0)
    values = np.where(finite, Y, 0.)

    best = np.full(k, -np.inf)
    fitted = np.full_like(Y, np.nan)

    for degree in range(1, max_degree + 1):
        X = _mat(t, degree)

        for ids in _models(t, degree):
            ids = np.asarray(ids, int)
            usable = finite[ids].all(axis=0)

            if not np.any(usable):
                continue

            try:
                M = X @ np.linalg.inv(X[ids])
            except np.linalg.LinAlgError:
                continue

            pred = M @ values[ids]
            residual = Y - pred

            close = finite & (np.abs(residual) <= err)
            score = close.sum(axis=0).astype(float)

            # A cut-away stretch is allowed to be missing. A span
            # model buried inside broad stretches of intact skin
            # deserves a substantial penalty.
            if outward:
                outside = finite & (outward * residual > 2. * err)
                score -= 0.65 * outside.sum(axis=0)

            score -= 1.2 * (degree - 1)
            score -= 0.05 * np.where(
                close, np.abs(residual) / err, 0.
            ).sum(axis=0)

            improve = usable & (score > best)

            if np.any(improve):
                fitted[:, improve] = pred[:, improve]
                best[improve] = score[improve]

        # Refitting is done below after all degrees have competed.

    support = finite & (np.abs(Y - fitted) <= 1.5 * err)

    for j in range(k):
        valid = finite[:, j]
        use = support[:, j]

        if use.sum() < max(4, int(0.28 * count[j])):
            if valid.sum() < 3:
                continue

            # The column has very little consensus. A straight
            # interpolation of observed stations is a last resort.
            fitted[:, j] = np.interp(
                t, t[valid], Y[valid, j]
            )
            support[:, j] = valid
            continue

        # Refit the lowest degree consistent with the consensus.
        chosen = fitted[:, j]

        for degree in range(1, max_degree + 1):
            if use.sum() < degree + 2:
                break

            X = _mat(t, degree)
            coef = np.linalg.lstsq(
                X[use], Y[use, j], rcond=None
            )[0]
            pred = X @ coef

            error = np.abs(pred[use] - Y[use, j])

            if np.quantile(error, 0.90) < 0.75 * err:
                chosen = pred
                break

        fitted[:, j] = chosen
        support[:, j] = valid & (
            np.abs(Y[:, j] - chosen) <= 1.5 * err
        )

    if single:
        return fitted[:, 0], support[:, 0]

    return fitted, support


def _fill_across(P, x):
    """Fill columns that could not be measured at any span station."""
    P = P.copy()

    for i in range(len(P)):
        ok = np.isfinite(P[i])
        if ok.sum() < 5:
            raise ValueError("insufficient skin")
        if not ok.all():
            P[i, ~ok] = PchipInterpolator(
                x[ok], P[i, ok], extrapolate=True
            )(x[~ok])

    return P


def _edge_values(P, x, left, centre, chord):
    """Actual extremes at a sharp, blunt or rounded edge."""
    d = P[:, 0] - x
    if not left:
        d = -d

    near = np.abs(d) <= max(0.0003, 2.e-6 * chord)

    if not np.any(near):
        return np.nan, np.nan

    y = P[near, 1]

    if np.ptp(y) < max(0.003, 0.00005 * chord):
        return float(y.mean()), float(y.mean())

    return float(y.min()), float(y.max())


def _outline(t, raw, err, outward):
    """The leading or trailing edge as seen from above. Mostly a line or a gentle curve; a rounded tip or a fin
    needs more than one polynomial can do."""
    fit, good = _robust(t, raw, err, outward)
    if np.isfinite(fit).all() and good.mean() > 0.7 or len(t) < 9:
        return fit, good
    from scipy.interpolate import make_splrep
    w = np.ones(len(t))
    for _ in range(6):                            # what stands back is a cut-out: it counts less and less
        s = make_splrep(t, raw, w=w, k=3, s=len(t) * (0.7 * err) ** 2)(t)
        off = outward * (raw - s)
        w = np.where(off < -2. * err, 0.02, np.where(off > 4. * err, 0.2, 1.))
    ok = np.abs(raw - s) <= 2. * err
    if ok.mean() < 0.6 or ok.mean() <= good.mean() or np.abs(np.diff(s, 2)).max() > 0.2 * np.ptp(raw) + err:
        return fit, good
    return s, ok


def _square_end(data, t, sign, chord):
    """Is the profile cut off at this end, as where a rudder is hinged? -> its two corners at every station, or None.
    A groove for the hinge does not matter: that is cut into the straight end later."""
    low, high, ok = np.zeros((len(data), 2)), np.zeros((len(data), 2)), np.zeros(len(data), bool)

    for i, s in enumerate(data):
        P = s["P"]
        Q = P[sign * P[:, 0] > (sign * P[:, 0]).max() - 0.12 * chord]
        if len(Q) < 2:
            continue
        lo = Q[np.argmax(sign * Q[:, 0] - Q[:, 1])]
        hi = Q[np.argmax(sign * Q[:, 0] + Q[:, 1])]
        low[i], high[i] = lo, hi
        d = hi - lo
        w = float(np.linalg.norm(d))
        if w < 0.1 or w < 0.45 * np.ptp(P[:, 1]) and w < 0.6 * np.ptp(Q[:, 1]) or abs(d[1]) < 0.7 * w:
            continue
        out = np.array([d[1], -d[0]]) * sign / w
        ok[i] = ((Q - lo) @ out).max() < 0.05 * w       # a round nose stands out beyond that line

    if ok.sum() < max(3, 0.55 * len(data)):
        return None

    at = np.where(ok[:, None], np.c_[low, high], np.nan)
    fit, good = _robust(t, at, 0.1, 0)

    if not np.isfinite(fit).all() or good[ok].mean() < 0.5:
        return None

    return fit[:, :2], fit[:, 2:]


def _measure(data, end):
    t = np.array([s["t"] for s in data])
    raw_l = np.array([s["left"] for s in data])
    raw_r = np.array([s["right"] for s in data])

    chord = float(np.median(raw_r - raw_l))
    if chord < 1.e-4:
        return None

    edge_err = max(0.025, min(0.10, 0.0006 * chord))

    left, good_l = _outline(t, raw_l, edge_err, -1)
    right, good_r = _outline(t, raw_r, edge_err, +1)

    if not np.isfinite(left).all() or not np.isfinite(right).all():
        return None

    if np.any(right - left < 0.10 * chord):
        return None

    # Cosine spacing captures the strong curvature at a rounded nose.
    angle = np.linspace(0., np.pi, 121)
    x = 0.5 * (1. - np.cos(angle))

    lower, upper = [], []

    for i, s in enumerate(data):
        _check(end)

        c = right[i] - left[i]
        X = left[i] + x * c

        lo, hi = _rays(s["pp"], X)

        for j, good in ((0, good_l[i]), (-1, good_r[i])):
            if good:
                a, b = _edge_values(
                    s["P"], X[j], j == 0,
                    0.5 * (s["top"] + s["bottom"]), c
                )
                lo[j], hi[j] = a, b
            else:
                lo[j], hi[j] = np.nan, np.nan

        lower.append(lo)
        upper.append(hi)

    lower = np.asarray(lower)
    upper = np.asarray(upper)

    _check(end)

    # The tolerance is for finding surface agreement across span,
    # independently of the final geometric acceptance tolerance.
    err = max(0.035, min(0.075, chord * 0.0005))

    L, ML = _robust(t, lower, err, -1)
    _check(end)
    U, MU = _robust(t, upper, err, +1)
    _check(end)

    L = _fill_across(L, x)
    U = _fill_across(U, x)

    # The model is constrained to the observed common skin only.
    # A very narrow accidental inversion at a sharp edge is harmless.
    # Towards a sharp edge the two sides are continued on their own and may cross; they are brought together below.
    inner = (x > 0.04) & (x < 0.96)
    if np.nanmax((L - U)[:, inner]) > 0.12 or not np.isfinite(L).all() or not np.isfinite(U).all():
        return None

    mid = 0.5 * (L + U)
    half = np.maximum(0., 0.5 * (U - L))
    L, U = mid - half, mid + half

    # Force an edge to be consistently sharp or consistently blunt.
    # Avoid a zero-length line appearing in only one loft section.
    for j in (0, -1):
        if np.median(U[:, j] - L[:, j]) < 0.025:
            L[:, j] = U[:, j] = mid[:, j]
        elif np.min(U[:, j] - L[:, j]) < 0.002:
            half = np.maximum((U[:, j] - L[:, j]) / 2, 0.001)
            L[:, j] = mid[:, j] - half
            U[:, j] = mid[:, j] + half

    _tips_between(L, U)

    support = (ML.sum() + MU.sum()) / max(
        1, np.isfinite(lower).sum() + np.isfinite(upper).sum()
    )

    if support < 0.42:
        return None

    X = left[:, None] + (right - left)[:, None] * x
    lower_, upper_, square = np.stack([X, L], axis=2), np.stack([X, U], axis=2), []

    for sign in (-1, 1):
        corners = _square_end(data, t, sign, chord)
        square.append(corners is not None)
        if corners is None:
            continue
        # the skin runs straight on to its corner: next to it the rays tell about the groove, and not about the skin
        for side, corner in zip((lower_, upper_), corners):
            for i in range(len(t)):
                keep = np.nonzero(sign * (corner[i, 0] - X[i]) > 0.02 * chord)[0]
                if len(keep) < 20:
                    continue
                k = keep[-1] if sign > 0 else keep[0]
                js = np.arange(k, len(x)) if sign > 0 else np.arange(k, -1, -1)
                skin_ = keep[-16:] if sign > 0 else keep[:16]
                line = np.polyfit(side[i, skin_, 0], side[i, skin_, 1], 1)
                y = float(np.polyval(line, corner[i, 0]))
                if abs(y - corner[i, 1]) < 0.25:  # where the skin leads to; the corner itself may be rounded
                    corner[i, 1] = y
                side[i, js] = side[i, k] + np.linspace(0, 1, len(js))[:, None] * (corner[i] - side[i, k])

    return dict(
        x=x, t=t, square=square,
        z=np.array([s["z"] for s in data]),
        left=left, right=right,
        lower=lower_,
        upper=upper_,
        observed_l=lower,
        observed_u=upper,
        mask_l=ML,
        mask_u=MU,
        support=float(support),
    )


# ----------------------------------------------------------------------
# Persistent control-surface recesses
# ----------------------------------------------------------------------

def _walk(P, i, j):
    if i <= j:
        return P[i:j + 1]
    return np.vstack([P[i:], P[:j + 1]])


def _edge_chain(P, lower, upper, left):
    """Follow the actual boundary around one end of the chord."""
    i = int(np.argmin(np.linalg.norm(P - lower, axis=1)))
    j = int(np.argmin(np.linalg.norm(P - upper, axis=1)))

    A = _walk(P, i, j)
    B = _walk(P, j, i)[::-1]

    if left:
        Q = A if A[:, 0].mean() < B[:, 0].mean() else B
    else:
        Q = A if A[:, 0].mean() > B[:, 0].mean() else B

    if len(Q) < 3:
        return None

    Q = Q.copy()
    Q[0] = lower
    Q[-1] = upper

    d = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    Q = Q[np.r_[True, d > 1.e-6]]

    return Q if len(Q) >= 3 else None


def _resample(P, count):
    d = np.r_[0., np.cumsum(
        np.linalg.norm(np.diff(P, axis=0), axis=1)
    )]
    if d[-1] < 1.e-7:
        raise ValueError("short contour")
    t = np.linspace(0., d[-1], count)
    return np.column_stack([
        np.interp(t, d, P[:, j]) for j in range(2)
    ])


def _corner_ids(P):
    Q = loops.simplify_open(P, 0.025)

    if len(Q) < 3:
        return []

    D = np.diff(Q, axis=0)
    length = np.linalg.norm(D, axis=1)
    D /= np.maximum(length, 1.e-12)[:, None]

    cos = np.einsum("ij,ij->i", D[:-1], D[1:])
    turn = np.arccos(np.clip(cos, -1., 1.))

    return [i + 1 for i in range(len(turn))
            if turn[i] > 0.32 and
            min(length[i], length[i + 1]) > 0.08]


def _persistent_edge(data, skin, j, left):
    """Keep an edge recess only when it repeats along the span.

    A local notch belongs to the residual search. This method is for
    a groove or step that is already part of the basic profile.
    """
    selected = []

    for i, s in enumerate(data):
        lo = skin["lower"][i, j]
        hi = skin["upper"][i, j]

        if np.linalg.norm(hi - lo) < 0.04:
            continue

        P = _edge_chain(s["P"], lo, hi, left)
        if P is None:
            continue

        c = skin["right"][i] - skin["left"][i]

        # Reject a path that has entered an unrelated pocket.
        if np.ptp(P[:, 0]) > 0.28 * c:
            continue

        Q = loops.simplify_open(P, 0.025)
        ids = _corner_ids(Q)

        if len(ids) < 2:
            continue

        # A recess has at least one substantial inward turn.
        D = np.diff(Q, axis=0)
        D /= np.maximum(np.linalg.norm(D, axis=1), 1.e-12)[:, None]
        turn = D[:-1, 0] * D[1:, 1] - D[:-1, 1] * D[1:, 0]

        if not (np.any(turn > 0.20) and np.any(turn < -0.20)):
            continue

        R = _resample(Q, 65)
        C = 0.5 * (lo + hi)

        selected.append((i, Q, (R - C) / c))

    if len(selected) < max(5, int(0.60 * len(data))):
        return None

    R = np.array([s[2] for s in selected])
    med = np.median(R, axis=0)

    delta = np.linalg.norm(R - med, axis=2)
    score = np.quantile(delta, 0.85, axis=1)

    stable = score < 0.008
    if stable.sum() < 0.55 * len(data):
        return None

    # Choose a real template to retain its real corners.
    index = int(np.argmin(score))
    i, Q, _ = selected[index]

    Q = loops.simplify_open(Q, 0.035)
    if len(Q) > 28:
        return None

    return i, Q


def _carry_chain(template, lo, hi, chord_ratio):
    """Map an edge template while retaining its two attachment points."""
    P = template
    d = P[-1] - P[0]
    D = hi - lo

    e = _unit(d)
    g = _unit(D)
    f = np.array([-e[1], e[0]])
    h = np.array([-g[1], g[0]])

    A = P - P[0]
    s = (A @ e) / max(np.linalg.norm(d), 1.e-12)

    Q = lo + s[:, None] * D + (
        chord_ratio * (A @ f)
    )[:, None] * h

    Q[0] = lo
    Q[-1] = hi
    return Q


# ----------------------------------------------------------------------
# Corresponding loft profiles
# ----------------------------------------------------------------------

def _line(a, b):
    return dict(t="line", a=a.copy(), b=b.copy())


def _few(P, err):
    """Fit points for a spline. A curve somebody drew has a dozen of them. If it takes a hundred, they follow the
    unevenness of the mesh, and Fusion will not loft through all those ripples."""
    Q = None
    for e in (err, 2. * err, 4. * err):
        try:
            Q = loops.thin(np.array(P, float), e, False)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
        if len(Q) <= 24:
            return Q
    if Q is None:
        return None
    # a few points of the mesh lie beside the curve, and a hundred would follow them as well: most of them count
    d = np.r_[0., np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    w = np.ones(len(P))
    w[[0, -1]] = 1.e3
    try:
        for _ in range(3):
            C = make_smoothing(d, P, w, 0.03)
            off = np.linalg.norm(C(d) - P, axis=1)
            w[1:-1] = np.where(off[1:-1] > 0.06, 0.05, 1.)
        t = np.linspace(0., d[-1], 300)
        R = loops.thin(np.vstack([P[:1], C(t)[1:-1], P[-1:]]), 0.02, False)
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        return Q
    return R if len(R) <= 24 and np.quantile(off, 0.9) < 0.07 and off.max() < 0.4 else Q


def make_smoothing(d, P, w, err):
    """A smooth curve that passes the points at about the distance err"""
    from scipy.interpolate import make_splrep
    parts = [make_splrep(d, P[:, k], w=w, k=3, s=len(d) * err ** 2) for k in (0, 1)]
    return lambda t: np.stack([q(t) for q in parts], -1)


def _spline(P, err=0.015):
    P = np.asarray(P, float)
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    P = P[np.r_[True, d > 1.e-7]]

    if len(P) < 2:
        raise ValueError("empty spline")

    if len(P) == 2:
        return _line(P[0], P[-1])

    Q = _few(P, err)
    Q = np.asarray(P if Q is None else Q, float).copy()
    Q[0], Q[-1] = P[0], P[-1]

    return dict(t="spline", pts=Q)


def _profile(skin, i, ends):
    L = skin["lower"][i]
    U = skin["upper"][i]
    C = skin["right"][i] - skin["left"][i]

    j0, j1, nose, tail = ends

    E = []
    raw = []

    def add_side(P):
        E.append(_spline(P))
        raw.extend(P[:-1])

    def add_lines(P):
        for a, b in zip(P[:-1], P[1:]):
            if np.linalg.norm(a - b) < 1.e-7:
                raise ValueError("collapsed edge")
            E.append(_line(a, b))
            raw.append(a)

    # CCW: along the lower side, up the trailing edge, back along
    # the upper side, then around the nose.
    add_side(L[j0:j1 + 1])

    if tail is not None:
        k, Q = tail
        ref = skin["right"][k] - skin["left"][k]
        add_lines(_carry_chain(Q, L[j1], U[j1], C / ref))

    elif j1 < len(L) - 1:
        Q = np.vstack([L[j1:], U[j1:][::-1]])
        d = np.linalg.norm(np.diff(Q, axis=0), axis=1)
        Q = Q[np.r_[True, d > 1.e-7]]
        add_side(Q)

    elif np.linalg.norm(L[-1] - U[-1]) > 1.e-7:
        add_lines(np.vstack([L[-1], U[-1]]))

    add_side(U[j0:j1 + 1][::-1])

    if nose is not None:
        k, Q = nose
        ref = skin["right"][k] - skin["left"][k]
        add_lines(_carry_chain(Q, L[j0], U[j0], C / ref)[::-1])

    elif j0 > 0:
        Q = np.vstack([U[:j0 + 1][::-1], L[:j0 + 1]])
        d = np.linalg.norm(np.diff(Q, axis=0), axis=1)
        Q = Q[np.r_[True, d > 1.e-7]]
        add_side(Q)

    elif np.linalg.norm(L[0] - U[0]) > 1.e-7:
        add_lines(np.vstack([U[0], L[0]]))

    R = np.asarray(raw, float)
    q = loops.Loop(E, R)

    if q.area <= 0:
        raise ValueError("inverted profile")

    return q


def _edge_plan(data, skin):
    x = skin["x"]
    j0 = int(np.argmin(np.abs(x - 0.065)))
    j1 = int(np.argmin(np.abs(x - 0.935)))

    square = skin.get("square", (False, False))
    nose = None if square[0] else _persistent_edge(data, skin, j0, True)
    tail = None if square[1] else _persistent_edge(data, skin, j1, False)

    L, U = skin["lower"], skin["upper"]

    # A rounded edge has appreciable thickness very near its
    # extremity. Split that stretch off for adequate loft sampling.
    h = np.median(np.max(U[:, :, 1] - L[:, :, 1], axis=1))
    left = np.median(U[:, 4, 1] - L[:, 4, 1])
    right = np.median(U[:, -5, 1] - L[:, -5, 1])

    if nose is None and left < 0.08 * h or square[0]:
        j0 = 0
    if tail is None and right < 0.08 * h or square[1]:
        j1 = len(x) - 1

    return j0, j1, nose, tail


def _choose(skin, end):
    """Select two to five span stations using the actual loft blend.

    Compare only observed stretches that belong to the common skin.
    """
    Z = skin["z"]
    n = len(Z)

    M = np.concatenate(
        [skin["lower"], skin["upper"][:, ::-1]], axis=1
    )
    support = np.concatenate(
        [skin["mask_l"], skin["mask_u"][:, ::-1]], axis=1
    )

    ids = [0, n - 1]

    while True:
        _check(end)

        predicted = skins.blend(Z[ids], M[ids], Z)
        D = np.linalg.norm(predicted - M, axis=2)

        error = np.zeros(n)
        for i in range(n):
            d = D[i, support[i]]
            if len(d):
                error[i] = max(
                    float(np.quantile(d, 0.95)),
                    0.6 * float(np.quantile(d, 0.995))
                )

        error[ids] = 0.

        # Sections very close to an existing one are poor controls
        # for a cubic loft and can make its neighbours oscillate.
        for i in range(n):
            if min(abs(Z[i] - Z[k]) for k in ids) < 0.055 * np.ptp(Z):
                error[i] = 0.

        worst = int(np.argmax(error))

        if error[worst] <= 0.055 or len(ids) >= 5 and (
                error[worst] <= 0.2 or len(ids) >= 9):
            return ids, float(error.max())

        ids.append(worst)
        ids.sort()


def _loft(Z, Q, a, u, v):
    if len(Q) < 2:
        return None

    kinds = [[e["t"] for e in q.ents] for q in Q]
    if any(k != kinds[0] for k in kinds[1:]):
        return None

    M = skins.in_step(Q)
    if M is None or not np.isfinite(M).all():
        return None

    for P in M:
        if area2(P) <= 0:
            return None

    return dict(
        type="loft",
        name="Wing",
        op="new",
        body=0,
        piece=0,
        dir=1,
        distance=float(Z[-1] - Z[0]),
        plane=_plane(a, u, v, Z[0]),
        loops=[Q[0]],
        plane2=_plane(a, u, v, Z[-1]),
        loops2=[Q[-1]],
        mids=[
            dict(plane=_plane(a, u, v, z), loops=[q])
            for z, q in zip(Z[1:-1], Q[1:-1])
        ],
    )


def _fitted(data, a, u, v, end):
    skin = _measure(data, end)
    if skin is None:
        return None

    ids, drift = _choose(skin, end)
    plan = _edge_plan(data, skin)

    Q = []

    for i in ids:
        _check(end)
        Q.append(_profile(skin, i, plan))

    trace("wing sections", len(ids),
          "drift", round(drift, 4),
          "support", round(skin["support"], 3),
          "entities", [len(q.ents) for q in Q])

    return _loft(skin["z"][ids], Q, a, u, v)


def _fallback(data, a, u, v):
    """Carry the largest existing outline without spline fitting."""
    s = max(data, key=lambda x: abs(area2(x["P"])))
    P = loops.simplify(s["P"], 0.025)

    if len(P) < 4 or len(P) > 320:
        return None

    if area2(P) < 0:
        P = P[::-1].copy()

    lo = P.min(0)
    size = np.ptp(P, axis=0)
    if size.min() < 1.e-6:
        return None

    UV = (P - lo) / size
    Q = []

    for station in (data[0], data[-1]):
        box = np.array([station["left"], station["bottom"]])
        scale = np.array([
            station["right"] - station["left"],
            station["top"] - station["bottom"],
        ])

        R = box + UV * scale
        E = [_line(p, q) for p, q in zip(R, np.roll(R, -1, axis=0))]
        Q.append(loops.Loop(E, R))

    return _loft(
        np.array([data[0]["z"], data[-1]["z"]]),
        Q, a, u, v
    )


# ----------------------------------------------------------------------
# Direct spanwise tube recognition
# ----------------------------------------------------------------------

def _circle(P):
    """Algebraic fit followed by geometric radius measurement."""
    O = P.mean(axis=0)
    Q = P - O

    A = np.column_stack([2. * Q, np.ones(len(P))])
    b = np.einsum("ij,ij->i", Q, Q)

    x, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank < 3:
        return None

    c = O + x[:2]
    d = np.linalg.norm(P - c, axis=1)
    r = float(np.median(d))

    if r <= 0.:
        return None

    return c, r, np.abs(d - r)


def _arcs(P, chord):
    """Circle candidates from complete bores and concave stretches."""
    if len(P) < 7:
        return []

    P = loops.simplify(P, 0.002)
    if len(P) < 7:
        return []

    out = []

    def propose(Q, complete):
        got = _circle(Q)
        if got is None:
            return

        c, r, err = got

        if not 0.08 < r < 0.40 * chord:
            return

        if np.quantile(err, 0.95) > max(0.012, 0.002 * r):
            return

        d = Q - c
        theta = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        sweep = theta[-1] - theta[0]

        if not complete and sweep > -0.65:
            return

        # Extend the seed to all matching vertices on this outline.
        rad = np.linalg.norm(P - c, axis=1)
        mask = np.abs(rad - r) <= max(0.025, 0.004 * r)

        if mask.sum() < 7:
            return

        fit = _circle(P[mask])
        if fit is None:
            return

        c, r, error = fit
        if np.quantile(error, 0.90) > max(0.018, 0.003 * r):
            return

        angle = np.sort(np.arctan2(
            P[mask, 1] - c[1], P[mask, 0] - c[0]
        ))
        gap = np.diff(np.r_[angle, angle[0] + 2. * np.pi])
        coverage = float(2. * np.pi - gap.max())

        if coverage < 1.30:
            return

        if any(np.linalg.norm(c - p) < 0.04 and
               abs(r - q) < 0.04 for p, q, _ in out):
            return

        out.append((c, r, coverage))

    if area2(P) < 0:
        propose(P, True)

    # The bore can open into the exterior here. Its concave arc then
    # belongs to the positive outer contour.
    n = len(P)
    for count in (9, 15, 25):
        if count > n:
            continue

        for i in range(0, n, max(3, count // 3)):
            Q = P[(i + np.arange(count)) % n]

            D = np.diff(Q, axis=0)
            D /= np.maximum(
                np.linalg.norm(D, axis=1), 1.e-12
            )[:, None]

            turn = (D[:-1, 0] * D[1:, 1] -
                    D[:-1, 1] * D[1:, 0])

            if np.sum(turn < -0.003) < 0.55 * len(turn):
                continue

            if np.sum(turn) > -0.45:
                continue

            propose(Q, False)

    return out


def _bores(data, end):
    # Several well-spaced witnesses are more valuable than many
    # immediately neighbouring slices.
    stations = np.unique(np.linspace(
        0, len(data) - 1, min(11, len(data))
    ).round().astype(int))

    observations = []

    for i in stations:
        _check(end)

        s = data[i]
        chord = s["right"] - s["left"]

        for P in s["pp"]:
            for centre, r, sweep in _arcs(P, chord):
                observations.append((i, centre, r, sweep))

    if not observations:
        return []

    X = np.array([
        [c[0], c[1], r] for _, c, r, _ in observations
    ])

    tree = cKDTree(X)
    groups = []

    for j, row in enumerate(X):
        ids = tree.query_ball_point(row, 0.055)

        by_station = {}
        for k in ids:
            i, c, r, sweep = observations[k]
            if i not in by_station or sweep > by_station[i][2]:
                by_station[i] = (c, r, sweep)

        if len(by_station) < max(3, int(0.36 * len(stations))):
            continue

        present = np.array(sorted(by_station))
        times = np.array([data[i]["t"] for i in present])

        if np.ptp(times) < 0.45:
            continue

        values = list(by_station.values())
        C = np.array([q[0] for q in values])
        R = np.array([q[1] for q in values])
        sweep = np.array([q[2] for q in values])

        c = np.median(C, axis=0)
        r = float(np.median(R))

        if np.max(np.linalg.norm(C - c, axis=1)) > 0.045:
            continue

        if np.ptp(R) > 0.05:
            continue

        if np.median(sweep) < 2.2:
            continue

        score = len(values) * float(np.mean(sweep)) * r
        groups.append((score, c, r))

    result = []

    for _, c, r in sorted(groups, key=lambda q: -q[0]):
        if any(np.linalg.norm(c - p) < 0.06 and
               abs(r - q) < 0.06 for p, q in result):
            continue
        result.append((c, r))

    return result


def _circle_cut(c, r, a, u, v, z0, z1):
    theta = np.linspace(0., 2. * np.pi, 128, endpoint=False)
    P = c + r * np.column_stack([np.cos(theta), np.sin(theta)])

    q = loops.Loop(
        [dict(t="circle", c=c.copy(), r=float(r))],
        P,
    )

    return dict(
        type="extrude",
        name="Spar tube",
        op="cut",
        plane=_plane(a, u, v, z0),
        loops=[q],
        dir=1,
        distance=float(z1 - z0),
        body=0,
        piece=0,
    )


def _tube_clear(source, c, r, a, u, v, z0, z1):
    """A full-span cut must not pass through a blind end or a rib."""
    inset = min(0.025, 0.08 * r)
    radius = r - inset

    if radius <= 0.:
        return False

    core = md.Manifold.cylinder(
        float(z1 - z0), float(radius), float(radius), 96
    )

    origin = a * z0 + c[0] * u + c[1] * v
    M = np.c_[u, v, a, origin]

    core = core.transform(M.astype(float))
    blocked = source ^ core

    if blocked.status() != md.Error.NoError:
        return False

    allowed = max(0.0005, 0.0002 * np.pi * radius**2)
    return abs(float(blocked.volume())) < allowed


def _tubes(h, source, data, fs, H, hit, axes, end, publish):
    a, u, v, z0, z1 = axes

    for c, r in _bores(data, end):
        _check(end)

        try:
            if not _tube_clear(source, c, r, a, u, v, z0, z1):
                continue

            f = _circle_cut(c, r, a, u, v, z0, z1)

            G = verify.simulate([f], 1, start=[H])[0]

            if G is None or G.is_empty():
                continue

            if G.status() != md.Error.NoError:
                continue

            now = h.far(h.P, G, hand.NEAR) < hand.NEAR
            gain = int(now.sum() - hit.sum())

            if gain < 2:
                continue

            fs = fs + [f]
            H, hit = G, now

            publish(copy.deepcopy(fs))

            trace("wing tube", c.tolist(), round(r, 5),
                  "gain", gain)

        except (ValueError, RuntimeError, IndexError,
                np.linalg.LinAlgError):
            continue

    return fs, H, hit


# ----------------------------------------------------------------------
# Hand integration and publication
# ----------------------------------------------------------------------

def _finish(fs, m):
    fs = list(fs)

    if not fs:
        return None

    fs[0]["op"] = "new"

    # Directly measured tubes already have their correct end planes.
    # Only regular residual extrusions need the usual overshoot.
    extra = [
        f for f in fs[1:]
        if f["type"] == "extrude" and f.get("name") != "Spar tube"
    ]

    if extra:
        overshoot(extra, m)

    for f in fs:
        f["body"] = 0
        f.setdefault("piece", 0)

    return fs


# ----------------------------------------------------------------------
# Corner-tracked lofts, acute trailing edges and loft safety
# ----------------------------------------------------------------------


def _wl_cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _wl_positive(P):
    P = np.asarray(P, float)
    return P.copy() if area2(P) > 0 else P[::-1].copy()


def _wl_clean(P, eps=0.0005):
    P = np.asarray(P, float)
    if len(P) < 3:
        raise ValueError("short outline")

    d = np.linalg.norm(P - np.roll(P, 1, axis=0), axis=1)
    P = P[d > eps]

    if len(P) < 3:
        raise ValueError("collapsed outline")

    return _wl_positive(P)


def _wl_length(P):
    return float(np.linalg.norm(
        np.diff(P, axis=0), axis=1
    ).sum())


def _wl_closed_sample(P, n=128):
    P = _wl_positive(P)
    return _resample(np.vstack([P, P[:1]]), n + 1)[:-1]


def _wl_chain(P, i, j):
    if i < j:
        return P[i:j + 1].copy()
    return np.vstack([P[i:], P[:j + 1]])


def _wl_sections(m, T, axes, end):
    """Recover the real mesh stations where the mesh supplies them.

    The regular sections used by wing() are excellent witnesses for
    skin fitting. The original mesh rings are particularly valuable
    for finding a genuine break in the spanwise rails.
    """
    a, u, v, z0, z1 = axes
    L = z1 - z0

    z = m.V @ a
    eps = max(0.0001, 2.e-6 * L)

    order = np.argsort(z)
    zs = z[order]

    groups = np.split(
        order, np.flatnonzero(np.diff(zs) > eps) + 1
    )

    candidates = []

    for ids in groups:
        if len(ids) < 6:
            continue

        P = m.V[ids] @ np.column_stack([u, v])
        b = np.ptp(P, axis=0)

        if b.min() < 0.001:
            continue

        candidates.append((
            float(np.median(z[ids])),
            float(np.prod(b)),
            len(ids),
        ))

    if candidates:
        scale = max(q[1] for q in candidates)
        candidates = [
            q for q in candidates
            if q[1] >= 0.035 * scale
        ]

    if len(candidates) > 48:
        # Keep more densely supported rings, but do not discard
        # the extreme ones.
        candidates = sorted(
            candidates, key=lambda q: -q[2]
        )[:48]

    actual = [z0, z1]
    actual.extend(q[0] for q in candidates
                  if z0 + eps < q[0] < z1 - eps)

    actual = sorted(actual)

    compact = []
    for z in actual:
        if not compact or z - compact[-1] > 4. * eps:
            compact.append(z)

    if (len(compact) < 5 or
            np.max(np.diff(compact)) > 0.40 * L):
        compact.extend(np.linspace(z0, z1, 17).tolist())

    compact = np.asarray(sorted(set(compact)), float)

    # Merge duplicate regular and measured stations.
    Z = []
    for z in compact:
        if not Z or z - Z[-1] > 4. * eps:
            Z.append(float(z))

    out = []

    for z in Z:
        _check(end)

        inset = min(0.0002, L * 1.e-6)
        actual_z = float(np.clip(z, z0 + inset, z1 - inset))

        pp = _polys(T, actual_z)

        P = _outer(pp)

        if P is None or len(P) < 3:
            continue

        try:
            P = _wl_clean(P)
        except ValueError:                        # a scrap beyond the tip
            continue

        out.append(dict(
            z=float(z),
            actual=actual_z,
            t=float((z - z0) / L),
            P=P,
            pp=pp,
            left=float(P[:, 0].min()),
            right=float(P[:, 0].max()),
            bottom=float(P[:, 1].min()),
            top=float(P[:, 1].max()),
            area=float(area2(P)),
        ))

    return out


# ----------------------------------------------------------------------
# Correspondence of persistent corners
# ----------------------------------------------------------------------


def _wl_landmarks(P):
    """Strong turns and persistent straight-to-curve transitions.

    Each candidate has a position on the closed perimeter and a
    strength. The strength distinguishes a chine from tessellation
    vertices on a smooth curve.
    """
    P = _wl_clean(P)
    size = float(np.linalg.norm(np.ptp(P, axis=0)))

    eps = max(0.003, min(0.025, 0.00020 * size))
    Q = loops.simplify(P, eps)
    Q = _wl_positive(Q)

    if len(Q) < 3:
        return [], Q

    E = np.roll(Q, -1, axis=0) - Q
    length = np.linalg.norm(E, axis=1)
    D = E / np.maximum(length, 1.e-12)[:, None]

    before = np.roll(D, 1, axis=0)
    turn = np.arctan2(
        _wl_cross(before, D),
        np.einsum("ij,ij->i", before, D),
    )

    perimeter = float(length.sum())
    s = np.r_[0., np.cumsum(length[:-1])] / perimeter

    candidates = []

    for j in range(len(Q)):
        a = abs(float(turn[j]))
        prev = length[j - 1]
        nxt = length[j]

        strong = a > 0.24

        # A long straight side ending at an almost tangent roof
        # deserves a landmark even when the angular break is small.
        long_enough = max(prev, nxt) > 0.072 * perimeter
        unequal = max(prev, nxt) > 2.4 * min(prev, nxt)

        transition = (
            long_enough and unequal and a > 0.018
        )

        if not strong and not transition:
            continue

        weight = a + (0.16 if transition else 0.)

        candidates.append(dict(
            index=j,
            point=Q[j].copy(),
            share=float(s[j]),
            turn=float(turn[j]),
            weight=float(weight),
        ))

    # Thin out clusters of nearly coincident weak landmarks.
    selected = []

    for q in sorted(candidates, key=lambda q: -q["weight"]):
        if any(
            min(abs(q["share"] - k["share"]),
                1. - abs(q["share"] - k["share"])) < 0.012
            for k in selected
        ):
            continue
        selected.append(q)

    selected.sort(key=lambda q: q["index"])

    # Retain original points between corners. The simplifier was
    # only used to identify changes of direction.
    for q in selected:
        q["index"] = int(np.argmin(
            np.linalg.norm(P - q["point"], axis=1)
        ))
        q["point"] = P[q["index"]].copy()

    return selected, P


def _wl_normalised(P):
    lo = P.min(axis=0)
    size = np.maximum(np.ptp(P, axis=0), 1.e-8)
    return (P - lo) / size


def _wl_reference_marks(ref, other):
    """Match by normalised position and by relative perimeter.

    Relative perimeter is measured from a matched anchor. This
    removes dependence on where manifold started a contour.
    """
    A, P = ref
    B, Q = other

    if not A or not B:
        return {}

    X = _wl_normalised(P)
    Y = _wl_normalised(Q)

    Axy = np.array([X[q["index"]] for q in A])
    Bxy = np.array([Y[q["index"]] for q in B])

    d = np.linalg.norm(
        Axy[:, None] - Bxy[None], axis=2
    )

    best = None

    anchor = sorted(
        ((d[i, j], i, j)
         for i in range(len(A))
         for j in range(len(B))),
        key=lambda x: x[0]
    )[:8]

    for _, i, j in anchor:
        sa = np.array([
            (q["share"] - A[i]["share"]) % 1.
            for q in A
        ])
        sb = np.array([
            (q["share"] - B[j]["share"]) % 1.
            for q in B
        ])

        delta = np.abs(sa[:, None] - sb[None])
        delta = np.minimum(delta, 1. - delta)

        ta = np.array([q["turn"] for q in A])
        tb = np.array([q["turn"] for q in B])

        mismatch = (
            np.sign(ta[:, None]) != np.sign(tb[None])
        ).astype(float)

        cost = (
            d + 1.5 * delta +
            0.10 * mismatch +
            0.035 * np.abs(ta[:, None] - tb[None])
        )

        rows, cols = linear_sum_assignment(cost)

        mapping = {
            int(r): int(c)
            for r, c in zip(rows, cols)
            if d[r, c] < 0.20 and
            delta[r, c] < 0.10 and
            cost[r, c] < 0.31
        }

        score = (
            len(mapping),
            -sum(cost[r, c] for r, c in mapping.items())
        )

        if best is None or score > best[0]:
            best = score, mapping

    return best[1] if best is not None else {}


def _wl_quadrants(P):
    """Virtual landmarks for a smooth oval inner outline."""
    P = _wl_positive(P)
    C = 0.5 * (P.min(axis=0) + P.max(axis=0))

    D = (P - C) / np.maximum(np.ptp(P, axis=0), 1.e-9)

    directions = np.array([
        [1., 0.], [0., 1.],
        [-1., 0.], [0., -1.]
    ])

    ids = [int(np.argmax(D @ e)) for e in directions]

    if len(set(ids)) < 4:
        return None

    return ids


def _wl_ordered(ids, n):
    if len(set(ids)) != len(ids):
        return False

    d = np.diff(np.r_[ids, ids[0]]) % n
    return bool(np.all(d > 0) and d.sum() == n)


def _wl_correspond(Ps, end, allow_round=False):
    marks = [_wl_landmarks(P) for P in Ps]
    n = len(marks)

    if n < 2:
        return None

    counts = np.array([len(q[0]) for q in marks])

    if np.median(counts) < 2:
        if not allow_round:
            return None

        chains = []

        for _, P in marks:
            ids = _wl_quadrants(P)
            if ids is None or not _wl_ordered(ids, len(P)):
                return None

            chains.append([
                _wl_chain(P, ids[k], ids[(k + 1) % len(ids)])
                for k in range(len(ids))
            ])

        return np.arange(n), chains

    typical = int(np.median(counts))
    candidates = sorted(
        range(n),
        key=lambda i: (
            abs(len(marks[i][0]) - typical),
            abs(i - (n - 1) / 2)
        )
    )[:5]

    best = None

    for ref_id in candidates:
        _check(end)

        ref = marks[ref_id]

        if len(ref[0]) < 2:
            continue

        mappings = [
            _wl_reference_marks(ref, q) for q in marks
        ]

        votes = np.zeros(len(ref[0]), int)

        for mapping in mappings:
            for k in mapping:
                votes[k] += 1

        stable = [
            j for j in range(len(votes))
            if votes[j] >= max(2, int(np.ceil(0.62 * n)))
        ]

        if not 2 <= len(stable) <= 20:
            continue

        good = []
        chains = []

        for i, ((A, P), mapping) in enumerate(zip(marks, mappings)):
            if any(j not in mapping for j in stable):
                continue

            ids = [A[mapping[j]]["index"] for j in stable]

            if not _wl_ordered(ids, len(P)):
                continue

            C = [
                _wl_chain(P, ids[k], ids[(k + 1) % len(ids)])
                for k in range(len(ids))
            ]

            if any(_wl_length(q) < 0.015 for q in C):
                continue

            good.append(i)
            chains.append(C)

        if len(good) < max(2, int(np.ceil(0.52 * n))):
            continue

        score = (
            len(good) + 0.20 * len(stable),
            sum(votes[j] for j in stable),
        )

        if best is None or score > best[0]:
            best = score, np.asarray(good, int), chains

    if best is None:
        return None

    return best[1], best[2]


# ----------------------------------------------------------------------
# Represent each corresponding chain by one entity
# ----------------------------------------------------------------------


def _wl_line_error(P):
    d = P[-1] - P[0]
    length = np.linalg.norm(d)

    if length < 1.e-9:
        return np.inf

    return float(np.max(
        np.abs(_wl_cross(P - P[0], d / length))
    ))


def _wl_arc(P, tolerance=0.023):
    """A circle through both ends with its centre on the bisector."""
    if len(P) < 4:
        return None

    p, q = P[0], P[-1]
    d = q - p
    length = float(np.linalg.norm(d))

    if length < 1.e-5:
        return None

    n = np.array([-d[1], d[0]]) / length
    mid = 0.5 * (p + q)

    X = P - mid
    y = X @ n

    A = 2. * y
    B = np.einsum("ij,ij->i", X, X) - 0.25 * length**2

    denom = float(A @ A)

    if denom < 1.e-12:
        return None

    offset = float(A @ B / denom)
    c = mid + offset * n
    r = float(np.linalg.norm(p - c))

    if r < 0.01 or r > 1000. * length:
        return None

    error = np.abs(np.linalg.norm(P - c, axis=1) - r)

    if float(error.max()) > tolerance:
        return None

    theta = np.unwrap(np.arctan2(
        P[:, 1] - c[1], P[:, 0] - c[0]
    ))

    sweep = float(theta[-1] - theta[0])

    if not 0.065 < abs(sweep) < 2. * np.pi - 0.005:
        return None

    if np.any(np.diff(theta) * np.sign(sweep) < -0.012):
        return None

    return dict(
        t="arc", a=p.copy(), b=q.copy(),
        c=c, r=r, ccw=bool(sweep > 0)
    )


def _wl_spline(P):
    P = np.asarray(P, float)

    if len(P) < 3 or _wl_line_error(P) < 0.0002:
        Q = _resample(P, 4)
    else:
        Q = _few(P, 0.014)
        if Q is None:
            Q = _resample(P, min(24, max(5, len(P))))

    Q = np.asarray(Q, float).copy()

    if len(Q) < 3:
        Q = _resample(P, 4)

    Q[0], Q[-1] = P[0], P[-1]

    return dict(t="spline", pts=Q)


def _wl_kinds(chains):
    """The simplest kind that works at every selected station."""
    result = []

    for group in zip(*chains):
        if max(_wl_line_error(P) for P in group) <= 0.018:
            result.append("line")
        elif all(_wl_arc(P) is not None for P in group):
            result.append("arc")
        else:
            result.append("spline")

    return result


def _wl_loop(chains, kinds):
    E = []
    raw = []

    for P, kind in zip(chains, kinds):
        if kind == "line":
            e = _line(P[0], P[-1])
        elif kind == "arc":
            e = _wl_arc(P)
            if e is None:
                raise ValueError("inconsistent arc")
        else:
            e = _wl_spline(P)

        E.append(e)
        raw.extend(P[:-1])

    q = loops.Loop(E, np.asarray(raw, float))

    if q.area <= 0.:
        raise ValueError("invalid corner profile")

    return q


def _wl_track(Z, chains, end):
    """Choose the fewest sketches needed by the observed rails."""
    Z = np.asarray(Z, float)
    if len(Z) < 2 or np.any(np.diff(Z) <= 0.):
        return None

    M = np.array([
        np.vstack([_resample(q, 25)[:-1] for q in section])
        for section in chains
    ])

    # Local cut-outs may displace one chain. Use broad agreement
    # along the chain rather than its most displaced vertex.
    use = np.ones(M.shape[:2], bool)
    whole = M.copy()

    if len(Z) >= 7:
        t = (Z - Z[0]) / (Z[-1] - Z[0])
        predicted = np.empty_like(M)

        for d in range(2):
            _check(end)
            predicted[:, :, d], _ = _robust(
                t, M[:, :, d], 0.10, 0, max_degree=3
            )

        deviation = np.linalg.norm(predicted - M, axis=2)

        good = np.isfinite(deviation)
        support = good & (deviation <= 0.20)

        for j in range(M.shape[1]):
            if support[:, j].sum() >= 0.60 * len(Z):
                use[:, j] = support[:, j]

        # Where a joint or a slit bites into a section, the skin goes on as it does in the others.
        bad = ~use & np.isfinite(predicted).all(axis=2)
        whole[bad] = predicted[bad]

        # A fully interrupted interior section is a poor loft control.
        eligible = use.mean(axis=1) > 0.55
    else:
        eligible = np.ones(len(Z), bool)

    ids = [0, len(Z) - 1]

    while True:
        _check(end)

        Q = skins.blend(Z[ids], whole[ids], Z)

        deviation = np.linalg.norm(Q - M, axis=2)
        score = np.zeros(len(Z))

        for i in range(len(Z)):
            if not eligible[i]:
                continue

            d = deviation[i, use[i]]
            if len(d):
                score[i] = max(
                    float(np.quantile(d, 0.95)),
                    0.75 * float(np.quantile(d, 0.995))
                )

        score[ids] = 0.
        worst = int(np.argmax(score))

        if score[worst] <= 0.055 or len(ids) >= 5:
            break

        ids.append(worst)
        ids.sort()

    def mended(i):
        """The chains of a section, or what the others say they would be"""
        if use[i].all():
            return chains[i]
        n = len(chains[i])
        ring = np.vstack([whole[i], whole[i][:1]])
        return [ring[24 * k:24 * k + 25] for k in range(n)]

    selected = [mended(i) for i in ids]
    kinds = _wl_kinds(selected)

    Q = [_wl_loop(C, kinds) for C in selected]

    trace("wing corner track",
          len(chains), "observations",
          "stations", [round(float(Z[i]), 4) for i in ids],
          "drift", round(float(score.max()), 4),
          "entities", kinds)

    return Z[ids], Q


def _wl_corner_track(data, inner, end):
    Z = []
    Ps = []

    for s in data:
        if inner:
            holes = [
                p for p in s["pp"]
                if area2(p) < -0.001
            ]

            if not holes:
                continue

            P = max(holes, key=lambda p: abs(area2(p)))

            # The second loft is for a persistent body cavity.
            # A small spar bore is better made as a circle cut.
            fraction = abs(area2(P)) / max(area2(s["P"]), 1.e-10)

            if fraction < 0.10:
                continue

            if len(holes) > 1:
                others = sum(abs(area2(q)) for q in holes)
                if abs(area2(P)) < 0.75 * others:
                    continue

        else:
            P = s["P"]

        Z.append(s["z"])
        Ps.append(_wl_positive(P))

    if len(Ps) < 2:
        return None

    if inner:
        if len(Ps) < 0.65 * len(data):
            return None

        L = data[-1]["z"] - data[0]["z"]

        if Z[-1] - Z[0] < 0.65 * L:
            return None

    result = _wl_correspond(Ps, end, allow_round=inner)

    if result is None:
        return None

    ids, chains = result
    Z = np.asarray(Z, float)[ids]

    if not inner:
        L = data[-1]["z"] - data[0]["z"]

        # A missing corner at an end cannot just shorten the part.
        if (Z[0] > data[0]["z"] + 0.025 * L or
                Z[-1] < data[-1]["z"] - 0.025 * L):
            return None

        Z[0] = data[0]["z"]
        Z[-1] = data[-1]["z"]

    return _wl_track(Z, chains, end)


# ----------------------------------------------------------------------
# Actual short closing edges
# ----------------------------------------------------------------------


def _wl_closing(P, right=True):
    """Find a real short trailing facet and return its two ends.

    Both neighbouring skin directions must point into the profile.
    This excludes an ordinary facet on a smoothly rounded nose.
    """
    P = _wl_positive(P)
    Q = loops.simplify(P, 0.002)

    if len(Q) < 4:
        return None

    chord = float(np.ptp(Q[:, 0]))
    if chord < 0.01:
        return None

    sign = 1. if right else -1.
    extreme = float(np.max(sign * Q[:, 0]))

    candidates = []

    for j in range(len(Q)):
        p = Q[j]
        q = Q[(j + 1) % len(Q)]

        d = q - p
        length = float(np.linalg.norm(d))

        if not 0.0005 < length < 0.12 * chord:
            continue

        if abs(d[1]) < 0.60 * length:
            continue

        setback = extreme - min(sign * p[0], sign * q[0])

        if setback > max(0.015, 0.0075 * chord):
            continue

        prev = _unit(Q[j - 1] - p)
        following = _unit(Q[(j + 2) % len(Q)] - q)

        # Both adjacent sides must head back into the chord.
        if sign * prev[0] > -0.40:
            continue
        if sign * following[0] > -0.40:
            continue

        # The two flanks should run in approximately the same
        # direction when both are traversed from the cap inward.
        if prev @ following < 0.40:
            continue

        low, high = (p, q) if p[1] <= q[1] else (q, p)

        candidates.append((
            setback + 0.01 * length,
            low.copy(), high.copy()
        ))

    if not candidates:
        return None

    _, low, high = min(candidates, key=lambda x: x[0])
    return low, high


def _wl_edges(data, right):
    hits = []

    for i, s in enumerate(data):
        got = _wl_closing(s["P"], right)
        if got is not None:
            hits.append((i, got[0], got[1]))

    if len(hits) < max(2, int(np.ceil(0.55 * len(data)))):
        return None

    z = np.array([data[i]["z"] for i, _, _ in hits])
    X = np.array([np.r_[p, q] for _, p, q in hits])

    widths = np.linalg.norm(X[:, 2:] - X[:, :2], axis=1)

    # A persistent closing facet should not periodically turn into
    # the entire cut face of a recess.
    typical = max(float(np.median(widths)), 1.e-6)
    ok = (widths > 0.10 * typical) & (widths < 4. * typical)

    if ok.sum() < 2:
        return None

    z, X = z[ok], X[ok]

    def at(height):
        return np.array([
            np.interp(height, z, X[:, j]) for j in range(4)
        ]).reshape(2, 2)

    return at


def _tips_between(L, U, square=(False, False)):
    """Towards an edge a profile gets thinner: each of the last few points lies between the two before it. There is little
    to measure there, and a point continued from elsewhere makes a needle, along which no loft can be led."""
    n = L.shape[1]
    for order, flat in zip((range(5, -1, -1), range(n - 6, n)), square):
        for j in order if not flat else ():
            k = j + 1 if j < n // 2 else j - 1
            lo, hi = np.minimum(L[:, k], U[:, k]), np.maximum(L[:, k], U[:, k])
            L[:, j] = np.clip(L[:, j], lo, hi)
            U[:, j] = np.clip(U[:, j], L[:, j], hi)
    for j in (0, -1):                             # an edge is sharp all along, or nowhere
        gap = U[:, j] - L[:, j]
        mid, half = (U[:, j] + L[:, j]) / 2, np.maximum(gap / 2, 0.005) if np.median(gap) > 0.02 else 0. * gap
        L[:, j], U[:, j] = mid - half, mid + half


def _wl_apply_edges(skin, data, plan):
    """Put the two spline endpoints on the measured closing facet."""
    j0, j1, nose, tail = plan

    for right in (False, True):
        if (right and tail is not None) or (
                not right and nose is not None) or skin.get("square", (False, False))[right]:
            continue

        measure = _wl_edges(data, right)
        if measure is None:
            continue

        j = -1 if right else 0

        for i, z in enumerate(skin["z"]):
            low, high = measure(z)

            # Adjustment is local to the last few chord samples.
            # This avoids a hook from a single changed endpoint.
            for P, target in (
                (skin["lower"][i], low),
                (skin["upper"][i], high)
            ):
                old = P[j].copy()
                delta = target - old

                span = float(np.ptp(P[:, 0]))
                if np.linalg.norm(delta) > max(0.5, 0.04 * span):
                    continue

                for k, weight in enumerate(
                    (1., 0.80, 0.50, 0.22, 0.06)
                ):
                    index = -1 - k if right else k
                    P[index] += weight * delta

                P[j] = target

        if right:
            j1 = len(skin["x"]) - 1
        else:
            j0 = 0

    if nose is None and tail is None:
        _tips_between(skin["lower"][:, :, 1], skin["upper"][:, :, 1], skin.get("square", (False, False)))

    return j0, j1, nose, tail


# ----------------------------------------------------------------------
# Straight-sided teardrop with a round nose
# ----------------------------------------------------------------------


def _wl_teardrop(P):
    """Measure the four natural chains of a straight-sided teardrop.

    The closing edge is an observed facet. The other two junctions
    are where the long straight flanks finish against the nose.
    """
    P = _wl_positive(P)

    cap = _wl_closing(P, True)
    if cap is None:
        return None

    low, high = cap
    Q = loops.simplify(P, 0.004)
    n = len(Q)

    i = int(np.argmin(np.linalg.norm(Q - low, axis=1)))
    j = int(np.argmin(np.linalg.norm(Q - high, axis=1)))

    if (i + 1) % n != j:
        return None

    # Walk the other way round the profile, from the high end of
    # the cap to its low end.
    R = _wl_chain(Q, j, i)

    if len(R) < 5:
        return None

    chord = float(np.ptp(P[:, 0]))
    if chord <= 0.:
        return None

    def straight(A):
        last = 1

        for k in range(2, len(A) - 1):
            if _wl_line_error(A[:k + 1]) > 0.012:
                break
            last = k

        return last

    a = straight(R)
    b = len(R) - 1 - straight(R[::-1])

    if b <= a + 2:
        return None

    if R[0, 0] - R[a, 0] < 0.42 * chord:
        return None

    if R[-1, 0] - R[b, 0] < 0.42 * chord:
        return None

    # Use the mesh vertices around the nose for the circle test.
    upper_joint = R[a]
    lower_joint = R[b]

    k = int(np.argmin(np.linalg.norm(P - upper_joint, axis=1)))
    l = int(np.argmin(np.linalg.norm(P - lower_joint, axis=1)))

    nose = _wl_chain(P, k, l)
    if len(nose) < 4:
        return None

    if _wl_arc(nose, 0.035) is None:
        return None

    # CCW from the lower nose junction.
    return [
        np.vstack([lower_joint, low]),
        np.vstack([low, high]),
        np.vstack([high, upper_joint]),
        nose,
    ]


def _wl_teardrop_track(data, end):
    Z, chains = [], []

    for s in data:
        _check(end)
        C = _wl_teardrop(s["P"])

        if C is not None:
            Z.append(s["z"])
            chains.append(C)

    if len(chains) < max(2, int(np.ceil(0.65 * len(data)))):
        return None

    if abs(Z[0] - data[0]["z"]) > 0.001:
        return None

    if abs(Z[-1] - data[-1]["z"]) > 0.001:
        return None

    return np.asarray(Z, float), chains


# ----------------------------------------------------------------------
# Fusion loft safety
# ----------------------------------------------------------------------


def _wl_simple(P):
    """Reject intersections of non-adjacent polygon segments."""
    n = len(P)
    if n < 3 or area2(P) <= 1.e-9:
        return False

    A = P
    B = np.roll(P, -1, axis=0)
    D = B - A

    if np.min(np.linalg.norm(D, axis=1)) < 1.e-9:
        return False

    lo, hi = np.minimum(A, B), np.maximum(A, B)

    for start in range(0, n, 128):
        stop = min(start + 128, n)

        ii = np.arange(start, stop)[:, None]
        jj = np.arange(n)[None, :]

        use = (jj > ii + 1) & ~((ii == 0) & (jj == n - 1))

        use &= (
            (lo[start:stop, None, 0] <= hi[None, :, 0]) &
            (lo[None, :, 0] <= hi[start:stop, None, 0]) &
            (lo[start:stop, None, 1] <= hi[None, :, 1]) &
            (lo[None, :, 1] <= hi[start:stop, None, 1])
        )

        i, j = np.nonzero(use)
        i += start

        if not len(i):
            continue

        denom = _wl_cross(D[i], D[j])
        valid = np.abs(denom) > 1.e-13

        if not np.any(valid):
            continue

        i, j, denom = i[valid], j[valid], denom[valid]
        delta = A[j] - A[i]

        t = _wl_cross(delta, D[j]) / denom
        u = _wl_cross(delta, D[i]) / denom

        if np.any(
            (t >= -1.e-9) & (t <= 1. + 1.e-9) &
            (u >= -1.e-9) & (u <= 1. + 1.e-9)
        ):
            return False

    return True


def _wl_kink_scores(Z, M):
    """Change of rail direction in three dimensions."""
    if len(Z) < 3:
        return np.zeros(len(Z))

    D = np.diff(M, axis=0)
    dz = np.diff(Z)

    R = np.concatenate([
        D,
        np.broadcast_to(
            dz[:, None, None], D.shape[:2] + (1,)
        )
    ], axis=2)

    R /= np.maximum(
        np.linalg.norm(R, axis=2), 1.e-12
    )[:, :, None]

    cosine = np.einsum("ijk,ijk->ij", R[:-1], R[1:])
    angle = np.arccos(np.clip(cosine, -1., 1.))

    # The trailing closure may occupy a fairly small part of the
    # perimeter. A high quantile detects a coherent short rail group.
    scores = np.zeros(len(Z))
    scores[1:-1] = np.quantile(angle, 0.90, axis=1)

    return scores


def loft_safety(Z, Q, end=None):
    """Return a diagnostic dictionary for an ordinary parallel loft.

    The check evaluates the same correspondence and parameterisation
    as skins.in_step / skins.blend. It also checks the unconstrained
    height spline, before blend's monotonic-height fallback.
    """
    Z = np.asarray(Z, float)
    M = skins.in_step(Q)

    def answer(ok, reason, index=None, value=0.):
        return dict(
            ok=bool(ok), reason=reason,
            index=index, value=float(value)
        )

    if M is None or not np.isfinite(M).all():
        return answer(False, "correspondence")

    if len(Z) != len(Q) or np.any(np.diff(Z) <= 0.):
        return answer(False, "station order")

    for i, P in enumerate(M):
        if not _wl_simple(P):
            return answer(False, "input section", i)

    K = _wl_kink_scores(Z, M)
    kink = int(np.argmax(K)) if len(Z) > 2 else None

    if len(Z) > 2:
        d = np.sqrt(
            (np.diff(M, axis=0)**2).sum(axis=2) +
            np.diff(Z)[:, None]**2
        ).mean(axis=1)

        k = np.r_[0., np.cumsum(d)]

        height = CubicSpline(k, Z)

        for i in range(len(k) - 1):
            t = np.linspace(k[i], k[i + 1], 25)

            minimum = float(height(t, 1).min())

            if minimum <= 1.e-6:
                return answer(
                    False, "height rail reversal",
                    kink, minimum
                )

    worst = 0.
    wrong = None

    for i in range(len(Z) - 1):
        if end is not None:
            _check(end)

        t = np.linspace(Z[i], Z[i + 1], 13)
        R = skins.blend(Z, M, t)

        A, B = M[i], M[i + 1]
        span = float(Z[i + 1] - Z[i])

        # A point that leaves the box of its neighbouring rail
        # endpoints indicates a reversal or overshoot. Permit small
        # round-off and the bow of an ordinary smoothly curved loft.
        lo = np.minimum(A, B)
        hi = np.maximum(A, B)

        excursion = np.linalg.norm(
            np.maximum(np.maximum(lo - R, R - hi), 0.),
            axis=2
        )

        excess = float(np.max(
            np.quantile(excursion, 0.975, axis=1)
        ))

        if excess > worst:
            worst = excess
            wrong = i

        for j, P in enumerate(R):
            if not _wl_simple(P):
                return answer(
                    False, "crossed intermediate outline",
                    kink if kink is not None else i,
                    t[j]
                )

        # Along-section tangents should not reverse against the
        # direction of the corresponding neighbouring edges.
        E = np.roll(R, -1, axis=1) - R
        lengths = np.linalg.norm(E, axis=2)

        endpoint = np.minimum(lengths[0], lengths[-1])
        collapse = lengths < np.maximum(
            1.e-8, 0.025 * endpoint[None, :]
        )

        if np.any(collapse):
            return answer(
                False, "collapsing rail strip",
                kink if kink is not None else i
            )

        E /= np.maximum(lengths, 1.e-12)[:, :, None]

        # Reference directions are interpolated from both ends,
        # allowing genuine twist without treating it as a flip.
        alpha = ((t - Z[i]) / span)[:, None, None]
        ref = (1. - alpha) * E[0] + alpha * E[-1]

        dot = np.sum(E * ref, axis=2)
        if np.any(dot < -0.10):
            return answer(
                False, "flipped surface normal",
                kink if kink is not None else i,
                float(dot.min())
            )

    if len(Z) > 2:
        # Use a scale appropriate for a change SMALLER than the
        # geometric feature. Avoid splitting ordinary smooth taper
        # simply because one coordinate has a shallow extremum.
        size = float(np.median([
            np.linalg.norm(np.ptp(P, axis=0)) for P in M
        ]))

        limit = max(0.12, 0.0025 * size)

        if worst > limit:
            return answer(
                False, "rail overshoot", kink, worst
            )

        # A large, coherent change of direction is a design break
        # even when a particular cubic happens not to cross itself.
        if K[kink] > np.radians(27.):
            return answer(
                False, "span kink", kink,
                np.degrees(K[kink])
            )

    return answer(True, "ok", wrong, worst)


def _wl_safe_features(Z, Q, a, u, v, op, end):
    """Make the minimum recursively split sequence of safe lofts."""
    Z = np.asarray(Z, float)

    def build(z, q, operation):
        _check(end)

        report = loft_safety(z, q, end)

        trace("wing loft safety",
              [round(float(x), 4) for x in z],
              report)

        if report["ok"]:
            f = _loft(z, q, a, u, v)

            if f is None:
                return None

            f["op"] = operation
            f["name"] = (
                "Inner profile" if operation == "cut"
                else "Wing" if operation == "new"
                else "Wing continuation"
            )

            return [f]

        if report["reason"] == "input section" and report["index"] in (0, len(q) - 1) and len(q) > 2:
            # a tip that runs out in a point has no outline there: the loft ends at the section before
            k = slice(1, None) if report["index"] == 0 else slice(None, -1)
            return build(z[k], q[k], operation)

        if len(q) <= 2:
            return None

        j = report["index"]

        if j is None or j <= 0 or j >= len(q) - 1:
            M = skins.in_step(q)
            K = _wl_kink_scores(z, M)
            j = int(np.argmax(K[1:-1])) + 1

        left = build(z[:j + 1], q[:j + 1], operation)
        if left is None:
            return None

        next_op = "cut" if operation == "cut" else "join"

        right = build(z[j:], q[j:], next_op)
        if right is None:
            return None

        # The loops at the meeting plane are the same Loop object.
        # This also prevents two almost-identical fitted sections
        # creating a microscopic ridge at the join.
        return left + right

    return build(Z, list(Q), op)


# ----------------------------------------------------------------------
# Find a design break before global skin fitting
# ----------------------------------------------------------------------


def _wl_break(Z, chains):
    if len(Z) < 3:
        return None

    M = np.asarray([
        np.vstack([_resample(p, 25)[:-1] for p in C])
        for C in chains
    ])

    K = _wl_kink_scores(np.asarray(Z), M)
    j = int(np.argmax(K))

    if j == 0 or j == len(Z) - 1:
        return None

    if K[j] < np.radians(24.):
        return None

    # A single isolated bad station usually produces two opposing
    # slope changes. Check that the direction change is supported
    # on a longer baseline as well.
    i = max(0, j - 2)
    k = min(len(Z) - 1, j + 2)

    coarse = _wl_kink_scores(
        np.asarray(Z)[[i, j, k]],
        M[[i, j, k]]
    )

    if coarse[1] < np.radians(18.):
        return None

    return j


def _wl_from_chains(Z, chains, a, u, v, end, op="new"):
    """Track the stations independently either side of a real kink."""
    Z = np.asarray(Z, float)
    j = _wl_break(Z, chains)

    if j is None:
        result = _wl_track(Z, chains, end)
        if result is None:
            return None

        z, Q = result
        return _wl_safe_features(z, Q, a, u, v, op, end)

    trace("wing measured break", float(Z[j]))

    left = _wl_track(Z[:j + 1], chains[:j + 1], end)
    right = _wl_track(Z[j:], chains[j:], end)

    if left is None or right is None:
        return None

    z1, q1 = left
    z2, q2 = right

    # Fit the same entity kinds on both sides of the join.
    # In particular an arc and an almost circular spline should
    # not meet as two different profiles.
    kinds = _wl_kinds(chains)

    def remake(zs):
        return [
            _wl_loop(
                chains[int(np.argmin(np.abs(Z - z)))],
                kinds
            )
            for z in zs
        ]

    q1, q2 = remake(z1), remake(z2)
    q2[0] = q1[-1]

    A = _wl_safe_features(z1, q1, a, u, v, op, end)
    B = _wl_safe_features(
        z2, q2, a, u, v,
        "cut" if op == "cut" else "join",
        end
    )

    if A is None or B is None:
        return None

    return A + B


def _wl_feature_sections(f):
    planes = [f["plane"]]
    Q = [f["loops"][0]]

    for mid in f.get("mids", []):
        planes.append(mid["plane"])
        Q.append(mid["loops"][0])

    planes.append(f["plane2"])
    Q.append(f["loops2"][0])

    Z = np.array([float(p["offset"]) for p in planes])
    return Z, Q


def _wl_airfoil(data, measured, axes, end):
    a, u, v, z0, z1 = axes

    # Straight-sided elevators and rudders can be built directly
    # from their actual flanks, nose and closing edge. A short root
    # transition must be recognised before robust span fitting.
    special = _wl_teardrop_track(measured, end)

    if special is not None:
        Z, chains = special

        fs = _wl_from_chains(Z, chains, a, u, v, end)

        if fs:
            trace("wing measured teardrop", len(fs), "lofts")
            return fs

    skin = _measure(data, end)
    if skin is None:
        return None

    plan = _edge_plan(data, skin)
    plan = _wl_apply_edges(skin, data, plan)

    ids, drift = _choose(skin, end)

    Q = []

    for i in ids:
        _check(end)
        Q.append(_profile(skin, i, plan))

    trace("wing airfoil sections", len(ids),
          "drift", round(drift, 4),
          "entities", [len(q.ents) for q in Q])

    return _wl_safe_features(
        skin["z"][ids], Q, a, u, v, "new", end
    )


def _wl_float(data, axes, end):
    a, u, v, z0, z1 = axes

    outer = _wl_corner_track(data, False, end)

    if outer is None:
        return None

    Z, Q = outer
    fs = _wl_safe_features(Z, Q, a, u, v, "new", end)

    if not fs:
        return None

    for f in fs:
        f["name"] = (
            "Outer profile" if f["op"] == "new"
            else "Outer profile continuation"
        )

    inner = _wl_corner_track(data, True, end)

    if inner is not None:
        z, q = inner

        cuts = _wl_safe_features(
            z, q, a, u, v, "cut", end
        )

        if cuts:
            fs.extend(cuts)

    return fs


def _run(rec, m, tol, pick, axes, end, publish):
    _check(end)

    a, u, v, z0, z1 = axes

    source = air.solid_of(m)

    if source.is_empty() or source.status() != md.Error.NoError:
        return

    T = _section_body(source, a, u, v)

    if pick != 1:
        z0, z1 = _without_tip(T, z0, z1, end)
        axes = a, u, v, z0, z1

    data = _stations(T, z0, z1, end)

    if data is None:
        return

    _check(end)

    measured = _wl_sections(m, T, axes, end)

    if len(measured) < 2:
        measured = data

    _check(end)

    if pick == 0:
        fs = _wl_airfoil(data, measured, axes, end)

        if not fs:                                # its checks are strict: the plain fit is a start as well
            f = _fitted(data, a, u, v, end)
            fs = [f] if f is not None else None

    elif pick == 1:
        f = _fallback(data, a, u, v)

        if f is None:
            return

        Z, Q = _wl_feature_sections(f)

        fs = _wl_safe_features(
            Z, Q, a, u, v, "new", end
        )

    elif pick == 2:
        fs = _wl_float(measured, axes, end)

        if not fs and measured is not data:
            fs = _wl_float(data, axes, end)

    else:
        return

    if not fs:
        return

    _check(end)

    # First simulate the outer lofts together. Consecutive joins
    # share a section and should produce a single connected body.
    outer = [f for f in fs if f["op"] != "cut"]
    cuts = [f for f in fs if f["op"] == "cut"]

    bodies = verify.simulate(outer, 1)

    if not bodies:
        return

    H = bodies[0]

    if H is None or H.is_empty():
        return

    if H.status() != md.Error.NoError:
        return

    if H.volume() <= 0.:
        return

    _check(end)

    local = copy.copy(rec)

    for key in ("unexplained", "blend_surfs", "windows"):
        if hasattr(local, key):
            setattr(local, key, list(getattr(local, key) or []))

    h = hand.Hand(
        local, m, tol,
        time.time() + max(0., end - time.monotonic())
    )

    h.solid = True
    h.teller.rounds = False                       # the corners of an outline stay in its sketch
    h.teller.rough = 0.02

    h.ds = [a, u, v] + [
        d for d in h.ds
        if not any(abs(float(d @ q)) > 0.9999
                   for q in (a, u, v))
    ]

    hit = h.far(h.P, H, hand.NEAR) < hand.NEAR

    fs = list(outer)

    # A persistent inner contour, when present, is a second loft.
    # It is not a Shell feature and therefore need not have uniform
    # thickness or identical inner and outer edge types.
    if cuts:
        _check(end)

        try:
            trial = verify.simulate(cuts, 1, start=[H])

            if trial:
                G = trial[0]

                if (G is not None and
                        not G.is_empty() and
                        G.status() == md.Error.NoError and
                        0.002 * H.volume() < G.volume() < H.volume()):

                    now = h.far(h.P, G, hand.NEAR) < hand.NEAR
                    gain = int(now.sum() - hit.sum())

                    # Check the material removed from the target.
                    # Small differences at the fitted surfaces are
                    # expected, but cutting through a rib is not.
                    old_error = abs(H.volume() - abs(m.volume))
                    new_error = abs(G.volume() - abs(m.volume))

                    if gain >= 3 and new_error < old_error:
                        fs.extend(cuts)
                        H, hit = G, now

                        trace("wing inner loft",
                              len(cuts), "features",
                              "gain", gain)

        except (ValueError, RuntimeError, IndexError):
            pass

    ratio = float(H.volume()) / max(abs(m.volume), 1.e-12)

    if ratio < 0.45:
        return

    if pick != 2 and ratio > 4.0:
        return

    if pick == 2 and ratio > 20.0:
        return

    trace("wing base", pick,
          "features", len(fs),
          "right", round(100. * float(hit.mean()), 2),
          "volume ratio", round(ratio, 4))

    if hit.mean() < 0.18:
        return

    publish(copy.deepcopy(fs))

    _check(end)

    # The existing direct tube recognition remains useful for
    # floats, nacelles and solid control surfaces.
    fs, H, hit = _tubes(
        h, source, data, fs, H, hit, axes, end, publish
    )

    trace("wing before growth",
          len(fs), "features",
          round(100. * float(hit.mean()), 2), "percent")

    _check(end)

    def keep(features):
        publish(_finish(copy.deepcopy(features), m))

    h.keep = keep

    lost, grown, right = h.grow(fs, H, hit)

    trace("wing grown",
          len(grown), "features",
          "right", round(100. * right, 2),
          "lost", round(lost, 2))

    if right >= float(hit.mean()) - 0.002:
        publish(_finish(copy.deepcopy(grown), m))


def wing(rec, m, tol, pick=0, patience=120):
    """Return a hand-style feature list, or None.

    The short initial deadline applies only to finding a credible
    span axis. Expensive manifold work starts after that test.

    As with tube_hull, the caller has a bounded wait. Native geometry
    calls already in progress cannot safely be interrupted.
    """
    try:
        start = time.monotonic()
        patience = float(patience)

        if pick not in (0, 1, 2):
            return None

        if not np.isfinite(patience) or patience <= 0.05:
            return None

        if not _worker.acquire(blocking=False):
            return None

        end = start + patience - min(0.05, 0.02 * patience)
        axis_end = min(end, start + max(0.90, 0.08 * patience))    # (other work may slow this down)

        done = threading.Event()
        tested = threading.Event()
        stop = threading.Event()
        lock = threading.Lock()

        result = [None]
        found = [False]

        def publish(fs):
            if (fs is not None and not stop.is_set()
                    and time.monotonic() < end):
                with lock:
                    result[0] = fs

        def work():
            try:
                axes = _axis(m, axis_end, pick)

                if axes is None or time.monotonic() >= axis_end:
                    return

                if stop.is_set():
                    return

                found[0] = True
                tested.set()

                _run(rec, m, tol, pick, axes, end, publish)

            except _Expired:
                pass

            except Exception as exc:
                try:
                    trace("wing failed", type(exc).__name__, str(exc))
                except Exception:
                    pass

            finally:
                tested.set()
                _worker.release()
                done.set()

        try:
            thread = threading.Thread(
                target=work,
                name="stl2f3d-wing",
                daemon=True,
            )
            thread.start()

        except Exception:
            _worker.release()
            return None

        tested.wait(max(0., axis_end - time.monotonic()))

        if not found[0]:
            stop.set()
            return None

        done.wait(max(0., end - time.monotonic()))

        with lock:
            return result[0]

    except Exception:
        return None
