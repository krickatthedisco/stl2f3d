"""One smooth curve where the designer drew one.

An outline comes out of a mesh as many short lines. Several ways of reading it are tried, and the plainest one that stays with
the points everywhere, and has no bow of its own in between, is the one that is drawn: a line, a circle, an arc or a spline for
every run between two real corners.

`designer_outline` with its helpers was written by OpenAI's Codex, the search for the fewest curves in `fewest` by Google's Gemini;
on some two hundred outlines of real parts each of them was the best one now and then, and so was `loops.plainest`."""
import time

import numpy as np

from . import loops as L2
from .loops import Loop, area2, fit_ellipse, rot, spline_curve, thin

PRICE = dict(line=1.0, circle=1.0, ellipse=1.5, arc=1.2, spline=2.6)


def outline_distance(A, B, closed=True, chunk=128):
    """Maximum distance from points in A to segments of B."""
    A = np.asarray(A, float)
    B = np.asarray(B, float)

    if len(A) == 0 or len(B) < 2:
        return float("inf")

    if closed:
        X = B
        D = np.roll(B, -1, axis=0) - B
    else:
        X = B[:-1]
        D = np.diff(B, axis=0)

    length2 = np.maximum((D * D).sum(axis=1), 1e-24)
    worst = 0.0

    for i in range(0, len(A), chunk):
        W = A[i:i + chunk, None, :] - X[None, :, :]

        t = np.clip(
            (W * D[None]).sum(axis=2) / length2[None],
            0.0,
            1.0,
        )

        delta = W - t[:, :, None] * D[None]

        d2 = (delta * delta).sum(axis=2).min(axis=1)

        if len(d2):
            worst = max(worst, float(np.sqrt(d2.max())))

    return worst


def faithful_both(loop, P, tol):
    """Check the original facets and the actual fitted curve."""
    P = np.asarray(P, float)
    Q = loop.polygon(0.035)

    if len(P) < 3 or len(Q) < 3:
        return False

    a = area2(P)
    b = area2(Q)

    if a * b <= 0:
        return False

    if abs(a - b) > max(0.02, 0.025 * abs(a)):
        return False

    err = max(0.025, min(0.055, 5.0 * tol))

    if outline_distance(P, Q) > err:
        return False

    # Original circular facets may be chords of a true curve.
    # Allow modest chord error in the reverse comparison.
    return outline_distance(Q, P) <= max(0.045, 1.5 * err)


def endpoint_arc(P, err):
    """Fit one circle through both endpoints of a smooth open run."""
    P = np.asarray(P, float)

    if len(P) < 4:
        return None

    a, b = P[0], P[-1]
    chord = b - a
    length = np.linalg.norm(chord)

    if length < 1e-8:
        return None

    midpoint = (a + b) / 2
    normal = rot(chord / length)

    X = P - midpoint
    half = length / 2

    # Algebraic estimate for the signed centre displacement.
    y = X @ normal
    rhs = (X * X).sum(axis=1) - half * half
    denom = 2.0 * float(y @ y)

    if denom < 1e-16:
        return None

    # Only one unknown is left: how far the centre lies off the chord. Least squares with a soft l1 loss by Gauss and Newton,
    # a good ten times faster than a general solver, and this is asked many thousand times for one part
    h, x2 = float(y @ rhs) / denom, (X * X).sum(axis=1) - y * y
    scale = max(err * 0.5, 1e-5)

    def residual(h):
        return np.sqrt(np.maximum(x2 + (y - h) ** 2, 0.0)) - np.hypot(half, h)

    def soft(r):
        return float(np.sqrt(1 + (r / scale) ** 2).sum())
    r = residual(h)
    worth = soft(r)
    for _ in range(20):
        J = (h - y) / np.maximum(r + np.hypot(half, h), 1e-12) - h / np.hypot(half, h)
        w = J / np.sqrt(1 + (r / scale) ** 2)
        step = -float(w @ r) / max(float(w @ J), 1e-300)
        for _ in range(6):
            r2 = residual(h + step)
            now = soft(r2)
            if now <= worth:
                break
            step /= 2
        else:
            break
        h, r, done, worth = h + step, r2, abs(step) < 1e-9 * (1 + abs(h)) or worth - now < 1e-9 * worth, now
        if done:
            break

    centre = midpoint + h * normal
    radius = float(np.hypot(half, h))

    if radius > 40.0 * max(np.ptp(P, axis=0).max(), 1e-9):
        return None

    if np.max(np.abs(r)) > err:
        return None

    V = P - centre
    angles = np.unwrap(np.arctan2(V[:, 1], V[:, 0]))
    turns = np.diff(angles)
    sweep = angles[-1] - angles[0]

    if not 0.08 < abs(sweep) < 2 * np.pi - 1e-4:
        return None

    sign = 1.0 if sweep > 0 else -1.0

    if (sign * turns < -0.01).any():
        return None

    # A long intentional flat with endpoints on a circle must
    # not disappear into the circle.
    lengths = np.linalg.norm(np.diff(P, axis=0), axis=1)
    median = max(float(np.median(lengths)), 1e-9)

    mids = (P[1:] + P[:-1]) / 2
    deviation = np.abs(
        np.linalg.norm(mids - centre, axis=1) - radius
    )

    if np.any(
        (lengths > 2.5 * median)
        & (deviation > max(0.025, 2 * err))
    ):
        return None

    return dict(
        t="arc",
        a=a.copy(),
        b=b.copy(),
        c=centre,
        r=radius,
        ccw=bool(sweep > 0),
    )


def tangent_corner(P, before, after, err):
    """Fit a circular corner tangent to two observed support lines."""
    from scipy.optimize import least_squares

    P = np.asarray(P, float)
    before = np.asarray(before, float)
    after = np.asarray(after, float)

    if len(P) < 4:
        return None

    A = before[-1]
    B = after[0]

    u = before[-1] - before[0]
    v = after[-1] - after[0]

    lu = np.linalg.norm(u)
    lv = np.linalg.norm(v)

    if min(lu, lv) < 1e-8:
        return None

    u /= lu
    v /= lv

    cross = u[0] * v[1] - u[1] * v[0]

    if abs(cross) < 1e-4:
        return None

    n1 = rot(u)
    n2 = rot(v)

    M = np.array([n1, n2])
    side = 1.0 if cross > 0 else -1.0

    def geometry(r):
        c = np.linalg.solve(
            M,
            np.array([
                n1 @ A + side * r,
                n2 @ B + side * r,
            ]),
        )

        a = c - side * r * n1
        b = c - side * r * n2

        return c, a, b

    def residual(x):
        r = float(x[0])
        c, a, b = geometry(r)

        radial = np.linalg.norm(P - c, axis=1) - r

        return np.r_[
            radial,
            0.5 * (a - P[0]),
            0.5 * (b - P[-1]),
        ]

    initial = endpoint_arc(P, max(0.03, 3 * err))

    if initial is None:
        return None

    upper = max(lu, lv, np.ptp(P, axis=0).max()) * 20

    fit = least_squares(
        residual,
        [min(initial["r"], 0.99 * upper)],
        bounds=(1e-5, upper),
        loss="soft_l1",
        f_scale=max(err, 1e-5),
        max_nfev=24,
    )

    r = float(fit.x[0])
    c, a, b = geometry(r)

    if np.max(np.abs(residual([r]))) > 2 * err:
        return None

    if np.linalg.norm(a - P[0]) > 3 * err:
        return None

    if np.linalg.norm(b - P[-1]) > 3 * err:
        return None

    if (a - before[0]) @ u <= 0:
        return None

    if (after[-1] - b) @ v <= 0:
        return None

    return dict(
        t="arc",
        a=a,
        b=b,
        c=c,
        r=r,
        ccw=bool(side > 0),
    )


def smooth_run(P, err):
    """One straight line, one arc, or one controlled spline."""
    P = np.asarray(P, float)

    if len(P) < 2:
        return []

    if len(P) == 2:
        return [
            dict(t="line", a=P[0].copy(), b=P[-1].copy())
        ]

    if outline_distance(P, P[[0, -1]], closed=False) <= err:
        return [
            dict(t="line", a=P[0].copy(), b=P[-1].copy())
        ]

    arc = endpoint_arc(P, err)

    if arc is not None:
        return [arc]

    if len(P) < 5:
        return [
            dict(t="line", a=a.copy(), b=b.copy())
            for a, b in zip(P[:-1], P[1:])
        ]

    try:
        fits = thin(P, max(err, 0.008), closed=False)
        actual = spline_curve(fits, 16, closed=False)
    except (
        ValueError,
        RuntimeError,
        FloatingPointError,
        np.linalg.LinAlgError,
    ):
        return []

    if len(fits) > min(32, max(8, len(P) // 2)):
        return []

    if outline_distance(P, actual, closed=False) > 1.5 * err:
        return []

    if outline_distance(actual, P, closed=False) > max(0.04, 2 * err):
        return []

    return [
        dict(
            t="spline",
            pts=np.asarray(fits, float),
            closed=False,
        )
    ]


def designer_outline(P, tol):
    """Fit maximal smooth runs without replacing corners by fillets."""
    P = np.asarray(P, float)

    if len(P) < 3:
        return None

    keep = np.linalg.norm(
        P - np.roll(P, 1, axis=0),
        axis=1,
    ) > 1e-7

    P = P[keep]

    if len(P) < 3:
        return None

    err = max(0.008, min(0.025, 4 * tol))

    if len(P) >= 8:
        oval = fit_ellipse(P, max(err, 0.012))

        if oval:
            q = Loop([oval], P)

            if faithful_both(q, P, tol):
                return q

    D = np.roll(P, -1, axis=0) - P
    lengths = np.linalg.norm(D, axis=1)

    if np.min(lengths) < 1e-10:
        return None

    U = D / lengths[:, None]
    previous = np.roll(U, 1, axis=0)

    turn = np.abs(
        np.arctan2(
            previous[:, 0] * U[:, 1] - previous[:, 1] * U[:, 0],
            (previous * U).sum(axis=1),
        )
    )

    nearby = np.median(
        np.stack(
            [
                np.roll(turn, k)
                for k in (-2, -1, 1, 2)
            ]
        ),
        axis=0,
    )

    sharp = (
        (turn > 0.65)
        | ((turn > 0.15) & (turn > 3.5 * nearby + 0.025))
    )

    cuts = set(np.flatnonzero(sharp).tolist())

    # Keep separate long support lines, including tangent flats.
    for i, length in enumerate(lengths):
        j = (i + 1) % len(P)

        neighbours = [
            lengths[(i - 1) % len(P)],
            lengths[j],
        ]

        if (
            length > 3.0 * max(min(neighbours), 1e-9)
            and length > max(0.08, 0.025 * lengths.sum())
        ):
            cuts.update((i, j))

    if not cuts:
        Q = np.vstack([P, P[:1]])

        try:
            fits = thin(Q, err, closed=True)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            return None

        if len(fits) > 48:
            return None

        q = Loop(
            [
                dict(
                    t="spline",
                    pts=fits,
                    closed=True,
                )
            ],
            P,
        )

        return q if faithful_both(q, P, tol) else None

    ids = sorted(cuts)
    runs = []

    for i, start in enumerate(ids):
        finish = ids[(i + 1) % len(ids)]
        count = (finish - start) % len(P)

        if count == 0:
            count = len(P)

        indices = (start + np.arange(count + 1)) % len(P)
        runs.append(P[indices])

    pieces = []

    for run in runs:
        entities = smooth_run(run, err)

        if not entities:
            return None

        pieces.append(entities)

    # Replace suitable fitted arcs by exactly tangent arcs.
    if len(pieces) >= 3:
        for i, entities in enumerate(pieces):
            if len(entities) != 1 or entities[0]["t"] != "arc":
                continue

            left = pieces[i - 1]
            right = pieces[(i + 1) % len(pieces)]

            if (
                len(left) != 1
                or len(right) != 1
                or left[0]["t"] != "line"
                or right[0]["t"] != "line"
            ):
                continue

            arc = tangent_corner(
                runs[i],
                runs[i - 1],
                runs[(i + 1) % len(runs)],
                err,
            )

            if arc is None:
                continue

            left[0]["b"] = arc["a"]
            right[0]["a"] = arc["b"]
            pieces[i] = [arc]

    E = [e for group in pieces for e in group]

    if len(E) < 2:
        return None

    q = Loop(E, P)

    if faithful_both(q, P, tol):
        return q

    return None


def _fit_circle_geom(Q):
    """Algebraic Kasa circle fit refined by median radius."""
    if len(Q) < 3:
        return None
    O = Q.mean(0)
    X = Q - O
    A = np.c_[2.0 * X, np.ones(len(Q))]
    b = (X * X).sum(1)
    sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank < 3:
        return None
    c = O + sol[:2]
    rad = np.hypot(*(Q - c).T)
    r = float(np.median(rad))
    if not np.isfinite(r) or r < 1e-4 or r > 1e5:
        return None
    err = float(np.max(np.abs(rad - r)))
    return c, r, err


def _arc_from_chain(Q, err):
    """Fit a single circular arc to polyline Q within geometric tolerance err."""
    fit = _fit_circle_geom(Q)
    if fit is None:
        return None
    c, r, max_err = fit
    if max_err > err:
        return None
    d = Q - c
    th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    step = np.diff(th)
    sweep = float(th[-1] - th[0])
    if abs(sweep) < 0.08 or abs(sweep) > 2 * np.pi - 1e-3:
        return None
    # Monotonic angular progression
    if sweep > 0 and np.min(step) < -0.05:
        return None
    if sweep < 0 and np.max(step) > 0.05:
        return None
    # Project endpoints onto fitted circle so arcs stay watertight
    a = c + r * (Q[0] - c) / max(float(np.hypot(*(Q[0] - c))), 1e-12)
    b = c + r * (Q[-1] - c) / max(float(np.hypot(*(Q[-1] - c))), 1e-12)
    if np.hypot(*(a - Q[0])) > err or np.hypot(*(b - Q[-1])) > err:
        return None
    return dict(t="arc", a=Q[0].copy(), b=Q[-1].copy(), c=c.copy(), r=r, ccw=bool(sweep > 0))


def _fit_smooth_spline(Q, err, closed=False):
    """Fit a single smooth cubic spline to Q with the fewest fit points meeting err."""
    Q = np.asarray(Q, float)
    n = len(Q)
    if n < 4:
        return None
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
    if s[-1] < 1e-6:
        return None
    for k in (5, 7, 9, 13, 17, 25):
        if k >= n:
            ctrl = Q.copy()
        else:
            targets = np.linspace(0.0, s[-1], k)
            idx = np.unique(np.r_[0, np.searchsorted(s, targets[1:-1]), n - 1])
            ctrl = Q[idx]
        curve = spline_curve(ctrl, 8, closed)
        # Measure max point-to-polyline distance from Q to curve
        A = curve[:-1]
        B = np.diff(curve, axis=0)
        BB = np.maximum((B * B).sum(1), 1e-30)
        worst = 0.0
        for p in Q:
            t = np.clip(((p - A) * B).sum(1) / BB, 0.0, 1.0)
            d = float(np.sqrt(((A + t[:, None] * B - p) ** 2).sum(1).min()))
            if d > worst:
                worst = d
        if worst <= err:
            ent = dict(t="spline", a=ctrl[0].copy(), b=ctrl[-1].copy(), pts=ctrl.copy())
            if closed:
                ent["closed"] = True
            return ent
        if k >= n:
            break
    return dict(t="spline", a=Q[0].copy(), b=Q[-1].copy(), pts=Q.copy(), closed=closed)


def _sharp_corners(P, closed=True):
    """Return indices of genuine sharp corners (excluding smooth faceted curve vertices)."""
    n = len(P)
    e = np.roll(P, -1, 0) - P if closed else np.diff(P, axis=0)
    L = np.hypot(e[:, 0], e[:, 1])
    ang = np.arctan2(e[:, 1], e[:, 0])
    if closed:
        turn = (ang - np.roll(ang, 1) + np.pi) % (2 * np.pi) - np.pi
        abs_t = np.abs(turn)
        med = float(np.median(abs_t))
        # Sharp corner: large turn (> 22 deg) OR sudden jump relative to local smooth curvature
        local = np.minimum(np.roll(abs_t, 1), np.roll(abs_t, -1))
        sharp = (abs_t > 0.38) | ((abs_t > 0.14) & (abs_t > 3.5 * np.maximum(local, med) + 0.05))
        # Also mark transitions between long straight lines and curves
        long_edge = L > max(3.0 * float(np.median(L)), 0.5)
        sharp |= (long_edge != np.roll(long_edge, 1)) & (abs_t > 0.06)
        return np.nonzero(sharp)[0].tolist()
    turn = (ang[1:] - ang[:-1] + np.pi) % (2 * np.pi) - np.pi
    abs_t = np.abs(turn)
    med = float(np.median(abs_t)) if len(abs_t) else 0.0
    sharp = (abs_t > 0.38) | ((abs_t > 0.14) & (abs_t > 3.5 * med + 0.05))
    return [0] + (np.nonzero(sharp)[0] + 1).tolist() + [n - 1]


def fewest_open(P, tol, closed=False):
    """Fit clean lines, single arcs, or single smooth splines between sharp corners."""
    P = np.asarray(P, float)
    if closed and len(P) > 1 and np.hypot(*(P[0] - P[-1])) < 1e-7:
        P = P[:-1]
    err = max(float(tol), 0.015)

    # Full closed smooth curve check (single circle or single closed spline)
    if closed and len(P) >= 8:
        corners = _sharp_corners(P, closed=True)
        if not corners:
            fit = _fit_circle_geom(P)
            if fit is not None and fit[2] <= err:
                c, r, _ = fit
                return [dict(t="circle", c=c.copy(), r=r, ccw=bool(area2(P) > 0))]
            sp = _fit_smooth_spline(np.vstack([P, P[:1]]), err, closed=True)
            if sp is not None:
                return [sp]
        # Rotate P so it starts at a genuine sharp corner (never splits a smooth arc)
        P = np.roll(P, -corners[0], axis=0)
        cuts = [0] + [(k - corners[0]) % len(P) for k in corners[1:]] + [len(P)]
        P = np.vstack([P, P[:1]])
    else:
        cuts = _sharp_corners(P, closed=False)

    ents = []
    for i0, i1 in zip(cuts, cuts[1:]):
        Q = P[i0:i1 + 1]
        if len(Q) < 2:
            continue
        # 1. Single straight line
        d = Q[-1] - Q[0]
        L = float(np.hypot(*d))
        if L < 1e-7:
            continue
        if len(Q) == 2:
            ents.append(dict(t="line", a=Q[0].copy(), b=Q[-1].copy()))
            continue
        perp = np.abs((Q - Q[0]) @ np.array([-d[1], d[0]])) / L
        if float(perp.max()) <= err:
            ents.append(dict(t="line", a=Q[0].copy(), b=Q[-1].copy()))
            continue
        # 2. Single circular arc
        arc = _arc_from_chain(Q, err)
        if arc is not None:
            ents.append(arc)
            continue
        # 3. Single smooth cubic spline (preferred over multi-arc chains of varying radii)
        sp = _fit_smooth_spline(Q, err, closed=False)
        if sp is not None:
            ents.append(sp)
            continue
        ents.extend(dict(t="line", a=a.copy(), b=b.copy()) for a, b in zip(Q, Q[1:]))
    return ents


def fewest(P, err):
    """Minimum-entity DP over a closed polygon, preferring one smooth arc or spline over arc chains."""
    P = np.asarray(P, float)
    err = max(float(err), 0.012)
    corners = _sharp_corners(P, closed=True)
    if not corners:
        return fewest_open(P, err, closed=True)
    if len(P) > 220:
        return fewest_open(P, err, closed=True)

    # Rotate so vertex 0 is a true sharp corner
    P = np.roll(P, -corners[0], axis=0)
    Q = np.vstack([P, P[:1]])
    n = len(P)

    LINE_COST, ARC_COST, SPLINE_COST = 1.0, 1.25, 2.05
    dp = [1e18] * (n + 1)
    prev = [None] * (n + 1)
    dp[0] = 0.0

    for i in range(n):
        if dp[i] >= 1e17:
            continue
        for j in range(i + 1, n + 1):
            seg = Q[i:j + 1]
            # Line test
            d = seg[-1] - seg[0]
            L = float(np.hypot(*d))
            if L > 1e-7:
                perp = np.abs((seg - seg[0]) @ np.array([-d[1], d[0]])) / L
                if float(perp.max()) <= err:
                    c = dp[i] + LINE_COST
                    if c < dp[j]:
                        dp[j] = c
                        prev[j] = (i, dict(t="line", a=seg[0].copy(), b=seg[-1].copy()))
                    continue
            # Single arc test
            if j - i >= 3:
                arc = _arc_from_chain(seg, err)
                if arc is not None:
                    c = dp[i] + ARC_COST
                    if c < dp[j]:
                        dp[j] = c
                        prev[j] = (i, arc)
                    continue
            # Single smooth spline test (for runs >= 5 vertices with no internal sharp corner)
            if j - i >= 5:
                inner_corners = _sharp_corners(seg, closed=False)
                if len(inner_corners) == 2:  # only endpoints
                    sp = _fit_smooth_spline(seg, err, closed=False)
                    if sp is not None:
                        c = dp[i] + SPLINE_COST
                        if c < dp[j]:
                            dp[j] = c
                            prev[j] = (i, sp)

    if prev[n] is None:
        return fewest_open(P, err, closed=True)
    ents, k = [], n
    while k > 0:
        i, e = prev[k]
        ents.append(e)
        k = i
    ents.reverse()
    return ents


def _sample_ent(e, step=0.15):
    """Dense polyline points along one entity (excluding the closing point)."""
    if e["t"] == "line":
        return np.array([e["a"], e["b"]], float)
    lp = Loop([e], None)
    P = lp.polygon(step)
    end = e.get("b", np.asarray(e["pts"])[-1] if "pts" in e else P[0])
    return np.vstack([P, end])


def _merge_curved_runs(ents, err):
    """Merge consecutive tangent arcs/splines of the same turning sense into one arc or spline."""
    if len(ents) < 2:
        return ents

    def is_curved(e):
        return e["t"] in ("arc", "spline")

    def tangent_end(e, at_end):
        P = _sample_ent(e, 0.1)
        d = P[-1] - P[-2] if at_end else P[1] - P[0]
        return d / max(float(np.hypot(*d)), 1e-12)

    out, i = [], 0
    n = len(ents)
    while i < n:
        if not is_curved(ents[i]):
            out.append(ents[i])
            i += 1
            continue
        run = [ents[i]]
        j = i + 1
        while j < n:
            cur = ents[j]
            if is_curved(cur):
                t0 = tangent_end(run[-1], True)
                t1 = tangent_end(cur, False)
                if float(t0 @ t1) > 0.94:  # tangent within ~20 deg
                    run.append(cur)
                    j += 1
                    continue
            elif cur["t"] == "line" and np.hypot(*(cur["b"] - cur["a"])) < max(0.35, 8 * err):
                if j + 1 < n and is_curved(ents[j + 1]):
                    t0 = tangent_end(run[-1], True)
                    t1 = tangent_end(ents[j + 1], False)
                    if float(t0 @ t1) > 0.94:
                        run.append(cur)
                        run.append(ents[j + 1])
                        j += 2
                        continue
            break
        if len(run) == 1:
            out.append(run[0])
        else:
            pts = np.vstack([_sample_ent(e, 0.1)[:-1] for e in run] + [_sample_ent(run[-1], 0.1)[-1:]])
            merged = _arc_from_chain(pts, err * 1.35) or _fit_smooth_spline(pts, err * 1.25, closed=False)
            out.append(merged if merged is not None else run[0])
            if merged is None:
                out.extend(run[1:])
        i = j
    return out


def fewest_tidy(ents, tol=1e-3):
    """Collapse micro-lines, merge collinear lines, and merge multi-radius arc chains."""
    if not ents:
        return ents
    err = max(12.0 * tol, 0.025)
    # 1. Merge collinear consecutive lines
    out = []
    for e in ents:
        if out and out[-1]["t"] == "line" and e["t"] == "line":
            a, b, c = out[-1]["a"], out[-1]["b"], e["b"]
            d = c - a
            L = float(np.hypot(*d))
            if L > 1e-7 and abs((b[0] - a[0]) * d[1] - (b[1] - a[1]) * d[0]) / L < err:
                out[-1] = dict(t="line", a=a.copy(), b=c.copy())
                continue
        out.append(e)
    # 2. Merge consecutive tangent arcs/splines into one single arc or spline
    out = _merge_curved_runs(out, err)
    # 3. Check wrap-around merge on closed loop
    if len(out) >= 2 and out[0]["t"] in ("arc", "spline") and out[-1]["t"] in ("arc", "spline"):
        wrapped = _merge_curved_runs([out[-1], out[0]], err)
        if len(wrapped) == 1:
            out = wrapped + out[1:-1]
    return out


def sure(P, err, until):
    """The cheapest way round the outline in runs that were each looked at: straight, an arc through both ends, or a spline
    from corner to corner. There is always one: from point to point."""
    d = np.roll(P, -1, 0) - P
    w = np.arctan2(d[:, 1], d[:, 0])
    turn = np.abs((w - np.roll(w, 1) + np.pi) % (2 * np.pi) - np.pi)
    k = int(np.argmax(turn))
    Q, turn = np.vstack([np.roll(P, -k, 0), P[k:k + 1]]), np.roll(turn, -k)
    n = len(P)
    best, back = np.full(n + 1, 1e9), [None] * (n + 1)
    best[0] = 0.0

    def offer(i, j, c, e):
        if best[i] + c < best[j] - 1e-9:
            best[j], back[j] = best[i] + c, (i, e)
    sharp = [0] + [i for i in range(1, n) if turn[i] > 0.45] + [n]
    bends = {a: b for a, b in zip(sharp, sharp[1:])}
    for i in range(n):
        offer(i, i + 1, 1.0, ("line", None))
        for j in range(i + 2, n + 1):             # as far as it stays straight
            u = Q[j] - Q[i]
            L = np.hypot(*u)
            if L < 1e-9 or np.abs((Q[i + 1:j] - Q[i]) @ np.array([-u[1], u[0]])).max() / L > err:
                break
            offer(i, j, 1.0, ("line", None))
        missed = 0
        for j in range(i + 3, min(n, i + 90) + 1):                  # as far as one arc goes
            if missed > 2 or time.time() > until or turn[i + 1:j].max() > 0.7:
                break
            e = endpoint_arc(Q[i:j + 1], err)
            if e is None:
                missed += 1
                continue
            missed = 0
            offer(i, j, 1.2, ("arc", e))
        j = bends.get(i)
        if j and j - i > 4 and time.time() < until:
            got = smooth_run(Q[i:j + 1], err)
            if len(got) == 1 and got[0]["t"] == "spline" and even(got[0]):
                offer(i, j, 2.6, ("spline", got[0]))
    E, j = [], n
    while j:
        i, (t, e) = back[j]
        E.append(e if e is not None else dict(t="line", a=Q[i].copy(), b=Q[j].copy()))
        j = i
    return E[::-1]


def two_way(q, P):
    """How far the outline and its drawing are apart, whichever way one looks"""
    C = q.polygon(0.05)
    k = np.maximum(1, np.ceil(np.hypot(*(np.roll(P, -1, 0) - P).T) / 0.4).astype(int))
    D = np.vstack([a + (b - a) * np.arange(n)[:, None] / n for a, b, n in zip(P, np.roll(P, -1, 0), k)])
    return max(outline_distance(D, C), outline_distance(C, P))


def even(e):
    """A spline may only go where its points follow each other evenly. One that takes a tight corner and a long straight stretch
    in one go looks right here, and shoots far out in Fusion, which lays it through its points a little differently"""
    if e["t"] != "spline":
        return True
    P = np.asarray(e["pts"], float)
    if len(P) < 3:
        return False
    d = np.diff(np.vstack([P, P[:1]]) if e.get("closed") and np.hypot(*(P[0] - P[-1])) > 1e-9 else P, axis=0)
    g = np.hypot(*d.T)
    if g.min() < 1e-6 or (np.maximum(g[1:], g[:-1]) / np.minimum(g[1:], g[:-1])).max() > 4 or g.max() > 6 * np.median(g):
        return False
    u = d / g[:, None]
    return bool((u[1:] * u[:-1]).sum(1).min() > 0.5)         # nor does it turn by more than sixty degrees from one point to the next


def rounded(E, near=0.03):
    """Two or three short lines that take the outline round a corner were an arc: a small rounding has no more facets than that"""
    E = [dict(e) for e in E]
    size = lambda e: float(np.hypot(*(np.asarray(e["b"]) - e["a"]))) if e["t"] == "line" else 0.0
    i, tries = 0, 0
    while i < len(E) and tries < 4 * len(E) + 8 and len(E) > 4:
        tries += 1
        A = E[i]
        if A["t"] != "line":
            i += 1
            continue
        done = False
        for n in (6, 5, 4, 3, 2):
            if n + 2 > len(E):
                continue
            run = [E[(i + 1 + k) % len(E)] for k in range(n)]
            B = E[(i + 1 + n) % len(E)]
            if B is A or B["t"] != "line" or any(e["t"] != "line" for e in run):
                continue
            s = [size(e) for e in run]
            if max(s) > 0.6 * min(size(A), size(B)) or max(s) > 2.6 * min(s):
                continue
            u, v = (A["b"] - A["a"]) / size(A), (B["b"] - B["a"]) / size(B)
            det = u[0] * v[1] - u[1] * v[0]
            turn = np.arctan2(det, u @ v)
            if abs(turn) < 0.25 or abs(turn) > 2.8:
                continue
            w = np.asarray(B["a"]) - A["b"]
            t = (w[0] * v[1] - w[1] * v[0]) / det
            X = A["b"] + t * u
            back = float((B["a"] - X) @ v)
            if t <= 0 or back <= 0 or abs(t - back) > 0.25 * max(t, back) + 0.02:
                continue
            m = (t + back) / 2                    # as far from the corner on both sides
            a, b = X - m * u, X + m * v
            r = m / np.tan(abs(turn) / 2)
            c = a + np.sign(turn) * r * rot(u)
            Q = np.array([e["a"] for e in run] + [run[-1]["b"]], float)
            Q = np.vstack([Q, (Q[1:] + Q[:-1]) / 2])
            if np.abs(np.hypot(*(Q - c).T) - r).max() > near + 0.03 * r * abs(turn) / n or (a - A["a"]) @ u <= 1e-6 or (B["b"] - b) @ v <= 1e-6:
                continue
            A["b"], B["a"] = a, b
            arc = dict(t="arc", a=a.copy(), b=b.copy(), c=c, r=float(r), ccw=bool(turn > 0))
            E = [e for e in E if not any(e is q for q in run)]
            k = next(k for k, e in enumerate(E) if e is A)
            E.insert(k + 1, arc)
            i, done = k + 2, True
            break
        if not done:
            i += 1
    return E


def to_chain(Q, C):
    """How far each point lies from an open run of short lines"""
    a, b = C[:-1], C[1:]
    d = b - a
    t = np.clip(((Q[:, None] - a) * d).sum(2) / ((d ** 2).sum(1) + 1e-18), 0, 1)
    return np.sqrt((((a + t[..., None] * d) - Q[:, None]) ** 2).sum(2).min(1))


def bends(E, near=0.045, only=None):
    """A bend from one straight side into another is a rounded corner, or two of them where it swings to and fro: arcs, tangent to
    the sides and to each other, take the place of a spline that says no more than that"""
    from scipy.optimize import least_squares
    E = [dict(e) for e in E]
    unit = lambda w: np.array([np.cos(w), np.sin(w)])

    def corner(p, u, q, v):
        """Where two lines meet, and by how much the way turns there"""
        det = u[0] * v[1] - u[1] * v[0]
        if abs(det) < 1e-6:
            return None
        w = q - p
        return p + (w[0] * v[1] - w[1] * v[0]) / det * u, float(np.arctan2(det, u @ v))

    def arc(X, u, v, turn, r):
        m = r * np.tan(abs(turn) / 2)
        a, b = X - m * u, X + m * v
        return dict(t="arc", a=a, b=b, c=a + np.sign(turn) * r * rot(u), r=float(r), ccw=bool(turn > 0)), m

    def run(e):
        w0, sweep = L2.arc_angles(e)
        w = w0 + sweep * np.linspace(0, 1, 15)
        return e["c"] + e["r"] * np.c_[np.cos(w), np.sin(w)]

    for i in range(len(E)):
        e, A, B = E[i], E[i - 1], E[(i + 1) % len(E)]
        if e["t"] != "spline" or A["t"] != "line" or B["t"] != "line" or A is B or only is not None and i != only:
            continue
        a0, a1, b0, b1 = (np.asarray(x, float) for x in (A["a"], A["b"], B["a"], B["b"]))
        if min(np.linalg.norm(a1 - a0), np.linalg.norm(b1 - b0)) < 0.05:
            continue
        u, v = (a1 - a0) / np.linalg.norm(a1 - a0), (b1 - b0) / np.linalg.norm(b1 - b0)
        Q = spline_curve(np.asarray(e["pts"], float), 6)
        d = np.diff(Q, axis=0)
        w = np.unwrap(np.r_[np.arctan2(u[1], u[0]), np.arctan2(d[:, 1], d[:, 0])])
        size = float(np.linalg.norm(np.ptp(Q, axis=0)))
        found = None
        X = corner(a0, u, b0, v)
        if X is not None and 0.15 < abs(X[1]) < 2.9:                            # one corner
            m = (np.linalg.norm(X[0] - Q[0]) + np.linalg.norm(X[0] - Q[-1])) / 2

            def off(x):
                g, k = arc(X[0], u, v, X[1], abs(x[0]) + 1e-3)
                return to_chain(Q, np.vstack([a0, run(g), b1]))

            x = least_squares(off, [m / np.tan(abs(X[1]) / 2)], x_scale=[size], max_nfev=30).x
            g, k = arc(X[0], u, v, X[1], abs(x[0]) + 1e-3)
            if off(x).max() < near and (g["a"] - a0) @ u > 0.01 and (b1 - g["b"]) @ v > 0.01:
                found = [g]
        if found is None:                                                       # two, one way and then the other
            k = int(np.argmax(np.abs(w - np.linspace(w[0], w[-1], len(w)))))

            def chain(x):
                n = unit(x[0])
                p = Q[min(k, len(Q) - 1)] + x[1] * rot(n)
                X1, X2 = corner(a0, u, p, n), corner(p, n, b0, v)
                if X1 is None or X2 is None:
                    return None
                (g, m1), (h, m2) = arc(X1[0], u, n, X1[1], abs(x[2]) + 1e-3), arc(X2[0], n, v, X2[1], abs(x[3]) + 1e-3)
                return g, h, float((X2[0] - X1[0]) @ n) - m1 - m2, X1[1], X2[1]

            def off2(x):
                c = chain(x)
                if c is None:
                    return np.full(len(Q) + 1, size)
                g, h, rest = c[:3]
                return np.r_[to_chain(Q, np.vstack([a0, run(g), run(h), b1])), 3 * min(rest, 0)]

            try:
                n = unit(w[k])
                X1, X2 = corner(a0, u, Q[min(k, len(Q) - 1)], n), corner(Q[min(k, len(Q) - 1)], n, b0, v)
                r1, r2 = (np.linalg.norm(q - x[0]) / np.tan(abs(x[1]) / 2) for q, x in ((Q[0], X1), (Q[-1], X2)))
                x = least_squares(off2, [w[k], 0.0, r1, r2], x_scale=[0.1, 0.1 * size, size, size], max_nfev=60).x
                g, h, rest, t1, t2 = chain(x)
            except (TypeError, ValueError, ZeroDivisionError):
                continue
            if t1 * t2 < 0 and off2(x)[:-1].max() < near and rest > -0.02 and min(abs(t1), abs(t2)) > 0.1 and \
                    (g["a"] - a0) @ u > 0.01 and (b1 - h["b"]) @ v > 0.01:
                if rest > max(0.4, 0.05 * min(g["r"], h["r"])):
                    found = [g, dict(t="line", a=g["b"].copy(), b=h["a"].copy()), h]
                else:                             # they touch
                    p = (g["b"] + h["a"]) / 2
                    g["b"], h["a"] = p.copy(), p.copy()
                    found = [g, h]
        if found:
            E[i] = found
            A["b"], B["a"] = found[0]["a"].copy(), found[-1]["b"].copy()
    return [f for e in E for f in (e if isinstance(e, list) else [e])]


def touching(E, F=None, short=0.4):
    """Without the slivers of straight line between two arcs that swing to and fro: there the arcs touch. F: the same outline at the
    other end of a loft; it loses the same curves, so that both stay alike. -> E, or (E, F)"""
    both = [list(E)] + ([list(F)] if F is not None else [])
    size = lambda e: float(np.linalg.norm(np.asarray(e["b"], float) - e["a"]))
    i = 0
    while i < len(both[0]) and len(both[0]) > 4:
        n = len(both[0])
        rows = [(q[i - 1], q[i], q[(i + 1) % n]) for q in both]
        if all(a["t"] == "arc" and e["t"] == "line" and b["t"] == "arc" and a.get("ccw", True) != b.get("ccw", True) for a, e, b in rows) and \
                min(size(e) for _, e, _ in rows) < short and max(size(e) for _, e, _ in rows) < 4 * short:
            for q, (a, e, b) in zip(both, rows):
                p = (np.asarray(e["a"], float) + e["b"]) / 2
                q[i - 1], q[(i + 1) % n] = dict(a, b=p.copy()), dict(b, a=p.copy())
                del q[i]
        else:
            i += 1
    return both[0] if F is None else tuple(both)


def smooth(E, near=0.06, bend=6.0):
    """Where a side runs almost smoothly into an arc, it was tangent to it. A kink of two degrees does not show, but Fusion ends every
    fillet there, and refuses one that has to go round. Between two sides an arc of its radius is laid anew, touching both; two
    arcs that swing to and fro touch each other as well. The sides stay where they are."""
    E = [{k: (np.array(v, float) if k in ("a", "b", "c", "pts") else v) for k, v in e.items()} for e in E]
    n = len(E)
    if n < 3:
        return E

    def way(e, end):
        """Direction of the curve at its start or end"""
        if e["t"] == "line":
            d = e["b"] - e["a"]
        else:
            q = e[end] - e["c"]
            d = np.array([-q[1], q[0]]) * (1 if e.get("ccw", True) else -1)
        return d / max(np.linalg.norm(d), 1e-12)

    def kink(e, f):
        a, b = way(e, "b"), way(f, "a")
        return abs(np.degrees(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)))
    side = lambda e: 1.0 if e.get("ccw", True) else -1.0
    left = lambda d: np.array([-d[1], d[0]])
    for i in range(n):
        A = E[i]
        for m in (1, 2):
            if n < m + 2:
                break
            run, B = [E[(i + 1 + k) % n] for k in range(m)], E[(i + 1 + m) % n]
            if A["t"] != "line" or B["t"] != "line" or A is B or any(e["t"] != "arc" for e in run):
                continue
            chain = [A, *run, B]
            if max(kink(p, q) for p, q in zip(chain, chain[1:])) > bend or min(np.linalg.norm(A["b"] - A["a"]), np.linalg.norm(B["b"] - B["a"])) < 0.05:
                continue
            u, v = way(A, "b"), way(B, "a")
            # the centre of an arc lies its radius to the side of the line it touches
            p, q = A["a"] + side(run[0]) * run[0]["r"] * left(u), B["a"] + side(run[-1]) * run[-1]["r"] * left(v)
            if m == 1:
                det = u[0] * v[1] - u[1] * v[0]
                if abs(det) < 0.02:
                    continue
                w = q - p
                c = [p + (w[0] * v[1] - w[1] * v[0]) / det * u]
            else:
                if side(run[0]) == side(run[1]):
                    continue
                c2 = q + ((run[1]["c"] - q) @ v) * v              # it stays where it is along its side; the other one slides up to it
                w, far = p - c2, run[0]["r"] + run[1]["r"]
                k, h = w @ u, w @ w - far * far
                if k * k - h < 0:
                    continue
                s = min((-k + z * np.sqrt(k * k - h) for z in (1, -1)), key=lambda x: np.linalg.norm(p + x * u - run[0]["c"]))
                c = [p + s * u, c2]
            t = [c[0] - side(run[0]) * run[0]["r"] * left(u)]
            if m == 2:
                t.append(c[0] + (c[1] - c[0]) * run[0]["r"] / np.linalg.norm(c[1] - c[0]))
            t.append(c[-1] - side(run[-1]) * run[-1]["r"] * left(v))
            old = [run[0]["a"], *[e["b"] for e in run]]
            if max(np.linalg.norm(x - y) for x, y in zip(t, old)) > 0.8 or max(np.linalg.norm(x - e["c"]) for x, e in zip(c, run)) > 3 * near or \
                    (t[0] - A["a"]) @ u < 0.01 or (B["b"] - t[-1]) @ v < 0.01:
                continue
            for k, e in enumerate(run):
                e.update(a=t[k].copy(), b=t[k + 1].copy(), c=c[k].copy())
                e.pop("d", None)
            A["b"], B["a"] = t[0].copy(), t[-1].copy()
    return E


def straights(E, A):
    """A spline that takes a straight stretch in one go with the bends before and after it is three curves. In the outline of the
    mesh the stretch is one long line among short ones."""
    out = []
    for e in E:
        P = np.asarray(e["pts"], float) if e["t"] == "spline" else None
        if P is None or e.get("closed") or len(P) < 5:
            out.append(e)
            continue
        i, j = (int(np.argmin(((A - p) ** 2).sum(1))) for p in (P[0], P[-1]))
        if max(np.linalg.norm(A[i] - P[0]), np.linalg.norm(A[j] - P[-1])) > 0.1 or i == j:
            out.append(e)
            continue
        R = A[i:j + 1] if j > i else np.vstack([A[i:], A[:j + 1]])
        if len(R) < 6 or to_chain(P, R).max() > 0.2:                 # it runs the other way round
            out.append(e)
            continue
        R = R.copy()
        R[0], R[-1] = P[0], P[-1]
        g = np.linalg.norm(np.diff(R, axis=0), axis=1)
        long = [k for k in range(len(g)) if g[k] > max(1.0, 5 * np.median(g))]
        if not long:
            out.append(e)
            continue
        at = 0
        for k in long:
            if k - at >= 2:
                out.append(dict(t="spline", pts=R[at:k + 1].copy()))
            elif k > at:
                out += [dict(t="line", a=R[q].copy(), b=R[q + 1].copy()) for q in range(at, k)]
            out.append(dict(t="line", a=R[k].copy(), b=R[k + 1].copy()))
            at = k + 1
        if len(R) - 1 - at >= 2:
            out.append(dict(t="spline", pts=R[at:].copy()))
        else:
            out += [dict(t="line", a=R[q].copy(), b=R[q + 1].copy()) for q in range(at, len(R) - 1)]
    return out


def fewer(P, near=0.03, closed=False):
    """The curve through the points P drawn through as few of them as stay within `near` of it, both ways"""
    P = np.asarray(P, float)                      # a closed one comes back to its first point, which is there twice
    if closed and np.hypot(*(P[0] - P[-1])) > 1e-9:
        return fewer(np.vstack([P, P[:1]]), near, True)[:-1]
    C = spline_curve(P, 6, closed)
    d = np.diff(C, axis=0)
    s = np.r_[0, np.cumsum(np.hypot(*d.T))]
    w = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    turn = np.r_[0, np.cumsum(np.abs(np.diff(w))), 0]
    turn[-1] = turn[-2]
    for n in [*range(6 if closed else 5, 30), 36, 44, 56]:
        if n >= len(P):
            break
        for mix in (0.35, 0.6, 0.15):             # spread by length and by how much the curve turns: closer together round the nose of a wing
            u = np.maximum.accumulate((1 - mix) * s / s[-1] + mix * turn / max(turn[-1], 1e-9) + 1e-9 * np.arange(len(s)))
            x = np.interp(np.linspace(0, u[-1], n), u, s)
            Q = np.c_[np.interp(x, s, C[:, 0]), np.interp(x, s, C[:, 1])]
            Q[0], Q[-1] = P[0], P[-1]
            K = spline_curve(Q, 12, closed)
            if to_chain(C[1::max(3, len(C) // 12)], K).max() < near and max(to_chain(C[::3], K).max(), to_chain(K, C).max()) < near:
                return Q
    return P


def lighter(feats, near=0.03, most=12):
    """The curves of lofts, drawn through few points. A wing section through a hundred of them looks the same in its sketch, but
    Fusion's loft between two such sections wavers: one flap was right on 74 % of its surface, and on 92 % with the same curves
    drawn through ten points. (That dense splines spoil lofts is also what experienced users write; found by Google's Gemini.)"""
    for f in feats:
        if f["type"] != "loft":
            continue
        for q in [*f["loops"], *f.get("loops2", ()), *(q for m in f.get("mids", ()) for q in m["loops"])]:
            for i, e in enumerate(q.ents):
                if e["t"] == "spline" and len(e["pts"]) > most:
                    try:
                        Q = fewer(e["pts"], near, bool(e.get("closed")))
                    except (ValueError, IndexError, FloatingPointError, ZeroDivisionError):
                        continue
                    if len(Q) < len(e["pts"]):
                        q.ents[i] = dict({k: v for k, v in e.items() if k not in ("_line", "raw", "tol", "a", "b")}, pts=Q,
                                         **{k: Q[j].copy() for k, j in (("a", 0), ("b", -1)) if k in e})


def price(q):
    return sum(PRICE.get(e["t"], 2.6) for e in q.ents)


def drawn(P, tol, near=0.045):
    """The plainest drawing of the closed outline P: a Loop, or None. near: mm it may be off"""
    P = np.asarray(P, float)
    P = P[np.hypot(*(P - np.roll(P, 1, 0)).T) > 1e-7]
    if len(P) < 3:
        return None
    way = area2(P) > 0
    A = P if way else P[::-1]                     # they are used to outlines that run counter-clockwise
    d = np.roll(A, -1, 0) - A
    chord = float(np.hypot(*d.T).max())
    begun, best = time.time(), None

    def plain():
        w = np.arctan2(d[:, 1], d[:, 0])
        k = int(np.argmax(np.abs((w - np.roll(w, 1) + np.pi) % (2 * np.pi) - np.pi)))
        Q = np.roll(A, -k, 0)
        E = L2.plainest(A, max(4 * tol, 0.006)) if len(A) <= 150 else L2.free_ents(np.vstack([Q, Q[:1]]), tol, True)
        if len(E) > 1:
            E = L2.tidy_ents(E, tol)
            L2.trim_corners(E)
        return E

    def oval():
        f = fit_ellipse(A, max(6 * tol, 0.012)) if len(A) >= 10 else None
        return [f] if f else None

    def codex():
        q = designer_outline(A, tol)
        return q.ents if q else None

    def few():
        E = fewest(A, max(4 * tol, 0.012)) if len(A) <= 45 else fewest_open(A, tol, True)
        return fewest_tidy(E, tol) if len(E) > 1 else E

    def certain():
        return sure(A, 0.02, begun + 2.5) if len(A) <= 600 else None

    for way_of in (oval, codex, plain, few, certain):
        if best and (best[0] < 5 or way_of is few and time.time() - begun > 0.5 or way_of is certain and best[0] < 9):
            break
        try:
            E = way_of()
            if not E or len(E) == 1 and E[0]["t"] == "line":
                continue
            E = [{k: v for k, v in e.items() if not (e["t"] == "spline" and k in ("a", "b"))} for e in E]
            q = Loop(E, A).tidy()
            if not all(map(even, q.ents)):
                continue
            off = two_way(q, A)
            F = rounded(q.ents)
            if len(F) < len(q.ents):
                q2 = Loop(F, A)
                off2 = two_way(q2, A)
                if off2 < near:
                    q, off = q2, off2
        except (ValueError, RuntimeError, IndexError, KeyError, TypeError, ZeroDivisionError, FloatingPointError, np.linalg.LinAlgError):
            continue
        if off < near and abs(q.area - area2(A)) < 0.02 * abs(area2(A)) + 0.02 * chord:
            v = price(q) + 15 * off
            if best is None or v < best[0]:
                best = v, q
    if best is None:
        return None
    q = best[1]
    if any(e["t"] == "spline" for e in q.ents):
        # each for itself, and an arc may be a little further off than a spline: Fusion rounds the edge of one, and trips over the other
        far, i = max(1.35 * near, near + 0.02), 0
        try:
            whole = q
            q2 = Loop(straights(q.ents, A), A)
            if len(q2.ents) > len(q.ents) and two_way(q2, A) < near:
                q = q2
        except (ValueError, RuntimeError, IndexError, KeyError, TypeError):
            pass
        while i < len(q.ents):
            if q.ents[i]["t"] == "spline":
                try:
                    q2 = Loop(bends(q.ents, far, i), A)
                    if len(q2.ents) >= len(q.ents) and q2.ents[i]["t"] != "spline" and two_way(q2, A) < far and \
                            abs(q2.area - area2(A)) < 0.02 * abs(area2(A)) + 0.02 * chord:
                        q = q2
                except (ValueError, RuntimeError, IndexError, KeyError, TypeError, ZeroDivisionError, FloatingPointError, np.linalg.LinAlgError):
                    pass
            i += 1
        if len(q.ents) > len(whole.ents) and sum(e["t"] == "spline" for e in q.ents) > sum(e["t"] == "spline" for e in whole.ents):
            q = whole                             # nothing became plainer
    try:
        q2 = Loop(smooth(touching(q.ents), near, 9.0), A)
        if two_way(q2, A) < max(1.35 * near, two_way(q, A) + 0.01):
            q = q2
    except (ValueError, RuntimeError, IndexError, KeyError, TypeError, ZeroDivisionError, FloatingPointError):
        pass
    if not way:                                   # the way it was
        q = Loop([turned(e) for e in q.ents[::-1]], P)
    return Loop(q.ents, P)


def turned(e):
    """A curve run through from its other end"""
    e = dict(e)
    if e["t"] == "spline":
        e["pts"] = np.asarray(e["pts"])[::-1].copy()
        e.pop("_line", None)
    if "a" in e:
        e["a"], e["b"] = e["b"], e["a"]
    if e["t"] in ("arc", "circle", "ellipse"):
        e["ccw"] = not e.get("ccw", True)
    return e
