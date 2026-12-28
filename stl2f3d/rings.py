"""Put the points of round rims back on their circles.

Several programs round every point to a hundredth of a millimetre before they save a file. On a large
face that does no harm, but it tilts the narrow facets of a small hole by a degree or more: its wall then
looks like a ring of flats, and the rounding at its mouth like nothing at all. A full ring of points gives
its circle away much more precisely than any single point, so the rings come first: each one is moved back
onto its circle, circles about one axis share their centre, and the roundings between them become true
quarter circles again. No point moves further than the rounding did."""
import numpy as np
from .mesh import Mesh, frame
from .segment import fit_circle, nice

SLACK = 0.012          # mm; what rounding to 0.01 does to a point, with a little to spare
OFF = 4e-4             # points this close are as good as exact
LEVEL = 0.0025         # a rim at right angles to the axis has all its points at one height
CREASE = np.cos(np.radians(1.5))


def circles(m, a):
    """Closed rims at right angles to a: [dict(i=points in order, c, r, z, off)]"""
    H = m.V @ a
    b = m.F.reshape(-1)
    e = m.F[:, [1, 2, 0]].reshape(-1)
    f = np.repeat(np.arange(len(m.F)), 3)
    g = m.twin // 3
    use = (np.abs(H[b] - H[e]) < LEVEL) & ((m.N[f] * m.N[g]).sum(1) < CREASE) & (b < e)
    link = {}
    for p, q in zip(b[use].tolist(), e[use].tolist()):
        link.setdefault(p, []).append(q)
        link.setdefault(q, []).append(p)
    u, v = frame(a)
    XY = np.c_[m.V @ u, m.V @ v]
    seen, out = set(), []
    for s in link:
        if s in seen:
            continue
        comp, stack = [], [s]
        seen.add(s)
        while stack:
            p = stack.pop()
            comp.append(p)
            for q in link[p]:
                if q not in seen:
                    seen.add(q)
                    stack.append(q)
        if len(comp) < 12 or any(len(link[p]) != 2 for p in comp):
            continue
        walk = [s, link[s][0]]
        while walk[-1] != s:
            p, q = link[walk[-1]]
            walk.append(q if p == walk[-2] else p)
        i = np.array(walk[:-1])
        if np.ptp(H[i]) > 2 * LEVEL:
            continue
        fit = fit_circle(XY[i])
        if fit is None or fit[1] < 0.3:
            continue
        off = np.abs(np.hypot(*(XY[i] - fit[0]).T) - fit[1]).max()
        if off > min(SLACK, 0.02 * fit[1]):
            continue
        t = np.unwrap(np.arctan2(*(XY[i] - fit[0]).T[::-1]))
        step = np.diff(np.r_[t, t[0] + 2 * np.pi * np.sign(t[-1] - t[0])])
        if abs(abs(step.sum()) - 2 * np.pi) > 1e-6 or np.abs(step).max() > np.radians(45):
            continue
        out.append(dict(i=i, c=fit[0], r=fit[1], z=float(np.median(H[i])), off=off))
    return out


def together(rings):
    """Rings about one axis."""
    left, out = sorted(rings, key=lambda q: (-len(q["i"]), -q["r"])), []
    while left:
        c = left[0]["c"]
        near = [q for q in left if np.hypot(*(q["c"] - c)) < 0.008]
        w = np.array([len(q["i"]) for q in near], float)
        c = (np.array([q["c"] for q in near]) * w[:, None]).sum(0) / w.sum()
        out.append((c, near))
        ids = {id(q) for q in near}
        left = [q for q in left if id(q) not in ids]
    return out


def chains(m, group):
    """Rings that follow each other along one surface, in order."""
    of = np.full(len(m.V), -1)
    for k, q in enumerate(group):
        of[q["i"]] = k
    T = of[m.F]
    next_to = {k: set() for k in range(len(group))}
    for t in np.unique(np.sort(T[(T >= 0).all(1)], axis=1), axis=0):
        if t[0] != t[2] and (t[0] == t[1] or t[1] == t[2]):
            next_to[int(t[0])].add(int(t[2]))
            next_to[int(t[2])].add(int(t[0]))
    seen, out = set(), []
    for s in sorted(next_to, key=lambda k: len(next_to[k])):      # open ends first
        if s in seen:
            continue
        chain = [s]
        seen.add(s)
        while True:
            on = [k for k in next_to[chain[-1]] if k not in seen]
            if len(next_to[chain[-1]]) > 2 or not on:
                break
            chain.append(on[0])
            seen.add(on[0])
        out.append(chain)
    return out


def round_off(P):
    """Quarter circles in a profile of (height, radius) points -> the profile with its points on them."""
    P, n, i = P.copy(), len(P), 0
    while i < n - 3:
        best = None
        for j in range(min(n - 1, i + 40), i + 2, -1):
            A, B = P[i], P[j]
            dz, dr = np.abs(B - A)
            if abs(dz - dr) > 2.5 * SLACK or min(dz, dr) < 0.05:
                continue
            q = nice((dz + dr) / 2, 0.75 * SLACK)
            for c in (np.array([B[0], A[1]]), np.array([A[0], B[1]])):      # the centre faces one end of each kind
                w = P[i:j + 1] - c
                d = np.hypot(*w.T)
                t = np.unwrap(np.arctan2(w[:, 1], w[:, 0]))
                if np.abs(d - q).max() < 1.5 * SLACK and (np.diff(t) * np.sign(t[-1] - t[0]) > 0.02).all():
                    best = (j, c, q)
            if best:
                break
        if best is None:
            i += 1
            continue
        j, c, q = best
        # the end at the height of the centre lies on the wall, the other one on the flat face: both stay
        flat, wall = (P[i], P[j]) if abs(P[j][0] - c[0]) < 1e-9 else (P[j], P[i])
        c = np.array([flat[0] + np.sign(c[0] - flat[0]) * q, wall[1] + np.sign(c[1] - wall[1]) * q])
        w = P[i:j + 1] - c
        w = w / np.hypot(*w.T)[:, None]
        for k, p in ((0, P[i]), (-1, P[j])):
            w[k] = np.round(w[k])
        P[i:j + 1] = c + q * w
        i = j
    return P


def along(m, V, moved, a, uv, c, group, R, off):
    """The rest of a round wall goes with its rings: points half way up, and rims that something else cuts into.
    A point in the middle of a facet stays on the flat between the facet's corners."""
    W = m.V @ uv.T - c
    rho, phi = np.hypot(*W.T), np.arctan2(W[:, 1], W[:, 0])
    upright = np.abs(m.N @ a) < 0.05
    for r in np.unique(R):
        near, due = np.full(len(rho), 9.0), np.full(len(rho), r)
        reach = np.zeros(len(rho), bool)
        some = np.abs(rho - r) < 0.03 * r + off
        for q in (q for q, x in zip(group, R) if x == r):
            reach[q["i"]] = True
            t = np.sort(phi[q["i"]])
            t = np.r_[t[-1] - 2 * np.pi, t, t[0] + 2 * np.pi]
            k = np.clip(np.searchsorted(t, phi), 1, len(t) - 1)
            half, mid = (t[k] - t[k - 1]) / 2, (t[k] + t[k - 1]) / 2
            flat = r * np.cos(half) / np.cos(phi - mid)
            flat[np.minimum(t[k] - phi, phi - t[k - 1]) < 2 * off / r] = r        # one of the corners
            d = np.where(some, np.abs(rho - flat), 9.0)
            due, near = np.where(d < near, flat, due), np.minimum(d, near)
        wall = upright & (near < 1.5 * off + 1e-3)[m.F].all(1)
        if not wall.any():
            continue
        F = m.F[wall]
        while True:                               # from the rings over the wall, triangle by triangle
            new = reach.copy()
            new[F[reach[F].any(1)]] = True
            if (new == reach).all():
                break
            reach = new
        i = np.nonzero(reach & ~moved)[0]
        V[i] += (W[i] * (due[i] / rho[i] - 1)[:, None]) @ uv
        moved[i] = True


def true(m):
    """-> (mesh, number of rings put right). The very same mesh if its rings are exact already."""
    from .straighten import axes
    todo = []
    for a in axes(m):
        rings = circles(m, a)
        if rings and max(q["off"] for q in rings) > OFF:
            todo.append((a, rings))
    if not todo:
        return m, 0
    V, done, moved = m.V.copy(), 0, np.zeros(len(m.V), bool)
    for a, rings in todo:
        u, v = frame(a)
        for c, group in together(rings):
            if max(q["off"] for q in group) < OFF:
                continue
            R = np.array([q["r"] for q in group])
            o = np.argsort(R)
            for k in np.split(o, np.nonzero(np.diff(R[o]) > 0.004)[0] + 1):     # one wall, one radius
                w = np.array([len(group[j]["i"]) for j in k], float)
                R[k] = nice((R[k] * w).sum() / w.sum(), 0.003)
            Z = np.array([q["z"] for q in group])
            for ch in chains(m, group):
                if len(ch) > 3:
                    X = round_off(np.c_[Z[ch], R[ch]])
                    if np.abs(X - np.c_[Z[ch], R[ch]]).max() < 1.5 * SLACK:
                        Z[ch], R[ch] = X.T
            for q, z, r in zip(group, Z, R):
                i = q["i"][~moved[q["i"]]]
                W = np.c_[m.V[i] @ u, m.V[i] @ v] - c
                W *= (r / np.hypot(*W.T))[:, None]
                new = (c + W) @ np.array([u, v]) + z * a
                if np.linalg.norm(new - m.V[i], axis=1).max() < 2 * SLACK:
                    V[i], moved[i], done = new, True, done + 1
            along(m, V, moved, a, np.array([u, v]), c, group, R, max(q["off"] for q in group))
    if not done:
        return m, 0
    out = Mesh(V, m.F, m.label)
    wide = np.minimum(m.area, out.area) > 0.01 * np.linalg.norm(m.V[m.F] - np.roll(m.V[m.F], -1, axis=1), axis=2).max(1)
    if ((m.N * out.N).sum(1)[wide] < 0.5).any() or abs(out.volume - m.volume) > 2e-3 * abs(m.volume):
        return m, 0
    return out, done
