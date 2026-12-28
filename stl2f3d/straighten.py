"""Re-mesh straight walls whose top and bottom edge carry different points.

Many programs divide the two rims of a curved wall independently. The triangles between them
then lean a little although the wall is perfectly upright, and every later step sees a warped
surface. Where both rims follow the same curve, their points are merged and the wall is rebuilt
from upright strips. Slopes and lofts have different rims and stay as they are."""
import numpy as np
from .mesh import Mesh
from .restripe import clip


def axes(m):
    """Directions of the largest flat faces."""
    key = np.round(m.N * np.sign(m.N[np.arange(len(m.N)), np.abs(m.N).argmax(1)])[:, None], 3)
    U, inv = np.unique(key, axis=0, return_inverse=True)
    w = np.bincount(inv.reshape(-1), m.area)
    out = []
    for k in np.argsort(-w)[:8]:
        n = m.N[inv.reshape(-1) == k]
        n = (n * np.sign(n @ U[k])[:, None]).mean(0)
        n /= np.linalg.norm(n)
        if w[k] > 0.03 * m.area.sum() and all(abs(n @ q) < 0.9999 for q in out):
            j = int(np.argmax(np.abs(n)))
            if abs(n[j]) > 1 - 1e-6:
                n = np.eye(3)[j]
            out.append(n)
    return out[:4]


def straighten(m, tol=1e-3):
    done = 0
    for a in axes(m):
        m, k = along(m, a, tol)
        done += k
    return m, done


def along(m, a, tol, skip=frozenset()):
    """skip: walls (by their first triangle) that could not be rebuilt before; the others still are"""
    from .mesh import frame
    H = m.V @ a
    T = H[m.F]
    tall = T.max(1) - T.min(1)
    lean = np.abs(m.N @ a)
    E = np.linalg.norm(m.V[m.F] - np.roll(m.V[m.F], -1, axis=1), axis=2)
    thin = 2 * m.area / np.maximum(E.max(1), 1e-12) < 0.25 * E.max(1)      # slivers can point anywhere
    wall = (tall > 5 * tol) & (lean < np.where(thin, 0.97, 0.3))
    if not (wall & (lean > 1e-3)).any():
        return m, 0
    u, v = frame(a)
    XY = np.c_[m.V @ u, m.V @ v]
    seen, bands = np.zeros(len(m.F), bool), []
    for f0 in np.nonzero(wall & (lean < 0.3))[0]:
        if seen[f0]:
            continue
        comp, stack = [int(f0)], [int(f0)]
        seen[f0] = True
        while stack:
            f = stack.pop()
            for i in range(3):
                g = int(m.twin[3 * f + i]) // 3
                if wall[g] and not seen[g] and (thin[f] or thin[g] or m.N[f] @ m.N[g] > 0.7):
                    seen[g] = True
                    comp.append(g)
                    stack.append(g)
        if len(comp) > 2 and lean[comp].max() > 1e-3 and comp[0] not in skip:
            bands.append(comp)
    V, dead, new, splits, whose = [m.V], set(), [], {}, {}
    n, count = len(m.V), 0
    for comp in bands:
        r = band(m, comp, H, XY, tol)
        if r is None:
            continue
        low, high, order, sides = r               # order: (point, low id or None, high id or None)
        z0, z1 = H[low[0]], H[high[0]]
        L, U = [], []
        for p, i, j in order:
            if i is None:
                V.append((p[0] * u + p[1] * v + z0 * a)[None])
                i, n = n, n + 1
            if j is None:
                V.append((p[0] * u + p[1] * v + z1 * a)[None])
                j, n = n, n + 1
            L.append(i)
            U.append(j)
        for ring, rim, flip in ((L, set(low), True), (U, set(high), False)):
            run = [ring[0]]
            for i in ring[1:]:
                run.append(i)
                if i in rim:
                    if len(run) > 2:              # the neighbour across this rim runs the other way
                        w = run[::-1] if flip else run
                        splits[(w[0], w[-1])], whose[(w[0], w[-1])] = w[1:-1], comp[0]
                    run = [i]
        dead.update(comp)
        last = len(L) - 2
        for k in range(len(L) - 1):
            ring = [L[k], L[k + 1]] + (sides[1] if k == last else []) + [U[k + 1], U[k]] + (sides[0] if k == 0 else [])
            if len(ring) == 4:
                new += [(L[k], L[k + 1], U[k + 1]), (L[k], U[k + 1], U[k])]
            else:                                 # keep the points on the wall's upright ends
                w = np.hypot(*(order[k + 1][0] - order[k][0]))
                q = {i: np.array([w if i in (L[k + 1], U[k + 1]) or k == last and i in sides[1] else 0.0,
                                  z0 if i in L else z1 if i in U else H[i]]) for i in ring}
                t = clip(ring, q, 1.0)
                if t is None:
                    return along(m, a, tol, skip | {comp[0]})
                new += t
        count += 1
    if not count:
        return m, 0
    V = np.vstack(V)
    out = []
    for i, f in enumerate(m.F.tolist()):
        if i in dead:
            continue
        ring = []
        for k in range(3):
            ring.append(f[k])
            ring += splits.get((f[k], f[(k + 1) % 3]), [])
        if len(ring) == 3:
            out.append(tuple(f))
            continue
        x = V[f[1]] - V[f[0]]
        x = x / np.linalg.norm(x)
        y = np.cross(m.N[i], x)
        q = {p: np.array([(V[p] - V[f[0]]) @ x, (V[p] - V[f[0]]) @ y]) for p in ring}
        t = clip(ring, q, 1.0) if len(set(ring)) == len(ring) else None
        if t is None:                             # leave the walls alone that this triangle has to follow
            bad = {whose[e] for e in ((f[k], f[(k + 1) % 3]) for k in range(3)) if e in whose} - skip
            return along(m, a, tol, skip | bad) if bad else (m, 0)
        out += t
    F = np.array(out + new, int)
    used, inv = np.unique(F, return_inverse=True)
    g = Mesh(V[used], inv.reshape(-1, 3))
    if (g.twin < 0).any() or abs(g.volume - m.volume) > 0.005 * abs(m.volume):
        return m, 0
    return g, count


def rims(m, comp, H, XY, tol):
    """Boundary of a wall -> lower rim, upper rim (same direction), points on its two upright ends."""
    inside = set(comp)
    nxt = {}
    for f in comp:
        for i in range(3):
            if int(m.twin[3 * f + i]) // 3 not in inside:
                p, q = int(m.F[f, i]), int(m.F[f, (i + 1) % 3])
                if p in nxt:
                    return None
                nxt[p] = q
    loops = []
    while nxt:
        p = next(iter(nxt))
        ring = [p]
        q = nxt.pop(p)
        while q != p:
            ring.append(q)
            if q not in nxt:
                return None
            q = nxt.pop(q)
        loops.append(ring)
    h = np.concatenate([H[r] for r in loops])
    z0, z1 = h.min(), h.max()
    if z1 - z0 < 10 * tol:
        return None
    level = lambda i: 0 if H[i] - z0 < tol / 5 else 1 if z1 - H[i] < tol / 5 else 2
    if len(loops) == 2:                           # all the way round
        k = [set(map(level, r)) for r in loops]
        if sorted(map(tuple, k)) != [(0,), (1,)]:
            return None
        low, high = loops if k[0] == {0} else loops[::-1]
        high = high[::-1]
        D = np.linalg.norm(XY[low][:, None] - XY[high][None], axis=2)
        i, j = np.unravel_index(D.argmin(), D.shape)
        low, high = low[i:] + low[:i], high[j:] + high[:j]
        return low + low[:1], high + high[:1], ([], [])
    if len(loops) != 1:
        return None
    r = loops[0]
    k = list(map(level, r))
    if 0 not in k or 1 not in k:
        return None
    st = next(i for i in range(len(r)) if k[i] == 0 and k[i - 1] != 0)
    r, k = r[st:] + r[:st], k[st:] + k[:st]
    runs = [[k[0], [r[0]]]]
    for i, l in zip(r[1:], k[1:]):
        if l == runs[-1][0]:
            runs[-1][1].append(i)
        else:
            runs.append([l, [i]])
    kinds = [l for l, _ in runs]
    if kinds not in ([0, 1], [0, 2, 1], [0, 1, 2], [0, 2, 1, 2]):
        return None
    get = lambda q: next((x for l, x in runs if l == q), [])
    a = runs[1][1] if kinds[1] == 2 else []       # up the far end
    b = runs[-1][1] if kinds[-1] == 2 else []     # down the near end
    low, high = get(0), get(1)[::-1]
    for ends, at in ((a, low[-1]), (b, low[0])):
        if any(np.hypot(*(XY[i] - XY[at])) > 2 * tol for i in ends):
            return None
    return low, high, (b, a)


def band(m, comp, H, XY, tol):
    """-> rims and the merged point order of a wall that is really upright, else None."""
    r = rims(m, comp, H, XY, tol)
    if r is None:
        return None
    low, high, sides = r
    A, B = XY[low], XY[high]
    if len(low) < 2 or len(high) < 2 or np.hypot(*(A[0] - B[0])) > 2 * tol or np.hypot(*(A[-1] - B[-1])) > 2 * tol:
        return None
    sa = np.r_[0, np.cumsum(np.hypot(*np.diff(A, axis=0).T))]

    def project(P, Q, s):
        """Arc length on Q of the points nearest to P, and their distance."""
        d = np.diff(Q, axis=0)
        L2 = np.maximum((d * d).sum(1), 1e-18)
        w = P[:, None] - Q[None, :-1]
        t = np.clip((w * d[None]).sum(2) / L2, 0, 1)
        g = np.linalg.norm(w - t[..., None] * d[None], axis=2)
        # keep the order along the wall when it comes back near itself
        out, dist, last = [], [], 0.0
        for i in range(len(P)):
            at = s[:-1] + t[i] * np.sqrt(L2)
            ok = at >= last - 1e-9
            k = int(np.argmin(np.where(ok, g[i] + 1e-3 * np.maximum(at - last - 3 * np.sqrt(L2).max(), 0), 1e9)))
            out.append(at[k])
            dist.append(g[i, k])
            last = max(last, at[k])
        return np.array(out), np.array(dist), np.sqrt(L2)
    sb, off, seg = project(B, A, sa)
    sc = np.r_[0, np.cumsum(np.hypot(*np.diff(B, axis=0).T))]
    _, off2, seg2 = project(A, B, sc)
    near = lambda o, L: o.max() <= min(0.12, 0.15 * max(np.median(L), 0.2 * L.max())) + tol
    if not (near(off, seg) and near(off2, seg2)):
        return None                               # the rims differ: a slope or a loft
    sb[0], sb[-1] = 0.0, sa[-1]
    ev = sorted([(s, 0, i) for i, s in enumerate(sa)] + [(s, 1, j) for j, s in enumerate(sb)])
    order, i = [], 0
    while i < len(ev):
        s, k, j = ev[i]
        if i + 1 < len(ev) and ev[i + 1][1] != k and np.hypot(*((A[j] if k == 0 else B[j]) - (B if k == 0 else A)[ev[i + 1][2]])) < 2 * tol:
            x, y = (j, ev[i + 1][2]) if k == 0 else (ev[i + 1][2], j)
            order.append((A[x], low[x], high[y]))
            i += 2
            continue
        order.append((A[j], low[j], None) if k == 0 else (B[j], None, high[j]))
        i += 1
    if order[0][1] is None or order[0][2] is None or order[-1][1] is None or order[-1][2] is None:
        return None
    return low, high, order, sides
