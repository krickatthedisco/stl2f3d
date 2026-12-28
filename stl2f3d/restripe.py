"""Drop redundant interior vertices from cylindrical faces.

Some exporters add staggered rows of points along a cylinder. They sit on the
surface but make every cross-section slightly different. Removing them leaves
plain strips, so sections and boolean differences are free of slivers."""
import numpy as np
from .mesh import Mesh
from .segment import basis


def restripe(m, regs):
    """-> mesh with the same labels and fewer vertices (or m itself)."""
    F = [tuple(f) for f in m.F.tolist()]
    lab = m.label.tolist()
    at = {}
    for i, f in enumerate(F):
        for v in f:
            at.setdefault(v, set()).add(i)
    alive = set(range(len(F)))
    removed = 0
    for l, r in enumerate(regs):
        if r.surf.kind != "cyl":
            continue
        s = r.surf
        u, w = basis(s.a)
        verts = np.unique(m.F[m.label == l])
        inner = [int(v) for v in verts if all(lab[i] == l for i in at[int(v)])]
        if not inner:
            continue
        P = m.V - s.c
        th, z = np.arctan2(P @ w, P @ u), P @ s.a
        for v in inner:
            star = at[v]
            nxt = {}
            for i in star:                      # ring of neighbours, counter-clockwise
                f = F[i]
                k = f.index(v)
                nxt[f[(k + 1) % 3]] = f[(k + 2) % 3]
            ring = [next(iter(nxt))]
            while len(ring) < len(nxt) and nxt.get(ring[-1]) not in (None, ring[0]):
                ring.append(nxt[ring[-1]])
            if len(ring) != len(nxt) or nxt.get(ring[-1]) != ring[0] or len(set(ring)) != len(ring):
                continue
            q = {a: np.array([s.r * r.sign * ((th[a] - th[v] + np.pi) % (2 * np.pi) - np.pi), z[a]]) for a in ring}
            tris = clip(ring, q, s.r)
            if tris is None:
                continue
            # refuse to create an edge that already exists elsewhere
            old = {frozenset((ring[i], ring[(i + 1) % len(ring)])) for i in range(len(ring))}
            new = {frozenset(e) for t in tris for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))} - old
            if any(any(b in F[i] for i in at[a] - star) for a, b in map(tuple, new)):
                continue
            for i in list(star):
                alive.discard(i)
                for a in F[i]:
                    at[a].discard(i)
            for t in tris:
                i = len(F)
                F.append(t)
                lab.append(l)
                alive.add(i)
                for a in t:
                    at[a].add(i)
            removed += 1
    if not removed:
        return m
    keep = sorted(alive)
    G = np.array([F[i] for i in keep])
    used, inv = np.unique(G, return_inverse=True)
    out = Mesh(m.V[used], inv.reshape(-1, 3), np.array(lab)[keep])
    if (out.twin < 0).any() or abs(out.volume - m.volume) > 0.01 * abs(m.volume):
        return m
    return out


def clip(ring, q, r):
    """Ear clipping that prefers diagonals running along the axis."""
    ring, out = list(ring), []

    def cross(a, b, c):
        (ax, ay), (bx, by), (cx, cy) = q[a], q[b], q[c]
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    while len(ring) > 3:
        best = None
        n = len(ring)
        for i in range(n):
            a, b, c = ring[i - 1], ring[i], ring[(i + 1) % n]
            if cross(a, b, c) <= 1e-12:
                continue
            if any(cross(a, b, p) >= 0 and cross(b, c, p) >= 0 and cross(c, a, p) >= 0
                   for p in ring if p not in (a, b, c)):
                continue
            span = abs(q[a][0] - q[c][0])
            if best is None or span < best[0]:
                best = (span, i, (a, b, c))
        if best is None:
            return None
        out.append(best[2])
        ring.pop(best[1])
    if cross(*ring) <= 1e-12:
        return None
    return out + [tuple(ring)]
