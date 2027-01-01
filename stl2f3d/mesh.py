"""STL loading, welding, half-edge topology and planar sectioning."""
import itertools
import re
import numpy as np

UNIT_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4, "ft": 304.8}


class MeshError(Exception):
    pass


def read_stl(path):
    """Return an (n,3,3) float64 triangle soup."""
    with open(path, "rb") as fh:
        raw = fh.read()
    if len(raw) >= 84:
        n = int.from_bytes(raw[80:84], "little")
        if n and len(raw) >= 84 + 50 * n and (len(raw) == 84 + 50 * n or not raw[:5].lower() == b"solid"):
            dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            return np.frombuffer(raw, dt, count=n, offset=84)["v"].astype(float)
    num = rb"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
    found = re.findall(rb"vertex\s+" + num + rb"\s+" + num + rb"\s+" + num, raw)
    if not found or len(found) % 3:
        raise MeshError("not a readable STL file: %s" % path)
    return np.array(found, dtype=float).reshape(-1, 3, 3)


def write_stl(path, V, F):
    T = np.asarray(V)[np.asarray(F)].astype("<f4")
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    out = np.zeros(len(T), dt)
    out["n"], out["v"] = n, T
    with open(path, "wb") as fh:
        fh.write(b"stl2f3d".ljust(80, b" ") + np.uint32(len(T)).tobytes() + out.tobytes())


class Mesh:
    """Indexed triangle mesh; half-edge h = 3*face + corner runs corner -> corner+1."""

    def __init__(self, V, F, label=None):
        self.V = np.asarray(V, float)
        self.F = np.asarray(F, int).reshape(-1, 3)
        self.label = None if label is None else np.asarray(label, int)
        T = self.V[self.F]
        c = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        L = np.linalg.norm(c, axis=1)
        self.area = L / 2
        self.N = c / np.maximum(L, 1e-300)[:, None]
        self._twin = None

    def __getstate__(self):
        """For another process: without the search trees and measurements kept on the side"""
        return {k: v for k, v in self.__dict__.items() if k not in ("_near", "_fine", "_asked", "_edges", "_smooth")}

    @property
    def twin(self):
        if self._twin is None:
            a = self.F.reshape(-1)
            b = self.F[:, [1, 2, 0]].reshape(-1)
            m = len(self.V) + 1
            fwd, rev = a * m + b, b * m + a
            order = np.argsort(fwd, kind="stable")
            sf = fwd[order]
            pos = np.clip(np.searchsorted(sf, rev), 0, len(sf) - 1)
            tw = np.where(sf[pos] == rev, order[pos], -1)
            # keep only mutual pairs (drops non-manifold extras)
            ok = (tw >= 0) & (tw[np.maximum(tw, 0)] == np.arange(len(tw)))
            self._twin = np.where(ok, tw, -1)
        return self._twin

    @property
    def volume(self):
        T = self.V[self.F]
        o = T.reshape(-1, 3).mean(0) if len(T) else 0
        T = T - o
        return float(np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() / 6)

    @property
    def diag(self):
        P = self.V[np.unique(self.F)]
        return float(np.linalg.norm(P.max(0) - P.min(0)))

    def flipped(self):
        return Mesh(self.V, self.F[:, ::-1], self.label)

    def components(self, blocked=None):
        """Face component ids, connecting over half-edges that are not blocked."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        tw = self.twin
        h = np.nonzero(tw >= 0)[0]
        if blocked is not None:
            h = h[~blocked[h]]
        n = len(self.F)
        g = coo_matrix((np.ones(len(h)), (h // 3, tw[h] // 3)), shape=(n, n))
        return connected_components(g, directed=False)[1]


def _weld(T, eps):
    P = T.reshape(-1, 3)
    if eps <= 0:
        V, inv = np.unique(P, axis=0, return_inverse=True)
        return V, inv.reshape(-1, 3)
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    V, inv = np.unique(P, axis=0, return_inverse=True)
    pairs = cKDTree(V).query_pairs(eps, output_type="ndarray")
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(V), len(V)))
    k, lab = connected_components(g, directed=False)
    W = np.zeros((k, 3))
    np.add.at(W, lab, V)
    W /= np.bincount(lab, minlength=k)[:, None]
    return W, lab[inv.reshape(-1)].reshape(-1, 3)


def _drop_degenerate(F):
    return F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]


def _drop_flaps(F):
    """Two faces on the same three points that look away from each other enclose nothing: drop both."""
    k = np.sort(F, axis=1)
    _, inv, n = np.unique(k, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    if not (n > 1).any():
        return F
    turn = np.where((F == k).all(1) | (F != k).all(1), 1, -1)        # the sorted order or a rotation of it, or its reverse
    keep = np.ones(len(F), bool)
    for g in np.nonzero(n > 1)[0]:
        i = np.nonzero(inv == g)[0]
        a, b = i[turn[i] > 0], i[turn[i] < 0]
        m = min(len(a), len(b))
        keep[a[:m]] = keep[b[:m]] = False
    return F[keep]


def _drop_sheets(V, F, most=0.01):
    """Loose sheets that hang on the surface by an edge three faces share -> faces, how many sheets were taken off"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    a, b = F.reshape(-1), F[:, [1, 2, 0]].reshape(-1)
    _, inv, n = np.unique(np.minimum(a, b) * (len(V) + 1) + np.maximum(a, b), return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    if not (n % 2).any() or (n % 2).sum() > 2000:
        return F, 0
    order = np.argsort(inv, kind="stable")
    at = np.concatenate([[0], np.cumsum(n)])[:-1][n == 2]
    i, j = order[at] // 3, order[at + 1] // 3
    k, lab = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(len(F), len(F))), directed=False)
    each = Mesh(V, F).area
    area, total = np.bincount(lab, each, k), each.sum()
    keep, off = np.ones(k, bool), 0
    left = n.copy()
    for g in np.argsort(area):                    # the smallest first, as long as that mends more edges than it opens
        if area[g] > most * total:
            break
        e, c = np.unique(inv[np.repeat(lab == g, 3)], return_counts=True)
        if ((left[e] - c) % 2).sum() < (left[e] % 2).sum():
            left[e] -= c
            keep[g] = False
            off += 1
    return F[keep[lab]], off


def _fix_t_junctions(V, F, tol):
    """Split triangles whose open edge passes through other open vertices."""
    from scipy.spatial import cKDTree
    for _ in range(4):
        m = Mesh(V, F)
        open_h = np.nonzero(m.twin < 0)[0]
        if not len(open_h):
            break
        ov = np.unique(np.concatenate([F.reshape(-1)[open_h], F[:, [1, 2, 0]].reshape(-1)[open_h]]))
        A, B = V[F.reshape(-1)[open_h]], V[F[:, [1, 2, 0]].reshape(-1)[open_h]]
        # only points near an edge can lie on it: with all of them, a fine mesh would take hours
        near = cKDTree(V[ov]).query_ball_point((A + B) / 2, np.linalg.norm(B - A, axis=1) / 2 + 2 * tol, return_sorted=True)
        drop, add = [], []
        used = set()
        for h, close in zip(open_h, near):
            f, i = divmod(int(h), 3)
            if f in used or len(close) < 3:       # its own two ends are always there
                continue
            a, b, c = F[f, i], F[f, (i + 1) % 3], F[f, (i + 2) % 3]
            d = V[b] - V[a]
            L = np.linalg.norm(d)
            if L <= 0:
                continue
            q = ov[close]
            t = (V[q] - V[a]) @ d / L ** 2
            off = np.linalg.norm(V[q] - V[a] - t[:, None] * d, axis=1)
            hit = np.nonzero((off < tol) & (t * L > tol) & ((1 - t) * L > tol) & (q != c))[0]
            if len(hit):
                used.add(f)
                chain = [a, *q[hit[np.argsort(t[hit])]], b]
                drop.append(f)
                add += [[chain[k], chain[k + 1], c] for k in range(len(chain) - 1)]
        if not drop:
            break
        F = np.vstack([np.delete(F, drop, axis=0), np.array(add, int)])
    return F


def _part_edges(V, F, off):
    """Where four faces share an edge, two edges of the solid touch. Give each its own point halfway, moved into the
    solid by a hair -> points, faces, how many such edges"""
    a, b = F.reshape(-1), F[:, [1, 2, 0]].reshape(-1)
    k = np.minimum(a, b) * (len(V) + 1) + np.maximum(a, b)
    _, inv, n = np.unique(k, return_inverse=True, return_counts=True)
    inv, N = inv.reshape(-1), Mesh(V, F).N
    crowded = np.nonzero((n > 2) & (n % 2 == 0))[0]
    if not len(crowded) or len(crowded) > 500:
        return V, F, 0
    new, cut, done = list(V), {}, 0
    for e in crowded:
        h = np.nonzero(inv == e)[0]
        p, q = V[min(a[h[0]], b[h[0]])], V[max(a[h[0]], b[h[0]])]
        d = (q - p) / max(np.linalg.norm(q - p), 1e-300)
        fwd = a[h] < b[h]
        if fwd.sum() * 2 != len(h):
            continue
        w = np.cross(N[h // 3], np.where(fwd, 1, -1)[:, None] * d)         # from the edge into each face
        ang = np.arctan2(w @ np.cross(d, w[0]), w @ w[0]) % (2 * np.pi)
        back, ahead = np.nonzero(~fwd)[0], np.nonzero(fwd)[0]
        # the solid lies from a face that runs back to the next one ahead; slivers tell their direction only roughly
        gap = lambda i, j: (ang[j] - ang[i] + 0.05) % (2 * np.pi)
        best = min(itertools.permutations(ahead), key=lambda q: sum(gap(i, j) for i, j in zip(back, q))) if len(h) < 9 else ahead
        for i, j in zip(back, best):
            into = w[i] + w[j]
            if np.linalg.norm(into) < 0.05:
                into = np.cross(d, w[i])
            new.append((p + q) / 2 + off * into / np.linalg.norm(into))
            for x in (i, j):
                cut.setdefault(int(h[x]) // 3, {})[int(h[x]) % 3] = len(new) - 1
        done += 1
    out = [f for i, f in enumerate(F.tolist()) if i not in cut]
    for i, at in cut.items():
        f = F[i].tolist()
        ring = [v for c in range(3) for v in ([f[c], at[c]] if c in at else [f[c]])]
        if len(ring) == 4:                        # one side split
            c = next(iter(at))
            out += [[f[c], at[c], f[(c + 2) % 3]], [at[c], f[(c + 1) % 3], f[(c + 2) % 3]]]
        else:                                     # two or three: a corner off each split pair, fan the rest
            m = ring.index(next(iter(at.values())))
            ring = ring[m:] + ring[:m]
            out += [[ring[0], ring[x], ring[x + 1]] for x in range(1, len(ring) - 1)]
    return np.array(new), np.array(out, int), done


def _close_gaps(V, F, longest):
    """Fill holes whose rim is short and nearly flat -> points, faces, how many"""
    m = Mesh(V, F)
    o = np.nonzero(m.twin < 0)[0]
    if not len(o) or len(o) > 400:
        return V, F, 0
    import manifold3d as md
    add, holes, seen = [], 0, set()
    tw = m.twin
    for s in o.tolist():
        if s in seen:
            continue
        ring, h = [], s
        while h not in seen:                      # along the rim: turn about its end until the next open edge comes
            seen.add(h)
            ring.append(int(F[h // 3, h % 3]))
            h = h // 3 * 3 + (h % 3 + 1) % 3
            for _ in range(200):
                if tw[h] < 0:
                    break
                h = int(tw[h])
                h = h // 3 * 3 + (h % 3 + 1) % 3
        if h != s or len(ring) < 3:
            return V, F, 0
        loops, walk = [], []
        for v in ring:                            # holes that meet in a point have one rim that passes it twice
            if v in walk:
                loops.append(walk[walk.index(v):])
                walk = walk[:walk.index(v)]
            walk.append(v)
        for ring in loops + [walk]:
            ring = ring[::-1]                     # the patch faces the other way along it
            P = V[ring]
            if len(ring) < 3 or np.linalg.norm(np.roll(P, -1, 0) - P, axis=1).sum() > longest:
                return V, F, 0
            c = P - P.mean(0)
            n = np.cross(c, np.roll(c, -1, 0)).sum(0)
            if np.linalg.norm(n) < 1e-12:
                return V, F, 0
            u, w = frame(n / np.linalg.norm(n))
            t = np.asarray(md.triangulate([np.c_[c @ u, c @ w]]))
            if len(t) != len(ring) - 2:
                return V, F, 0
            add.append(np.asarray(ring)[t])
            holes += 1
    return V, np.vstack([F, *add]), holes


def load(path, unit="mm", strict=True):
    """Load an STL or 3MF as a clean outward-facing Mesh in millimetres, plus warnings."""
    if str(path).lower().endswith(".3mf"):
        import xml.etree.ElementTree as ET
        import zipfile
        from . import threemf
        try:
            parts = [V[F] for _, V, F in threemf.read(path)]
        except (ValueError, KeyError, zipfile.BadZipFile, NotImplementedError, ET.ParseError) as e:
            raise MeshError("could not read %s: %s" % (path, e))
        if not parts:
            raise MeshError("the 3MF contains no meshes")
    else:
        parts = [read_stl(path) * UNIT_MM[unit]]
    Vs, Fs, n, warnings = [], [], 0, []
    for T in parts:                                  # clean bodies separately so touching ones stay apart
        V, F = _clean_soup(T, warnings, strict)
        part = Mesh(V, F)
        if len(F) and (part.twin >= 0).all() and part.volume < 0:     # drawn inside out
            F = F[:, ::-1].copy()
            warnings.append("the mesh was inside out")
        V, F = _in_one_piece(V, F, warnings)
        Vs.append(V)
        Fs.append(F + n)
        n += len(V)
    return Mesh(np.vstack(Vs), np.vstack(Fs)), sorted(set(warnings))


def _in_one_piece(V, F, warnings):
    """Leaves out shells that are flat, and joins those that share edges and run into each other: one part, drawn in pieces."""
    m = Mesh(V, F)
    comp = m.components()
    if comp.max() < 1:
        return V, F
    def some(c):
        used, inv = np.unique(F[c], return_inverse=True)
        return Mesh(V[used], inv.reshape(-1, 3))
    parts = [some(comp == i) for i in range(comp.max() + 1)]
    thick = [abs(p.volume) / max(float(p.area.sum()), 1e-12) for p in parts]
    kept = [p for p, t in zip(parts, thick) if t > 1e-6 * m.diag]
    if not kept:
        return V, F
    if len(kept) < len(parts):
        warnings.append("left out %d flat shell%s" % (len(parts) - len(kept), "s" * (len(parts) - len(kept) > 1)))
    if len(kept) > 1 and any("touches itself" in w for w in warnings) and all(p.volume > 0 for p in kept):
        from . import air
        try:
            whole = air.solid_of(kept[0])
            for p in kept[1:]:
                whole = whole + air.solid_of(p)
            g = whole.to_mesh64()
            one = Mesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int))
            total = sum(p.volume for p in kept)
            if (one.twin >= 0).all() and one.components().max() + 1 < len(kept) and one.volume < (1 - 1e-4) * total:
                warnings.append("joined shells that run into each other")
                return one.V, one.F
        except (ValueError, RuntimeError, IndexError):
            pass
    n = np.cumsum([0] + [len(p.V) for p in kept])
    return np.vstack([p.V for p in kept]), np.vstack([p.F + k for p, k in zip(kept, n)])


def _clean_soup(T, warnings, strict=True):
    if not np.isfinite(T).all():
        raise MeshError("the file contains invalid (NaN/inf) coordinates")
    diag = float(np.linalg.norm(T.reshape(-1, 3).max(0) - T.reshape(-1, 3).min(0))) if len(T) else 0
    if diag <= 0:
        raise MeshError("the mesh is empty or has zero size")
    welds = []
    for eps in (0, 1e-6 * diag, 1e-5 * diag, 5e-5 * diag):
        V, F = _weld(T, eps)
        F = _drop_flaps(_drop_degenerate(F))
        welds.append((V, F))
        if (Mesh(V, F).twin >= 0).all():
            return V, F
    welds.append((V, _drop_flaps(_fix_t_junctions(V, F, 5e-5 * diag))))
    F = welds[-1][1]
    bad = int((Mesh(V, F).twin < 0).sum())
    for W, G in welds[::-1] if bad else []:       # loose sheets, surfaces that only touch, or small gaps
        G, sheets = _drop_sheets(W, G)
        touching = 0
        for _ in range(3):
            W, G, n = _part_edges(W, G, 3e-5 * diag)
            touching += n
            if not n:
                break
        W, G, holes = _close_gaps(W, G, 0.25 * diag)
        if (Mesh(W, G).twin >= 0).all():
            if touching:
                warnings.append("the part touches itself along %d edge%s" % (touching, "s" * (touching > 1)))
            if sheets:
                warnings.append("left out %d loose sheet%s that enclose%s nothing" % (sheets, "s" * (sheets > 1), "s" * (sheets == 1)))
            if holes:
                warnings.append("closed %d small gap%s in the mesh" % (holes, "s" * (holes > 1)))
            return W, G
    if bad and not strict:
        warnings.append("%d open edges" % bad)
        return V, F
    if bad:
        raise MeshError("the mesh is not watertight (%d open or non-manifold edges). "
                        "Repair it first, e.g. in Fusion's Mesh > Repair." % bad)
    warnings.append("repaired T-junctions in the mesh")
    return V, F


def section(mesh, origin, axis, u, v, z):
    """Slice a closed mesh at height z. Returns loops [(pts2d, labels)], where
    labels[i] is the face label of segment pts[i] -> pts[i+1]; solid is on the left."""
    H = (mesh.V - origin) @ axis - z
    # nudge vertices that sit exactly on the plane
    H = np.where(np.abs(H) < 1e-9, 1e-9, H)
    s = H[mesh.F] > 0
    cross = np.nonzero(s.any(1) & ~s.all(1))[0]
    P2 = np.stack([(mesh.V - origin) @ u, (mesh.V - origin) @ v], 1)
    F, tw = mesh.F, mesh.twin
    done, loops = set(), []

    def exit_edge(f):
        for i in range(3):               # leaving through the edge going down
            if s[f, i] and not s[f, (i + 1) % 3]:
                return 3 * f + i

    def point(h):
        f, i = divmod(h, 3)
        a, b = F[f, i], F[f, (i + 1) % 3]
        t = H[a] / (H[a] - H[b])
        return P2[a] + t * (P2[b] - P2[a])

    for f0 in cross:
        f0 = int(f0)
        if f0 in done:
            continue
        pts, labs, f = [], [], f0
        while f not in done:
            done.add(f)
            h = exit_edge(f)
            if h is None or tw[h] < 0:
                raise MeshError("the mesh is open where it was cut")
            pts.append(point(h))          # end point of this face's segment
            labs.append(int(mesh.label[f]))
            f = int(tw[h]) // 3
        pts = np.array(pts)
        # segment i is pts[i] -> pts[i+1] and lies on the *next* face
        loops.append((pts, labs[1:] + labs[:1]))
    if loops:
        # the walk keeps the solid on its right in a right-handed frame; a loop whose solid
        # is inside out (a bore running on into the neighbouring piece) stays negative
        if np.cross(u, v) @ axis > 0:
            loops = [(p[::-1], l[-2::-1] + l[-1:]) for p, l in loops]
    return loops


def crossed(P):
    """Does an outline run across itself somewhere? No sketch like that makes a solid"""
    a = np.asarray(P, float)
    d, n = np.roll(a, -1, 0) - a, len(a)
    turn = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    w = turn(d[:, None], a[None] - a[:, None])                     # which side of every piece each point lies on
    X = w * np.roll(w, -1, 1) < -1e-18
    gap = np.abs(np.arange(n)[:, None] - np.arange(n)[None])
    return bool((X & X.T & (np.minimum(gap, n - gap) > 1)).any())


def area2(P):
    x, y = P[:, 0], P[:, 1]
    return float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum() / 2)


def frame(axis, hint=None):
    """Right-handed (u, v) perpendicular to axis, aligned with the world where possible."""
    a = np.asarray(axis, float)
    if hint is None:
        hint = [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0]
    u = np.asarray(hint, float)
    u = u - a * (u @ a)
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)
