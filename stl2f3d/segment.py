"""Split a mesh into analytic surfaces: plane, cyl, cone, sphere, torus (or 'free').

CAD tessellators put vertices exactly on the original surface, so surfaces are
fitted to vertices (not to facet normals) and recovered to float precision.
"""
import numpy as np

UP = np.eye(3)


def cross(a, b):
    """np.cross for 3D, which spends most of its time on questions that do not come up here"""
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim == b.ndim == 1:
        (x, y, z), (u, v, w) = a.tolist(), b.tolist()
        return np.array([y * w - z * v, z * u - x * w, x * v - y * u])
    out = np.empty(np.broadcast_shapes(a.shape, b.shape))
    out[..., 0] = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
    out[..., 1] = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
    out[..., 2] = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return out


def unit(v):
    return v / max(np.linalg.norm(v), 1e-300)


def nice(x, tol):
    """Round to the coarsest 'designer' value that lies within tol."""
    for q in (1.0, 0.5, 0.1, 0.05, 0.01, 0.005, 0.001):
        r = round(x / q) * q
        if abs(r - x) <= tol:
            return round(r, 6)
    return float(x)


class Surf:
    """Analytic surface. p: plane(n,d) cyl(a,c,r) cone(a,c=apex,t=half angle)
    sphere(c,r) torus(a,c,R,r)."""

    def __init__(self, kind, **p):
        self.kind = kind
        self.__dict__.update(p)

    def __repr__(self):
        g = lambda x: np.round(x, 4).tolist() if hasattr(x, "__len__") else round(float(x), 4)
        return self.kind + str({k: g(v) for k, v in self.__dict__.items() if k != "kind"})

    def _cyl(self, P):
        d = P - self.c
        z = d @ self.a
        q = d - z[:, None] * self.a
        rho = np.linalg.norm(q, axis=1)
        return z, rho, q / np.maximum(rho, 1e-12)[:, None]

    def dist(self, P):
        k = self.kind
        if k == "plane":
            return P @ self.n - self.d
        if k == "sphere":
            return np.linalg.norm(P - self.c, axis=1) - self.r
        z, rho, _ = self._cyl(P)
        if k == "cyl":
            return rho - self.r
        if k == "cone":
            return rho * np.cos(self.t) - z * np.sin(self.t)
        return np.hypot(rho - self.R, z) - self.r

    def normal(self, P):
        """Unsigned surface normals (pointing away from axis/centre)."""
        k = self.kind
        if k == "plane":
            return np.broadcast_to(self.n, P.shape)
        if k == "sphere":
            d = P - self.c
            return d / np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]
        z, rho, e = self._cyl(P)
        if k == "cyl":
            return e
        if k == "cone":
            n = np.cos(self.t) * e - np.sin(self.t) * self.a
            n[rho < 1e-6] = 0             # undefined at the apex
            return n
        d = (rho - self.R)[:, None] * e + z[:, None] * self.a
        return d / np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]


# ---------------------------------------------------------------- fitting

def fit_circle(P):
    """Least-squares circle through 2D points -> (centre, r, max residual) or None."""
    o = P.mean(0)
    Q = P - o
    s = np.abs(Q).max()
    if s < 1e-9:
        return None
    Q = Q / s
    A = np.c_[2 * Q, np.ones(len(Q))]
    sol, _, rank, sv = np.linalg.lstsq(A, (Q ** 2).sum(1), rcond=1e-9)
    if rank < 3 or sv[-1] < 1e-6 * sv[0]:
        return None
    r2 = sol[2] + sol[0] ** 2 + sol[1] ** 2
    if r2 <= 0:
        return None
    r = np.sqrt(r2) * s
    c = sol[:2] * s + o
    return c, r, np.abs(np.linalg.norm(P - c, axis=1) - r).max()


def basis(a):
    h = UP[int(np.argmin(np.abs(a)))]
    u = unit(cross(a, h))
    return u, cross(a, u)


def fit_cyl(P, a):
    u, v = basis(a)
    f = fit_circle(np.c_[P @ u, P @ v])
    if f is None:
        return None
    (x, y), r, _ = f
    z = (P @ a).mean()
    return Surf("cyl", a=a, c=x * u + y * v + z * a, r=r)


def fit_sphere(P):
    o = P.mean(0)
    Q = P - o
    s = np.abs(Q).max()
    if s < 1e-9 or len(P) < 4:
        return None
    Q = Q / s
    sol, _, rank, sv = np.linalg.lstsq(np.c_[2 * Q, np.ones(len(Q))], (Q ** 2).sum(1), rcond=1e-9)
    if rank < 4 or sv[-1] < 1e-5 * sv[0]:
        return None
    r2 = sol[3] + (sol[:3] ** 2).sum()
    return None if r2 <= 0 else Surf("sphere", c=sol[:3] * s + o, r=np.sqrt(r2) * s)


def fit_torus_axis(P, a, c):
    d = P - c
    z = d @ a
    rho = np.linalg.norm(d - z[:, None] * a, axis=1)
    f = fit_circle(np.c_[rho, z])
    if f is None:
        return None
    (R, h), r, _ = f
    if abs(R) < 1e-6 or r > 50 * max(np.ptp(rho), np.ptp(z)):
        return None
    return Surf("torus", a=a, c=c + h * a, R=R, r=r)


def refine(s, P):
    """Nonlinear least-squares polish on vertices."""
    if len(P) > 1500:
        P = P[:: len(P) // 1500 + 1]
    if s.kind in ("plane", "sphere"):
        return s
    u, v = basis(s.a)
    scale = max(np.ptp(P, axis=0).max(), 1e-6)
    extra = {"cyl": ["r"], "cone": ["t"], "torus": ["R", "r"]}[s.kind]

    def make(x):
        a = unit(s.a + x[0] * u + x[1] * v)
        c = s.c + scale * (x[2] * u + x[3] * v + (x[4] * s.a if s.kind != "cyl" else 0))
        k = 5 if s.kind != "cyl" else 4
        vals = {n: getattr(s, n) + (x[k + i] if n == "t" else scale * x[k + i]) for i, n in enumerate(extra)}
        return Surf(s.kind, a=a, c=c, **vals)

    n = (5 if s.kind != "cyl" else 4) + len(extra)
    if len(P) < n:
        return s
    # small Gauss-Newton: these problems are tiny, smooth and start close to the answer
    x, f = np.zeros(n), s.dist(P) / scale
    h = 1e-7
    for _ in range(12):
        J = np.stack([(make(x + h * e).dist(P) / scale - f) / h for e in np.eye(n)], 1)
        step = np.linalg.lstsq(J, -f, rcond=1e-10)[0]
        if not np.isfinite(step).all():
            break
        g = make(x + step).dist(P) / scale
        if not (g @ g < f @ f):
            break
        done = f @ f - g @ g < 1e-6 * (f @ f)
        x, f = x + step, g
        if done or f @ f < 1e-26:
            break
    t = make(x)
    return t if np.abs(t.dist(P)).max() <= np.abs(s.dist(P)).max() else s


# ---------------------------------------------------------------- segmentation

class Region:
    def __init__(self, surf, faces):
        self.surf, self.faces = surf, faces
        self.sign = 1               # +1: outward normal points away from axis/centre (convex)

    @property
    def kind(self):
        return self.surf.kind


class Segmenter:
    def __init__(self, mesh, max_angle=31.0, tol=None):
        self.m, self.diag = mesh, mesh.diag
        self.tol = tol or max(1e-3, 2e-5 * mesh.diag)
        self.cosmax = np.cos(np.radians(max_angle))
        self.max_angle = np.radians(max_angle)

    # -- coplanar triangle groups ("facets")
    def facets(self):
        m, tol = self.m, self.tol
        nf = len(m.F)
        T = m.V[m.F]
        E = np.linalg.norm(T - np.roll(T, -1, axis=1), axis=2)
        alt = 2 * m.area / np.maximum(E.max(1), 1e-300)
        lab = np.full(nf, -1)
        cos_flat = np.cos(np.radians(0.15))
        k = 0
        for s in np.argsort(-alt):
            if lab[s] >= 0:
                continue
            n, d = m.N[s], m.N[s] @ T[s, 0]
            lab[s] = k
            stack = [int(s)]
            while stack:
                f = stack.pop()
                for i in range(3):
                    g = int(m.twin[3 * f + i]) // 3
                    if lab[g] >= 0:
                        continue
                    if (m.N[g] @ n > cos_flat or alt[g] < tol / 4) and np.abs(T[g] @ n - d).max() < tol / 2:
                        lab[g] = k
                        stack.append(g)
            k += 1
        self.lab, self.k = lab, k
        self.members = np.split(np.argsort(lab, kind="stable"), np.cumsum(np.bincount(lab, minlength=k))[:-1])
        self.farea = np.bincount(lab, m.area, minlength=k)
        n = np.zeros((k, 3))
        np.add.at(n, lab, m.N * m.area[:, None])
        self.fn = n / np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
        self.fv = [np.unique(m.F[f]) for f in self.members]
        # facet adjacency over smooth (small dihedral) edges, remembering the longest shared edge
        A, B = lab, lab[(m.twin // 3).reshape(-1, 3)]
        self.adj = [dict() for _ in range(k)]
        fa, ia = np.nonzero(B != A[:, None])
        for f, i in zip(fa, ia):
            a, b = int(A[f]), int(B[f, i])
            if self.fn[a] @ self.fn[b] < self.cosmax:
                continue
            e = m.V[m.F[f, (i + 1) % 3]] - m.V[m.F[f, i]]
            L = e @ e
            old = self.adj[a].get(b)
            if old is None or old[0] < L:
                self.adj[a][b] = (L, e, m.V[m.F[f, i]])

    def verts(self, fs):
        return self.m.V[np.unique(np.concatenate([self.fv[f] for f in fs]))]

    def fit_mask(self, s, sign):
        m = self.m
        used = np.abs(s.dist(m.V)) < self.tol
        ok = used[m.F].all(1)
        idx = np.nonzero(ok)[0]
        if len(idx):
            N = s.normal(m.V[m.F[idx].reshape(-1)]).reshape(-1, 3, 3)
            dots = sign * np.einsum("ijk,ik->ij", N, self.fn[self.lab[idx]])
            zero = np.abs(N).sum(2) == 0
            ok[idx] = ((dots > self.cosmax) | zero).all(1)
        return np.bincount(self.lab[~ok], minlength=self.k) == 0

    def grow(self, s, seed, steal=False):
        P = self.m.V[self.fv[seed]]
        sign = 1 if (s.normal(P) @ self.fn[seed]).sum() > 0 else -1
        ok = self.fit_mask(s, sign)
        if not ok[seed]:
            return [], sign
        free = self.owner < 0
        if steal:
            for r, fs in self.regions_f.items():
                if ok[fs].all():
                    free[fs] = True
        ok &= free
        if not ok[seed]:
            return [], sign
        out, stack = {seed}, [seed]
        while stack:
            for g in self.adj[stack.pop()]:
                if ok[g] and g not in out:
                    out.add(g)
                    stack.append(g)
        return sorted(out), sign

    def plausible(self, s, seed, need):
        """Cheap local test before looking at the whole mesh."""
        near = [seed, *self.adj[seed]]
        V = [self.fv[f] for f in near]
        bad = np.abs(s.dist(self.m.V[np.concatenate(V)])) >= self.tol
        ends = np.cumsum([0] + [len(v) for v in V])
        hits = [f for f, a, b in zip(near, ends, ends[1:]) if not bad[a:b].any()]
        if not hits or hits[0] != seed:
            return False
        if len(hits) >= min(need, 3):
            return True
        # a chain end sees only one matching neighbour: look one step further
        return any(np.abs(s.dist(self.m.V[self.fv[g]])).max() < self.tol
                   for f in hits[1:] for g in self.adj[f] if g != seed and g not in hits)  or need <= 2 and len(hits) >= 2

    def attempt(self, s, seed, steal=False, need=2):
        """Grow, polish on the grown region, grow again."""
        if s is None:
            return None
        self.work += 1
        if not self.plausible(s, seed, need):
            return None
        fs, sign = self.grow(s, seed, steal)
        if len(fs) < min(need, 3):
            return None
        s2 = refine(s, self.verts(fs)) if s.kind != "sphere" else (fit_sphere(self.verts(fs)) or s)
        fs2, sign2 = self.grow(s2, seed, steal)
        out = (s2, fs2, sign2) if len(fs2) >= len(fs) else (s, fs, sign)
        a = self.pulled(out[1])
        if a is not None and (s.kind != "cyl" or abs(out[0].a @ a) < 0.9999):
            return None                           # a straight extrusion cannot be a cone, ball or torus
        if s.kind in ("sphere", "torus"):
            c = self.really_cone(out[1])          # a ring between two circles fits all of them
            if c is not None:
                cs, csign = self.grow(c, seed, steal)
                return (c, cs, csign) if len(cs) >= 0.8 * len(out[1]) else None
            if self.strides(out[0], out[1]):
                return None
        return out

    def strides(self, s, fs):
        """Three rings of points fit a torus whatever they are, say a wall and the bevel above it. But
        then single facets span far more of its bend than a mesh would allow."""
        n = np.array([len(self.fv[f]) for f in fs])
        at = np.r_[0, np.cumsum(n)[:-1]]
        P = self.m.V[np.concatenate([self.fv[f] for f in fs])]
        if s.kind == "torus":
            z, rho, _ = s._cyl(P)
            a = np.arctan2(z, rho - s.R)
            a = (a - np.repeat(a[at], n) + np.pi) % (2 * np.pi) - np.pi
            span = np.maximum.reduceat(a, at) - np.minimum.reduceat(a, at)
        else:
            q = s.normal(P)
            o = np.add.reduceat(q, at)
            o /= np.maximum(np.linalg.norm(o, axis=1), 1e-12)[:, None]
            span = 1.6 * np.maximum.reduceat(np.arccos(np.clip((q * np.repeat(o, n, 0)).sum(1), -1, 1)), at)
        w = self.farea[fs]
        return w[span > 1.25 * self.max_angle].sum() > 0.3 * w.sum()

    def pulled(self, fs):
        """The one direction all these facets run along, or None. Their normals then lie in a
        plane, which leaves only cylinders and other straight extrusions."""
        if len(fs) < 3:
            return None
        N = self.fn[fs]
        _, sv, Vt = np.linalg.svd(N, full_matrices=False)
        n = np.sqrt(len(fs))
        if sv[1] < 0.02 * n or np.abs(N @ Vt[-1]).max() > 2e-3:
            return None
        return Vt[-1]

    def really_cone(self, fs):
        """Points on just two circles fit a sphere, a torus and a cone alike. The facets
        decide: on a cone they all lean by the same angle, give or take a degree where the two
        circles carry different points."""
        if len(fs) < 3:
            return None
        N = self.fn[fs]
        w = np.sqrt(self.farea[fs])
        o = np.average(N, axis=0, weights=w)
        _, sv, Vt = np.linalg.svd((N - o) * w[:, None], full_matrices=False)
        a, lean = Vt[-1], N @ Vt[-1]
        if np.ptp(lean) > 0.02 or sv[1] < 5 * max(sv[2], 1e-12) or not 0.02 < abs(lean.mean()) < 0.9998:
            return None
        P = np.array([self.m.V[self.fv[f]].mean(0) for f in fs])
        scale = max(np.ptp(P, axis=0).max(), 1e-9)
        sol, _, rank, _ = np.linalg.lstsq(N, ((P - P.mean(0)) * N).sum(1) / scale, rcond=1e-6)
        if rank < 3:
            return None
        c = sol * scale + P.mean(0)
        if ((P - c) @ a).sum() < 0:
            a = -a
        Q = self.verts(fs)
        z = (Q - c) @ a
        rho = np.linalg.norm(Q - c - z[:, None] * a, axis=1)
        s = Surf("cone", a=unit(a), c=c, t=float(np.arctan2(rho.sum(), z.sum())))
        s = refine(s, Q)
        return s if s.t < 1.55 and np.abs(s.dist(Q)).max() < self.tol else None

    def accept(self, best):
        s, fs, sign = best
        for r in {int(self.owner[f]) for f in fs if self.owner[f] >= 0}:
            del self.regions_f[r], self.surfs[r]
        r = self.next_id
        self.next_id += 1
        self.owner[fs] = r
        self.regions_f[r] = fs
        self.surfs[r] = (s, sign)

    def is_cylinder(self, s, fs):
        """Reject coincidences: few facets always fit *some* cylinder, so demand that
        shared edges are rulings and that facet widths look like one tessellated arc."""
        if len(fs) >= 8:                  # trimmed walls have irregular facets, but ample evidence
            return len(self.verts(fs)) >= 12
        inside = set(fs)
        good = total = 0.0
        for f in fs:
            for g, (L2, e, _) in self.adj[f].items():
                if g in inside:
                    L = np.sqrt(L2)
                    total += L
                    if np.linalg.norm(cross(e, s.a)) < max(2 * self.tol, 0.01 * L):
                        good += L
        if total == 0 or good < 0.98 * total:
            return False
        if s.r > self.diag:
            return False
        u, v = basis(s.a)
        w = []
        for f in fs:
            P = self.m.V[self.fv[f]] - s.c
            q = np.c_[P @ u, P @ v] @ np.array([self.fn[f] @ v, -(self.fn[f] @ u)])
            w.append(np.ptp(q))
        w.sort()
        if w[-1] > 1.8 * w[-2]:
            return False
        return len(fs) > 2 or self.tangent_pair(fs)

    def tangent_pair(self, fs):
        """Two facets are only a cylinder if the faces at both ends continue tangentially."""
        inside = set(fs)
        cand = []
        for f in fs:
            step = max((np.arccos(np.clip(self.fn[f] @ self.fn[g], -1, 1)) for g in self.adj[f] if g in inside),
                       default=0)
            hits = [g for g in self.adj[f] if g not in inside and
                    abs(np.arccos(np.clip(self.fn[f] @ self.fn[g], -1, 1)) - step / 2) < 0.03]
            cand.append(bool(hits))
        return all(cand)

    def spheres(self):
        """Obvious spheres first: a facet and all its neighbours on one sphere."""
        for f in np.argsort(-self.farea):
            f = int(f)
            if self.owner[f] >= 0 or len(self.adj[f]) < 3:
                continue
            fs = self.patch(f, 2)
            if len(fs) < 6 or len(self.patch(f, 1)) < len(self.adj[f]) + 1:
                continue
            P = self.verts(fs)
            s = fit_sphere(P)
            if s is None or s.r > self.diag or np.abs(s.dist(P)).max() > self.tol / 2:
                continue
            if min(np.linalg.svd(self.fn[fs])[1]) < 1e-3:
                continue
            t = self.attempt(s, f)
            if t and len(t[1]) >= 8:
                self.accept(t)

    def mostly_round(self, run, a):
        """One cylinder plus a stray facet or two (a flat crown strip can span two surfaces)."""
        inside = set(run)
        for f in (run[len(run) // 2], run[len(run) // 3], run[len(run) // 5]):
            fs = [g for g in self.patch(f, 1) if g in inside]
            s = fit_cyl(self.verts(fs), a) if len(fs) > 1 else None
            if s is not None and s.r < 3 * self.diag and \
                    sum(np.abs(s.dist(self.m.V[self.fv[g]])).max() < 3 * self.tol for g in run) >= 0.8 * len(run):
                return True
        return False

    def rounder(self, run):
        """Is this chain only a band of a torus or sphere that reaches well beyond it?"""
        self.sus = getattr(self, "sus", set())
        for f in (run[len(run) // 2], run[len(run) // 4]):
            fs = self.patch(f, 2)
            seeds = [fit_sphere(self.verts(fs))] if len(fs) > 5 else []
            for i, s in enumerate(self.torus_seeds(f)):
                if i > 30:
                    break
                seeds.append(s)
            for s in seeds:
                if s is None or getattr(s, "r", 0) > self.diag:
                    continue
                t = self.attempt(s, f, False, 4)
                if t and len(set(t[1]) - set(run)) > 0.6 * len(run) and len(set(t[1]) & set(run)) > 0.6 * len(run):
                    return True
        return False

    def extruded_walls(self):
        """Spline outlines pulled straight: smooth chains of facets that all run along one
        likely axis, but do not share one radius. Each chain becomes a single surface."""
        for a in self.likely:
            flat = (np.abs(self.fn @ a) < 0.02) & (self.owner < 0)
            seen = set()
            for f0 in np.nonzero(flat)[0]:
                f0 = int(f0)
                if f0 in seen:
                    continue
                comp, stack = [f0], [f0]
                seen.add(f0)
                while stack:
                    for g in self.adj[stack.pop()]:
                        if flat[g] and g not in seen:
                            seen.add(g)
                            comp.append(g)
                            stack.append(g)
                if len(comp) < 6:
                    continue
                wide = {f: self.farea[f] / max(np.ptp(self.m.V[self.fv[f]] @ a), 1e-9) for f in comp}
                tall = {f: np.ptp(self.m.V[self.fv[f]] @ a) for f in comp}
                order = sorted(comp, key=lambda f: tall[f])      # typical height, weighted by area
                half = np.searchsorted(np.cumsum(self.farea[order]), 0.5 * self.farea[order].sum())
                need = 0.25 * tall[order[int(min(half, len(order) - 1))]]
                small = {f for f in comp if tall[f] >= need and
                         wide[f] <= 3 * max([wide[g] for g in self.adj[f] if g in wide and tall[g] >= need] or [0])}
                while small:                      # flats separate one curve from the next
                    run, stack = [], [small.pop()]
                    while stack:
                        f = stack.pop()
                        run.append(f)
                        for g in self.adj[f]:
                            if g in small:
                                small.discard(g)
                                stack.append(g)
                    if len(run) < 6:
                        continue
                    P = self.verts(run)
                    s = fit_cyl(P, a)
                    if s is not None and s.r < 3 * self.diag and np.abs(s.dist(P)).max() < 3 * self.tol:
                        continue                  # one honest cylinder
                    if self.mostly_round(run, a) or self.rounder(run):
                        continue
                    self.accept((Surf("free", a=a), sorted(run), 1))
                    self.walls += 1

    def cylinders(self, min_facets, direct=False):
        fails, start = 0, self.next_id
        likely = [np.asarray(e) for e in UP]         # axes the part itself suggests
        for f in np.argsort(-self.farea)[:12]:
            if not any(abs(self.fn[f] @ a) > 0.99999 for a in likely) and len(likely) < 8:
                likely.append(self.fn[f])
        self.likely = likely
        for f in np.argsort(-self.farea):
            f = int(f)
            if self.owner[f] >= 0:
                continue
            best = None
            # staggered triangulations have no edge along the axis: test likely axes directly
            if min_facets > 2 and len(self.adj[f]) >= 2:
                near = [g for g in self.patch(f, 1)]
                P = self.verts(near) if len(near) > 2 else None
                for a in likely if P is not None and self.farea[f] < 12 * np.median(self.farea[near]) else ():
                    if abs(self.fn[f] @ a) > 0.2:
                        continue
                    s = fit_cyl(P, a)
                    if s is None or s.r > self.diag or np.abs(s.dist(P)).max() > self.tol:
                        continue
                    t = self.attempt(s, f)
                    if t and len(t[1]) >= 8 and self.is_cylinder(t[0], t[1]) and (best is None or len(t[1]) > len(best[1])):
                        best = t
            if best:
                self.accept(best)
                if not any(abs(best[0].a @ a) > 0.99999 for a in likely) and len(likely) < 14:
                    likely.append(best[0].a)
                continue
            if direct:
                continue
            if self.work > (1800 if self.walls else 2500) + 3 * len(self.regions_f):
                break
            for g in sorted(self.adj[f], key=lambda g: -self.adj[f][g][0])[:5]:
                if self.owner[g] >= 0:
                    continue
                s = fit_cyl(self.verts([f, g]), unit(self.adj[f][g][1]))
                if s is None or s.r > 1e3 * self.diag:
                    continue
                t = self.attempt(s, f)
                if t and len(t[1]) >= min_facets and (best is None or len(t[1]) > len(best[1])):
                    if not self.is_cylinder(t[0], t[1]):
                        continue
                    best = t
            if best:
                self.accept(best)
            elif len(self.adj[f]) > 2:
                fails += 1
                if self.hopeless(fails, start):
                    break

    def cone_seed(self, f):
        nb = [g for g in self.adj[f] if self.owner[g] < 0]
        for i, g in enumerate(nb):
            for h in nb[i + 1:]:
                N = self.fn[[g, f, h]]
                a = cross(N[1] - N[0], N[2] - N[0])
                if np.linalg.norm(a) < 1e-9:
                    continue
                # rulings meet at the apex
                M, b = np.zeros((3, 3)), np.zeros(3)
                for q in (g, h):
                    _, e, p = self.adj[f][q]
                    Q = np.eye(3) - np.outer(unit(e), unit(e))
                    M += Q
                    b += Q @ p
                if np.linalg.cond(M) > 1e10:
                    continue
                c, a = np.linalg.solve(M, b), unit(a)
                P = self.verts([f, g, h]) - c
                if (P @ a).sum() < 0:
                    a = -a
                z = P @ a
                rho = np.linalg.norm(P - z[:, None] * a, axis=1)
                yield Surf("cone", a=a, c=c, t=float(np.arctan2(rho.sum(), z.sum())))

    def patch(self, f, rings):
        out, front = {f}, {f}
        for _ in range(rings):
            front = {g for x in front for g in self.adj[x] if g not in out and
                     self.farea[g] < 12 * self.farea[f]}
            out |= front
        return sorted(out)

    def torus_seeds(self, f):
        P0 = self.m.V[self.fv[f]]
        uniq = {}
        for q, (s, _) in self.surfs.items():
            if s.kind in ("cyl", "cone", "torus") and q not in self.sus:
                k = int(np.argmax(np.abs(s.a)))
                a = s.a * np.sign(s.a[k])
                foot = s.c - a * (s.c[k] / a[k])
                uniq.setdefault((k, *np.round(a, 5), *np.round(foot, 2)), (s.a, s.c))
        uniq = list(uniq.values())
        if len(uniq) > 12:                       # nearest axes only
            uniq.sort(key=lambda x: np.linalg.norm(cross(P0[0] - x[1], x[0])))
            uniq = uniq[:12]
        for a, c in uniq:
            # facet normal must lie in the plane through the axis
            mid = P0.mean(0) - c
            if abs(cross(a, mid) @ self.fn[f]) > 0.35 * (np.linalg.norm(cross(a, mid)) + 1e-9):
                continue
            for g in list(self.adj[f])[:6]:
                yield fit_torus_axis(self.verts([f, g]), a, c)
        # unknown axis: all normals of a surface of revolution meet its axis
        for rings in (2, 3):
            fs = self.patch(f, rings)
            if len(fs) < 8:
                continue
            P = np.array([self.m.V[self.fv[x]].mean(0) for x in fs])
            o = P.mean(0)
            sc = np.abs(P - o).max()
            Q = (P - o) / sc
            N = self.fn[fs]
            _, sv, Vt = np.linalg.svd(np.c_[cross(Q, N), N])
            a, w = Vt[-1, :3], Vt[-1, 3:]
            if np.linalg.norm(a) < 1e-6:
                continue
            w = w / np.linalg.norm(a)
            a = unit(a)
            s = fit_torus_axis(self.verts(fs), a, cross(a, w) * sc + o)
            if s is not None:
                yield refine(s, self.verts(fs))

    def suspects(self):
        """Cylinders that smoothly touch an equal-radius, non-parallel one are torus strips."""
        out = set()
        for r, fs in self.regions_f.items():
            s = self.surfs[r][0]
            for f in fs:
                for g in self.adj[f]:
                    q = int(self.owner[g])
                    if q >= 0 and q != r and s.kind == "cyl" == self.surfs[q][0].kind:
                        t = self.surfs[q][0]
                        if abs(s.r - t.r) < 0.02 * s.r + 3 * self.tol and abs(s.a @ t.a) < 0.99999:
                            out.add(r)
        return out

    def hopeless(self, fails, start):
        """Sculpted surfaces match nothing: stop early instead of trying every facet."""
        return fails > 250 and self.next_id - start < fails / 40

    def curved(self):
        fails, start = 0, self.next_id
        sus = self.sus = self.suspects()
        tries = {}
        for f in np.argsort(-self.farea):
            f = int(f)
            if (self.owner[f] >= 0 and int(self.owner[f]) not in sus) or not self.adj[f]:
                continue
            near = self.patch(f, 1)
            if len(near) < 3 or self.farea[f] > 12 * np.median(self.farea[near[:]]):
                continue                  # flat face bordered only by slivers
            o = int(self.owner[f])
            if o >= 0:                            # a few looks at each suspicious strip are enough
                tries[o] = tries.get(o, 0) + 1
                if tries[o] > 3:
                    continue
            best = None

            def consider(s, need, steal):
                nonlocal best
                t = self.attempt(s, f, steal, need)
                if t and len(t[1]) >= need and (best is None or len(t[1]) > len(best[1])):
                    if t[0].kind != "cone" and len(self.verts(t[1])) < (8 if t[0].kind == "sphere" else 12):
                        return
                    ar = self.farea[t[1]]
                    if t[0].kind != "cone" and ar.max() > 8 * np.median(ar):
                        return            # a large flat face is not part of a blend
                    if getattr(t[0], "r", 0) > self.diag or t[0].kind == "cone" and t[0].t > 1.55:
                        return
                    best = t

            for s in self.cone_seed(f):
                consider(s, 3, False)
            for rings in (1, 2):
                fs = self.patch(f, rings)
                if len(fs) >= 3:
                    consider(fit_sphere(self.verts(fs)), 4, True)
            for g in list(self.adj[f])[:6]:
                consider(fit_sphere(self.verts([f, g])), 4, True)
            covered = best and best[0].kind == "sphere" and set(self.patch(f, 2)) <= set(best[1])
            for i, s in enumerate(() if covered else self.torus_seeds(f)):
                if i > 60:
                    break
                consider(s, 4, True)
            fails += 1
            if self.hopeless(fails, start) or self.work > (4500 if self.walls else 6000):
                break
            if best and (self.owner[f] < 0 or len(best[1]) > 2 * len(self.regions_f[int(self.owner[f])])):
                self.accept(best)

    def run(self):
        self.facets()
        self.owner = np.full(self.k, -1)
        self.regions_f, self.surfs, self.next_id = {}, {}, 0
        self.work = self.walls = 0
        self.spheres()
        self.cylinders(3, True)
        self.work = 0
        self.extruded_walls()
        self.cylinders(3)
        self.curved()
        self.cylinders(2)
        self.free_curves()
        self.leftovers()
        self.merge()
        return self.finish()

    def free_curves(self):
        """A spline edge looks like a chain of short arcs that never repeat a radius.
        Dissolve such chains; what is left over becomes one free surface."""
        weak = {}
        for r, fs in self.regions_f.items():
            s = self.surfs[r][0]
            if s.kind in ("cyl", "cone", "sphere", "torus") and len(fs) <= 9:
                weak[r] = s
        if len(weak) < 3:
            return
        nb = {r: set() for r in weak}
        for r in weak:
            for f in self.regions_f[r]:
                for g in self.adj[f]:
                    q = int(self.owner[g])
                    if q < 0:
                        nb[r].add(-1 - g)
                    elif q != r and q in weak:
                        a, b = weak[r], weak[q]
                        alike = a.kind == b.kind and abs(getattr(a, "r", 0) - getattr(b, "r", 0)) < 0.02 * getattr(a, "r", 1)
                        if not alike or a.kind != "cyl":
                            nb[r].add(q)
        seen = set()
        for r0 in weak:
            if r0 in seen:
                continue
            group, stack, loose = [r0], [r0], set()
            seen.add(r0)
            while stack:
                for q in nb[stack.pop()]:
                    if q < 0:
                        loose.add(q)
                    elif q not in seen:
                        seen.add(q)
                        group.append(q)
                        stack.append(q)
            if len(group) >= 3:
                for r in group:
                    self.owner[self.regions_f[r]] = -1
                    del self.regions_f[r], self.surfs[r]

    def leftovers(self):
        """Remaining facets are true planes, or freeform patches of many small smooth facets."""
        seen = set()
        for f0 in np.nonzero(self.owner < 0)[0]:
            f0 = int(f0)
            if f0 in seen:
                continue
            comp, stack = [f0], [f0]
            seen.add(f0)
            while stack:
                for g in self.adj[stack.pop()]:
                    if self.owner[g] < 0 and g not in seen:
                        seen.add(g)
                        comp.append(g)
                        stack.append(g)
            ar = self.farea[comp]
            small = [f for f in comp if self.farea[f] <= 10 * np.median(ar)]
            free = small if len(small) >= 6 else []
            if free:
                a = self.pulled(free)
                if a is not None:
                    a = next((d for d in self.likely if abs(d @ a) > 0.99999), a)
                self.accept((Surf("free") if a is None else Surf("free", a=a), free, 1))
            for f in set(comp) - set(free):
                P = self.m.V[self.fv[f]]
                n = self.fn[f]
                self.accept((Surf("plane", n=n, d=float((P @ n).mean())), [f], 1))

    def same(self, r, q):
        (s, i), (t, j) = self.surfs[r], self.surfs[q]
        if s.kind != t.kind or i != j or s.kind in ("free", "plane"):
            return False
        return bool(np.abs(s.dist(self.verts(self.regions_f[q]))).max() < 2 * self.tol)

    def merge(self):
        changed = True
        while changed:
            changed = False
            pairs = {(int(self.owner[f]), int(self.owner[g])) for f in range(self.k) for g in self.adj[f]
                     if self.owner[f] < self.owner[g]}
            for r, q in pairs:
                if r in self.surfs and q in self.surfs and self.same(r, q):
                    s, sign = self.surfs[r] if len(self.regions_f[r]) >= len(self.regions_f[q]) else self.surfs[q]
                    self.accept((s, sorted(self.regions_f[r] + self.regions_f[q]), sign))
                    changed = True

    def hand_back(self):
        """A coplanar strip can run across several tangent curved faces (the crown of a
        bent pipe). Give its triangles back to the surfaces their vertices lie on."""
        over, m = {}, self.m
        for r, fs in list(self.regions_f.items()):
            if self.surfs[r][0].kind != "plane":
                continue
            nb = {int(self.owner[g]) for f in fs for g in self.adj[f]} - {r}
            nb = [q for q in nb if q in self.surfs and self.surfs[q][0].kind not in ("plane", "free")]
            tri = np.concatenate([self.members[f] for f in fs])
            give = np.full(len(tri), -1)
            P = m.V[m.F[tri]].reshape(-1, 3)
            for q in nb:
                s, sign = self.surfs[q]
                ok = (np.abs(s.dist(P)).reshape(-1, 3) < self.tol).all(1)
                n = s.normal(P).reshape(-1, 3, 3) * sign
                ok &= (np.einsum("ijk,ik->ij", n, m.N[tri]) > self.cosmax).all(1)
                give[ok & (give < 0)] = q
            if len(nb) and (give >= 0).all():
                for q in set(give.tolist()):
                    over.setdefault(q, []).append(tri[give == q])
                del self.regions_f[r], self.surfs[r]
        return over

    def finish(self):
        regs = []
        over = self.hand_back()
        label = np.full(len(self.m.F), -1)
        for r, fs in self.regions_f.items():
            s, sign = self.surfs[r]
            faces = np.concatenate([self.members[f] for f in fs] + over.get(r, []))
            label[faces] = len(regs)
            R = Region(s, faces)
            R.sign = sign
            regs.append(R)
        self.m.label = label
        return regs


def snap(mesh, regs, tol, dirs=None):
    """Align near-parallel/perpendicular directions and round dimensions within tol."""
    canon = [] if dirs is None else [np.asarray(d) for d in dirs]
    base = list(UP)
    order = sorted((r for r in regs if r.kind != "free"), key=lambda r: -mesh.area[r.faces].sum())
    cos_t, sin_t = np.cos(np.radians(0.1)), np.sin(np.radians(0.1))

    def fix(d):
        for c in base + canon:
            if abs(d @ c) > cos_t:
                return c * np.sign(d @ c)
        for c in canon[:3]:
            if abs(d @ c) < sin_t:
                d = unit(d - c * (d @ c))
        canon.append(d)
        return d

    for r in order:
        s = r.surf
        P = mesh.V[np.unique(mesh.F[r.faces])]
        lim = max(tol, 2 * np.abs(s.dist(P)).max())
        old = Surf(s.kind, **{k: v for k, v in s.__dict__.items() if k != "kind"})
        rtol = max(2e-3, tol)
        if s.kind == "plane":
            s.n = fix(s.n)
            s.d = float((P @ s.n).min() + (P @ s.n).max()) / 2
        elif s.kind == "sphere":
            s.r = nice(s.r, rtol)
            s.c = np.array([nice(x, rtol) for x in s.c])
        else:
            s.a = fix(s.a)
            if s.kind == "cyl":
                t = fit_cyl(P, s.a)
                if t:
                    s.c, s.r = t.c, t.r
            for k in ("r", "R"):
                if hasattr(s, k):
                    setattr(s, k, nice(getattr(s, k), rtol))
            if s.kind == "cone":
                deg = nice(np.degrees(s.t), 0.05)
                s.t = float(np.radians(deg))
        aligned = any(abs(abs(getattr(s, "n", getattr(s, "a", UP[0])) @ e) - 1) < 1e-12 for e in UP)
        if aligned and s.kind == "plane":
            s.d = nice(s.d, rtol)
        elif aligned and s.kind != "sphere":
            s.c = np.array([nice(x, rtol) for x in s.c])
        if np.abs(s.dist(P)).max() > lim + 3 * rtol:
            r.surf = old
    return canon


def turned(m, regs, tol):
    """Walls between two full rings of points about one axis are cones (or cylinders), however their
    triangles run. Rings with different numbers of points leave facets that fit no cone by themselves."""
    def axis_of(r):
        s = r.surf
        if s.kind in ("cyl", "cone", "torus"):
            return s.a, s.c
        if s.kind != "plane" or len(r.faces) < 8:
            return None
        P = m.V[np.unique(m.F[r.faces])]
        u, v = basis(s.n)
        Q = np.c_[P @ u, P @ v]
        c = (Q.max(0) + Q.min(0)) / 2
        q = np.hypot(*(Q - c).T)
        rim = Q[q > q.max() - 0.02]
        f = fit_circle(rim) if len(rim) >= 12 else None
        return None if f is None or f[2] > 0.005 else (s.n, f[0][0] * u + f[0][1] * v + s.n * s.d)
    area = np.array([m.area[r.faces].sum() for r in regs])
    axes, seen = [], []
    for k in np.argsort(-area)[:60]:
        got = axis_of(regs[k])
        if got is None:
            continue
        a, c = got
        for q in axes:
            if abs(q[0] @ a) > 1 - 1e-7 and np.linalg.norm(cross(c - q[1], q[0])) < 0.01:
                q[2] += area[k]
                break
        else:
            axes.append([a * np.sign(a[np.argmax(np.abs(a))]), c, area[k]])
    label, new, dead = m.label.copy(), [], set()
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    for a, c, _ in sorted(axes, key=lambda q: -q[2])[:4]:
        fits = lambda s: s.kind == "plane" and abs(s.n @ a) > 1 - 1e-6 or s.kind in ("cyl", "cone", "torus") and abs(s.a @ a) > 1 - 1e-6 and \
            np.linalg.norm(cross(s.c - c, a)) < 0.02 or s.kind == "sphere" and np.linalg.norm(cross(s.c - c, a)) < 0.02
        odd = [k for k, r in enumerate(regs) if k not in dead and not fits(r.surf)]
        if not odd:
            continue
        X = m.V - c
        z = X @ a
        W = X - z[:, None] * a
        rho = np.linalg.norm(W, axis=1)
        u, v = basis(a)
        phi = np.arctan2(W @ v, W @ u)
        Q = np.c_[z, rho]
        E = cKDTree(Q).query_pairs(0.004, output_type="ndarray")
        n, ring = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(Q),) * 2), directed=False)
        full = np.zeros(n, bool)
        for k in np.nonzero(np.bincount(ring) >= 12)[0]:
            i = ring == k
            t = np.sort(phi[i])
            full[k] = np.ptp(Q[i], axis=0).max() < 0.012 and np.diff(np.r_[t, t[0] + 2 * np.pi]).max() < np.radians(45)
        R = np.sort(ring[m.F], axis=1)
        two = full[R].all(1) & ((R[:, 0] == R[:, 1]) != (R[:, 1] == R[:, 2]))
        odd = [k for k in odd if (~two[regs[k].faces] * m.area[regs[k].faces]).sum() < 1e-3 * area[k]]
        T = np.nonzero(two & np.isin(label, odd))[0]
        if not len(T):
            continue
        mid = lambda k: Q[ring == k].mean(0)
        bands = {}
        for f in T:
            bands.setdefault((R[f, 0], R[f, 2]), []).append(f)
        if len(bands) > 6:
            continue
        good = []
        for (i, j), fs in bands.items():
            (z0, r0), (z1, r1) = mid(i), mid(j)
            if abs(m.area[fs].sum() / (np.pi * (r0 + r1) * np.hypot(z1 - z0, r1 - r0)) - 1) > 0.04:
                good = []
                break                             # does not go all the way round
            good.append((z0, r0, z1, r1, fs))
        if len({f for g in good for f in g[4]}) < len(T):
            continue
        walls = []
        for z0, r0, z1, r1, fs in sorted(good, key=lambda g: min(g[0], g[2])):
            hit = None
            for w in walls:                       # goes on in the same line
                d = np.array([w[2] - w[0], w[3] - w[1]])
                off = [abs(d[0] * (y - w[1]) - d[1] * (x - w[0])) / np.hypot(*d) for x, y in ((z0, r0), (z1, r1))]
                if max(off) < 0.006:
                    hit = w
            if hit is not None:
                hit[4] = hit[4] + fs
                p = sorted([(hit[0], hit[1]), (hit[2], hit[3]), (z0, r0), (z1, r1)])
                hit[:4] = [*p[0], *p[-1]]
            else:
                walls.append([z0, r0, z1, r1, list(fs)])
        for z0, r0, z1, r1, fs in walls:
            if abs(z1 - z0) < 1e-3:
                n0 = unit((m.N[fs] * m.area[fs][:, None]).sum(0))
                s = Surf("plane", n=n0, d=float(m.V[m.F[fs[0], 0]] @ n0))
            elif abs(r1 - r0) < 0.004:
                s = Surf("cyl", a=a, c=c, r=float((r0 + r1) / 2))
            else:
                g = (r1 - r0) / (z1 - z0)
                s = Surf("cone", a=a * np.sign(g), c=c + a * (z0 - r0 / g), t=float(np.arctan(abs(g))))
            q = Region(s, np.array(fs))
            out = (m.N[fs] * W[m.F[fs]].mean(1)).sum(1) @ m.area[fs]
            q.sign = 1 if out > 0 else -1
            new.append(q)
        dead |= set(odd)
    if not new:
        return regs
    keep = [r for k, r in enumerate(regs) if k not in dead] + new
    for k, r in enumerate(keep):
        label[r.faces] = k
    m.label = label
    return keep


def adopted(m, regs, tol):
    """Where ribs or slots cut a round wall into strips, the narrow ones have too few facets to show their curve.
    They belong to the cylinder they lie on. A flat ground onto the cylinder is wider than one of its facets."""
    size = [m.area[r.faces].sum() for r in regs]
    left = {k for k, r in enumerate(regs) if r.surf.kind in ("plane", "free") and len(r.faces) <= 200}
    took = {}
    for k in sorted((k for k, r in enumerate(regs) if r.surf.kind == "cyl" and len(r.faces) >= 6), key=lambda k: -size[k])[:40]:
        s = regs[k].surf
        u, v = basis(s.a)
        W = m.V - s.c
        rho, phi = np.hypot(W @ u, W @ v), np.arctan2(W @ v, W @ u)

        def wide(faces):
            t = phi[m.F[faces]]
            t = (t - t[:, :1] + np.pi) % (2 * np.pi) - np.pi
            return np.ptp(t, axis=1)
        step = wide(regs[k].faces).max()
        # where a rib stands, the wall ends between two corners of its facet, a little inside the circle
        on = (rho < s.r + tol) & (rho > s.r * np.cos(min(step, 0.55) / 2) - tol)
        near = [j for j in left if on[m.F[regs[j].faces]].all()]
        for j in near:
            f = regs[j].faces
            mid = W[m.F[f]].mean(1)
            mid = mid - np.outer(mid @ s.a, s.a)
            face = (m.N[f] * mid).sum(1) / np.maximum(np.linalg.norm(mid, axis=1), 1e-12) * regs[k].sign
            if wide(f).max() < min(1.25 * step, np.radians(31)) and np.abs(m.N[f] @ s.a).max() < 0.02 and face.min() > np.cos(step):
                took.setdefault(k, []).append(j)
                left.discard(j)
    if not took:
        return regs
    for k, js in took.items():
        regs[k].faces = np.concatenate([regs[k].faces] + [regs[j].faces for j in js])
    gone = {j for js in took.values() for j in js}
    keep, label = [r for j, r in enumerate(regs) if j not in gone], m.label.copy()
    for j, r in enumerate(keep):
        label[r.faces] = j
    m.label = label
    return keep


def segment(mesh, max_angle=31.0, tol=None):
    sg = Segmenter(mesh, max_angle, tol)
    regs = adopted(mesh, turned(mesh, sg.run(), sg.tol), sg.tol)
    snap(mesh, regs, sg.tol)
    return regs, sg.tol
