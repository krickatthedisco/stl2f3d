"""Threads and coils. A helical surface slides along itself under a screw motion
V(p) = w x p + t, so every surface normal satisfies n.V(p) = 0: a linear fit."""
import numpy as np
from .mesh import Mesh
from .mesh import area2
from .segment import unit, basis, nice, fit_circle

COARSE = {1.6: .35, 2: .4, 2.5: .45, 3: .5, 4: .7, 5: .8, 6: 1, 8: 1.25, 10: 1.5, 12: 1.75, 14: 2, 16: 2,
          18: 2.5, 20: 2.5, 22: 2.5, 24: 3, 27: 3, 30: 3.5, 36: 4}
FINE = {(8, 1), (10, 1), (10, 1.25), (12, 1.25), (12, 1.5), (14, 1.5), (16, 1.5), (18, 1.5), (20, 1.5), (20, 2),
        (24, 2), (30, 2)}
# inch threads: major diameter in inches -> threads per inch
UNC = {"#4": (.112, 40), "#5": (.125, 40), "#6": (.138, 32), "#8": (.164, 32), "#10": (.19, 24), "1/4": (.25, 20), "5/16": (.3125, 18),
       "3/8": (.375, 16), "7/16": (.4375, 14), "1/2": (.5, 13), "9/16": (.5625, 12), "5/8": (.625, 11), "3/4": (.75, 10), "7/8": (.875, 9),
       "1": (1.0, 8)}
UNF = {"#4": (.112, 48), "#6": (.138, 40), "#8": (.164, 36), "#10": (.19, 32), "1/4": (.25, 28), "5/16": (.3125, 24), "3/8": (.375, 24),
       "7/16": (.4375, 20), "1/2": (.5, 20), "9/16": (.5625, 18), "5/8": (.625, 18), "3/4": (.75, 16), "7/8": (.875, 14), "1": (1.0, 12)}


TRAPEZE = {8: (1.5,), 9: (1.5, 2), 10: (1.5, 2, 3), 11: (2, 3), 12: (2, 3), 14: (2, 3), 16: (2, 3, 4), 18: (2, 4), 20: (2, 4), 22: (3, 5, 8), 24: (3, 5, 8), 26: (3, 5, 8), 28: (3, 5, 8),
           30: (3, 6, 10), 32: (3, 6, 10), 36: (3, 6, 10), 40: (3, 7, 10)}
ACME = {.25: 16, .3125: 14, .375: 12, .4375: 12, .5: 10, .625: 8, .75: 6, .875: 6, 1.0: 5}
PIPE = {"G 1/16-28": (7.723, 28), "G 1/8-28": (9.728, 28), "G 1/4-19": (13.157, 19), "G 3/8-19": (16.662, 19), "G 1/2-14": (20.955, 14), "G 5/8-14": (22.911, 14), "G 3/4-14": (26.441, 14),
        "G 7/8-14": (30.201, 14), "G 1-11": (33.249, 11)}


def other_thread(D, p, ang):
    """Lead screws and pipe threads: the name Fusion has for them, or None"""
    near = lambda x: abs(x - D) < 0.03 * x + 0.05
    if 24 < ang < 36:
        got = [(abs(d - D) / d + 4 * abs(q - p) / p, "TR%gx%g" % (d, q)) for d, ps in TRAPEZE.items() for q in ps if near(d) and abs(q - p) < 0.01 * q]
        got += [(abs(d * 25.4 - D) / D + 4 * abs(25.4 / n - p) / p, "ACME %.4f-%d" % (d, n)) for d, n in ACME.items() if near(d * 25.4) and abs(25.4 / n - p) < 0.01 * p]
        return min(got)[1] if got else None
    if 50 < ang < 60:
        return next((k for k, (d, n) in PIPE.items() if near(d) and abs(25.4 / n - p) < 0.01 * p), None)


def inch_thread(major, pitch):
    """'1/4-20 UNC' for a matching inch thread, else None. Prints are often a little undersize."""
    best = None
    for name, table in (("UNC", UNC), ("UNF", UNF)):
        for k, (d, tpi) in table.items():
            if abs(25.4 / tpi - pitch) < 0.015 * pitch and abs(25.4 * d - major) < 0.03 * major + 0.05:
                e = abs(25.4 * d - major) / major + abs(25.4 / tpi - pitch) / pitch
                if best is None or e < best[0]:
                    best = (e, "%s-%d %s" % (k, tpi, name))
    return best and best[1]


def screw_fit(P, N, w):
    """-> (axis, point, pitch) or None. Robust: outliers are dropped twice."""
    o = P.mean(0)
    sc = max(np.abs(P - o).max(), 1e-9)
    Q = (P - o) / sc
    A = np.c_[np.cross(Q, N), N]
    keep = np.ones(len(A), bool)
    for _ in range(6):
        B = A[keep] * np.sqrt(w[keep])[:, None]
        _, sv, Vt = np.linalg.svd(B, full_matrices=False)
        x = Vt[-1]
        speed = np.linalg.norm(np.cross(x[:3], Q) + x[3:], axis=1)
        res = np.abs(A @ x) / np.maximum(speed, 1e-9)
        lim = max(0.03, 2.5 * np.median(res[keep]))
        new = res < lim
        if new.sum() < 30 or (new == keep).all():
            break
        keep = new
    if keep.mean() < 0.6 or np.median(res[keep]) > 0.03 or sv[-2] < 3 * sv[-1]:
        return None
    om, t = x[:3], x[3:]
    L = np.linalg.norm(om)
    if L < 1e-3:
        return None
    a = om / L
    c = np.cross(om, t) / L ** 2 * sc + o
    pitch = 2 * np.pi * (om @ t) / L ** 2 * sc
    return a, c, pitch


def polar(P, a, c):
    u, v = basis(a)
    d = P - c
    x, y = d @ u, d @ v
    return np.hypot(x, y), np.arctan2(y, x), d @ a


def refine_pitch(P, a, c, p0):
    """Vertices of a helical edge share one phase; find the pitch that lines them up."""
    rho, th, z = polar(P, a, c)
    key = np.round(rho / max(np.ptp(rho), 1e-6) * 200).astype(int)
    big = [np.nonzero(key == k)[0] for k in np.unique(key) if (key == k).sum() >= 12]
    if not big:
        return p0

    def score(p):
        ph = z / p - th / (2 * np.pi)
        return sum(abs(np.exp(2j * np.pi * ph[i]).sum()) for i in big)
    best, span = p0, 0.04 * abs(p0)
    for _ in range(4):
        g = np.linspace(best - span, best + span, 161)
        best = g[int(np.argmax([score(p) for p in g]))]
        span /= 25
    return best


def clusters(m, facet_ratio=25):
    """Groups of connected small triangles: threads and coils are made of nothing else."""
    from .segment import Segmenter
    sg = Segmenter(m)
    sg.facets()
    med = np.median(sg.farea)
    small = (sg.farea <= facet_ratio * med)[sg.lab]
    f = np.arange(len(m.twin)) // 3
    blocked = ~small[f] | ~small[m.twin // 3]
    comp = m.components(blocked)
    for i in np.unique(comp[small]):
        faces = np.nonzero((comp == i) & small)[0]
        if len(np.unique(sg.lab[faces])) >= 60:
            yield faces


def find(m, tol):
    """-> list of dicts describing threads/coils, with their faces."""
    out = []
    for faces in clusters(m):
        P, N, w = m.V[m.F[faces]].mean(1), m.N[faces], m.area[faces]
        s = screw_fit(P, N, w)
        if s is None:
            continue
        a, c, pitch = s
        k = int(np.argmax(np.abs(a)))
        if abs(a[k]) > np.cos(np.radians(1.0)):
            a = np.eye(3)[k]
        elif a[k] < 0:
            a = -a
        V = m.V[np.unique(m.F[faces])]
        rho, th, z = polar(V, a, c)
        length = np.ptp(z)
        if abs(pitch) < 20 * tol or length < 1.2 * abs(pitch) or abs(pitch) > 3 * m.diag:
            continue
        # the outermost vertices lie on a circle round the axis: exact centre
        for _ in range(3):
            u, v = basis(a)
            top = V[rho > rho.max() - max(0.03 * np.ptp(rho), 2 * tol)]
            f = fit_circle(np.c_[top @ u, top @ v]) if len(top) >= 8 else None
            if f is None or f[2] > 0.05 * f[1]:
                break
            c = f[0][0] * u + f[0][1] * v + (c @ a) * a
            rho, th, z = polar(V, a, c)
        # a real thread or coil goes all the way round an axis that runs through the part
        if 2 * rho.max() > 1.5 * m.diag or len(np.unique((th // (np.pi / 6)).astype(int))) < 11:
            continue
        c = np.array([nice(x, 0.01) for x in c]) if abs(a[k]) == 1 else c
        # faces that really follow the screw
        T = np.cross(a, m.V[m.F[faces]].mean(1) - c) + a * pitch / (2 * np.pi)
        good = np.abs((m.N[faces] * T).sum(1)) < 0.12 * np.linalg.norm(T, axis=1)
        if m.area[faces][good].sum() < 0.6 * w.sum():
            continue
        faces = faces[good]
        V = m.V[np.unique(m.F[faces])]
        pitch = refine_pitch(V, a, c, pitch)
        pitch = np.sign(pitch) * nice(abs(pitch), 0.004)
        out.append(dict(faces=faces, axis=a, point=c, pitch=float(pitch), V=V))
    return out


def as_coil(m, h, tol):
    """A free-standing wire: every radial half-plane cuts it in closed loops off the axis."""
    from .mesh import section
    a, c, p = h["axis"], h["point"], abs(h["pitch"])
    left = h["pitch"] < 0
    m.label = np.zeros(len(m.F), int)
    u, v = basis(a)
    # centroids of the wire's radial sections lie on a helix: fit centre, radius and pitch
    for _ in range(3):
        rows, rhs, zs, ts = [], [], [], []
        for k in np.arange(0.05, 2 * np.pi, 2 * np.pi / 16):
            e = np.cos(k) * u + np.sin(k) * v
            for pts, _ in section(m, c, np.cross(e, a), e, a, 0.0):
                if pts[:, 0].min() > tol:
                    x, y = pts[:, 0], pts[:, 1]
                    x2, y2 = np.roll(x, -1), np.roll(y, -1)
                    w = x * y2 - x2 * y
                    q = np.array([((x + x2) * w).sum(), ((y + y2) * w).sum()]) / (3 * w.sum())
                    rows.append([np.cos(k), np.sin(k), 1.0])
                    rhs.append(q[0])
                    zs.append(q[1])
                    ts.append(k)
        if len(rhs) < 12:
            break
        d = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
        zs, ts, s = np.array(zs), np.array(ts), -1 if left else 1
        n = np.round((zs - zs[0]) / p - s * (ts - ts[0]) / (2 * np.pi))
        g = s * ts / (2 * np.pi) + n
        p = float(np.polyfit(g, zs, 1)[0])
        c = c + d[0] * u + d[1] * v
        if np.hypot(d[0], d[1]) < 1e-5:
            break
    if abs(a).max() == 1:
        c = np.array([nice(x, 0.01) for x in c])
    p = nice(p, 0.004)
    mids = []
    for k in (0.3, 1.7, 2.9, 4.4):
        e = np.cos(k) * u + np.sin(k) * v
        for pts, _ in section(m, c, np.cross(e, a), e, a, 0.0):
            if pts[:, 0].min() > tol:
                mids.append(((pts.min(0) + pts.max(0)) / 2, k, pts))
    if len(mids) < 3:
        return None
    Rm = float(np.median([q[0][0] for q in mids]))
    sg = -1 if left else 1
    ph = np.array([q[0][1] - sg * p * q[1] / (2 * np.pi) for q in mids])
    ref = ph[0] % p
    z0 = ref + np.median((ph - ref + p / 2) % p - p / 2)      # centreline: z = z0 + sg p th/2pi  (mod p)
    # coordinates of every vertex in the plane normal to the wire
    def local(P):
        rho, th, z = polar(P, a, c)
        n = np.round((z - z0 - sg * p * th / (2 * np.pi)) / p)
        t = th + sg * 2 * np.pi * n
        for _ in range(12):
            f = (rho * Rm * np.sin(t - th)) + sg * p / (2 * np.pi) * (z0 + sg * p * t / (2 * np.pi) - z)
            g = rho * Rm * np.cos(t - th) + (p / (2 * np.pi)) ** 2
            t = t - f / np.where(np.abs(g) < 1e-9, 1e-9, g)
        C = c + Rm * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v) + (z0 + sg * p * t / (2 * np.pi))[:, None] * a
        er = np.cos(t)[:, None] * u + np.sin(t)[:, None] * v
        tg = Rm * (-np.sin(t)[:, None] * u + np.cos(t)[:, None] * v) + sg * p / (2 * np.pi) * a
        tg /= np.linalg.norm(tg, axis=1)[:, None]
        b = np.cross(tg, er)
        return t, ((P - C) * er).sum(1), ((P - C) * b).sum(1)
    t, x, y = local(m.V[np.unique(m.F)])
    f = fit_circle(np.c_[x, y])
    full = np.median([abs(area2(q[2])) for q in mids]) if mids else 0     # four corners fit a circle too
    slope = np.sqrt(1 + (p / (2 * np.pi * Rm)) ** 2)       # a radial cut shows the section stretched
    if f is None or f[2] > 0.06 * f[1] or full / slope < 0.85 * np.pi * f[1] ** 2:
        X, Y = np.ptp(x), np.ptp(y)
        sec = dict(shape="rect", width=nice(X, 0.01), height=nice(Y, 0.01))
        off = (x.max() + x.min()) / 2
    else:
        sec = dict(shape="circle", diameter=nice(2 * f[1], 0.02))
        off = f[0][0]
    end = np.abs(t - t.min()) < 0.02, np.abs(t - t.max()) < 0.02
    t0, t1 = float(np.median(t[end[0]])), float(np.median(t[end[1]]))
    lo = min(sg * t0, sg * t1)
    from .mesh import frame                        # report the angle from the world X (or Y) axis
    e = np.cos(sg * lo) * u + np.sin(sg * lo) * v
    fu, fv = frame(a)
    ang = float(np.degrees(np.arctan2(e @ fv, e @ fu))) % 360
    ang = nice(ang, 0.05) % 360
    return dict(type="coil", op="new", section=sec, axis=a.tolist(), point=c.tolist(), pitch=p,
                diameter=nice(2 * (Rm + off), 0.02), turns=nice((t1 - t0) / (2 * np.pi), 0.01),
                left_hand=bool(left), start_angle=ang,
                start_height=nice(float(z0 + p * lo / (2 * np.pi) + c @ a), 0.01))


def as_thread(m, h, tol):
    a, c, p = h["axis"], h["point"], abs(h["pitch"])
    rho, th, z = polar(h["V"], a, c)
    P = m.V[m.F[h["faces"]]].mean(1)
    N, w = m.N[h["faces"]], m.area[h["faces"]]
    u, v = basis(a)
    d = P - c
    er = d - (d @ a)[:, None] * a
    er /= np.linalg.norm(er, axis=1)[:, None]
    nr, nz = (N * er).sum(1), np.abs(N @ a)
    internal = bool((nr * w).sum() < 0)
    flank = nz > 0.3
    ang = 0.0
    if flank.any():                               # the slope of most of the flanks: where they turn into crest and root does not count
        g = np.degrees(np.arctan2(np.abs(nr[flank]), nz[flank]))
        order = np.argsort(g)
        ang = 2 * float(g[order][np.searchsorted(np.cumsum(w[flank][order]), w[flank].sum() / 2)])
    lo, hi = float(np.sort(rho)[max(3, len(rho) // 200)]), float(np.sort(rho)[-max(3, len(rho) // 200)])
    r0, r1 = nice(lo, 0.006), nice(hi, 0.006)
    std = None
    if 50 < ang < 70:
        for D, q in list(COARSE.items()) + sorted(FINE):
            if abs(q - p) < 0.02 * q + 1e-3 and abs(2 * r1 - D) < 0.035 * D + 0.05:
                std = "M%g" % D if COARSE.get(D) == q else "M%gx%g" % (D, q)
    zz = [float(z.min() + c @ a), float(z.max() + c @ a)]
    known = other_thread(2 * r1, p, ang)
    # M6x1 and 1/4-24 are close neighbours: take the family that fits better
    if 50 < ang < 70:
        inch = inch_thread(2 * r1, p)
        if inch:
            k, q = inch.split("-")[0], float(inch.split("-")[1].split()[0])
            d = (UNC if inch.endswith("UNC") else UNF)[k][0] * 25.4
            miss = abs(d - 2 * r1) / d + 4 * abs(25.4 / q - p) / p
            if std is None:
                std = inch
            else:
                D = float(std[1:].split("x")[0])
                Q = float(std.split("x")[1]) if "x" in std else COARSE[D]
                if miss < abs(D - 2 * r1) / D + 4 * abs(Q - p) / p:
                    std = inch
    std = known or std
    return dict(type="thread", op="thread", internal=internal, left_hand=h["pitch"] < 0, pitch=p,
                major=2 * r1, minor=2 * r0, angle=round(ang, 1), standard=std, axis=a.tolist(), point=c.tolist(),
                z0=nice(zz[0], 0.01), z1=nice(zz[1], 0.01), length=nice(zz[1] - zz[0], 0.01))


def smooth_thread(m, t):
    """Replace a modelled thread by the plain cylinder it was cut on."""
    import manifold3d as md
    r0, r1 = t["minor"] / 2, t["major"] / 2
    d = 0.15 * (r1 - r0)
    a, c = np.array(t["axis"]), np.array(t["point"])
    u, v = basis(a)
    h, o = t["z1"] - t["z0"], c - a * (c @ a) + a * t["z0"]
    M = np.c_[u, v, a, o]
    cyl = lambda r: md.Manifold.cylinder(h, r, r, 96).transform(M)
    ref = md.Manifold(md.Mesh64(vert_properties=m.V, tri_verts=m.F.astype(np.uint64)))
    ring = cyl(r1 + d) - cyl(max(r0 - d, r0 / 2))
    fill = cyl(r1 + d) - cyl(r0) if t["internal"] else cyl(r1) - cyl(max(r0 - d, r0 / 2))
    g = ((ref - ring) + fill).to_mesh64()
    return np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int)
