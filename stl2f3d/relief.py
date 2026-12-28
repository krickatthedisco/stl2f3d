"""Knurls and treads: a turned body whose skin repeats all the way round.

A person turns the smooth body, draws one block or one groove, and lets Circular Pattern do the rest. So does this. The part is
looked at in half sections through its axis: what every section has is the core, what any of them has is the hull. Between the
two lies the relief. Every row of it repeats a number of times of its own, and is either blocks that stand on the core or grooves
cut into the hull. Grooves may lean, and may cross others that lean the other way: a diamond knurl."""
import time

import manifold3d as md
import numpy as np

from . import air, curves
from .loops import Loop
from .mesh import area2, frame

trace = lambda *a: None


def spin(a, c, w):
    """Turned by w about the axis a through c"""
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + np.sin(w) * K + (1 - np.cos(w)) * K @ K
    return np.c_[R, c - R @ c]


class Skin:
    """A part, looked at round its axis"""

    def __init__(self, solid, a, c):
        self.solid, self.a, self.c = solid, a, c
        self.e, self.f = frame(a)                 # angle zero, and a quarter turn on
        # its own axes: x outward at angle zero, y round, z along the axis
        self.M = np.c_[np.array([self.e, self.f, a]), -np.array([self.e @ c, self.f @ c, a @ c])]
        self.own = solid.transform(self.M)
        lo, hi = np.array(self.own.bounding_box()).reshape(2, 3)
        self.z0, self.z1, self.R = float(lo[2]), float(hi[2]), float(np.abs([lo[:2], hi[:2]]).max())

    def section(self, w):
        """Half of the section at angle w, as outlines in (r, z)"""
        # turned back by w, then tipped so that the plane of the section lies flat
        q = self.own.rotate((0, 0, -float(np.degrees(w)))).rotate((90, 0, 0))      # (x, y, z) -> (x, -z, y)
        s = q.slice(0.0)
        half = md.CrossSection.square((3 * self.R, 4 * (self.z1 - self.z0) + 9)).translate((1e-4, -2 * self.z1 - (self.z1 - self.z0) - 4))
        return (s ^ half).mirror((0, 1))

    def inside(self, r, z, w):
        P = np.c_[r * np.cos(w), r * np.sin(w), z]
        return np.abs(np.asarray(self.own.winding_number(P))) > 0.5


def axis_of(m, solid):
    """(axis, a point on it) that the part turns about, or None: tried are the main axes of its body and those it stands on"""
    lo, hi = np.array(solid.bounding_box()).reshape(2, 3)
    rng = np.random.default_rng(3)
    P = lo + rng.random((9000, 3)) * (hi - lo)
    P = P[np.abs(np.asarray(solid.winding_number(P))) > 0.5]
    if len(P) < 300:
        return None
    c = P.mean(axis=0)
    # the middle of the volume, exactly: from the mesh
    X = np.asarray(m.V, float)[m.F]
    v = (X[:, 0] * np.cross(X[:, 1], X[:, 2])).sum(axis=1)
    if abs(v.sum()) > 1e-9:
        c = (X.sum(axis=1) * v[:, None]).sum(axis=0) / (4 * v.sum())
    axes = [np.eye(3)[k] for k in (2, 1, 0)] + list(np.linalg.svd(P - c, full_matrices=False)[2])
    best = None
    for a in axes:
        a = a * np.sign(a[np.argmax(np.abs(a))])
        if best is not None and any(abs(a @ b) > 0.99999 for b in best[2]):
            continue
        same = []
        for w in (0.7, 1.9, 3.3):                 # turned by odd angles it still fills the same room
            T = spin(a, c, w)
            same.append((np.abs(np.asarray(solid.winding_number(P @ T[:, :3].T + T[:, 3]))) > 0.5).mean())
        q = float(np.mean(same))
        if best is None or q > best[0] + 0.002:
            best = (q, a, (best[2] if best else []) + [a])
        else:
            best[2].append(a)
    return (best[1], c) if best and best[0] > 0.72 else None


def biggest(s):
    return max(s.decompose(), key=lambda q: q.area(), default=None)


def clean(s, film):
    """Without films thinner than twice this"""
    return s.offset(-film, md.JoinType.Miter, 4.0).offset(film, md.JoinType.Miter, 4.0)


def repeats(H):
    """How often the rows of H, samples all the way round, repeat: (count, how alike the copies are)"""
    n = H.shape[1]
    G = H - H.mean(axis=1, keepdims=True)
    power = (np.abs(np.fft.rfft(G, axis=1)) ** 2).sum(axis=0)
    total = (G ** 2).sum()
    if total < 1e-9:
        return 0, 0.0
    best = 0, 0.0
    for k in np.argsort(-power[:n // 6])[:12]:
        for N in {int(k), int(k) // 2, int(k) // 3}:
            if N < 5:                             # what repeats 36 times repeats 18 times as well: the greater number is meant
                continue
            w = np.arange(n) + n / N              # one step on
            i = np.floor(w).astype(int)
            t = w - i
            S = (1 - t) * G[:, i % n] + t * G[:, (i + 1) % n]
            like = float((S * G).sum() / total)
            # copies are never quite alike in a file that has been worked on, least of all small ones
            lax = 0.25 if best[0] and max(N, best[0]) % min(N, best[0]) == 0 else 0.03
            if like > 0.7 and like > best[1] + (-lax if N > best[0] else lax if N < best[0] else 0):
                best = N, like
    return best


def rows_of(skin, core, hull, film):
    """The rows of the relief: [dict(area, n, H, r, z, w)]; H tells for places in the area and angles whether there is material"""
    out = []
    rng = np.random.default_rng(5)
    zone = clean(hull - core, film)
    for q in sorted(zone.decompose(), key=lambda q: -q.area()):
        if q.area() < 0.12 or len(out) >= 10:
            continue
        lo, hi = np.array(q.bounds()).reshape(2, 2)
        P = lo + rng.random((4000, 2)) * (hi - lo)
        P = P[within(q.offset(-0.4 * film, md.JoinType.Round), P)][:90]
        if len(P) < 12:
            continue
        n = 1440
        w = np.arange(n) * 2 * np.pi / n
        H = skin.inside(np.repeat(P[:, 0], n), np.repeat(P[:, 1], n), np.tile(w, len(P))).reshape(len(P), n).astype(float)
        N, like = repeats(H)
        trace("  row", np.round(np.r_[lo, hi], 2).tolist(), "repeats", N, "alike %.3f" % like, "filled %.2f" % H.mean())
        if N >= 5 and like > 0.72:
            out.append(dict(area=q, n=N, like=like, H=H, P=P, w=w, fill=float(H.mean()), lo=lo, hi=hi))
    return out


def within(s, P):
    """Which points lie in this cross section"""
    ok = np.zeros(len(P), bool)
    for ring in s.to_polygons():
        R = np.asarray(ring, float)
        a, b = R, np.roll(R, -1, axis=0)
        y = P[:, 1][:, None]
        hit = (a[:, 1] > y) != (b[:, 1] > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            x = a[:, 0] + (y - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0])
        ok ^= ((hit & (P[:, 0][:, None] < x)).sum(axis=1) % 2).astype(bool)
    return ok


def drawing(P, tol, near=0.04):
    q = curves.drawn(P, tol, near)
    if q is not None:
        return q
    P = np.asarray(md.CrossSection([P if area2(P) > 0 else P[::-1]]).simplify(0.01).to_polygons()[0], float)
    return Loop([dict(t="line", a=P[i], b=P[(i + 1) % len(P)]) for i in range(len(P))], P) if len(P) >= 3 else None


def blocks(skin, row, core, hull, tol):
    """One block of this row as a sketch and an extrusion, and the pattern that repeats it: [(features, volume it gets wrong)]"""
    N, H = row["n"], row["H"]
    per = 2 * np.pi / N
    # where a gap runs right through the row: there one block ends and the next begins
    n = H.shape[1]
    k = max(24, int(round(n / N)))
    fold = np.zeros(k)
    at = np.floor((row["w"] % per) / per * k).astype(int) % k
    np.add.at(fold, at, H.sum(axis=0))
    free = fold <= 0.02 * max(fold.max(), 1)
    if not free.any() or free.all():
        return []
    runs, i = [], 0                               # the free stretches, round the corner as well
    two = np.r_[free, free]
    while i < k:
        if two[i] and (i == 0 or not two[i - 1] or i == 0):
            j = i
            while j < 2 * k and two[j]:
                j += 1
            runs.append((j - i, i))
            i = j
        i += 1
    if free[0] and free[-1]:                      # the one that starts at zero began before
        b = k - 1
        while free[b]:
            b -= 1
        runs = [q for q in runs if q[1] != 0] + ([(0, 0)] if False else [])
    if not runs:
        return []
    cuts = sorted(((i + size / 2) / k * per) % per for size, i in runs if size >= max(1, 0.03 * k))
    if not cuts:
        return []
    out = []
    skirt = row["area"].offset(0.25, md.JoinType.Miter, 4.0) ^ hull.offset(0.02, md.JoinType.Miter, 4.0)
    ring = md.CrossSection([np.asarray(p, float) for p in skirt.to_polygons()]).revolve(max(96, 4 * N))
    body = core.revolve(max(180, 6 * N))
    for a, b in zip(cuts, cuts[1:] + [cuts[0] + per]):
        mid, half = (a + b) / 2, (b - a) / 2
        far = 3 * skin.R
        wedge = md.CrossSection([np.array([(0, 0), (far * np.cos(mid - half), far * np.sin(mid - half)), (far * np.cos(mid), far * np.sin(mid)),
                                           (far * np.cos(mid + half), far * np.sin(mid + half))])]).extrude(skin.z1 - skin.z0 + 2).translate((0, 0, skin.z0 - 1))
        lump = (skin.own ^ ring ^ wedge) - body
        lump = max(lump.decompose(), key=lambda q: q.volume(), default=None)
        if lump is None or lump.volume() < 0.01:
            continue
        around = md.CrossSection([np.array([(0, 0)] + [(far * np.cos(mid + k * half), far * np.sin(mid + k * half)) for k in (-3, -1.5, 0, 1.5, 3)])]) \
            if 3 * half < 1.3 else None           # only the piece of the body next to it matters
        near = body if around is None else body ^ around.extrude(skin.z1 - skin.z0 + 2).translate((0, 0, skin.z0 - 1))
        got = one_block(skin, lump, near, core, tol)
        if got is not None:
            out.append((got[0], got[1] * N, lump.volume() * N))
    return out


def one_block(skin, lump, body, core, tol):
    """A lump on the core, as an outline extruded out of the body: (feature, volume that is wrong), in the axes of the skin"""
    g = lump.to_mesh64()
    V, F = np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int)
    X = V[F]
    w = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
    a = np.linalg.norm(w, axis=1)
    c = X.mean(axis=1)
    c = (c * a[:, None]).sum(axis=0) / a.sum()
    out = np.array([c[0], c[1], 0.0])
    far = np.linalg.norm(out)
    out /= far
    side = lambda r: within(core, np.array([[r, c[2]]]))[0]
    if side(far + 0.8 * np.ptp(V @ out)) and not side(far - 0.8 * np.ptp(V @ out)):
        out = -out                                # it stands on the inside of a ring, and points to the axis
    up = np.array([0.0, 0.0, 1.0])
    # its top looks outward: the biggest flat bit of it says how the block stands; else straight out, or as the skin lies there
    n = w / (a[:, None] + 1e-15)
    ways = []
    look = n @ out > 0.3
    if look.any():
        k = np.round(n[look], 2)
        kinds, which = np.unique(k, axis=0, return_inverse=True)
        share = np.bincount(which.ravel(), a[look])
        for j in np.argsort(-share)[:3]:
            d = (n[look] * a[look][:, None])[which.ravel() == j].sum(axis=0)
            ways.append(d / np.linalg.norm(d))
        d = (w[look]).sum(axis=0)
        ways.append(d / np.linalg.norm(d))
    ways += [out]
    for t in np.radians((15, 30, 45, 60, 75, 90)):
        ways += [np.cos(t) * out + np.sin(t) * up, np.cos(t) * out - np.sin(t) * up]
    best = None
    seen = []
    for d in ways:
        side = d - (d @ out) * out                # in the plane through the axis, if it is nearly so
        if abs(side @ np.cross(up, out)) < 0.02:
            d = d - (d @ np.cross(up, out)) * np.cross(up, out)
        d = d / np.linalg.norm(d)
        if any(d @ q > 0.99995 for q in seen):
            continue
        seen.append(d)
        got = stood(skin, lump, body, d, V, tol)
        if got is not None and (best is None or got[1] < best[1] - 1e-3 * lump.volume()):
            best = got
        if best is not None and best[1] < 0.02 * lump.volume():
            break
    return best


def stood(skin, lump, body, d, V, tol):
    """The lump as an extrusion along d: the outline from above where the skin lets go of it"""
    side = np.cross(np.array([0.0, 0.0, 1.0]), d)
    u = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.array([1.0, 0.0, 0.0])
    v = np.cross(d, u)
    T = np.c_[np.array([u, v, d]), np.zeros(3)]
    own = lump.transform(T)
    h = V @ d
    lo, hi = float(h.min()), float(h.max())
    best = None
    for share in (0.55, 0.75):
        s = biggest(own.slice(lo + share * (hi - lo)))
        if s is None or s.area() < 0.02:
            continue
        P = np.asarray(max(s.simplify(0.004).to_polygons(), key=area2), float)
        q = drawing(P, tol, 0.03)
        if q is None:
            continue
        shape = md.CrossSection([q.polygon(0.02)])
        # down into the body, so that nothing is left open below, but not through to its other side
        deep = 0.3 + 0.15 * (hi - lo)
        tops = [hi]
        flat = [z for z in np.unique(np.round(h, 3)) if (np.abs(h - z) < 2e-3).sum() >= 3 and z > lo + 0.4 * (hi - lo)]
        tops += [float(z) for z in flat[-3:]]
        for top in {round(t, 4) for t in tops}:
            t = shape.extrude(top - lo + deep).translate((0, 0, lo - deep)).transform(np.c_[np.array([u, v, d]).T, np.zeros(3)])
            seen = t - body
            wrong = (seen - lump).volume() + (lump - seen).volume()
            if best is None or wrong < best[1]:
                pl = dict(n=d.tolist(), u=u.tolist(), v=v.tolist(), o=(d * (lo - deep)).tolist(), offset=float(lo - deep))
                best = dict(type="extrude", op="join", loops=[q], plane=pl, dir=1, distance=float(top - lo + deep), on_face=False, body=0), wrong
    return best


def grooves(skin, row, core, hull, tol):
    """The grooves of this row: one of each direction as a sketch that is led along the axis, turning if the groove leans"""
    N = row["n"]
    z0, z1 = float(row["lo"][1]), float(row["hi"][1])
    r0, r1 = float(row["lo"][0]), float(row["hi"][0])
    if z1 - z0 < 0.8:
        return []
    # how the pattern moves on along the axis, looked at halfway down the grooves
    n, k = 64 * N if N < 60 else 24 * N, 48
    w = np.arange(n) * 2 * np.pi / n
    pad = 0.04 * (z1 - z0)
    z = np.linspace(z0 + pad, z1 - pad, k)
    r = r0 + 0.5 * (r1 - r0)
    H = skin.inside(np.full(n * k, r), np.repeat(z, n), np.tile(w, k)).reshape(k, n).astype(float)
    A = np.fft.fft(H, axis=1)[:, N] / n           # the wave that goes N times round, at every height
    lean = np.linspace(-6.0, 6.0, 4801) * N / max(r1, 1)          # radians of that wave for each mm along the axis, up to 80 degrees
    S = np.abs(np.exp(-1j * np.outer(lean, z - z.mean())) @ A) / k
    top = float(S.max())
    if top < 0.02:
        return []
    peaks = []
    for i in np.argsort(-S):
        if S[i] < 0.6 * top:
            break
        if all(abs(lean[i] - lean[j]) > 2.2 * np.pi / (z1 - z0) for j in peaks):
            peaks.append(int(i))
        if len(peaks) > 2:
            return []
    leans = []
    for i in peaks:                               # finer: the wave fits best where its phase stands still
        x = np.linspace(lean[max(i - 2, 0)], lean[min(i + 2, len(lean) - 1)], 201)
        q = np.abs(np.exp(-1j * np.outer(x, z - z.mean())) @ A)
        leans.append(float(x[int(np.argmax(q))]) / N)               # angle for each mm; the sign says which way
    leans = [-t for t in leans]
    if len(leans) == 1 and abs(leans[0]) * (z1 - z0) < 0.01 * 2 * np.pi / N:
        leans = [0.0]
    if len(leans) == 2:                           # a knurl leans as much one way as the other
        if abs(abs(leans[0]) - abs(leans[1])) > 0.04 * max(map(abs, leans)) or leans[0] * leans[1] > 0:
            return []
        t = (abs(leans[0]) + abs(leans[1])) / 2
        leans = [t, -t]
    trace("  grooves", N, "lean", [round(float(np.degrees(np.arctan(t * r1))), 2) for t in leans])
    out = []
    for t in leans:
        P = notch(skin, row, t, z0, z1, r0, r1)
        if P is None:
            return []
        # where the body ends, the groove runs out through its face: ending right on it, a skin would be left over
        room = lambda z: not within(hull, np.array([[r0 + s * (r1 - r0), z] for s in (0.1, 0.5, 0.9)])).any()
        low, high = 0.5 * room(z0 - 0.06), 0.5 * room(z1 + 0.06)
        c, s = np.cos(-t * low), np.sin(-t * low)
        P = P @ np.array([[c, s], [-s, c]])
        a, b = z0 - low, z1 + high
        pl = dict(n=[0.0, 0.0, 1.0], u=[1.0, 0.0, 0.0], v=[0.0, 1.0, 0.0], o=[0.0, 0.0, a], offset=a)
        q = Loop([dict(t="line", a=P[i], b=P[(i + 1) % len(P)]) for i in range(len(P))], P)
        f = dict(op="cut", loops=[q], plane=pl, dir=1, distance=float(b - a), on_face=False, body=0)
        deg = float(np.degrees(t * (b - a)))
        if t:
            f.update(type="twist", angle=round(deg, 2) if abs(deg - round(deg, 1)) < 0.03 else round(deg, 4), center=[0.0, 0.0, a])
        else:
            f["type"] = "extrude"
        out.append(f)
    return out


def notch(skin, row, t, z0, z1, r0, r1):
    """The section of one groove across the axis, at the lower end of the row; its open side lies beyond the hull. Every section of
    the row is turned back by as much as this groove has moved on: what is empty in all of them is this groove, for those that
    lean the other way are somewhere else every time."""
    N, per = row["n"], 2 * np.pi / row["n"]
    disk = md.CrossSection.circle(r1, max(360, 8 * N))
    # the crossing grooves have to pass right over it, so all heights are asked; for straight ones a few would do
    zs = np.linspace(z0 + 0.03 * (z1 - z0), z1 - 0.03 * (z1 - z0), 41 if t else 9)
    empty = [(disk - skin.own.slice(float(z))).rotate(-float(np.degrees(t * (z - z0)))) for z in zs]
    left = md.CrossSection.batch_boolean(empty, md.OpType.Intersect)
    least = 0.02 * (r1 - r0) * per * r1
    got = [q for q in left.decompose() if q.area() > least and np.hypot(*np.array(q.bounds()).reshape(2, 2).T).max() > r0]
    if len(got) < 0.7 * N:
        return None
    got.sort(key=lambda q: q.area())
    q = got[len(got) // 2]                        # one like most of them
    P = np.asarray(max(q.simplify(0.012 * (r1 - r0)).to_polygons(), key=area2), float)
    rad = np.hypot(*P.T)
    mouth = rad > r1 - 0.06 * (r1 - r0) - 0.004
    if mouth.all() or mouth.sum() < 2:
        return None
    k = next(i for i in range(len(P)) if mouth[i - 1] and not mouth[i])     # from one lip down and up to the other
    P, mouth = np.roll(P, -k, axis=0), np.roll(mouth, -k)
    end = int(np.argmax(mouth))
    if mouth[end:].sum() != len(P) - end:         # it is open in two places: no plain groove
        return None
    chain = np.vstack([P[-1:], P[:end + 1]])
    if len(chain) < 3:
        return None

    def beyond(a, b):
        """The side from a to b, straight on past the hull"""
        d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        far = r1 + 0.25 * (r1 - r0) + 0.1
        u, c = b @ d, b @ b - far * far
        return b + (-u + np.sqrt(max(u * u - c, 0.0))) * d
    P = np.vstack([beyond(chain[1], chain[0])[None], chain[1:-1], beyond(chain[-2], chain[-1])[None]])
    return P if area2(P) > 0 else P[::-1]


def how_wrong(skin, row, base, feats):
    """Volume that the features of a row get wrong within it"""
    from .verify import simulate
    # asked at points spread over the row: whole volumes taken from each other take a hundred times as long
    rng = np.random.default_rng(7)
    lo, hi = row["lo"], row["hi"]
    P = lo + rng.random((60000, 2)) * (hi - lo)
    P = P[(rng.random(len(P)) * hi[0] < P[:, 0]) & within(row["area"], P)][:6000]
    if not len(P):
        return 0.0
    w = rng.random(len(P)) * 2 * np.pi
    P = np.c_[P[:, 0] * np.cos(w), P[:, 0] * np.sin(w), P[:, 1]]
    whole = [f for g in feats for f in (g, dict(type="pattern_circ", of=[g], axis=[0.0, 0.0, 1.0], point=[0.0, 0.0, 0.0], count=row["n"], body=0))]
    H = simulate(whole, 1, start=[base.revolve(max(180, 6 * row["n"]))])[0]
    full = lambda s: np.abs(np.asarray(s.winding_number(P))) > 0.5
    middle = float(np.hypot(P[:, 0], P[:, 1]).mean())
    return float((full(skin.own) != full(H)).mean() * row["area"].area() * 2 * np.pi * middle)


def relief(r, m, tol, pick=0, patience=60.0):
    """A whole history for a turned body with a knurl or a tread, or None if it is none"""
    begun = time.time()
    solid = air.solid_of(m)
    if solid is None or solid.is_empty():
        return None
    got = axis_of(m, solid)
    if got is None:
        return None
    a, c = got
    skin = Skin(solid, a, c)
    if skin.R < 1:
        return None
    # sections at angles that no pattern is in step with
    w = (np.arange(97) * 0.6180339887498949 % 1.0) * 2 * np.pi
    S = [skin.section(x) for x in w]
    if any(s.is_empty() for s in S):
        return None
    core, hull = md.CrossSection.batch_boolean(S, md.OpType.Intersect), md.CrossSection.batch_boolean(S, md.OpType.Add)
    film = max(0.03, 0.002 * skin.R)
    if (hull - core).area() < 0.004 * hull.area():
        return None
    rows = rows_of(skin, core, hull, film)
    if not rows:
        return None
    cuts, stands = [], []
    base = core
    for q in rows:
        if time.time() - begun > patience:
            break
        # blocks that stand on the core, or grooves in the hull? Both are drawn, and the one that comes closer is taken
        full = core + (q["area"].offset(1.5 * film, md.JoinType.Miter, 4.0) ^ hull)
        nothing = min(how_wrong(skin, q, core, []), how_wrong(skin, q, full, []))
        up = [f for f, wrong, all_of in blocks(skin, q, core, hull, tol) if wrong < 0.3 * all_of] if q["fill"] < 0.85 else []
        with_blocks = how_wrong(skin, q, core, up) if up else 1e9
        down = grooves(skin, q, core, hull, tol) if q["fill"] > 0.12 and with_blocks > 0.03 * nothing else []
        with_grooves = how_wrong(skin, q, full, down) if down else 1e9
        trace("  %d times: blocks wrong %.2f (%d), grooves %.2f (%d), neither %.2f mm3" % (q["n"], with_blocks, len(up), with_grooves, len(down), nothing))
        if min(with_blocks, with_grooves) > 0.5 * nothing:
            continue
        if with_grooves < with_blocks:
            cuts.append((q, down))
            base = base + (q["area"].offset(1.5 * film, md.JoinType.Miter, 4.0) ^ hull)
        else:
            stands.append((q, up))
    if not cuts and not stands:
        return None
    base = clean(base, 0.4 * film)
    rings = [np.asarray(p, float) for p in biggest(base).simplify(0.004).to_polygons()]
    loops = []
    for P in sorted(rings, key=lambda p: -abs(area2(p))):
        P = np.where(np.abs(P) < 2e-3, 0.0, P) if P[:, 0].min() < 2e-3 else P
        q = drawing(P, tol, 0.03)
        if q is None:
            return None
        loops.append(q)
    I = np.array([skin.e, skin.f, a])             # from the skin's own axes back to the part's
    back = lambda p: np.asarray(p, float) @ I
    n = -skin.f
    origin = c - a * (c @ a)
    feats = [dict(type="revolve", op="new", body=0, loops=[shifted(q, 0.0, float(c @ a)) for q in loops], axis=a.tolist(), point=c.tolist(), on_face=False,
                  axis2d=[[0.0, skin.z0 + float(c @ a)], [0.0, skin.z1 + float(c @ a)]],
                  plane=dict(n=n.tolist(), u=skin.e.tolist(), v=a.tolist(), o=origin.tolist(), offset=float(origin @ n)))]
    for q, fs in stands + cuts:
        # what it is, for the timeline
        inner = not within(core, np.array([[max(q["lo"][0] - 0.3, 1e-3), (q["lo"][1] + q["hi"][1]) / 2]]))[0]
        what = ("Knurl Groove", "Knurl") if fs[0]["op"] == "cut" and (q["n"] >= 20 or "angle" in fs[0]) else ("Groove", "Grooves") if fs[0]["op"] == "cut" else \
            ("Key", "Keys") if inner else ("Tread Block", "Tread") if q["n"] >= 12 and skin.R >= 12 else ("Block", "Blocks")
        for f in fs:
            f["title"] = what[0]
            pl = f["plane"]
            o = back(pl["o"]) + c
            nn, u, v = back(pl["n"]), back(pl["u"]), back(pl["v"])
            f["plane"] = dict(n=nn.tolist(), u=u.tolist(), v=v.tolist(), o=o.tolist(), offset=float(o @ nn))
            if "center" in f:
                f["center"] = (back(f["center"]) + c).tolist()
            feats += [f, dict(type="pattern_circ", op="pattern", of=[f], axis=a.tolist(), point=c.tolist(), count=int(q["n"]), body=0, title=what[1])]
    trace("relief: %d rows, %d features, %.1f s" % (len(rows), len(feats), time.time() - begun))
    return feats


def shifted(q, x, y):
    d = np.array([x, y])
    E = [{k: (np.asarray(v, float) + d if k in ("a", "b", "c", "pts") else v) for k, v in e.items() if k != "_line"} for e in q.ents]
    return Loop(E, None if q.raw is None else np.asarray(q.raw, float) + d)
