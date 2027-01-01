"""Impellers, propellers, augers: a turned hub with blades that wind round it.

The hub is what stays the same however the part is turned about its axis. A blade fits no plane, cylinder
or cone, but unrolled, with the angle round the axis taken as a height, it is a straight bar: its slices are
the outlines of the blade in planes through the axis, and those are the sections of a loft."""
import time
import numpy as np
from . import air, shells
from .loops import Loop
from .mesh import area2, crossed, frame
from .retell import Teller, layouts
from .segment import fit_circle

STEP = 36.0                                       # degrees between two sections, at most
trace = lambda *a: None


def spin_axis(b, diag):
    """(direction, point) of the line most of the round slices are centred on, or None."""
    best = None
    for k in (2, 0, 1):
        a = np.eye(3)[k]
        u, v = frame(a)
        t = b.transform(np.c_[np.array([u, v, a]), np.zeros(3)].astype(float))
        box = t.bounding_box()
        C = []
        for z in np.linspace(box[2], box[5], 62)[1:-1]:
            for p in t.slice(float(z)).to_polygons():
                p = np.asarray(p, float)
                if len(p) >= 12:
                    f = fit_circle(p)
                    if f is not None and f[2] < 0.03 and f[1] < diag / 2:
                        C.append(f[0])
        if len(C) < 8:
            continue
        C = np.array(C)
        n = (np.hypot(*(C[:, None] - C[None]).transpose(2, 0, 1)) < 0.03).sum(1)
        i = int(np.argmax(n))
        if n[i] >= 8 and (best is None or n[i] > best[0]):
            c = C[np.hypot(*(C - C[i]).T) < 0.03].mean(0)
            c = np.array([round(x, 2) if abs(x - round(x, 2)) < 4e-3 else x for x in c])
            best = n[i], a, c[0] * u + c[1] * v
    return None if best is None else best[1:]


def hub(t, tol):
    """Outline (radius, height) of the turned body inside t, whose axis is z -> polygon or None"""
    import manifold3d as md
    H = t
    for ang in (47.0, 101.0, 163.0, 211.0, 283.0, 331.0, 23.0, 137.0):
        H = H ^ t.rotate([0, 0, ang])
    if H.is_empty():
        return None
    half, big = None, 2 * max(abs(x) for x in H.bounding_box())
    right = md.CrossSection.square([big, 2 * big]).translate([0, -big])
    for ang in (3.0, 41.0, 77.0, 118.0, 159.0):   # what every plane through the axis shows
        cs = H.rotate([0, 0, ang]).rotate([-90, 0, 0]).slice(0.0) ^ right      # radius, height
        half = cs if half is None else half ^ cs
    half = half.offset(-0.02, md.JoinType.Miter, 2.0).offset(0.02, md.JoinType.Miter, 2.0)
    P = [np.asarray(p, float) for p in half.simplify(0.02).to_polygons()]
    if not P:
        return None
    P = max(P, key=lambda p: abs(area2(p)))
    P = P if area2(P) > 0 else P[::-1]
    P = P[shells.straight(P, 0.035)]
    neat = lambda x: round(x, 1) if abs(x - round(x, 1)) < 0.012 else round(x, 2) if abs(x - round(x, 2)) < 6e-3 else x
    P = np.array([[neat(x) for x in q] for q in P])
    for k in range(len(P)):                       # walls along the axis and across it are exactly that
        q = (k + 1) % len(P)
        for c in (0, 1):
            if P[k][c] != P[q][c] and abs(P[k][c] - P[q][c]) < 0.03 and abs(P[k][1 - c] - P[q][1 - c]) > 1:
                P[q][c] = P[k][c]
    keep = [i for i in range(len(P)) if np.hypot(*(P[i] - P[i - 1])) > 5e-3]
    P = P[keep]
    return P if len(P) > 3 and abs(area2(P)) > 1e-2 else None


def turned_solid(P, n=180):
    """Mesh of the outline P (radius, height) turned about z."""
    import manifold3d as md
    P = P if area2(P) > 0 else P[::-1]
    Q = P.copy()
    Q[:, 0] = np.maximum(Q[:, 0], 0)
    return md.Manifold.revolve(md.CrossSection([Q]), n)


def unrolled(q, R0):
    """Angle round z becomes height: (r, z, angle * R0). The solid must not reach the axis or close on itself."""
    import manifold3d as md
    q = q.refine_to_length(1.2)
    g = q.to_mesh64()
    V, F = np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts).astype(int)
    phi = np.arctan2(V[:, 1], V[:, 0])
    # walk over the surface so that the angle never jumps
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(V),) * 2).tocsr()
    order, before = breadth_first_order(A, 0, directed=False)
    if len(order) < len(V):
        return None
    out = phi.copy()
    for i in order[1:]:
        p = before[i]
        out[i] = out[p] + (phi[i] - phi[p] + np.pi) % (2 * np.pi) - np.pi
    if np.abs(np.diff(out[E], axis=1)).max() > np.pi:
        return None                               # it closes on itself
    W = np.c_[np.hypot(V[:, 0], V[:, 1]), V[:, 2], out * R0]
    w = md.Manifold(md.Mesh64(vert_properties=W, tri_verts=F.astype(np.uint64)))
    if w.is_empty():
        w = md.Manifold(md.Mesh64(vert_properties=W, tri_verts=F[:, ::-1].astype(np.uint64)))
    if w.volume() < 0:
        w = md.Manifold(md.Mesh64(vert_properties=W, tri_verts=F[:, ::-1].astype(np.uint64)))
    return None if w.is_empty() else w


def stretched(S, z0, z1, floor, ceiling):
    """Sections [(height, loop)] carried on smoothly to both ends, or until they are past the flat that cuts them."""
    def beyond(z, near):
        Z = np.array([q[0] for q in near])
        ents = []
        for j in range(len(near[0][1].ents)):
            G = [q[1].ents[j] for q in near]
            fit = lambda k: np.polyfit(Z - z, np.array([np.ravel(g[k]) for g in G]), 2)[-1].reshape(np.shape(G[0][k]))
            ents.append({**G[0], **{k: fit(k) for k in ("a", "b", "pts") if k in G[0]}})
        for e, g in zip(ents, ents[1:] + ents[:1]):
            e["b"] = g["a"].copy()
            if "pts" in e:
                e["pts"][0], e["pts"][-1] = e["a"], e["b"]
        q = Loop(ents, None)
        q.raw = q.polygon(0.05)
        return z, q
    n = max(4, len(S) // 6)
    step = np.median(np.diff([q[0] for q in S]))
    if not step > 1e-6:
        return S
    past = lambda q: q.polygon(0.3)[:, 1].max() < floor - 0.3 or q.polygon(0.3)[:, 1].min() > ceiling + 0.3
    for end, way in ((z0, -1), (z1, 1)):
        while (end - (S[0] if way < 0 else S[-1])[0]) * way > 1e-3:
            at = S[0][0] if way < 0 else S[-1][0]
            q = beyond(at + way * min(4 * step, abs(end - at)), S[:n] if way < 0 else S[-n:])
            size = (S[0] if way < 0 else S[-1])[1].area
            if not 0.6 * size < q[1].area < 1.6 * size or crossed(q[1].polygon(0.1)):       # carried too far
                break
            S = [q] + S if way < 0 else S + [q]
            if past(q[1]):
                break
    return S


def on_flat(p, z):
    """How much of an outline runs along the height z."""
    q = np.roll(p, -1, 0)
    k = (np.abs(p[:, 1] - z) < 0.02) & (np.abs(q[:, 1] - z) < 0.02)
    return float(np.hypot(*(q - p)[k].T).sum())


def outline(p, P, flats):
    """One slice of a blade as (radius, height): root inside the hub, underside, tip, top side. All slices are
    built alike, so that a loft can follow them. -> Loop or None"""
    p = p if area2(p) > 0 else p[::-1]
    n = len(p)
    d = np.hypot(*(np.roll(p, -1, 0) - p).T)
    s = np.r_[0, np.cumsum(d)]
    Q = np.vstack([p, p[:1]])
    at = lambda x: np.c_[np.interp(np.asarray(x) % s[-1], s, Q[:, 0]), np.interp(np.asarray(x) % s[-1], s, Q[:, 1])]
    x = np.arange(0, s[-1], 0.04)
    X = at(x)
    root = shells.skins.gap(X, P) < 0.09
    if root.sum() < 3 or root.all() or any(on_flat(p, z) > 0.25 for z in flats):
        return None
    # the outline runs up the tip and back along the top: the root comes down from B to A
    span = X[:, 0].min(), X[:, 0].max()
    root &= X[:, 0] < span[0] + 0.6 * (span[1] - span[0])
    if root.sum() < 3:
        return None
    k = np.nonzero(root)[0]
    lo, hi = k[np.argmin(X[k, 1])], k[np.argmax(X[k, 1])]
    A, B = x[lo], x[hi]
    L = s[-1]
    way = np.linspace(0, (B - A) % L, 1500)       # from A along the underside to the tip and back to B
    Y = at(A + way)
    t = 2 * abs(area2(p)) / L                     # about its thickness
    top = Y[:, 0].max()
    w = 0.12 * t
    a0, a1 = Y - at(A + way - w), at(A + way + w) - Y
    g = np.degrees(np.arctan2(a0[:, 0] * a1[:, 1] - a0[:, 1] * a1[:, 0], (a0 * a1).sum(1)))
    end = (Y[:, 0] > top - 0.35 * t)
    sharp = np.nonzero(end & (g > 38))[0]
    i = int(np.argmax(Y[:, 0]))
    if len(sharp) and way[sharp[-1]] - way[sharp[0]] > 0.3 * t:
        first, last = sharp[sharp < (sharp[0] + sharp[-1]) / 2], sharp[sharp > (sharp[0] + sharp[-1]) / 2]
        C, D = way[first[np.argmax(g[first])]], way[last[np.argmax(g[last])]]
    else:                                         # a round nose
        low = np.nonzero(Y[:i, 0] < top - 0.3 * t)[0]
        up = np.nonzero(Y[i:, 0] < top - 0.3 * t)[0]
        if not len(low) or not len(up):
            return None
        C, D = way[low[-1]], way[i + up[0]]
    f = np.array([0, 0.06, 0.13, 0.22, 0.36, 0.55, 0.77, 1.0])      # close together at the root fillet
    under, tip, over = at(A + C * f), at(A + np.linspace(C, D, 5)), at(A + D + (way[-1] - D) * (1 - f[::-1]))
    if np.median(shells.skins.gap(tip, P)) < 0.12:            # a web: the far side runs into a wall as well
        for q in (tip, under[-1:], over[:1]):
            q += [0.7, 0]
    a, b = under[0], over[-1]
    a2, b2 = a - [0.7, 0], b - [0.7, 0]
    spl = lambda q: dict(t="spline", a=q[0].copy(), b=q[-1].copy(), pts=q)
    line = lambda q, r: dict(t="line", a=np.array(q), b=np.array(r))
    out = Loop([spl(under), spl(tip), spl(over), line(b, b2), line(b2, a2), line(a2, a)], None)
    out.raw = out.polygon(0.05)
    return out


def blade(q, Z, a, tol, P, op="join"):
    """The loft for one blade q; Z maps the part to its axis standing at the origin.
    -> (feature, [flats it has to be trimmed at], (lowest, highest point)) or None"""
    t = q.transform(Z)
    box = t.bounding_box()
    R0 = 0.7 * max(abs(x) for x in (box[0], box[1], box[3], box[4]))
    w = unrolled(t, R0)
    if w is None:
        trace("    blade: cannot be unrolled")
        return None
    S = shells.Stack(w, np.eye(3)[2], 61)
    if not S.tracks:
        return None
    t = max(S.tracks, key=lambda t: sum(abs(area2(p)) for _, p in t))
    if len(t) < 8 or area2(t[0][1]) < 0:
        trace("    blade: slices", len(t))
        return None
    back = np.array([S.u[:2], S.v[:2]])           # frame(z) turned (radius, height): turn it back
    big = max(abs(area2(p)) for _, p in t)
    sec = []
    for i, p in t:
        l = outline(p @ back, P, (box[2], box[5])) if abs(area2(p)) > 0.04 * big else None
        if l is not None:
            sec.append((float(S.zs[i]), l))
    if len(sec) < 6:
        trace("    blade: only", len(sec), "good slices of", len(t))
        return None
    # slices cut off flat at the bottom are carried on from the others; the flat is cut afterwards
    lo, hi = S.zs[t[0][0]], S.zs[t[-1][0]]
    flat = lambda k, z: any(on_flat(p @ back, z) > 0.25 for _, p in (t[:6] if k == 0 else t[-6:]))
    ends = [[z for z in (box[2], box[5]) if flat(k, z)] for k in (0, -1)]
    z0, z1 = lo if ends[0] else sec[0][0], hi if ends[1] else sec[-1][0]
    sec = stretched(sec, z0, z1, box[2], box[5])
    z0, z1 = sec[0][0], sec[-1][0]
    L = np.linalg.inv(np.vstack([Z, [0, 0, 0, 1]]))
    Rm, c = L[:3, :3], L[:3, 3]

    def plane(h):
        th = h / R0
        u, v, n = Rm @ [np.cos(th), np.sin(th), 0], Rm @ [0, 0, 1.0], Rm @ [np.sin(th), -np.cos(th), 0]
        return dict(n=n.tolist(), u=u.tolist(), v=v.tolist(), o=c.tolist(), offset=float(c @ n),
                    spin=dict(axis=(Rm @ [0, 0, 1.0]).tolist(), point=c.tolist(), start=(Rm @ [1.0, 0, 0]).tolist(), angle=float(np.degrees(th))))
    got = shells.loft(sec, plane, op, z0, z1, 0.08, np.radians(STEP) * R0)
    if got is None:
        trace("    blade: no loft")
        return None
    f, off = got
    n = 2 + len(f.get("mids", []))
    trace("    blade: corners", len(f["loops"][0].ents), "wraps %.0f deg" % np.degrees((hi - lo) / R0), "good slices", len(sec),
          "sections", n, "off", round(off, 3))
    f.pop("distance"), f.pop("dir")
    f.update(body=0, swing=dict(axis=a.tolist(), point=c.tolist()))
    H = np.concatenate([q.polygon(0.3)[:, 1] for _, q in sec])
    cut = [z if z in ends[0] + ends[1] else None for z in (box[2], box[5])]
    return f, cut, (H.min(), H.max())


def impeller(rec, m, tol, patience=170):
    """Hub, blades, and the rest; or None."""
    import manifold3d as md
    from .retell import ways
    from .verify import simulate
    until = time.time() + patience
    b = air.solid_of(m)
    got = spin_axis(b, m.diag)
    if got is None:
        return None
    a, c = got
    u, v = frame(a)
    M = np.array([u, v, a])
    Z = np.c_[M, -M @ c].astype(float)
    P = hub(b.transform(Z), tol)
    if P is None:
        return None
    trace("  axis", a, c.round(3), "hub", P.round(2).tolist()[:24])
    L = np.linalg.inv(np.vstack([Z, [0, 0, 0, 1]]))[:3]
    H = turned_solid(P).transform(L)
    if H.volume() < 0.05 * m.volume or H.volume() > 0.97 * m.volume:
        return None
    grown = turned_solid(np.asarray(max(md.CrossSection([P if area2(P) > 0 else P[::-1]]).offset(0.04).to_polygons(), key=len), float)).transform(L)
    left = b - grown
    Q = [q for q in left.decompose() if q.volume() > 2e-3 * m.volume]
    Q.sort(key=lambda q: -q.volume())
    trace("  hub", round(H.volume(), 1), "of", round(m.volume, 1), "blades", [round(q.volume(), 1) for q in Q[:8]])
    if not Q or len(Q) > 40:
        return None
    ents = [dict(t="line", a=p, b=q) for p, q in zip(P, np.roll(P, -1, 0))]
    # outline in the plane through the axis: u is the radius, v runs along the axis
    e = u
    n = np.cross(e, a)
    off = float(c @ n)
    c0 = float(c @ e)
    base = Loop([dict(t="line", a=q["a"] + [c0, 0], b=q["b"] + [c0, 0]) for q in ents], None)
    base.raw = base.polygon(0.05)
    z = P[:, 1]
    feats = [dict(type="revolve", op="new", body=0, plane=dict(n=n.tolist(), u=e.tolist(), v=a.tolist(), o=(n * off).tolist(), offset=off), loops=[base],
                  axis2d=[[c0, float(z.min())], [c0, float(z.max())]], axis=a.tolist(), point=c.tolist(), on_face=False)]
    teller = Teller(rec, m, tol)
    made = []
    for idx, pat in layouts(Q, [a], b):
        for k in idx if pat is None else [pat.pop("seed")]:
            got = blade(Q[k], Z, a, tol, P)
            if got is not None:
                made.append((*got, None))
        if pat is not None and got is not None:
            pat.update(op="pattern", of=[got[0]], piece=None, body=0)
            made[-1] = (*got, pat)
    # the hub first, then the blades, highest first; each lot is trimmed flat before the next, all round the hub
    lots, wide = {}, max(np.hypot(*(m.V @ np.c_[u, v] - [c @ u, c @ v]).T)) + 1
    for f, flats, reach, pat in made:
        low = flats[0] if flats[0] is not None and flats[0] - reach[0] > 0.05 else None
        high = flats[1] if flats[1] is not None and reach[1] - flats[1] > 0.05 else None
        same = lambda x, y: x is y or None not in (x, y) and abs(x - y) < 0.05
        k = next((k for k in lots if same(k[0], low) and same(k[1], high)), (low, high))      # the same flat, measured on two blades
        lots.setdefault(k, []).append((f, reach, pat))
    core = md.CrossSection([P if area2(P) > 0 else P[::-1]])
    for (low, high), fs in sorted(lots.items(), key=lambda x: -max(r[1] for _, r, _ in x[1])):
        for f, _, pat in fs:
            feats += [f] + [pat] * (pat is not None)
        trace("    lot", low, high, [(np.round(r, 1).tolist()) for _, r, _ in fs])
        for h, way in ((low, -1), (high, 1)):
            if h is None:
                continue
            far = h + way * float(np.ceil(max(abs(r[0 if way < 0 else 1] - h) for _, r, _ in fs) + 1))
            if not (z.min() < max(h, far) - 1e-3 and z.max() > min(h, far) + 1e-3):      # the hub ends here as well
                feats.append(dict(type="extrude", op="cut", body=0, dir=way, distance=abs(far - h), on_face=False,
                                  plane=dict(n=a.tolist(), u=u.tolist(), v=v.tolist(), o=(a * h).tolist(), offset=float(h)),
                                  loops=[Loop([dict(t="circle", c=np.array([c @ u, c @ v]), r=float(np.ceil(wide)), ccw=True)], None)]))
                continue
            beside = (md.CrossSection.square([float(np.ceil(wide)), abs(far - h)]).translate([0, min(h, far)]) - core).simplify(1e-3)
            for p in beside.to_polygons():
                p = np.asarray(p, float)
                if area2(p) < 1e-3 or p[:, 0].max() < wide:            # in the bore of the hub there are no blades
                    continue
                p[:, 0] += c0
                ring = Loop([dict(t="line", a=i, b=j) for i, j in zip(p, np.roll(p, -1, 0))], None)
                ring.raw = ring.polygon(0.05)
                feats.append(dict(feats[0], op="cut", loops=[ring], axis2d=[[c0, float(p[:, 1].min())], [c0, float(p[:, 1].max())]]))
    if len(feats) < 2:
        return None
    try:
        S = simulate(feats, 1)[0]
    except (ValueError, RuntimeError, IndexError) as e:
        trace("  not simulated", e)
        return None
    trace("  missing", round((b - S).volume(), 1), "too much", round((S - b).volume(), 1))
    if (b - S).volume() + (S - b).volume() > 0.5 * m.volume:
        return None
    from .hand import NEAR, Hand
    h = Hand(rec, m, tol, until)                  # bores, slots and ears: step by step, whatever puts most of the rest right
    h.solid = True
    h.ds = [a] + [d for d in h.ds if abs(d @ a) < 0.9999]
    hit = h.far(h.P, S, NEAR) < NEAR
    got = h.grow(feats, S, hit)
    trace("  then, step by step: right %.1f%% -> %.1f%%" % (100 * hit.mean(), 100 * got[2]), "steps", len(got[1]))
    for q in got[1]:
        q["body"] = 0
    return got[1]
