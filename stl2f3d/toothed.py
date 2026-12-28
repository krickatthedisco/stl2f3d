"""Toothed wheels: gears, belt pulleys, sprockets and splines, told the way they are designed: a round blank, the space
between two teeth cut out of it once, and a circular pattern as often as the wheel has teeth. The numbers a designer
would type (module, teeth, pressure angle; belt type; chain) are worked out from the outline.

Belt profiles: dimensions as used in the well known parametric timing pulley by droftarts (2012)."""
import time

import numpy as np

from . import air
from .mesh import area2, frame
from .retell import ways

# name: pitch, pitch line below the rim, depth and width of a groove
BELTS = {"MXL": (2.032, 0.254, 0.508, 1.321), "XL": (5.08, 0.254, 1.27, 3.051), "L": (9.525, 0.381, 1.905, 5.359),
         "T2.5": (2.5, None, 0.7, 1.678), "T5": (5.0, None, 1.19, 3.264), "T10": (10.0, 0.93, 2.5, 6.13), "AT5": (5.0, None, 1.19, 4.268),
         "HTD 3M": (3.0, 0.381, 1.289, 2.27), "HTD 5M": (5.0, 0.5715, 2.199, 3.781), "HTD 8M": (8.0, 0.6858, 3.607, 6.603),
         "GT2 2M": (2.0, 0.254, 0.764, 1.494), "GT2 3M": (3.0, 0.381, 1.169, 2.31), "GT2 5M": (5.0, 0.5715, 1.969, 3.952)}
CURVED = {"T2.5": (0.7467, 0.796, 1.026), "T5": (0.6523, 1.591, 1.064), "AT5": (0.6523, 1.591, 1.064)}
# name: pitch, roller diameter
CHAINS = {"03C": (4.7625, 2.485), "05B": (8.0, 5.0), "06B": (9.525, 6.35), "08B": (12.7, 8.51), "10B": (15.875, 10.16), "12B": (19.05, 12.07), "16B": (25.4, 15.88),
          "#25": (6.35, 3.3), "#35": (9.525, 5.08), "#41": (12.7, 7.77), "#40": (12.7, 7.92), "#50": (15.875, 10.16), "#60": (19.05, 11.91)}
MODULES = [0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1, 1.125, 1.25, 1.375, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.5, 4, 4.5, 5, 5.5, 6, 7, 8, 9, 10, 12]
PITCHES = [64, 48, 40, 32, 24, 20, 18, 16, 14, 12, 10, 8, 6, 5, 4]              # diametral pitch, teeth per inch of diameter
ANGLES = [20.0, 14.5, 25.0, 22.5, 17.5, 30.0]
inv = lambda t: np.tan(t) - t


def trace(*a):
    pass


# ------------------------------------------------------------------ the outline of a wheel

def centre(P):
    x, y = P.T
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    w = x * y2 - x2 * y
    return np.array([((x + x2) * w).sum(), ((y + y2) * w).sum()]) / (3 * w.sum())


def dense(P, step):
    """The same outline with points no further apart than step"""
    d = np.roll(P, -1, 0) - P
    k = np.maximum(1, np.ceil(np.hypot(*d.T) / step).astype(int))
    i = np.repeat(np.arange(len(P)), k)
    t = np.concatenate([np.arange(q) / q for q in k])
    return P[i] + t[:, None] * d[i]


def around(P, c, n=7200):
    """How far out the outline is, all the way round -> n radii (the outermost, where it passes a direction twice)"""
    Q = dense(P, np.hypot(*(P - c).T).max() * np.pi / n) - c
    k = np.floor((np.arctan2(Q[:, 1], Q[:, 0]) / (2 * np.pi) % 1) * n).astype(int) % n
    r = np.zeros(n)
    np.maximum.at(r, k, np.hypot(*Q.T))
    gap = r == 0
    if gap.mean() > 0.2:
        return None
    if gap.any():
        x = np.arange(n)
        r[gap] = np.interp(x[gap], x[~gap], r[~gap], period=n)
    return r


def teeth(P):
    """Is this outline a ring of equal teeth? -> dict(n, c, tip, root, phase) or None. phase: the middle of a tooth;
    tip and root as seen from the centre, so in an internal gear the tip is the smaller one"""
    if len(P) < 24:
        return None
    far = np.hypot(*(P - P.mean(0)).T)
    if np.ptp(far) < 0.1:                         # simply round
        return None
    inner = area2(P) < 0
    P = P[::-1] if inner else P
    c = centre(P)
    r = around(P, c)
    if r is None:
        return None
    lo, hi = np.percentile(r, 2), np.percentile(r, 98)
    if hi - lo < max(0.12, 0.004 * hi) or hi - lo > 0.6 * hi:
        return None
    F = np.fft.rfft(r - r.mean())
    A = np.abs(F)
    A[:5] = 0
    N = int(np.argmax(A[:min(len(A), 400)]))
    if N < 6 or A[N] < 0.25 * (hi - lo) / 2 * len(r) / 2:
        return None
    m = len(r) // N
    turn = np.interp((np.arange(len(r)) + len(r) / N) % len(r), np.arange(len(r)), r, period=len(r))
    if np.abs(turn - r).mean() > 0.05 * (hi - lo) or np.percentile(np.abs(turn - r), 90) > 0.2 * (hi - lo) + 0.02:
        return None
    # the peak of each tooth and the bottom of each space; the middle one of them all
    each = np.array_split(np.roll(r, int(round(np.angle(F[N]) / (2 * np.pi) * len(r) / N))), N)
    lo, hi = float(np.median([q.min() for q in each])), float(np.median([q.max() for q in each]))
    phase = -np.angle(F[N]) / N if not inner else (-np.angle(F[N]) + np.pi) / N          # the crest of the main wave
    phase += np.pi / len(r)
    # how much the straight bits of the mesh cut off the crests
    R, top, at = np.hypot(*(P - c).T), lo if inner else hi, np.arctan2(*(P - c).T[::-1])
    d = np.abs(np.angle(np.exp(1j * (np.roll(at, -1) - at)))) * top
    flat = (np.abs(np.roll(R, -1) - R) < 0.15 * d) & (np.abs(R - top) < 0.12 * (hi - lo)) & (np.abs(np.roll(R, -1) - top) < 0.12 * (hi - lo))
    sag = float(np.abs(np.r_[np.hypot(*((P + np.roll(P, -1, 0)) / 2 - c).T)[flat], R[flat]] - top).max()) if flat.any() and not inner else 0.0
    return dict(sag=min(sag, 0.05 * (hi - lo)), n=N, c=c, inner=inner, tip=lo if inner else hi, root=hi if inner else lo, phase=float(phase % (2 * np.pi / N)), P=P)


def space(w):
    """One space between two teeth: its outline from tip to tip, turned so that its middle lies on the x axis. Of all of
    them the average one -> points (k, 2)"""
    N, c = w["n"], w["c"]
    Q = dense(w["P"], w["root"] * np.pi / N / 60) - c
    t = np.arctan2(Q[:, 1], Q[:, 0]) - w["phase"] - np.pi / N                  # 0: the middle of a space
    k = np.round(t / (2 * np.pi / N)).astype(int)
    best = None
    for j in range(N):
        a = -(w["phase"] + np.pi / N + 2 * np.pi * j / N)
        s = np.angle(np.exp(1j * (np.arctan2(Q[:, 1], Q[:, 0]) + a)))
        i = np.nonzero(np.abs(s) < np.pi / N)[0]
        if len(i) < 8:
            continue
        i = np.roll(i, -(int(np.argmax(np.diff(i))) + 1)) if np.diff(i).max() > 1 else i
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        S = Q[i] @ R.T
        S = S if S[0][1] < S[-1][1] else S[::-1]
        mirror = S[::-1] * [1, -1]
        x = np.linspace(0, 1, 60)
        even = lambda S: np.c_[[np.interp(x, np.linspace(0, 1, len(S)), S[:, q]) for q in (0, 1)]].T
        miss = np.abs(even(S) - even(mirror)).max()
        if best is None or miss < best[0]:
            best = miss, S
    return best[1] if best else None


# ------------------------------------------------------------------ what kind of wheel it is

def involute(w, S):
    """Module, pressure angle, profile shift and play of a gear, or None if its flanks are no involutes"""
    N, ra, rf = w["n"], w["tip"], w["root"]
    r, a = np.hypot(*S.T), np.arctan2(S[:, 1], S[:, 0])
    h = abs(ra - rf)
    lo, hi = min(ra, rf) + (0.12 if w["inner"] else 0.3) * h, max(ra, rf) - (0.3 if w["inner"] else 0.12) * h
    ok = (r > lo) & (r < hi)
    if ok.sum() < 8:
        return None
    r, half = r[ok], np.abs(a[ok])                # half the space, as an angle
    half = half if w["inner"] else np.pi / N - half                            # half a tooth; within an internal gear: half a space
    def fit(rb):
        f = inv(np.arccos(np.clip(rb / r, -1, 1)))
        b = np.median(half + f)
        miss = np.abs(half + f - b) * r
        return np.sqrt((miss ** 2).mean()), rb, b, miss.max()
    top = min(np.min(r), (ra + rf) / 2 * 1.02)
    e, rb, b, worst = min(map(fit, np.linspace(0.80, 1.0, 201) * top))
    e, rb, b, worst = min(map(fit, np.linspace(rb - 0.001 * top, min(rb + 0.001 * top, top), 41)))
    if e > 0.012 + 0.006 * h or worst > 0.03 + 0.03 * h:
        return None
    out = []
    for al in ANGLES:
        m0 = 2 * rb / (N * np.cos(np.radians(al)))
        rim = ra / (N / 2 + (1 if not w["inner"] else -1))                     # a gear that was scaled: flanks and tip say the same
        m1 = (m0 + rim) / 2 if abs(rim - m0) < 0.002 * m0 else m0
        m1 = next(round(m1, d) for d in (1, 2, 3, 4) if abs(round(m1, d) - m1) < 5e-4 * m1 or d == 4)
        for m, plain in [(m, 0.0) for m in MODULES] + [(25.4 / q, 0.4) for q in PITCHES] + [(m1, 1.0)]:
            off = abs(m - m0) / m
            if off > 0.012:
                continue
            add = ((ra - rf) if not w["inner"] else (rf - ra)) / m             # tooth depth in modules
            x = ra / m - N / 2 - 1 if not w["inner"] else ra / m - N / 2 + 1
            if not 1.6 < add < 3.0 or abs(x) > 1.1:
                continue
            x = 0.0 if abs(x) < 0.12 else round(float(x), 2)
            full = np.pi / (2 * N) + 2 * x * np.tan(np.radians(al)) / N + inv(np.radians(al))
            play = (full - b) * m * N * (1 if not w["inner"] else -1)          # along the pitch circle, for both flanks of a tooth
            if not -0.15 * m < play < 0.35 * m:
                continue
            out.append((300 * off + plain + 0.8 * ANGLES.index(al) ** 0.7 + 2.0 * abs(x) + abs(add - 2.25) + 1.5 * abs(play) / m, m, al, x, play))
    if not out:
        return None
    _, m, al, x, play = min(out)
    dp = 25.4 / m
    return dict(kind="gear", module=round(float(m), 5), teeth=N, angle=al, shift=x, play=round(float(play), 3), base=round(float(rb), 5), half=float(b), plain=bool(m in MODULES),
                note="%s, %d teeth, %g°" % ("module %g" % round(m, 3) if m in MODULES or abs(dp - round(dp)) > 0.01 else "DP %d" % round(dp), N, al))


def pulley(w, S):
    """The belt this wheel is made for, or None"""
    N, od, deep = w["n"], 2 * w["tip"], w["tip"] - w["root"]
    r = np.hypot(*S.T)
    y = S[np.abs(r - (w["tip"] - 0.12 * deep)).argsort()[:6], 1]
    wide = 2 * np.abs(y).mean()
    got = []
    for name, (p, line, h, b) in BELTS.items():
        if name in CURVED:
            k, c, d = CURVED[name]
            want = c * N ** d / (k + N ** d) * N
        else:
            want = 2 * (N * p / (2 * np.pi) - line)
        a, q, z = abs(od - want), abs(deep - h) / h, abs(wide - b) / b
        if a < 0.05 * p + 0.004 * od + 0.05 and q < 0.35 and z < 0.35:
            got.append((a / p + q + 0.5 * z, name))
    if not got:
        return None
    name = min(got)[1]
    return dict(kind="pulley", belt=name, pitch=BELTS[name][0], teeth=N, note="%s belt, %d teeth" % (name, N))


def sprocket(w, S):
    """The chain this wheel is made for, or None"""
    from .segment import fit_circle
    N = w["n"]
    deep = S[np.hypot(*S.T) < w["root"] + 0.25 * (w["tip"] - w["root"])]
    f = fit_circle(deep) if len(deep) > 7 else None
    if f is None or f[2] > 0.06:
        return None
    got = []
    for name, (p, d) in CHAINS.items():
        pd = p / np.sin(np.pi / N)
        a, b = (pd - d - 2 * w["root"]) / p, f[1] / d - 0.505                  # printed ones have some play
        if -0.04 < a < 0.14 and -0.02 < b < 0.11 and w["tip"] > pd / 2:
            a, b = abs(a - 0.03), abs(b - 0.02)
            got.append((a + b, name))
    if not got:
        return None
    name = min(got)[1]
    return dict(kind="sprocket", chain=name, pitch=CHAINS[name][0], teeth=N, note="%s chain, %d teeth" % (name, N))


def kind(w, S):
    gear = involute(w, S)
    if gear and gear["plain"] and not gear["shift"]:
        return gear
    got = None if w["inner"] else sprocket(w, S) or pulley(w, S)
    if got or gear:                               # curved flanks of other wheels can pass for involutes with odd numbers
        return got or gear
    spline = not w["inner"] and w["n"] in (21, 23, 24, 25) and 4.5 < 2 * w["tip"] < 6.5 or w["inner"] and w["n"] in (21, 23, 24, 25) and 4.5 < 2 * w["root"] < 6.6
    return dict(kind="spline" if spline else "teeth", teeth=w["n"], note="%d teeth%s" % (w["n"], ", as on the shaft of a servo" if spline else ""))


# ------------------------------------------------------------------ where the wheels of a part are

def wheels(m, until=9e9):
    """The toothed stretches of a part: [dict(a, z0, z1, n, c, tip, root, phase, twist, ...)]"""
    b = air.solid_of(m)
    flat = np.round(m.N * np.sign(m.N[np.arange(len(m.N)), np.abs(m.N).argmax(1)])[:, None], 4)
    U, idx = np.unique(flat, axis=0, return_inverse=True)
    ds = [U[k] / np.linalg.norm(U[k]) for k in np.argsort(-np.bincount(idx.reshape(-1), m.area))[:3]]
    for d in ways(m, 3):
        if not any(abs(d @ q) > 0.9999 for q in ds):
            ds.append(d)
    best = []
    for a in ds:
        a = np.asarray(a, float) * np.sign(a[np.abs(a).argmax()])
        u, v = frame(a)
        t = b.transform(np.c_[np.array([u, v, a]), np.zeros(3)].astype(float))
        lo, hi = t.bounding_box()[2], t.bounding_box()[5]
        zs = lo + (hi - lo) * (np.arange(25) + 0.5) / 25
        look = lambda z: [w for w in (teeth(np.asarray(p, float)) for p in t.slice(float(z)).to_polygons()) if w]
        if not any(look(lo + f * (hi - lo)) for f in (0.07, 0.23, 0.41, 0.59, 0.77, 0.93)):
            continue
        # (where the ends of the teeth are bevelled, tip and root both draw back a little there)
        same = lambda w, q: w["n"] == q["n"] and w["inner"] == q["inner"] and abs(w["tip"] - q["tip"]) + abs(w["root"] - q["root"]) < 0.12 * w["tip"] and np.hypot(*(w["c"] - q["c"])) < 0.1
        runs = []
        for i, z in enumerate(zs):
            if time.time() > until:
                break
            for w in look(z):
                r = next((r for r in runs if r[-1][0] == i - 1 and same(w, r[-1][2])), None)
                if r:
                    r.append((i, z, w))
                else:
                    runs.append([(i, z, w)])
        got = []
        for r in runs:
            tips = np.array([q[2]["tip"] for q in r])
            most = np.median(tips)
            if (np.abs(tips - most) < 0.02 + 0.002 * most).mean() < 0.4:       # a cone: a bevel gear is something else
                continue
            i, j, at = r[0][0], r[-1][0], r[int(np.argmin(np.abs(tips - most) + 1e-4 * np.abs(np.arange(len(r)) - len(r) / 2)))]
            w = at[2]

            def end(good, bad):
                for _ in range(12):
                    z = (good + bad) / 2
                    good, bad = (z, bad) if any(same(q, w) for q in look(z)) else (good, z)
                return good
            z0 = lo if i == 0 else end(zs[i], zs[i - 1])
            z1 = hi if j == len(zs) - 1 else end(zs[j], zs[j + 1])
            step = 2 * np.pi / w["n"]
            z, f = np.array([q[1] for q in r]), np.unwrap(np.array([q[2]["phase"] for q in r]) / step * 2 * np.pi) / (2 * np.pi) * step
            twist = 0.0
            if len(z) > 2:
                k, c0 = np.polyfit(z, f, 1)
                if np.abs(np.polyval([k, c0], z) - f).max() < 0.02 * step + 0.02 / w["tip"]:
                    twist = float(k) if abs(k) * (z1 - z0) > 0.01 * step else 0.0
                elif np.ptp(f) > 0.05 * step:
                    twist = None                  # turns one way and back again, or jumps
            rows = [(q[1], q[2]["tip"], q[2]["root"]) for q in r]
            rows += [(z, q["tip"], q["root"]) for z in (z0 + 0.004, z1 - 0.004) for q in look(z)
                     if q["n"] == w["n"] and q["inner"] == w["inner"] and np.hypot(*(q["c"] - w["c"])) < 0.1]
            rows = np.array(sorted(rows))
            shaped = None
            if np.ptp(rows[:, 2]) < 0.01 + 0.03 * np.ptp(rows[:, 1]) and np.ptp(rows[:, 1]) > 0.05:
                shaped = profile(m, np.array(w["c"]), u, v, a, w)              # the blank was turned to a shape before the teeth were cut
                for k, (z, far) in enumerate(((z0, lo), (z1, hi))):            # and there the cut runs out into the open
                    P = [np.hypot(*(np.asarray(p, float) - w["c"]).T).max() for p in t.slice(float((z + far) / 2)).to_polygons()] if abs(z - far) > 1e-6 else []
                    if P and not w["inner"] and max(P) < w["root"] + 0.02:
                        z0, z1 = (far, z1) if k == 0 else (z0, far)
            low = min([q[2]["root"] for q in r] + [q["root"] for z in (z0 + 0.004, z1 - 0.004) for q in look(z)
                                                             if q["n"] == w["n"] and q["inner"] == w["inner"] and np.hypot(*(q["c"] - w["c"])) < 0.1])
            got.append(dict(w, low=low, shaped=shaped, a=a, u=u, v=v, z0=float(z0), z1=float(z1), mid=float(at[1]), twist=twist))
        got = [w for w in got if w["twist"] is not None and w["z1"] - w["z0"] > 0.3]
        if got and (not best or sum(w["z1"] - w["z0"] for w in got) > sum(w["z1"] - w["z0"] for w in best)):
            best = got
        if best:
            break
    return best


# ------------------------------------------------------------------ the features

def cut_outline(w, S, err):
    """The outline of a space as lines, arcs and splines, reaching a little beyond the blank -> Loop about the origin"""
    from . import loops as L
    out = -1 if w["inner"] else 1
    r = np.hypot(*S.T)
    keep = r < w["tip"] - 0.002 - 1.1 * w["sag"] if not w["inner"] else r > w["tip"] + 0.004      # without the crests, which are on the blank
    i = np.nonzero(keep)[0]
    S = S[max(i[0] - 1, 0):i[-1] + 2]
    E = L.plainest(S, err, False)
    if not E:
        return None
    a, b = E[0]["a"] if "a" in E[0] else E[0]["pts"][0], E[-1]["b"] if "b" in E[-1] else E[-1]["pts"][-1]
    over = w["tip"] + out * (0.25 * abs(w["tip"] - w["root"]) + 0.1)
    half = max(abs(np.arctan2(a[1], a[0])), abs(np.arctan2(b[1], b[0])))
    far = over / np.cos(half) if out > 0 else over * np.cos(half)
    end = lambda s: far * np.array([np.cos(half), s * np.sin(half)])
    p, q = end(-1), end(1)
    for e in E:                                   # the ends of an arc lie on its circle, exactly
        if e["t"] == "arc":
            h = (np.asarray(e["b"], float) - e["a"]) / 2
            l = np.hypot(*h)
            e["r"] = max(e["r"], l)
            n = np.array([-h[1], h[0]]) / max(l, 1e-12)
            m = (np.asarray(e["a"], float) + e["b"]) / 2
            e["c"] = m + n * np.sign((e["c"] - m) @ n or 1) * np.sqrt(max(e["r"] ** 2 - l * l, 0))
    E += [dict(t="line", a=np.array(b), b=q), dict(t="line", a=q, b=p), dict(t="line", a=p, b=np.array(a))]
    g = L.Loop(E, np.vstack([S, [q, p]]))
    if g.area < 0:
        g = L.Loop([flip(e) for e in E[::-1]], g.raw[::-1])
    return g.tidy()


def flip(e):
    e = dict(e)
    if e["t"] == "spline":
        e["pts"] = np.asarray(e["pts"])[::-1]
    elif "a" in e:
        e["a"], e["b"] = e["b"], e["a"]
        if "ccw" in e:
            e["ccw"] = not e["ccw"]
    return e


def turned(g, t, c):
    """The outline turned about the origin and moved to c"""
    from . import loops as L
    R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    put = lambda p: np.asarray(p, float) @ R + c
    return L.Loop([{k: put(v) if k in ("a", "b", "c", "pts") else v for k, v in e.items()} for e in g.ents], put(g.raw))


NAMES = dict(gear=("Tooth Space", "Gear Teeth"), pulley=("Belt Groove", "Belt Grooves"), sprocket=("Roller Seat", "Sprocket Teeth"),
             spline=("Spline Groove", "Spline"), teeth=("Tooth Space", "Teeth"))


def middle(w):
    return np.array([0.0 if abs(x) < 0.004 else round(float(x), 3) if abs(x - round(float(x), 2)) < 0.004 else float(x) for x in w["c"]])


def features(w):
    """One space cut out of the blank and the pattern that repeats it, or None"""
    S = space(w)
    if S is None:
        return None
    what = kind(w, S)
    g = cut_outline(w, S, min(0.012, 0.01 + 0.002 * abs(w["tip"] - w["root"])))
    if g is None:
        return None
    a, u, v, h, c = w["a"], w["u"], w["v"], w["z1"] - w["z0"], middle(w)
    plane = dict(n=a.tolist(), u=u.tolist(), v=v.tolist(), o=(a * w["z0"]).tolist(), offset=round(w["z0"], 7))
    turn = w["phase"] + np.pi / w["n"] + w["twist"] * (w["z0"] - w["mid"])
    cut = dict(type="extrude", op="cut", plane=plane, loops=[turned(g, turn, c)], dir=1, distance=round(h, 5), body=0, piece=0, wheel=what)
    if w["twist"]:
        deg = float(np.degrees(w["twist"] * h))
        cut.update(type="twist", angle=round(deg, 1) if abs(deg - round(deg, 1)) < 0.06 else round(deg, 3), center=(c[0] * u + c[1] * v + a * w["z0"]).tolist())
        if what["kind"] == "gear":
            what["helix"] = round(float(np.degrees(np.arctan(abs(w["twist"]) * what["module"] * what["teeth"] / 2))), 1)
            what["note"] += ", helix %g°" % what["helix"]
    ring = dict(type="pattern_circ", axis=a.tolist(), point=(c[0] * u + c[1] * v).tolist(), count=w["n"], op="pattern", of=[cut], body=0, piece=0)
    cut["name"], ring["name"] = NAMES[what["kind"]]
    y = S[np.abs(np.hypot(*S.T) - (w["tip"] + w["root"]) / 2).argsort()[:4], 1]
    if what["kind"] == "teeth" and not w["inner"] and np.abs(y).mean() < 0.35 * np.pi * w["tip"] / w["n"]:       # narrow: grooves for the fingers or for looks
        cut["name"], ring["name"] = "Flute", "Flutes"
        what["note"] = "%d flutes" % w["n"]
    trace("wheel", what["note"], "tip %.3f root %.3f from %.2f to %.2f" % (w["tip"], w["root"], w["z0"], w["z1"]), "twist", w["twist"])
    return [cut, ring]


def profile(m, c, u, v, a, w):
    """The outline of the blank seen from the side: how far out the corners of the mesh reach at every height -> [(height, radius)]"""
    X = m.V @ np.c_[u, v] - c
    z, r = m.V @ a, np.hypot(*X.T)
    k = np.round(z, 3)
    out = []
    for h in np.unique(k):
        q = r[k == h]
        out.append((h, q.min() if w["inner"] else q.max()))
    out = np.array(out)
    out = out[out[:, 1] < w["root"] + 0.5] if w["inner"] else out[out[:, 1] > w["root"] - 0.5]
    # points of the flanks lie below the line of the crests: only what reaches out as far as its neighbours counts
    keep = np.ones(len(out), bool)
    way = -1 if w["inner"] else 1
    for _ in range(6):
        Q = out[keep]
        if len(Q) < 3:
            break
        mid = Q[:-2, 1] + (Q[2:, 1] - Q[:-2, 1]) * (Q[1:-1, 0] - Q[:-2, 0]) / np.maximum(Q[2:, 0] - Q[:-2, 0], 1e-9)
        bad = np.r_[False, way * (mid - Q[1:-1, 1]) > 0.02, False]
        if not bad.any():
            break
        keep[np.nonzero(keep)[0][bad]] = False
    return out[keep]


def filled(m, ws, tol):
    """The part with the spaces between the teeth filled up: what the wheel was cut from. The ring with the teeth is made
    anew as a whole, so that its rim does not come in two kinds of triangles."""
    import manifold3d as md
    from .loops import simplify_open
    b = air.solid_of(m)
    for w in ws:
        r = round(w["tip"], 2) if abs(w["tip"] - round(w["tip"], 2)) < 0.004 else w["tip"]
        n, h, wall = 360, w["z1"] - w["z0"], w["root"] + 0.05 if w["inner"] else w["low"] - 0.05
        rim = np.array([[r, 0.0], [r, h]])
        if w["shaped"] is not None and len(w["shaped"]) > 1:
            z = np.unique(np.r_[0.0, h, np.clip(w["shaped"][:, 0] - w["z0"], 0, h)])
            rim = simplify_open(np.c_[np.interp(z, w["shaped"][:, 0] - w["z0"], w["shaped"][:, 1]), z], 0.002)
            rim[:, 0] = np.minimum(rim[:, 0], wall - 1e-4) if w["inner"] else np.maximum(rim[:, 0], wall + 1e-4)
            n = 180
        side = np.vstack([[wall, 0], rim, [wall, h]])
        ring = md.Manifold.revolve(md.CrossSection([side if area2(side) > 0 else side[::-1]]), n)
        c = middle(w)
        at = np.c_[w["u"], w["v"], w["a"], c[0] * w["u"] + c[1] * w["v"] + w["a"] * w["z0"]].astype(float)
        far = 1.5 * w["tip"] + 1
        room = md.Manifold.cylinder(h, far, far, 64) - md.Manifold.cylinder(h + 2, wall, wall, n).translate((0, 0, -1))
        b = b + ring.transform(at) if w["inner"] else (b - room.transform(at)) + ring.transform(at)
    return air.mesh_of(b, tol)


def told(m, tol):
    """A part with toothed wheels -> (what it was before the teeth were cut, the features that cut them), or None"""
    ws = wheels(m, time.time() + 40)
    got = [(w, fs) for w, fs in ((w, features(w)) for w in ws) if fs]
    if not got:
        return None
    blank = filled(m, [w for w, _ in got], tol)
    return (blank, [f for _, fs in got for f in fs]) if blank is not None else None


def standard(m):
    """Is one of its wheels a gear, a belt pulley, a sprocket or a servo spline?"""
    for w in wheels(m, time.time() + 20):
        S = space(w)
        if S is not None and kind(w, S)["kind"] != "teeth":
            return True
    return False


def likely(m):
    try:
        return bool(wheels(m, time.time() + 20))
    except (ValueError, RuntimeError, IndexError, FloatingPointError, np.linalg.LinAlgError):
        return False
