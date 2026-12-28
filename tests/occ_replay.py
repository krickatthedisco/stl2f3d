"""Rebuild a recognised history in OpenCascade, independently of the recogniser."""
import math
import numpy as np
from build123d import *


def P3(pl, q):
    return Vector(*(np.array(pl["o"]) + q[0] * np.array(pl["u"]) + q[1] * np.array(pl["v"])))


def wire(pl, loop):
    out = []
    for e in loop.ents:
        if e["t"] == "ellipse":
            x = np.array(pl["u"]) * e["d"][0] + np.array(pl["v"]) * e["d"][1]
            return Wire([Edge.make_ellipse(e["ra"], e["rb"], Plane(P3(pl, e["c"]), x_dir=Vector(*x), z_dir=Vector(*pl["n"])))])
        if e["t"] == "circle":
            return Wire([Edge.make_circle(e["r"], Plane(P3(pl, e["c"]), x_dir=Vector(*pl["u"]), z_dir=Vector(*pl["n"])))])
        if e["t"] == "line":
            out.append(Edge.make_line(P3(pl, e["a"]), P3(pl, e["b"])))
        elif e["t"] == "spline":
            if e.get("closed"):
                return Wire([Edge.make_spline([P3(pl, q) for q in e["pts"][:-1]], periodic=True)])
            out.append(Edge.make_spline([P3(pl, q) for q in e["pts"]]))
        else:
            from stl2f3d.loops import arc_angles
            a0, sw = arc_angles(e)
            m = e["c"] + e["r"] * np.array([math.cos(a0 + sw / 2), math.sin(a0 + sw / 2)])
            out.append(Edge.make_three_point_arc(P3(pl, e["a"]), P3(pl, m), P3(pl, e["b"])))
    return Wire(out)


def nearest(body, p, tol=0.02):
    e = min(body.edges(), key=lambda e: e.distance_to(Vector(*p)))
    d = e.distance_to(Vector(*p))
    assert d < tol, "no edge at %s (nearest %.3f away)" % (p, d)
    return e


def tangent_chain(body, edges):
    got = list(edges)
    grew = True
    while grew:
        grew = False
        for e in body.edges():
            if any(e.is_same(g) for g in got):
                continue
            for g in got:
                for i in (0, 1):
                    for j in (0, 1):
                        if (e @ i - g @ j).length < 1e-4 and abs(abs((e % i).dot(g % j)) - 1) < 1e-5:
                            got.append(e)
                            grew = True
                            break
                    else:
                        continue
                    break
                else:
                    continue
                break
    return got


def hole_tool(f, p):
    d = Vector(*f["dir"])
    r, L = f["diameter"] / 2, f["depth"] + (1 if f["through"] else 0)
    if f["through_all"]:
        L += 1000
    pl = Plane(Vector(*p), z_dir=d)
    lo = (Align.CENTER, Align.CENTER, Align.MIN)
    t = pl * Cylinder(r, L, align=lo)
    if f["kind"] == "counterbore":
        t += pl * Cylinder(f["cb_diameter"] / 2, f["cb_depth"], align=lo)
    if f["kind"] == "countersink":
        R = f["cs_diameter"] / 2
        t += pl * Cone(R, r, (R - r) / math.tan(math.radians(f["cs_angle"] / 2)), align=lo)
    if f["tip_angle"] < 179.9:
        h = r / math.tan(math.radians(f["tip_angle"] / 2))
        t += pl * Pos(0, 0, L) * Cone(r, 0, h, align=lo)
    return t


def replay(features):
    bodies = {}
    for f in features:
        b, k = bodies.get(f["body"]), f["type"]
        if k in ("fillet", "chamfer"):
            es = []
            for q in f["edges"]:
                e = nearest(b, q["p"])
                if not any(e.is_same(x) for x in es):
                    es.append(e)
            es = tangent_chain(b, es)
            if k == "fillet":
                b = b.fillet(f["size"], es)
            elif abs(f["size"] - f["size2"]) < 1e-3:
                b = b.chamfer(f["size"], None, es)
            else:
                b = b.chamfer(f["size"], f["size2"], es)
            bodies[f["body"]] = b if isinstance(b, Part) else Part() + b
            continue
        if k == "shell":
            top = [min(b.faces(), key=lambda q: q.distance_to(Vector(*p))) for p in f["open_faces"]]
            bodies[f["body"]] = Part() + offset(b, -f["thickness"], openings=top)
            continue
        if k in ("pattern_rect", "pattern_circ"):
          for src in f["of"]:
            tool, = make_tools(src)
            if k == "pattern_circ":
                ax = Axis(Vector(*f["point"]), Vector(*f["axis"]))
                mv = [tool.rotate(ax, (f["angle"] / (f["count"] - 1) if "angle" in f else 360 / f["count"]) * i) for i in range(1, f["count"])]
            else:
                D = f["directions"] + [dict(dir=[0, 0, 0], spacing=0, count=1)]
                mv = [tool.translate(Vector(*D[0]["dir"]) * i * D[0]["spacing"] + Vector(*D[1]["dir"]) * j * D[1]["spacing"])
                      for i in range(D[0]["count"]) for j in range(D[1]["count"]) if i or j]
            for t in mv:
                b = b - t if src["op"] == "cut" else b + t
            bodies[f["body"]] = b
          continue
        if k == "thread":
            continue
        if k == "coil":
            r = f["diameter"] / 2
            n = Vector(*f["axis"])
            assert f["section"]["shape"] == "circle" and abs(n.Z) == 1
            hx = Edge.make_helix(f["pitch"], f["pitch"] * f["turns"], r, lefthand=f["left_hand"])
            pr = Plane(hx @ 0, z_dir=hx % 0) * Circle(f["section"]["diameter"] / 2)
            c = sweep(pr, path=hx, is_frenet=True)
            bodies[f["body"]] = Pos(f["point"][0], f["point"][1], f["start_height"]) * Rot(0, 0, f["start_angle"]) * c
            continue
        if k == "hole":
            for p in f["points"]:
                b -= hole_tool(f, p)
            bodies[f["body"]] = b
            continue
        tools = make_tools(f)
        for i, t in enumerate(tools):
            if b is None:
                b = Part() + t
            elif f["op"] == "cut":
                b -= t
            elif i == 0 or k != "revolve":
                b += t
            else:
                b -= t
        bodies[f["body"]] = b
    return list(bodies.values())


def make_tools(f):
        k = f["type"]
        if k == "sweep":
            V3 = lambda q: Vector(*q)
            es = [Edge.make_line(V3(e["a"]), V3(e["b"])) if e["t"] == "line" else
                  Edge.make_three_point_arc(V3(e["a"]), V3(e["mid"]), V3(e["b"])) for e in f["path"]]
            w = Wire(es)
            c = Wire([Edge.make_circle(f["diameter"] / 2, Plane(V3(f["path"][0]["a"]), z_dir=es[0] % 0))])
            t = Solid.sweep(Face(c), w)
            return [t if t.volume > 0 else Solid(t.wrapped.Reversed())]
        pl = f["plane"]
        loops = f["loops"]
        tools = []
        for i, q in enumerate(loops):
            w = wire(pl, q)
            fc = Face(w)
            if k == "extrude":
                d = Vector(*pl["n"]) * (f["dir"] * f["distance"])
                if f.get("taper"):
                    t = Solid.extrude_taper(fc, d, f["taper"])
                else:
                    t = Solid.extrude(fc, d)
            elif k == "loft":
                t = Solid.make_loft([w, wire(f["plane2"], f["loops2"][i])], True)
            elif k == "revolve":
                t = Solid.revolve(fc, 360, Axis(Vector(*f["point"]), Vector(*f["axis"])))
            if t.volume < 0:
                t = Solid(t.wrapped.Reversed())
            tools.append(t)
        tools.sort(key=lambda t: -t.volume)
        return tools
