"""Read the meshes in a .3mf (a zip with XML models) as separate bodies in mm."""
import posixpath
import re
import zipfile
import xml.etree.ElementTree as ET
import numpy as np

UNITS = {"micron": 1e-3, "millimeter": 1.0, "centimeter": 10.0, "inch": 25.4, "foot": 304.8, "meter": 1000.0}
MAX_XML = 1 << 29                                 # bytes of one model, unpacked


def _tag(e):
    return e.tag.rsplit("}", 1)[-1]


def _matrix(s, unit=1.0):
    """A transform as a matrix in millimetres; unit: that of the file it is written in"""
    if not s:
        return np.eye(4)
    v = [float(x) for x in s.split()]
    if len(v) != 12 or not np.isfinite(v).all():
        raise ValueError("a transform in the 3MF that is none")
    M = np.eye(4)
    M[:3, :3] = np.array(v[:9]).reshape(3, 3).T       # 3MF stores row vectors
    M[:3, 3] = np.array(v[9:12]) * unit
    return M


def read(path):
    """-> [(name, V, F)] in build position, millimetres."""
    models, main = {}, None
    with zipfile.ZipFile(path) as z:
        for i in z.infolist():
            if i.filename.lower().endswith(".model"):
                if i.file_size > MAX_XML:
                    raise ValueError("%s is too large" % i.filename)
                with z.open(i) as fh:             # what the directory says of its size need not be true
                    raw = fh.read(MAX_XML + 1)
                if len(raw) > MAX_XML:
                    raise ValueError("%s is too large" % i.filename)
                if re.search(rb"<!doctype", raw, re.IGNORECASE):
                    raise ValueError("unexpected DOCTYPE in " + i.filename)
                root = ET.fromstring(raw)
                name = "/" + i.filename.lstrip("/")
                objs = {}
                for e in root.iter():
                    if _tag(e) == "object":
                        objs[e.get("id")] = e
                unit = root.get("unit", "millimeter").strip().lower()
                if unit not in UNITS:
                    raise ValueError("%s is measured in %r, which is no unit of a 3MF file" % (i.filename, unit))
                models[name] = (UNITS[unit], objs, root)
                if any(_tag(e) == "build" and len(e) for e in root):
                    main = name
    if main is None:
        raise ValueError("no build plate found in the 3MF")
    out = []

    def attr(e, n):
        return next((v for k, v in e.attrib.items() if k.rsplit("}", 1)[-1] == n), None)

    def walk(model, oid, M, name, depth=0):
        if depth > 16 or model not in models or oid not in models[model][1]:      # better no part than one with something missing
            raise ValueError("the 3MF refers to an object that is not in it")
        unit, objs, _ = models[model]             # M leads to millimetres; what this file says is in its own unit
        o = objs[oid]
        name = o.get("name") or name
        if o.get("type", "model") != "model":
            return
        for c in o:
            if _tag(c) == "mesh":
                V = [(float(v.get("x")), float(v.get("y")), float(v.get("z"))) for q in c if _tag(q) == "vertices" for v in q if _tag(v) == "vertex"]
                F = [(int(t.get("v1")), int(t.get("v2")), int(t.get("v3"))) for q in c if _tag(q) == "triangles" for t in q if _tag(t) == "triangle"]
                if F and V:
                    P = np.c_[np.array(V) * unit, np.ones(len(V))] @ M.T
                    G = np.array(F)
                    if G.min() < 0 or G.max() >= len(V):
                        raise ValueError("a triangle in the 3MF refers to a point that is not there")
                    if np.linalg.det(M[:3, :3]) < 0:
                        G = G[:, ::-1]
                    out.append((name, P[:, :3], G))
            elif _tag(c) == "components":
                for k in c:
                    p = attr(k, "path")
                    walk(posixpath.normpath("/" + p.lstrip("/")) if p else model, k.get("objectid"),
                         M @ _matrix(k.get("transform"), unit), name, depth + 1)
    for e in models[main][2]:
        if _tag(e) == "build":
            for it in e:
                if _tag(it) == "item":
                    p = attr(it, "path")
                    walk(posixpath.normpath("/" + p.lstrip("/")) if p else main, it.get("objectid"), _matrix(it.get("transform"), models[main][0]), "part")
    return out
