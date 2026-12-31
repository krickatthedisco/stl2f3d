"""The other histories offered to Fusion when the first one does not come out right."""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from stl2f3d.cli import fillet_orders
from stl2f3d.convert import attempt
from stl2f3d.mesh import load

if __name__ == "__main__":
    path = os.path.join(HERE, "parts", "side_boss.stl")
    rec = attempt(load(path)[0], path, "mm", 31.0, 0.1, None, [], "first", 0, None, lambda s: None)[0]
    kinds = [[(f["name"], sorted({c["t"] for c in f["sketch"]["curves"]})) for f in q["features"] if "sketch" in f]
             for q in rec.get("alternatives", [])]
    assert [("Extrude New Body", ["line"]), ("Extrude Join", ["circle"])] in kinds, "a round boss on a straight side is its own cylinder: %s" % kinds

    # a rounding that reaches the rounded rim of an opening has to come after it
    block = dict(type="extrude", op="new", id=1, name="Extrude New Body")
    cut = dict(type="extrude", op="cut", id=2, name="Extrude Cut")
    edge = lambda x, host: dict(p=[x, 0, 0], host=host)
    big = dict(type="fillet", size=5.5, size2=5.5, vertical=False, id=3, name="Fillet 5.5", edges=[edge(0, 1)])
    small = dict(type="fillet", size=2.0, size2=2.0, vertical=False, id=4, name="Fillet 2", edges=[edge(5, 2), edge(40, 1)])
    order = lambda r: [(f["size"], [e["host"] for e in f["edges"]]) for f in r["features"][2:]]
    ways = list(fillet_orders(dict(features=[block, cut, big, small])))
    assert ways[1][0] == "the rims of openings first" and order(ways[1][1]) == [(2.0, [2]), (5.5, [1]), (2.0, [1])], order(ways[1][1])
    small["edges"][0]["p"] = [30, 0, 0]          # far apart: other orders are likelier
    assert list(fillet_orders(dict(features=[block, cut, big, small])))[1][0] != "the rims of openings first"
    print("OK")
