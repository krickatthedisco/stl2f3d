"""Replace a buried polygonal insert with two blind pockets on opposite ends."""
import numpy as np


def pockets(features):
    # Do not break pattern references or turn a cut through an earlier body
    # into a new pocket. Only consider an initial stack of straight pads.
    if any("of" in f for f in features):
        return features
    prior = []
    for i, pad in enumerate(features):
        if (pad["type"] != "extrude" or pad.get("op") not in ("new", "join")
                or pad.get("taper") or "until" in pad or pad.get("dir") != 1):
            break
        pl = pad["plane"]
        if any(not np.allclose(pl[k], f["plane"][k], atol=1e-9, rtol=0)
               for f in prior for k in ("u", "v", "n")):
            break
        prior.append(pad)
        if not i or pad["op"] != "join":
            continue
        plug = prior[-2]
        lo, start = pl["offset"], plug["plane"]["offset"]
        hi = lo + pad["distance"]
        depths = start-lo, hi-start-plug["distance"]
        if min(depths) < .05 or any(not np.allclose(f["plane"]["o"],
                np.multiply(pl["n"], f["plane"]["offset"]), atol=1e-8, rtol=0) for f in prior):
            continue
        s, tool = pad["sketch"], plug["sketch"]
        p, q = np.array(s["points"]), np.array(tool["points"])
        n = len(q)
        j = len(p)-n
        # Independent, closed line cycles. Trimming the last cycle keeps all
        # remaining point and constraint indices stable.
        if not (3 <= n <= 12 and j >= 3 and len(tool["curves"]) == n
                and all(len(x["curves"]) == len(x["points"]) and not x.get("offsets")
                        and not x.get("hole_points") and all(e["t"] == "line" for e in x["curves"])
                        for x in (s,tool))):
            continue
        if any(e["a"] != a+k or e["b"] != a+(k+1)%n for x,a in ((s,j),(tool,0))
               for k,e in enumerate(x["curves"][a:])):
            continue
        if any(max(e["a"],e["b"]) >= j for e in s["curves"][:j]):
            continue
        ring = p[j:]
        area = lambda r: np.sum(r[:,0]*np.roll(r[:,1],-1)-r[:,1]*np.roll(r[:,0],-1))
        if area(ring) >= 0 or area(q) <= 0 or not any(
                np.linalg.norm(ring-np.roll(q[::-1], k, axis=0),axis=1).max() < .002 for k in range(n)):
            continue
        if not all(separate(f["sketch"], q) for f in prior[:-2]):
            continue
        if (any(c["t"] not in ("horizontal","vertical") for c in s["constraints"])
                or any(d["t"] not in ("x","y") or d["q"] is not None and
                       (d["p"] < j) != (d["q"] < j) for d in s["dims"])
                or any(e.get("host") == i-1 for f in features for e in f.get("edges",[]))):
            continue
        solid = dict(s, points=s["points"][:j], curves=s["curves"][:j],
                     constraints=[c for c in s["constraints"] if c["line"] < j],
                     dims=[d for d in s["dims"] if d["p"] < j])
        base = dict(pad, op=plug["op"], sketch=solid)
        top = dict(pl, offset=hi, o=np.multiply(pl["n"], hi).tolist())
        cuts = [dict(type="extrude", op="cut", body=pad["body"], name="End pocket",
                     sketch=tool, plane=plane, dir=direction, distance=depth, on_face=True)
                for plane,direction,depth in zip((pl,top),(1,-1),depths)]
        result = features[:i-1]+[base,*cuts]+features[i+1:]
        for k,f in enumerate(result):
            result[k] = dict(f, id=k)
            if "edges" in f:
                result[k]["edges"] = [dict(e, host=i-1 if e["host"] == i else e["host"]+1)
                    if e.get("host") is not None and e["host"] >= i else e for e in f["edges"]]
        return result
    return features


def separate(sketch, q):
    if any(e["t"] not in ("line","circle") for e in sketch["curves"]):
        return False
    p = np.array(sketch["points"])
    margin = max([e.get("r",0) for e in sketch["curves"]]+[0]) + .01
    return np.any((p.max(0)+margin < q.min(0)) | (p.min(0)-margin > q.max(0)))


def align_loft(f):
    """Restore corner correspondence when a straight side has split in two."""
    from .loops import Loop
    from .constrain import plan
    if f["type"] != "loft" or f.get("rails") or f.get("swing"):
        return
    sections = [f["sketch"], *(m["sketch"] for m in f.get("mids", [])), f["sketch2"]]
    counts = [len(s["points"]) for s in sections]
    if min(counts) < 3 or max(counts) != min(counts)+1:
        return
    edits = []
    for s,n in zip(sections,counts):
        if (len(s["curves"]) != n or s.get("offsets") or s.get("hole_points")
                or any(e["t"] != "line" or e["a"] != k or e["b"] != (k+1)%n
                       for k,e in enumerate(s["curves"]))):
            return
        if n == min(counts):
            continue
        p = np.array(s["points"],float)
        a,b = np.roll(p,1,0),np.roll(p,-1,0)
        d = b-a
        u = ((p-a)*d).sum(1)/np.maximum((d*d).sum(1),1e-18)
        split = np.flatnonzero((u > 0) & (u < 1) & (np.linalg.norm(p-a-u[:,None]*d,axis=1) < 1e-7))
        if len(split) != 1:
            return
        q = np.delete(p,split,axis=0)
        ref = np.asarray(sections[counts.index(min(counts))]["points"])
        q = min((np.roll(q,k,0) for k in range(len(q))),key=lambda x: np.linalg.norm(x-ref))
        loop = Loop([dict(t="line",a=x,b=y) for x,y in zip(q,np.roll(q,-1,0))],q)
        new = plan([loop])
        if not np.allclose(new["points"], q, atol=1e-6, rtol=0):
            return
        edits.append((s,new))
    for s,new in edits:
        s.update(new)
