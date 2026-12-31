"""Recover opposing drilled seats from a faceted opening and a buried round pad."""
import numpy as np
from .constrain import plan


def seats(features, mesh):
    if any("of" in f for f in features):
        return features
    for i, pad in enumerate(features):
        if (pad["type"] != "extrude" or pad["op"] != "join" or pad.get("dir") != 1
                or pad.get("taper") or "until" in pad):
            continue
        c = pad["sketch"]["curves"]
        if len(c) != 1 or c[0]["t"] != "circle":
            continue
        radius = c[0]["r"]
        center = np.asarray(pad["sketch"]["points"][c[0]["c"]])
        pl = pad["plane"]
        axis = np.asarray(pl["n"])
        uv = np.array([pl["u"],pl["v"]])
        for j,base in enumerate(features[:i]):
            if (base["type"] != "extrude" or base["op"] not in ("new","join")
                    or base.get("dir") != 1 or "until" in base or base.get("taper")
                    or any(not np.allclose(base["plane"][k],pl[k]) for k in ("u","v","n"))):
                continue
            lo = base["plane"]["offset"]
            hi = lo+base["distance"]
            depths = pl["offset"]-lo, hi-pl["offset"]-pad["distance"]
            if min(depths) < .1 or not all(np.allclose(p["o"],axis*p["offset"]) for p in (pl,base["plane"])):
                continue
            s = base["sketch"]
            if (s.get("offsets") or s.get("hole_points") or len(s["curves"])!=len(s["points"])
                    or any(e["t"]!="line" or e["a"]!=k for k,e in enumerate(s["curves"]))
                    or any(d["t"] not in ("x","y") for d in s["dims"])
                    or any(c["t"] not in ("horizontal","vertical") for c in s["constraints"])):
                continue
            pts = np.array(s["points"])
            ring = np.flatnonzero(abs(np.linalg.norm(pts-center,axis=1)-radius)<.012)
            if len(ring)<12 or ring[0]==0 or not np.all(np.diff(ring)==1):
                continue
            if any(s["curves"][k]["b"]!=b for k,b in zip(ring,np.roll(ring,-1))):
                continue
            delta = pts[ring]-center
            angles = np.unwrap(np.arctan2(*delta.T[::-1]))
            if np.ptp(angles)<5.6 or np.any(np.diff(angles)>=0):
                continue
            if any(e.get("host")==i for f in features for e in f.get("edges",[])):
                continue
            for k,bev in enumerate(features[i+1:],i+1):
                if (bev["type"]!="chamfer" or len(bev["edges"])!=2 or bev["size"]!=bev["size2"]
                        or any(e.get("host")!=j for e in bev["edges"])):
                    continue
                edges = np.array([e["p"] for e in bev["edges"]])
                if (not np.allclose(sorted(edges@axis),[lo,hi],atol=.02,rtol=0)
                        or np.max(abs(np.linalg.norm(edges@uv.T-center,axis=1)-radius))>.03):
                    continue
                # Confirm both mouth rings, shoulders, blind ends and drill tips in the STL.
                V = mesh.V
                R = np.linalg.norm(V@uv.T-center,axis=1)
                z = V@axis
                near = R<.02
                if not np.any(near):
                    continue
                center3 = V[near][np.argmin(abs(z[near]-pl["offset"]))]@uv.T
                R = np.linalg.norm(V@uv.T-center3,axis=1)
                holes = []
                for end,sign,depth in zip((lo,hi),(1,-1),depths):
                    h = (z-end)*sign
                    tip = depth+radius/np.tan(np.deg2rad(59))
                    if not np.any(near & (abs(h-tip)<.012)):
                        break
                    w = bev["size"]
                    if any(np.count_nonzero((abs(h-t)<.012)&(abs(R-r)<.012))<10
                           for t,r in ((0,radius+w),(w,radius),(depth,radius))):
                        break
                    n = sign*axis
                    p = center3@uv+end*axis
                    plane = dict(n=n.tolist(),u=pl["u"],v=(sign*uv[1]).tolist(),
                                 o=(end*axis).tolist(),offset=end*sign)
                    holes.append(dict(type="hole",op="cut",kind="countersink",depth=depth,
                        through=False,through_all=False,diameter=2*radius,cs_angle=90.,
                        cs_diameter=2*(radius+w),tip_angle=118.,body=base["body"],
                        points=[p.tolist()],dir=n.tolist(),name="Countersunk hole",plane=plane,
                        sketch=plan([],np.array([[center3[0],sign*center3[1]]]))))
                if len(holes)!=2:
                    continue
                keep = [a for a in range(len(pts)) if a not in ring]
                ids = {a:b for b,a in enumerate(keep)}
                if any(s["curves"][a]["b"] not in ids for a in keep):
                    continue
                if any(d["q"] is not None and (d["p"] in ids)!=(d["q"] in ids) for d in s["dims"]):
                    continue
                solid = dict(s,points=pts[keep].tolist(),
                    curves=[dict(s["curves"][a],a=ids[a],b=ids[s["curves"][a]["b"]]) for a in keep],
                    constraints=[dict(c,line=ids[c["line"]]) for c in s["constraints"] if c["line"] in ids],
                    dims=[dict(d,p=ids[d["p"]],q=ids.get(d["q"])) for d in s["dims"] if d["p"] in ids])
                out = list(features)
                out[j] = dict(base,sketch=solid)
                out[i],out[k] = dict(holes[0],id=i),dict(holes[1],id=k)
                return out
    return features


def extend_slopes(features, mesh):
    """Find the common axial span of two opposing 45 degree walls of a relief."""
    if any("of" in f for f in features):
        return features
    for i,f in enumerate(features):
        if (f["type"]!="extrude" or f["op"]!="cut" or f.get("dir")!=1
                or "until" in f or f.get("taper") or f["distance"]<1):
            continue
        s,pl=f["sketch"],f["plane"]
        if any(e["t"]!="line" for e in s["curves"]):
            continue
        P=np.asarray(s["points"])
        axis=np.asarray(pl["n"])
        basis=np.array([pl["u"],pl["v"]])
        walls=[]
        for e in s["curves"]:
            if e.get("construction"):
                continue
            a,b=P[e["a"]],P[e["b"]]
            t=b-a
            if min(abs(t))<.5 or abs(abs(t[0])-abs(t[1]))>.005:
                continue
            t=t/np.linalg.norm(t)
            normal=np.array([-t[1],t[0]])@basis
            ids=np.flatnonzero(mesh.N@normal>.999999)
            if not len(ids):
                continue
            V=mesh.V[mesh.F[ids]]-pl["o"]-a@basis
            along=V@(t@basis)
            use=(np.max(abs(V@normal),axis=1)<.01)&(along.min(1)>-.2)&(along.max(1)<np.linalg.norm(b-a)+.2)
            if not use.any():
                continue
            z=V[use]@axis
            intervals=np.sort(z,axis=1)[:,[0,-1]]
            intervals=intervals[intervals[:,0].argsort()]
            if np.any(intervals[1:,0]>np.maximum.accumulate(intervals[:-1,1])+.02):
                continue
            walls.append((normal,z.min(),z.max()))
        if len(walls)!=2 or abs(walls[0][0]@walls[1][0])>.001:
            continue
        low,high=np.asarray([w[1:] for w in walls]).T
        if max(np.ptp(low),np.ptp(high))>.02 or low.max()>-.05 or high.min()<f["distance"]+.05:
            continue
        lo,hi=low.max(),high.min()
        if hi-lo>2*f["distance"]:
            continue
        # A fillet at the old cutoff can be an artifact. Remove it only if all
        # witnesses lie on the two measured flats where the cut now continues.
        out=list(features)
        plane=dict(pl,o=(np.asarray(pl["o"])+lo*axis).tolist(),offset=float(pl["offset"]+lo))
        out[i]=dict(f,plane=plane,distance=float(hi-lo),on_face=False)
        last=out[-1]
        if (last["type"]=="fillet" and last.get("size",1)<.5 and len(last["edges"])==2
                and all(e.get("host") is None for e in last["edges"])):
            from .verify import closest
            samples=np.array([q for e in last["edges"] for q in [e["p"],*e.get("along",[])]])
            gap=f["distance"]-(samples-pl["o"])@axis
            if np.all(abs(gap)<4*last["size"]) and closest(samples,mesh)[0].max()<.03:
                out.pop()
        return out
    return features


def bridge_rims(features,mesh):
    """Trace short straight segments between two verified rim witnesses."""
    from .verify import closest
    for f in features:
        if f["type"]!="chamfer" or f.get("vertical") or f["size"]!=f["size2"] or len(f["edges"])<4:
            continue
        hosts={e.get("host") for e in f["edges"]}
        if len(hosts)!=1 or None in hosts:
            continue
        h=next(iter(hosts))
        pad=features[h]
        if pad["type"]!="extrude" or pad.get("dir")!=1 or pad.get("taper") or "until" in pad:
            continue
        s=pad["sketch"]
        if any(e["t"]!="line" or e.get("construction") for e in s["curves"]):
            continue
        end=next((i+1 for i,e in enumerate(s["curves"]) if e["b"]==0),0)
        if not 8<=end<=300 or any(e["a"]!=i or e["b"]!=(i+1)%end for i,e in enumerate(s["curves"][:end])):
            continue
        pl=pad["plane"]
        axis=np.asarray(pl["n"])
        basis=np.array([pl["u"],pl["v"]])
        p=np.array(s["points"][:end])
        t=np.roll(p,-1,0)-p
        length=np.linalg.norm(t,axis=1)
        if min(length)<1e-5:
            continue
        q=(p+t/2)@basis+pl["o"]
        inward=np.c_[-t[:,1],t[:,0]]@basis/length[:,None]
        w=f["size"]
        for z,d in [(0,1),(pad["distance"],-1)]:
            rim=q+axis*z
            existing=np.array([e["p"] for e in f["edges"]])
            unit=(t@basis)/length[:,None]
            diff=existing[None,:,:]-rim[:,None,:]
            along=np.einsum("ijk,ik->ij",diff,unit)
            along=np.clip(along,-length[:,None]/2,length[:,None]/2)
            known=np.linalg.norm(diff-along[:,:,None]*unit[:,None,:],axis=2).min(1)<.04
            if known.sum()<2:
                continue
            probes=np.vstack([rim+w*(a*inward+(1-a)*axis*d) for a in (0,.5,1)])
            err=closest(probes,mesh)[0].reshape(3,end).max(0)
            supported=err<min(.08,.12*w)
            add=set()
            for start in np.flatnonzero(known):
                chain=[]
                for k in range(1,end):
                    j=(start+k)%end
                    if known[j]:
                        break
                    if length[j]>2*w:
                        chain=[]
                        break
                    chain.append(j)
                if chain and supported[chain].mean()>=.95:
                    add.update(chain)
            # A local round may interrupt the planar strip. Only span it
            # between supported shoulders when the sharp edge is absent.
            sharp=closest(rim,mesh)[0]
            for start in np.flatnonzero(known & supported):
                chain=[]
                for k in range(1,end):
                    j=(start-k)%end
                    if known[j] or length[j]>1.5*w:
                        break
                    chain.append(j)
                if (len(chain)>=3 and supported[j] and length[j]>1.5*w
                        and np.all((sharp[chain]>.25*w)&(sharp[chain]<1.5*w))
                        and np.median(err[chain])<.18*w and max(err[chain])<.65*w):
                    add.update(chain)
            f["edges"].extend(dict(p=rim[j].tolist(),host=h) for j in sorted(add))
