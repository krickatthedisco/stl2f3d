import sys,time,json,os
sys.path[:0]=['.','tests']
import make_parts, numpy as np
from build123d import Vector
exact=[f.__name__ for f in make_parts.PARTS if f.__name__ not in ('spring','tilted','pipe')]
from stl2f3d.mesh import load
from stl2f3d.recognize import Recognizer
from stl2f3d.convert import dress_up_last
from occ_replay import replay
for n in sys.argv[1:]:
    ref=getattr(make_parts,n)()
    m,_=load(f"tests/parts/{n}.stl"); t=time.time(); R=Recognizer(m); F=dress_up_last(R.run()); dt=time.time()-t
    try:
        B0=B=replay(F); V=sum(b.volume for b in B)
        lim=6e-3 if n=="spring" else 1e-3  # the reference sweep itself is 0.3% off pi*r^2*L
        # distance from original STL points to the rebuilt surface
        rng=np.random.default_rng(0); pts=load(f"tests/parts/{n}.stl")[0].V; pts=pts[rng.choice(len(pts),min(120,len(pts)),False)]
        sh=[x for b in B0 for x in b.shells()]
        dev=max(min(x.distance_to(Vector(*q)) for x in sh) for q in pts)
        x=y=0.0
        if n in exact:
            x=(ref-B[0]).volume; y=(B[0]-ref).volume
        ok=dev<(0.15 if n=='spring' else 0.02) and abs(V-ref.volume)<lim*ref.volume and x+y<lim*ref.volume
        print("OK  " if ok else "FAIL",f"{n:12s} {len(F):2d} feats {dt:5.1f}s vol {V:.2f} true {ref.volume:.2f} missing {x:.3f} extra {y:.3f} dev {dev:.4f} unexplained {len(R.unexplained)} |",", ".join(f["name"] for f in F))
    except Exception as e: print("FAIL",n,type(e).__name__,str(e)[:300],[f["name"] for f in F])
