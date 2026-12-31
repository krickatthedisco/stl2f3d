"""Peel isolated bore chains and four-wall protrusions or pockets from a solid."""
import numpy as np
from collections import defaultdict


def join_cylinder_patches(m, regs):
    """Unify adjacent inward patches on one cylinder for matching only.
    Preserve source labels so other recognition strategies see the original mesh.
    """
    from .mesh import Mesh
    ids = np.unique(m.label)
    inside = {i for i in ids if regs[i].kind == "cyl" and regs[i].sign < 0}
    if len(inside) < 2 or (m.twin < 0).any():
        return m
    left = np.repeat(m.label, 3)
    right = m.label[m.twin // 3]
    edges = np.flatnonzero((left < right) & np.isin(left, list(inside)) &
                           np.isin(right, list(inside)))
    links = defaultdict(set)
    for i, j in set(zip(left[edges], right[edges])):
        links[i].add(j)
        links[j].add(i)
    labels = np.arange(len(regs))
    tol = min(.01, max(.001, m.diag * 2e-5))
    for root in sorted(links):
        if labels[root] != root:
            continue
        s = regs[root].surf
        pending = [root]
        while pending:
            for j in links[pending.pop()]:
                if j <= root or labels[j] != j:
                    continue
                t = regs[j].surf
                # Test against the root to prevent cumulative drift across a chain.
                if (abs(t.r - s.r) > tol or abs(t.a @ s.a) < .999999 or
                        np.linalg.norm(np.cross(t.c - s.c, s.a)) > tol):
                    continue
                pts = m.V[np.unique(m.F[m.label == j])]
                if np.max(abs(np.linalg.norm(np.cross(pts - s.c, s.a), axis=1) - s.r)) > tol:
                    continue
                labels[j] = root
                pending.append(j)
    if np.array_equal(labels[ids], ids):
        return m
    return Mesh(m.V, m.F, labels[m.label])


class FaceGraph:
    def __init__(self, m, regs):
        from .recognize import inner_loops
        labels = m.label
        self.neighbors = defaultdict(dict)
        self.dihedral = {}
        self.rims = {}
        self.prisms = []
        self.kind = {int(i): regs[i].surf.kind for i in np.unique(labels)}
        twin = m.twin
        if (twin < 0).any():
            return
        h = np.flatnonzero(np.repeat(labels,3) != labels[twin//3])
        # Directed boundary halfedges retain both the ordering and source triangles.
        # Positive angles denote convex edges on outward-oriented solids.
        left, right = m.N[h//3], m.N[twin[h]//3]
        v = m.F.ravel()
        edge = m.V[v[twin[h]]] - m.V[v[h]]
        edge /= np.maximum(np.linalg.norm(edge, axis=1, keepdims=True), 1e-30)
        angles = np.arctan2(np.sum(np.cross(left, right)*edge, axis=1),
                            np.sum(left*right, axis=1))
        for e,angle in zip(h,angles):
            self.dihedral[int(e)] = float(angle)
            i,j = int(labels[e//3]),int(labels[twin[e]//3])
            self.neighbors[i].setdefault(j, []).append(e)

        for host,ring in inner_loops(m,regs):
            if self.kind[host]!='plane':
                continue
            walls=set(map(int,labels[twin[ring]//3]))
            if len(walls)==4 and all(abs(abs(self.dihedral[e])-np.pi/2)<1e-3 for e in ring) and all(self.kind[w]=='plane' for w in walls):
                # Four perpendicular walls, each bounded by the same planar end.
                n=regs[host].surf.n
                ends=set().union(*(self.neighbors[w] for w in walls))-walls-{host}
                if len(ends)==1:
                    end=ends.pop()
                    if (self.kind[end]=='plane' and set(self.neighbors[end])==walls
                        and abs(regs[end].surf.n@n)>0.999998
                        and all(len(self.neighbors[w])==4 and abs(regs[w].surf.n@n)<1e-5 for w in walls)
                        and all(set(self.neighbors[host][w])<=set(ring) for w in walls)):
                        self.prisms.append((sorted(walls)+[end],[(host,-1,ring)]))
            if len(ring)<6 or len(walls)!=1:
                continue
            wall = int(labels[twin[ring[0]]//3])
            if set(ring)==set(self.neighbors[host][wall]):
                self.rims[host,wall]=ring

    def templates(self):
        seen=set()
        for entry in self.rims:
            prev,i=entry
            path=[]
            rims=[entry]
            while i not in path and len(path)<4:
                path.append(i)
                onward=set(self.neighbors[i])-{prev}
                if not onward:
                    break
                if len(onward)!=1:
                    path=[]
                    break
                j=onward.pop()
                if (j,i) in self.rims:
                    rims.append((j,i))
                    break
                prev,i=i,j
            else:
                continue
            if not path or tuple(sorted(path)) in seen:
                continue
            kinds=tuple(self.kind[v] for v in path)
            for order in (kinds,kinds[::-1]) if len(rims)==2 else (kinds,):
                core=order if len(rims)==2 else order[:-1]
                if len(rims)==1 and order[-1] not in ('plane','cone'):
                    continue
                if core in [('cyl',),('cone','cyl'),('cyl','plane','cyl')]:
                    seen.add(tuple(sorted(path)))
                    yield path,[(a,b,self.rims[a,b]) for a,b in rims]
                    break


def on_a_seat(graph,regs,rims):
    """A bore that ends on the floor of a wider one round the same axis is half of a counterbore.
    The wider one has no flat mouth here, or the two would have matched together: leave both to the search."""
    for host,wall,_ in rims:
        a=regs[wall].surf
        around=[regs[i] for i in set(graph.neighbors[host])-{wall}]
        if around and graph.kind[wall]=='cyl' and all(
                r.kind=='cyl' and r.sign<0 and r.surf.r>a.r and abs(r.surf.a@a.a)>.999999
                and np.linalg.norm(np.cross(r.surf.c-a.c,a.a))<.01 for r in around):
            return True
    return False


def peel(rec,m,regs):
    from .recognize import Builder, Piece, Region, coaxial
    original = m
    m = join_cylinder_patches(m, regs)
    stack=[]
    # Bound graph rebuilds on perforated sheets. split handles the remainder.
    for _ in range(16):
        graph=FaceGraph(m,regs)
        for path,rims in sorted(graph.templates(),key=lambda x:-len(x[0]))+graph.prisms:
            mask=np.isin(m.label,path)
            if mask.all() or rims[0][1]!=-1 and on_a_seat(graph,regs,rims):
                continue
            plug=Builder(m,np.flatnonzero(mask))
            local=list(regs)
            for host,wall,ring in rims:
                reg=Region(regs[host].surf,None)
                reg.iface=host
                reg.sign=regs[host].sign
                reg.area=float(m.area[m.label==host].sum())
                plug.cap(m.F.ravel()[ring],reg.surf,len(local))
                local.append(reg)
            void=plug.mesh()
            if abs(void.volume)<1e-9 or (void.twin<0).any() or void.components().max()!=0:
                continue
            cut=void.volume<0
            tool=void.flipped() if cut else void
            piece=Piece(tool,local,'cut' if cut else 'join')
            if rims[0][1]==-1:
                from .recognize import SlabPlan
                plan=SlabPlan(piece,regs[rims[0][0]].surf.n,rec.tol)
                if plan.bad or plan.edges:
                    continue
                fs=rec.extrudes(plan)
                if len(fs)!=1 or fs[0]['type']!='extrude' or not rec.fits(piece,fs,0.01):
                    continue
            else:
                axis=coaxial(tool,local)
                if not cut or axis is None or any(regs[i].kind == "cyl" and regs[i].sign > 0 for i in path):
                    continue
                fs=rec.hole(piece,*axis)
            if not fs or len(fs)!=1:
                continue
            base=Builder(m,np.flatnonzero(~mask))
            for host,wall,ring in rims:
                base.cap(m.F.ravel()[ring][::-1],regs[host].surf,host)
            healed=base.mesh()
            if ((healed.twin<0).any() or healed.components().max()!=0 or
                healed.volume<=0 or
                abs(healed.volume-m.volume+void.volume)>max(1e-6,tool.volume*1e-6)):
                continue
            rec.pieces+=1
            fs[0]['piece']=rec.pieces
            stack.append(fs[0])
            rec.log('graph peel %s %s' % (fs[0].get('kind',fs[0]['op']),path))
            m=healed
            break
        else:
            break
    return (m if stack else original), stack[::-1]
