"""One-shot non-neural inference only for the high-loss Z-memory BB288 Mid-SWAP cell."""
from geometry11 import ROOT
from dual import system,score
from soft11 import belief
from midswap7 import mid_clock
from cascade import top
from rank7 import valley,mask
import numpy as np

def decide(api,z,dz,zz,pi,paths):
    # Recombine disconnected differences between physical witnesses only on difficult records.
    entries=valley(api,0,pi,paths,passes=2)
    k=max(entries,key=lambda u:entries[u].score)
    v=mask(z.n,entries[k].path)
    if not np.array_equal(z.problem.syndrome_of(v),dz) or z.problem.logical_class(v)!=k:
        raise ValueError('incompatible reduced path')
    word=zz.verify(v,k) if zz else k
    return word,v,entries

def decode(d,l):
    if d.shape!=(5184,) or l.shape!=(5472,) or d.dtype!=bool or l.dtype!=bool:raise ValueError('BB288 inputs')
    api,dz,dx,zz,xx=system(d,l,True)
    z,x=api.sectors
    D=np.r_[dz,dx] if zz else d
    p,q,_=belief(D,l,api=api)
    zs,nz=z.generate(p,dz,32)
    first,v,rows=score(z,p,dz,zs,zz)
    g=top(rows)
    row=dict(initial=first,alternated=first,final=first,projected=int(bool(zz)),gap0=g,gap1=g,
             gap_final=g,stages=0,extra=0,x_runs=0,z_runs=nz)
    if g>=25 and nz<32:return row
    w=mid_clock(api.t,l)
    xs=[]
    for j in range(3):
        side,n=x.generate(q,dx,24,j)
        xs+=side
        row['x_runs']+=n
        _,xc,_=score(x,q,dx,xs,xx)
        cond,_=w.conditional((1,xc))
        new,n=z.generate(cond,dz,48,j)
        zs+=new
        row['z_runs']+=n
        word,v,entries=score(z,cond,dz,zs,zz)
        stable=row['final']==word
        gap=top(entries)
        row.update(alternated=word,final=word,gap1=gap,gap_final=gap,stages=j+1)
        if stable and gap>=25 and n<48:return row
        q,_=w.conditional((0,v))
    soft,_,entries=score(z,p,dz,zs,zz)
    if soft==word and gap>=15 and top(entries)>=12:return row
    # Re-evaluate the clock beliefs with a different iteration horizon. Use these
    # priors to search only. A separate scoring pass sees all old and new paths.
    p2,q2,_=belief(D,l,n=56,api=api)
    side,n=x.generate(q2,dx,32,56)
    xs+=side
    row['x_runs']+=n
    _,xc,_=score(x,q2,dx,xs,xx)
    alternate,_=w.conditional((1,xc))
    for seed,pi in [(128,p),(156,p2),(157,(p2+alternate)*.5),(158,(p+cond)*.5)]:
        new,n=z.generate(pi,dz,64,seed)
        zs+=new
        row['z_runs']+=n
    # Use the common soft prior to select a witness, then update the companion
    # once and do a final ranking at a midpoint of the two probability models.
    soft,v,entries=decide(api,z,dz,zz,p,zs)
    q,_=w.conditional((0,v))
    side,n=x.generate(q,dx,32,63)
    xs+=side
    row['x_runs']+=n
    _,xc,_=score(x,q,dx,xs,xx)
    last,_=w.conditional((1,xc))
    new,n=z.generate(last,dz,64,169)
    zs+=new
    row['z_runs']+=n
    result,_,entries=decide(api,z,dz,zz,(p+last)*.5,zs)
    row.update(final=result,extra=1,gap_final=top(entries))
    return row

if __name__=='__main__':
    from geometry11 import dev
    import sys
    d,l=dev()
    for j in map(int,sys.argv[1:]):
        print(j,decode(d[j],l[j]),flush=True)
