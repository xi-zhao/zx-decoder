"""Instrumented copy of frozen v11. The observer only runs after its final decision."""
from sample import ROOT
import sys
sys.path.insert(0,str(ROOT.parent/'phase11'))
from policy11 import decide
from dual import system,score
from soft11 import belief
from midswap7 import mid_clock
from cascade import top
import numpy as np

def prefix(d,l,observe):
    if d.shape!=(5184,) or l.shape!=(5472,) or d.dtype!=bool or l.dtype!=bool:raise ValueError('BB288 inputs')
    api,dz,dx,zz,xx=system(d,l,True)
    z,x=api.sectors
    D=np.r_[dz,dx] if zz else d
    p,q,_=belief(D,l,api=api)
    zs,nz=z.generate(p,dz,32)
    first,v,rows=score(z,p,dz,zs,zz)
    seen=set(rows)
    def end(pi,final):
        seen.update(final)
        return observe(row,api,dz,zz,p,pi,zs,final,seen,dx,xx)
    g=top(rows)
    row=dict(initial=first,alternated=first,final=first,projected=int(bool(zz)),gap0=g,gap1=g,
             gap_final=g,stages=0,extra=0,x_runs=0,z_runs=nz)
    if g>=25 and nz<32:return end(p,rows)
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
        seen.update(entries)
        stable=row['final']==word
        gap=top(entries)
        row.update(alternated=word,final=word,gap1=gap,gap_final=gap,stages=j+1)
        if stable and gap>=25 and n<48:return end(cond,entries)
        q,_=w.conditional((0,v))
    soft,_,rescored=score(z,p,dz,zs,zz)
    if soft==word and gap>=15 and top(rescored)>=12:return end(cond,entries)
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
    seen.update(entries)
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
    return end((p+last)*.5,entries)
