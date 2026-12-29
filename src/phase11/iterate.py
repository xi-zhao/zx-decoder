"""Alternating conditional search for the BB288 neutral-atom memory."""
from geometry11 import ROOT,PRACTICE,dev
import numpy as np
from dataclasses import replace
from functools import lru_cache
from time import thread_time as cpu
from arena_data7 import read
from midswap7 import geometry,mid_clock,choose
from feed import EnsembleConfig
from feed.candidate_generators.ensemble import EnsembleGenerator

@lru_cache(None)
def setup():
    t=read(288)
    return t,geometry(t,0),geometry(t,1)

def generate(g,prior,det,runs,seed):
    q=g.with_priors(prior)
    c=replace(EnsembleConfig.hybrid(),max_runs=runs,votes_after_convergence=4,seed=seed)
    pool=EnsembleGenerator(q,c,threads=1).generate(det)
    paths=list({np.ascontiguousarray(z,np.int32).tobytes():np.asarray(z,np.int32) for z in pool.supports}.values())
    return paths,pool.runs_used

def step(g,pi,d,n,seed,old):
    t=cpu()
    new,runs=generate(g,pi,d,n,seed)
    t1=cpu()
    old.extend(new)
    k,y,m=choose(g,pi,d,old)
    return k,y,m,runs,t1-t,cpu()-t1

def pilot(d,l,iterations=5,verbose=False):
    t,g,h=setup()
    w=mid_clock(t,l)
    ds,aux=d[t['det0']],d[t['det1']]
    p=np.maximum(w.conditional(None)[0],np.exp(-512))
    x=p[w.nz:]
    zs,xs=[],[]
    rows=[]
    prev=None
    for i in range(iterations):
        _,xc,_,xr,xb,xf=step(h,x,aux,24,i,xs)
        adj,lx=w.conditional((1,xc))
        word,zc,num,zr,zb,zf=step(g,adj,ds,48,i,zs)
        x,lz=w.conditional((0,zc))
        same=prev is not None and np.array_equal(zc,prev)
        rows.append((word,num,xr,zr,xb,xf,zb,zf,same))
        if verbose:print(i,word,num,xr,zr,*[round(v,2) for v in [xb,xf,zb,zf]],same,flush=True)
        prev=zc
    return rows

if __name__=='__main__':
    import sys
    d,l=dev()
    setup()
    for j in range(*map(int,sys.argv[1:])):
        print('pilot',j,flush=True)
        pilot(d[j],l[j],verbose=True)
