"""Local transfer experiment on two public Mid-SWAP development sets, Z memory only.
Uses the published detector responses, and never reads true lost gate IDs or targets."""
import sys,os,time,hashlib
from pathlib import Path
import numpy as np
from dataclasses import replace
from scipy.sparse import csc_array,csr_array
from feed import DecodingProblem,EnsembleConfig,FreeEnergyConfig,FreeEnergyEstimator
from feed.candidate_generators.ensemble import EnsembleGenerator
from plan7 import ROOT
from arena_data7 import data,read,directory
from window7 import Windows

def geometry(t,a):
    d=t['det'+str(a)]
    idx,ptr=t['idx'+str(a)],t['ptr'+str(a)]
    n=len(ptr)-1
    h=csc_array((np.ones(len(idx),np.uint8),idx,ptr),shape=(len(d),n))
    obs=csr_array((0,n),dtype=np.uint8) if a else csr_array(
        ((t['labels'][None,:]>>np.arange(12)[:,None])&1).astype(np.uint8))
    return DecodingProblem.from_matrices(h,obs,.001).with_dem_stabilizers(4,coverage='paired')

def mid_clock(t,l):
    # QArena's surviving-neighbor model uses gate stripping. For a known survivor
    # before/at/after contributes 1, p10/[q(1-q)] and p00/(1-q)^2.
    loc=np.flatnonzero(l[t['meas']])
    wire=t['meas'][loc]
    valid=~l[t['other'][loc]]
    share=t['share'].copy()
    starts=np.searchsorted(wire,wire)
    counts=np.r_[0,np.cumsum(valid)]
    share[loc]*=np.where(valid,t['shift'][1],1.)*t['shift'][2]**(counts[:-1]-counts[starts])
    return Windows(dict(t,share=share),l)

def generate(g,prior,det,runs):
    q=g.with_priors(prior)
    c=replace(EnsembleConfig.hybrid(),max_runs=runs,votes_after_convergence=4)
    pool=EnsembleGenerator(q,c,threads=1).generate(det)
    paths=list({np.ascontiguousarray(s,np.int32).tobytes():np.asarray(s,np.int32) for s in pool.supports}.values())
    return paths

def choose(g,prior,det,paths):
    q=g.with_priors(prior)
    conf=FreeEnergyConfig(recombination_passes=0,margin_gate=0.,valley_cutoff=None,
                      adaptive_valleys=False,valley_max_expansions=96,valley_max_states=4096,beta=1.)
    out=FreeEnergyEstimator(q,conf).estimate_supports(paths,syndrome=det)
    if not np.array_equal(q.syndrome_of(out.correction),det):raise ValueError('physical check')
    return int(out.logical_class),out.correction.astype(bool),len(out.classes)

def run(t,g,h,d,l):
    w=mid_clock(t,l)
    det=d[t['det0']];aux=d[t['det1']]
    p,_=w.conditional(None)
    p=np.maximum(p,np.exp(-512.))
    z,x=p[:w.nz],p[w.nz:]
    paths=generate(g,z,det,24)
    before,_,_=choose(g,z,det,paths)
    side=generate(h,x,aux,24)
    _,xc,_=choose(h,x,aux,side)
    adj,_=w.conditional((1,xc))
    paths.extend(generate(g,adj,det,48))
    first,ans,classes=choose(g,adj,det,paths)
    if classes<=1:return before,first,first
    rev,_=w.conditional((0,ans))
    side.extend(generate(h,rev,aux,24))
    _,xs,_=choose(h,rev,aux,side)
    mix,_=w.conditional((1,xs))
    if np.array_equal(xs,xc):return before,first,first
    paths.extend(generate(g,mix,det,48))
    last,_,_=choose(g,mix,det,paths)
    return before,first,last

def predict(n,start,stop):
    p,_,d,l=data(n)
    t=read(n)
    begin=time.process_time()
    g,h=geometry(t,0),geometry(t,1)
    print(n,'setup',time.process_time()-begin,flush=True)
    file=directory(n)/f'pred{start:03}.csv'
    with file.open('w') as f:
        for j in range(start,min(len(d),stop)):
            tic=time.process_time()
            ans=run(t,g,h,d[j],l[j])
            print(j,*ans,sep=',',file=f,flush=True)
            if j<start+3 or j%20==0:print(n,j,'cpu',round(time.process_time()-tic,3),flush=True)

if __name__=='__main__':
    predict(*map(int,sys.argv[1:]))
