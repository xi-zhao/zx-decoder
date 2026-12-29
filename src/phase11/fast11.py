"""Shared BB288 loss-decoding tables for FEED. All input references are local."""
import ctypes as ct
from functools import lru_cache
from dataclasses import replace
import numpy as np
from geometry11 import ROOT
from iterate import setup
from rank7 import valley,mask
from feed import EnsembleConfig
from feed.candidate_generators.ensemble import _SEED,_EARLY_RUNS

def check(message):
    if message:raise RuntimeError(message.decode())

class Sector:
    def __init__(self,api,problem,axis):
        self.api,self.problem,self.axis=api,problem,axis
        self.n=n=problem.num_mechanisms
        self.maxrun=limit=32 if axis else 64
        if api.full is None and (n,problem.num_checks)!=((31248,2448) if axis else (34500,2736)):
            raise ValueError('unexpected Mid-SWAP memory')
        self.cfg=replace(EnsembleConfig.hybrid(),max_runs=limit,votes_after_convergence=4).resolved(problem)
        matrices=(problem.checks,problem.observables,problem.dem_stabilizers)
        arrays=[np.ascontiguousarray(v,np.int32) for m in matrices for v in (m.indptr,m.indices)]
        memory,_=self.tables(0)
        extra=(n,problem.num_checks) if api.full is not None else ()
        check(api._native.install_bb(axis,*extra,problem.dem_stabilizers.shape[0],
              *(a.ctypes.data for a in arrays),memory.ctypes.data,self.cfg.scaling))
        self.stats=np.empty(2,np.int32)
        self.offsets=np.empty(limit*12+1,np.int32)
        self.indices=np.empty(limit*12*3000,np.int32)
        self.labels=np.empty(limit*12,np.int32)
        self.table=np.empty((limit,n),np.float32)

    def tables(self,seed):
        if self.api.full is not None:
            memory,factors=self.api.full.sector(self.axis).fixed_tables(seed)
            return np.ascontiguousarray(memory[:,:self.n]),factors[:,:self.n]
        return self.fixed_tables(seed)

    @lru_cache(maxsize=16)
    def fixed_tables(self,seed):
        _,memory=replace(self.cfg,seed=seed).tables(self.problem)
        rng=np.random.default_rng([_SEED,seed,1])
        return memory,1+self.cfg.early_noise*rng.uniform(-1,1,(_EARLY_RUNS-1,self.n))

    def generate(self,p,syndrome,limit,seed=0):
        memory,factors=self.tables(seed)
        s=np.ascontiguousarray(syndrome,np.uint8)
        prior=np.ascontiguousarray(p,np.float64)
        if s.shape!=(self.problem.num_checks,) or prior.shape!=(self.n,) or not (prior.min()>0 and prior.max()<=.5):
            raise ValueError('prior or detector dimensions')
        if not s.any():return [np.empty(0,np.int32)],0
        if not 8<=limit<=self.maxrun:raise ValueError('FEED budget')
        w=np.log((1.-prior)/prior)
        self.table[:limit]=w
        self.table[1:_EARLY_RUNS]=w*factors
        check(self.api._native.generate_bb(self.axis,prior.ctypes.data,self.table.ctypes.data,s.ctypes.data,
              self.stats.ctypes.data,self.offsets.ctypes.data,self.indices.ctypes.data,self.labels.ctypes.data,
              len(self.indices),limit,memory.ctypes.data))
        runs,count=map(int,self.stats)
        data=self.indices[:self.offsets[count]].copy()
        pool={}
        for j in range(count):
            v=data[self.offsets[j]:self.offsets[j+1]]
            pool.setdefault(v.tobytes(),v)
        return list(pool.values()),runs

    def estimate(self,p,det,paths):
        rows=valley(self.api,self.axis,p,paths)
        word=max(rows,key=lambda k:rows[k].score)
        choice=mask(self.n,rows[word].path)
        if (not np.array_equal(self.problem.syndrome_of(choice),det)
            or self.problem.logical_class(choice)!=word):
            raise ValueError('incompatible physical path')
        return word,choice,rows

class API:
    check=staticmethod(check)
    def __init__(self,reduced=False):
        self.full=native() if reduced else None
        lib=ct.CDLL(str(ROOT/('build/reduced.so' if reduced else 'build/bb288.so')))
        ptr=ct.c_void_p
        n=ct.c_int
        lib.install_bb.argtypes=[n]*(4 if reduced else 2)+[ptr]*7+[ct.c_float]
        lib.generate_bb.argtypes=[n]+[ptr]*7+[n,n,ptr]
        lib.valleys7.argtypes=[n,ptr,n,ptr,ptr,n,n,n,ct.c_double,ptr,ptr,ptr,ptr,n,ptr]
        for f in [lib.install_bb,lib.generate_bb,lib.valleys7]:f.restype=ct.c_char_p
        self._native=lib
        if not reduced:self.install(*setup())

    def install(self,t,g,h):
        self.t=t
        self.sectors=[Sector(self,g,0),Sector(self,h,1)]
    def sector(self,i):return self.sectors[i]

@lru_cache(None)
def native():return API()

if __name__=='__main__':
    from iterate import generate,choose
    from geometry11 import dev
    from time import thread_time as cpu
    from midswap7 import mid_clock
    api=native()
    d,l=dev()
    for j in range(2):
        clock=mid_clock(api.t,l[j])
        p=np.maximum(clock.conditional(None)[0],np.exp(-512.))
        for axis in [1,0]:
            sec=api.sector(axis)
            pi=p[clock.nz:] if axis else p[:clock.nz]
            det=d[j,api.t['det'+str(axis)]]
            g=sec.problem
            t=cpu()
            new,n=sec.generate(pi,det,24,0)
            word,x,rows=sec.estimate(pi,det,new)
            dt=cpu()-t
            t=cpu()
            old,m=generate(g,pi,det,24,0)
            before,_,_=choose(g,pi,det,old)
            if m!=n or [a.tobytes() for a in old]!=[a.tobytes() for a in new] or before!=word:
                raise ValueError((m,n,before,word))
            print(j,axis,n,len(new),len(rows),'new/old seconds',round(dt,3),round(cpu()-t,3),flush=True)
