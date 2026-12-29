"""Targeted alternatives on the projected BB288 physical detector graph."""
import ctypes as ct
from functools import lru_cache
import numpy as np
from sample import ROOT

@lru_cache(None)
def bridge():
    fn=ct.CDLL(str(ROOT/'build/layered.so')).layered288
    n,v=ct.c_int,ct.c_void_p
    fn.argtypes=[n]*3+[v]*12+[n]*3+[v,v,n,v]
    fn.restype=ct.c_char_p
    return fn

def proposals(z,dz,pi,prior,anchor,groups=6,iters=38):
    g=z.problem
    if z.axis or g.num_observables!=12 or not 1<=groups<=64:raise ValueError('Z memory')
    cols,obs,mv=g.checks.tocsc(),g.observables.tocsr(),g.dem_stabilizers.tocsr()
    arrays=[np.ascontiguousarray(v,np.int32) for a in [cols,obs,mv,cols.tocsr()] for v in (a.indptr,a.indices)]
    n=cols.shape[1]
    s=np.ascontiguousarray(dz,np.uint8)
    p,q=[np.ascontiguousarray(x,np.float64) for x in (pi,prior)]
    if s.shape!=(g.num_checks,) or s.max()>1 or any(a.shape!=(n,) or not (a.min()>0 and a.max()<=.5)
                                                 for a in (p,q)):raise ValueError('rates')
    hint=np.zeros(n,np.float32)
    hint[anchor]=1.
    count=16*groups
    meta=np.zeros(1+count,np.int32)
    ptr=np.zeros(1+count*12,np.int32)
    buffer=np.empty(count*12*1000,np.int32)
    def addr(*items):return [x.ctypes.data for x in items]
    message=bridge()(n,g.num_checks,mv.shape[0],*addr(*arrays,p,s,q,hint),130288,groups,iters,
                     *addr(ptr,buffer),len(buffer),meta.ctypes.data)
    if message:raise RuntimeError(message.decode())
    if not 0<meta[0]<=count*12:raise ValueError('BB288 completion')
    pool={}
    for i in range(meta[0]):
        path=buffer[ptr[i]:ptr[i+1]]
        pool.setdefault(path.tobytes(),path)
    return list(pool.values()),meta[1:]
