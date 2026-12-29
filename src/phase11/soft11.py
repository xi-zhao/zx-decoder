"""Use soft information from both detector sectors to update loss-location probabilities."""
import ctypes as ct
from functools import lru_cache
import numpy as np
from scipy.sparse import block_diag
from geometry11 import ROOT,dev
from fast11 import native
from midswap7 import mid_clock
from window7 import bc

@lru_cache(None)
def setup():
    return system(native())

def system(api):
    t=api.t
    h=block_diag([s.problem.checks for s in api.sectors],format='csr')
    assert h.shape[1]==len(t["base"]) and h.shape[0]<=5184
    packed=[np.ascontiguousarray(x,np.int32) for x in [h.indptr,h.indices,t['iz'],t['ix']]]
    z=np.r_[t['zsolo'],t['xsolo']]
    lib=ct.CDLL(str(ROOT/'build/clocks11.so'))
    fn=lib.update11
    fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*5+[ct.c_int]+[ct.c_void_p]*9+[ct.c_double]
    fn.restype=ct.c_int
    return t,packed,1-2*z,fn

def clocks(w,le,lg,obs,damping):
    # Reuse the incidence and pair tables from the BB144 window implementation.
    score=w.logprior+bc(w.at,le[w.group],w.nl)
    if w.ng:score+=bc(w.slt,lg.ravel()[w.bin],w.nl)
    weights=np.exp(np.clip(score,-500,500))
    belief=weights/bc(w.w,weights,w.nw)[w.w]
    active=np.clip(bc(w.group,belief[w.at],w.ne),0.,1.)
    active/=active+(1-active)*np.exp(le)
    non=np.log(np.maximum(1.-active,1e-14))
    prod=bc(w.fe,non,w.nc)
    if w.ng:
        band=bc(w.bin,belief[w.slt]*np.exp(-lg.ravel()[w.bin]),w.ng*3).reshape(-1,2,3)
        band/=band.sum(axis=2,keepdims=True)
        to0=np.einsum('ijk,ik->ij',w.f,band[:,1])
        to1=np.einsum('ijk,ij->ik',w.f,band[:,0])
        raw=np.stack([to0,to1],axis=1).reshape(-1,3)
        lg+=damping*(np.log(raw)-lg)
    le+=damping*(-np.log(np.maximum(1.+obs[w.fe]*np.exp(prod[w.fe]-non),1e-12))-le)
    return np.exp(prod)

def belief(d,l,n=28,api=None):
    t,(ptr,cols,zi,xi),solo,fn=setup() if api is None else system(api)
    w=mid_clock(t,l)
    le,lg=np.zeros(w.ne),np.zeros((w.ng,3))
    p=t['joint']
    detectors=np.ascontiguousarray(np.r_[d[t['det0']],d[t['det1']]],np.uint8)
    m0,m1=1-2*p,1-2*p
    bias=1-2*t['base']
    keep=np.ones(len(bias))
    L=np.zeros_like(bias)
    u=np.zeros_like(bias)
    edge=np.zeros(len(cols))
    for _ in range(10):
        keep[w.comp]=clocks(w,le,lg,u[w.comp],.75)
    def addresses(*arrays):return [a.ctypes.data for a in arrays]
    a=addresses(ptr,cols,detectors,keep,solo)
    b=addresses(zi,xi,p,bias,m0,m1,L,edge,u)
    means=np.zeros_like(bias)
    for it in range(n):
        if fn(w.nz,len(bias),len(detectors),*a,len(p),*b,.7):raise ValueError('detector degree')
        keep[w.comp]=clocks(w,le,lg,u[w.comp]*bias[w.comp],.55)
        if it>=n-6:means+=bias*keep/6
    result=np.clip(.5*(1.-means),np.exp(-512),.5)
    if not np.isfinite(result).all():raise ValueError('invalid BP result')
    return result[:w.nz],result[w.nz:],L

if __name__=='__main__':
    from time import thread_time as cpu
    setup()
    d,l=dev()
    for j in range(3):
        tic=cpu()
        z,x,L=belief(d[j],l[j])
        print('moments CPU s',cpu()-tic,'nontrivial signs',sum(L<0),'mass',sum(z),sum(x))
