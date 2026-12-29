"""Class-wise evidence for the BB144 neutral-atom memory. Never loads measured logical bits."""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from plan7 import ROOT
from decoder6 import bind
from window7 import Windows,tables

@dataclass
class Entry:
    score:float
    minimum:float
    entropy:float
    count:float
    path:np.ndarray

@lru_cache(None)
def native(b,r):
    api=bind(b,r)
    if hasattr(api._local,'pool'):raise ValueError('load rank7 before sector()')
    lib=ct.CDLL(str(ROOT/f'build/{b}7.so'))
    for k in ['install_bb','generate_bb','rank_bb']:
        old=getattr(api._native,k)
        fn=getattr(lib,k)
        fn.argtypes=old.argtypes;fn.restype=old.restype
    api._native=lib
    ptr=ct.c_void_p
    lib.valleys7.argtypes=[ct.c_int,ptr,ct.c_int,ptr,ptr,ct.c_int,ct.c_int,ct.c_int,ct.c_double,
                           ptr,ptr,ptr,ptr,ct.c_int,ptr]
    lib.valleys7.restype=ct.c_char_p
    api.sector(0);api.sector(1)
    return api

def valley(api,axis,priors,paths,steps=96,beta=1.,passes=0):
    p=np.ascontiguousarray(priors,dtype=np.float64)
    if p.shape!=(api.sector(axis).n,) or not (p.min()>0 and p.max()<=.5):raise ValueError('bad priors')
    offsets=np.cumsum([0]+list(map(len,paths)),dtype=np.int32)
    indices=np.concatenate(paths,dtype=np.int32)
    meta=np.empty((4096,4),np.float64)
    count=ct.c_int()
    labels=np.empty(4096,np.int32);starts=np.empty(4097,np.int32)
    buf=np.empty(max(16384,indices.size*4),np.int32)
    api.check(api._native.valleys7(axis,p.ctypes.data,len(paths),offsets.ctypes.data,indices.ctypes.data,steps,
                max(4096,steps*32),passes,beta,ct.byref(count),labels.ctypes.data,starts.ctypes.data,
                buf.ctypes.data,len(buf),meta.ctypes.data))
    return {int(labels[i]):Entry(*map(float,meta[i]),buf[starts[i]:starts[i+1]].copy()) for i in range(count.value)}

def previous(api,item):
    a,_=api.xgeometry()
    px=api.xpriors(a,item.lost)
    q=api.Weights(1./(1.+np.exp(item.prices.astype(float)/16.)))
    return api.condition_z(q,item.side,px,1.).priors

def rank0(b,r,o):
    api=native(b,r)
    p=previous(api,o)
    f=valley(api,0,p,o.paths)
    keys=sorted(f,key=lambda k:-f[k].score)
    if set(f)!=set(o.labels) or (o.word not in f or f[o.word].score!=f[keys[0]].score) or abs((f[keys[0]].score-f[keys[1]].score)-o.gap)>1e-8:
        raise ValueError(('reference mismatch',o.id,o.word,keys[:2],o.gap,[f[k].score for k in keys[:2]]))
    return api,f,p

def mask(n,path):
    y=np.zeros(n,bool)
    y[path]=True
    return y

def scores(b,r,o,depth=1):
    api,ref,p=rank0(b,r,o)
    t=tables(b,r)
    clock=Windows(t,o.lost)
    w,side_mass=clock.conditional((1,o.side))
    win=valley(api,0,w,o.paths)
    p0,_=clock.conditional(None)
    pm=np.maximum(p0[:clock.nz],np.exp(-512))
    main=valley(api,0,pm,o.paths)
    if set(win)!=set(ref) or set(main)!=set(ref):raise ValueError('class change')
    klist=sorted(ref,key=lambda k:-ref[k].score)
    vlist=sorted(win,key=lambda k:-win[k].score)
    pool=list(dict.fromkeys(klist[:3]+vlist[:3]))
    if depth:
        side_seed=np.maximum(p0[clock.nz:],np.exp(-512))
        syn=o.det[t['xd']]
        supports=api.sector(1).generate(api.Weights(side_seed),syn)[0]
        supports.append(np.flatnonzero(o.side).astype(np.int32))
        if depth>=2:
            alt=valley(api,1,side_seed,supports)[0]
            altp,_=clock.conditional((1,mask(clock.nx,alt.path)))
            alternative=valley(api,0,altp,o.paths)
    result=[]
    for k in pool:
        a,u,h=ref[k],win[k],main[k]
        rec=[k,a.score,-a.minimum,u.score,-u.minimum,h.score]
        if depth:
            z=mask(clock.nz,u.path)
            cond,z_mass=clock.conditional((0,z))
            cond2=cond
            alt_paths=supports
            if depth>=2:
                alt_paths=supports+api.sector(1).generate(api.Weights(cond2),syn)[0]
            rev=valley(api,1,cond2,alt_paths)[0]
            x_mass=rev.score+np.log1p(-cond2).sum()
            rec.extend([z_mass+x_mass+u.entropy,z_mass+x_mass-u.entropy*0,rev.entropy])
            if depth>=2:
                px=np.zeros(clock.nx,bool);px[rev.path]=True
                conditional,priorx=clock.conditional((1,px))
                with_side=valley(api,0,conditional,[o.paths[i] for i in np.flatnonzero(o.labels==k)])[k]
                joint=with_side.score+np.log1p(-conditional).sum()+priorx+rev.entropy
                rec.extend([alternative[k].score,joint])
        result.append(rec)
    return np.array(result,dtype=np.float64)
