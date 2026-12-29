"""Neutral-atom BB144 only. Condition an entire loss window on one CSS projection.

One categorical clock per lost wire. Given a clock, its enabled gauge signatures
are uniform bits. Shared signatures open if any incident window opens them.
Pair factors are QEC-Atom's first-loss before/at/after likelihood ratios.
"""
from functools import lru_cache
import numpy as np
from plan7 import ROOT,P6

@lru_cache(None)
def tables(b,r):
    with np.load(ROOT/f'tables/{b}{r}.npz') as f:t=dict(f)
    with np.load(P6/f'tables/{b}/side{r}.npz') as f:t.update(dict(f))
    t['base']=np.r_[t['zbase'],t['xbase']]
    t['solo']=np.r_[t['zsolo'],t['xsolo']]
    t['pairw']=t['meas'][t['corr']]
    t['occ']=np.repeat(np.arange(len(t['meas'])),np.diff(t['ptr']))
    t['mwire']=t['meas'][t['occ']]
    pairloc=t['corr'].ravel()
    assert np.unique(pairloc).size==len(pairloc)
    # With a known surviving partner the last row/column is constant.
    f=t['logF']
    assert np.allclose(f[:,:,2],f[:,2:,2]) and np.allclose(f[:,2,:],f[:,2,2:])
    t['x_global']=int(t['nz'])+t['ix']
    return t

def bc(i,v,n):
    return np.bincount(i,v,minlength=n)

class Windows:
    def __init__(self,t,lost):
        self.t=t
        self.nz=nz=int(t['nz']);self.nx=int(t['nx'])
        loc=np.flatnonzero(lost[t['meas']])
        wm=np.flatnonzero(lost)
        w=self.w=np.searchsorted(wm,t['meas'][loc])
        self.nw=nw=len(wm)
        self.nl=len(w)
        self.first=first=np.searchsorted(w,np.arange(nw))
        assert np.array_equal(w,np.sort(w))
        # Each incidence joins a clock and one projected detector signature.
        ok=lost[t['mwire']]
        self.comp,inv=np.unique(t['mask'][ok],return_inverse=True)
        self.nc=len(self.comp)
        a=self.at=np.searchsorted(loc,t['occ'][ok])
        pairs,edges=np.unique(w[a]*self.nc+inv,return_inverse=True)
        self.group=edges
        self.fe=pairs%max(1,self.nc)
        self.we=pairs//max(1,self.nc)
        self.ne=len(pairs)
        self.logprior=np.log(t['share'][loc])
        shared=lost[t['pairw']].all(axis=1)
        g=np.searchsorted(loc,t['corr'][shared].ravel())
        self.ng=len(g)
        self.gw=w[g]
        self.f=np.exp(t['logF'][shared])
        cnt=np.bincount(w,minlength=nw)[self.gw]
        self.dir=np.repeat(np.arange(len(g)),cnt)
        self.slt=np.arange(len(self.dir))+np.repeat(first[self.gw]-np.cumsum(cnt)+cnt,cnt)
        self.rel=1+np.sign(self.slt-g[self.dir])
        self.bin=3*self.dir+self.rel
        self.pauli=t['base'][self.comp]

    def solve(self,side=None,iterations=12):
        # side = (0, main mask) or (1, companion mask); None uses loss flags alone.
        target=np.zeros(self.nc)
        obs=np.zeros(self.nc,bool)
        if side is not None:
            axis,mask=side
            obs=(self.comp>=self.nz)==bool(axis)
            y=mask[self.comp[obs]-(self.nz if axis else 0)]
            target[obs]=(1.-2*y)*(1.-2*self.pauli[obs])
        le=np.zeros(self.ne)
        lg=np.zeros((self.ng,3))
        for turn in range(iterations+1):
            score=self.logprior+bc(self.at,le[self.group],self.nl)
            if self.ng:score+=bc(self.slt,lg.ravel()[self.bin],self.nl)
            score=np.clip(score,-500,500)
            weights=np.exp(score)
            totals=bc(self.w,weights,self.nw)
            belief=weights/totals[self.w]
            # Cavity probability that clock w would open a given gauge.
            active=np.clip(bc(self.group,belief[self.at],self.ne),0.,1.)
            active/=active+(1.-active)*np.exp(le)
            non=np.log(np.maximum(1.-active,1e-14))
            prod=bc(self.fe,non,self.nc)
            if self.ng:
                cav=belief[self.slt]*np.exp(-lg.ravel()[self.bin])
                band=bc(self.bin,cav,self.ng*3).reshape(-1,2,3)
                band/=band.sum(axis=2,keepdims=True)
                to0=np.einsum('ijk,ik->ij',self.f,band[:,1])
                to1=np.einsum('ijk,ij->ik',self.f,band[:,0])
                raw=np.stack([to0,to1],axis=1).reshape(-1,3)
            if turn==iterations:break
            nl=-np.log(np.maximum(1.+target[self.fe]*np.exp(prod[self.fe]-non),1e-12))
            scale=1. if turn<2 else .75
            le+=scale*(nl-le)
            if self.ng:lg+=scale*(np.log(raw)-lg)
        # Bethe evidence of the selected projection. Global multiplicative
        # constants cancel between rival explanations on the same record.
        z=np.log(totals).sum() - np.log1p(active*np.expm1(le)).sum()
        if self.ng:z-=np.log((band[:,0]*to0).sum(axis=1)).sum()
        keep=np.ones(len(self.t['base']))
        keep[self.comp]=np.exp(prod)
        if side is not None:
            region=slice(self.nz,None) if axis else slice(None,self.nz)
            yprob=keep[region]*(1.-2*self.t['base'][region])
            z+=np.log(np.maximum(.5*(1.+(1.-2*mask)*yprob),1e-220)).sum()
        return keep,float(z)

    def conditional(self,side,iterations=12):
        t=self.t
        keep,z=self.solve(side,iterations)
        if side is None:return .5*(1.-keep*(1.-2*t['base'])),z
        axis,mask=side
        if axis==1: i,j,solo,remain=t['ix'],t['iz'],t['zsolo'],keep[:self.nz]
        else:i,j,solo,remain=t['iz'],t['ix'],t['xsolo'],keep[self.nz:]
        p=t['joint']
        observed=keep[self.nz:] if axis else keep[:self.nz]
        base=t['xbase'] if axis else t['zbase']
        signed=(1.-2*mask)*(1.-2*base)*observed
        cond=p*(1.-signed[i]/(1.-2*p))/np.maximum(1.+signed[i],1e-15)
        if np.min(cond)<-1e-10 or np.max(cond)>.50000001:raise ValueError('conditional probability')
        no_edge=np.log1p(-2*np.clip(cond,0,.5-1e-15))
        parity=np.exp(bc(j,no_edge,len(solo)))
        return np.maximum(.5*(1.-(1.-2*solo)*parity*remain),np.exp(-512)),z
