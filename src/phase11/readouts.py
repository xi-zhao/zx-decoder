"""Integrate compulsory random measurements out of the BB288 memory.
Keep a witness map back to every original detector and observable.
"""
from functools import lru_cache
from geometry11 import ROOT,dev
import numpy as np
from scipy.sparse import csr_array,csc_array,vstack
from aligned import align
from fast11 import API,native
from feed import DecodingProblem

class AmbiguousReadout(ValueError):
    """A pure logical shift, or a pure observable column, requires the full graph."""

def binary(a):
    a.sum_duplicates()
    a.data&=1
    a.eliminate_zeros()
    a.sort_indices()
    return a

@lru_cache(None)
def stack(a):
    g=native().sector(a).problem
    return vstack([g.checks,g.observables],format='csc')

def coalesce(h):
    # Verify the entire sparse representation after grouping. Preserve first appearance.
    key=h.T@np.random.default_rng(13671).integers(0,2**64,h.shape[0],dtype=np.uint64)
    _,first,rev=np.unique(key,return_index=True,return_inverse=True)
    good=first[np.diff(h.indptr)[first]>0]
    chosen=np.sort(good)
    ind=np.full(h.shape[1],-1,np.int32)
    ind[chosen]=np.arange(len(chosen),dtype=np.int32)
    ids=ind[first[rev]]
    if (h[:,first[rev]]!=h).nnz:raise AssertionError('response grouping mismatch')
    return chosen,ids

class Projection:
    def __init__(self,a,readouts,s):
        sec=native().sector(a)
        self.g=g=sec.problem
        self.d=np.asarray(s,bool)
        h=stack(a)
        n=g.num_checks
        m=h.shape[0]
        ops={}
        pivots={}
        for j in readouts:
            v=set(h.indices[h.indptr[j]:h.indptr[j+1]])
            support={int(j)}
            while v:
                r=min(v)
                if r>=n:raise AmbiguousReadout('logical readout ambiguity')
                if r not in pivots:break
                b,c=pivots[r]
                v^=b
                support^=c
            if v:pivots[min(v)]=(v,support)
        self.pivots=[]
        for r,(v,c) in sorted(pivots.items()):
            self.pivots.append((r,list(v),list(c)))
            row=ops.get(r,{r})
            for j in v-{r}:
                ops.setdefault(j,{j}).symmetric_difference_update(row)
        survive=np.ones(m,bool)
        survive[list(pivots)]=False
        source=np.flatnonzero(survive)
        k=len(source)-(m-n)
        rr,cc=[],[]
        for row,col in enumerate(source):
            if col in ops:
                rr.extend([row]*len(ops[col]))
                cc.extend(ops[col])
            else:
                rr.append(row)
                cc.append(col)
        u=csr_array((np.ones(len(cc),np.uint8),(np.asarray(rr,np.int32),np.asarray(cc,np.int32))),
                    shape=(len(source),m))
        reduced=binary((u@h).tocsc())
        if np.any(np.diff(reduced.indptr)[readouts]):raise ValueError('failed to eliminate readout')
        self.reps,self.ids=coalesce(reduced)
        hh=reduced[:k,self.reps].tocsc()
        if np.any(np.diff(hh.indptr)==0):raise AmbiguousReadout('detector-free observable')
        oo=reduced[k:,self.reps].tocsr()
        self.n=len(self.reps)
        # Project the precomputed FEED stabilizers along with the physical columns.
        kept=np.flatnonzero(self.ids>=0).astype(np.int32)
        colmap=csr_array((np.ones(len(kept),np.uint8),(kept,self.ids[kept])),shape=(h.shape[1],self.n))
        mv=binary((g.dem_stabilizers@colmap).tocsr())
        mv=mv[np.diff(mv.indptr)>0]
        self.problem=DecodingProblem.from_matrices(hh,oo,.001,mv)
        b=(u[:,:n]@self.d)&1
        self.s=b[:k].astype(bool)
        self.shift=int(b[k:]@(1<<np.arange(m-n)))

    def verify(self,mask,word):
        v=np.zeros(self.g.num_mechanisms,bool)
        v[self.reps]=mask
        residual=np.r_[self.d^self.g.syndrome_of(v).astype(bool),np.zeros(self.g.num_observables,bool)]
        for r,affected,flips in self.pivots:
            if residual[r]:
                residual[affected]^=True
                v[flips]^=True
        expected=int(word)^self.shift
        if not np.array_equal(self.d,self.g.syndrome_of(v)) or self.g.logical_class(v)!=expected:
            raise ValueError('original detector witness mismatch')
        return expected

def merge(t,z,x,lost):
    # Parity of Pauli components whose responses agree after erasure contraction.
    zz,xx=z.ids[t['iz']],x.ids[t['ix']]
    ok=(zz>=0)&(xx>=0)
    keys,inv=np.unique(zz[ok]*np.int64(x.n)+xx[ok],return_inverse=True)
    joint=-.5*np.expm1(np.bincount(inv,np.log1p(-2*t['joint'][ok])))
    def fold(block,v):
        keep=block.ids>=0
        return np.bincount(block.ids[keep],np.log1p(-2*v[keep]),minlength=block.n)
    def base(block,v,other,solo):
        dropped=(v>=0)&(other<0)
        add=np.bincount(v[dropped],np.log1p(-2*t['joint'][dropped]),minlength=block.n)
        return -.5*np.expm1(fold(block,solo)+add)
    zs=base(z,zz,xx,t['zsolo'])
    xs=base(x,xx,zz,t['xsolo'])
    orig=t['mask']
    cols=np.r_[z.ids,np.where(x.ids<0,-1,x.ids+z.n)][orig]
    # Only the flagged windows are queried in this shot. Repeated activations
    # of one uniform signature at the same onset represent a single fair bit.
    good=(cols>=0)&lost[t['mwire']]
    code=t['occ'][good]*(z.n+x.n)+cols[good]
    keep=np.flatnonzero(good)[np.sort(np.unique(code,return_index=True)[1])]
    out=dict(t,nz=z.n,nx=x.n,zsolo=zs,xsolo=xs,iz=keys//x.n,ix=keys%x.n,joint=joint,
        base=-.5*np.expm1(np.r_[fold(z,t['zbase']),fold(x,t['xbase'])]),
        mask=cols[keep],mwire=t['mwire'][keep],occ=t['occ'][keep],
        det0=np.arange(len(z.s)),det1=np.arange(len(x.s))+len(z.s))
    out['zbase'],out['xbase']=out['base'][:z.n],out['base'][z.n:]
    return out

@lru_cache(None)
def variable():return API(reduced=True)

def reduce_shot(d,l):
    t,_=align()
    ids=t['readout'][l]
    z=Projection(0,ids[ids<t['nz']],d[t['det0']])
    x=Projection(1,ids[ids>=t['nz']]-t['nz'],d[t['det1']])
    api=variable()
    api.install(merge(t,z,x,l),z.problem,x.problem)
    return api,z,x

if __name__=='__main__':
    from time import thread_time as cpu
    from midswap7 import mid_clock
    d,l=dev()
    native()
    align()
    for j in range(5):
        tic=cpu()
        api,z,x=reduce_shot(d[j],l[j])
        w=mid_clock(api.t,l[j])
        p=np.maximum(w.conditional(None)[0],np.exp(-512))
        print(j,'setup',round(cpu()-tic,3),z.n,x.n,z.shift,len(w.comp),flush=True)
        for a,block,pi in [(1,x,p[z.n:]),(0,z,p[:z.n])]:
            tic=cpu()
            s=api.sector(a)
            paths,n=s.generate(pi,block.s,12)
            word,mask,rows=s.estimate(pi,block.s,paths)
            print(a,len(paths),n,block.verify(mask,word),round(cpu()-tic,3),flush=True)
