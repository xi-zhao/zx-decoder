"""Local QEC inference for one neutral-atom BB288 Mid-SWAP shot."""
from time import thread_time
import json
from functools import lru_cache
from sample import R
import numpy as np
from scipy.sparse import csr_matrix
from prefix13 import prefix
from branch import branch,order,shortlist,unique,cross_scores
from layered import proposals
from expand import expand
from rank7 import mask,valley,Entry

def trigger(row):
    return bool(row['extra'] or (row['stages']>=2 and row['gap_final']<=32.))

def measure(z,dz,paths,prior):
    """Check every candidate counted in coverage. Return its label and physical cost."""
    if not paths:return [],[]
    h=z.problem.checks
    o=np.asarray(z.problem.observables.T@(1<<np.arange(12))).ravel()
    llr=np.log((1.-prior)/prior)
    labels=[]
    costs=[]
    for start in range(0,len(paths),256):
        batch=paths[start:start+256]
        idx=np.concatenate(batch,dtype=np.int32)
        ptr=np.cumsum([0]+list(map(len,batch)),dtype=np.int32)
        if len(idx) and (idx.min()<0 or idx.max()>=z.n):raise ValueError('fault index')
        mat=csr_matrix((np.ones(len(idx),np.uint8),idx,ptr),shape=(len(batch),z.n))
        mat.sort_indices()
        if not mat.has_canonical_format:raise ValueError('support must be sorted and unique')
        if not np.all(((mat@h.T).toarray().astype(np.uint16)&1)==dz):
            raise ValueError('incorrect detector witness')
        labels.extend(int(np.bitwise_xor.reduce(o[a])) for a in batch)
        costs.extend((mat@llr).tolist())
    return labels,costs

@lru_cache(None)
def chosen():
    name=json.loads((R/'development.json').read_text())['selected']
    if name not in ('branch','expand','integrate'):raise ValueError('unknown BB288 search')
    return name

def select(api,dz,dx,zz,xx,l,p,pi,paths):
    z=api.sector(0)
    generate=expand if chosen()=='expand' else branch
    main,bank,helpers,prior,w=generate(api,dz,dx,xx,l,p,pi,paths)
    serial=[]
    if chosen()=='integrate':
        serial,_=proposals(z,dz,pi,(p+pi)/2,paths[0],groups=8,iters=42)
        bank=unique(bank+shortlist(serial,prior,96)+shortlist(serial,pi,48)+shortlist(serial,p,48))
    f=valley(api,0,prior,bank,passes=2)
    # Every proposal competes under a common model. Lower-cost seeds also get
    # an estimate of local entropy and two rounds of fragment recombination.
    elite=list(f)
    active,_=measure(z,dz,[f[k].path for k in elite],prior)
    if active!=elite:raise ValueError('recombination observable mismatch')
    generated=[]
    for pool in [paths,main,serial]:
        keys,costs=measure(z,dz,pool,prior)
        generated.append(keys)
        for k,c,a in zip(keys,costs,pool):
            if k not in f or -c>f[k].score:
                f[k]=Entry(-c,c,0.,1,a)
    ranked=order(f)
    finalists=ranked[:5]
    joint=cross_scores(api,w,dx,xx,helpers,f,finalists)
    total={k:.5*f[k].score+.5*joint[k] for k in finalists}
    revised=sorted(finalists,key=lambda k:-total[k])
    gap=total[revised[0]]-total[revised[1]] if len(revised)>1 else 9999.
    selected=revised[0]
    corr=mask(z.n,f[selected].path)
    if z.problem.logical_class(corr)!=selected or not np.array_equal(z.problem.syndrome_of(corr),dz):
        raise ValueError('new logical class lacks witness')
    if zz:zz.verify(corr,selected)
    return revised+ranked[5:],generated,ranked[0],gap

def decode(d,l):
    """No random generator from the simulator, label, shot number or loss time."""
    t=thread_time()
    def observe(row,api,dz,zz,p,pi,zs,entries,seen,dx,xx):
        t1=thread_time()
        offset=zz.shift if zz else 0
        def lift(keys):return [int(k)^offset for k in keys]
        before=order(entries)
        if row['final']!=int(before[0])^offset:raise ValueError('v11 replay')
        active=trigger(row)
        if active:
            after,pools,first,gap=select(api,dz,dx,zz,xx,l,p,pi,[entries[k].path for k in before])
            if pools[0]!=before:raise ValueError('v11 support map')
            branches=sorted(set(pools[1]))
            layer=sorted(set(pools[2]))
        else:
            after,first,gap=before,before[0],row['gap_final']
            branches,layer=[],[]
        lists=dict(before=lift(before),seen=lift(sorted(seen)),branches=lift(branches),
                   layer=lift(layer),after=lift(after))
        meta=dict(v11=int(row['final']),v13=lists['after'][0],common=int(first)^offset,
                  initial=int(row['initial']),stages=row['stages'],extra=row['extra'],
                  gap_final=row['gap_final'],active=int(active),gap13=gap,
                  base_cpu_s=t1-t,added_cpu_s=thread_time()-t1)
        return meta,lists
    return prefix(d,l,observe)
