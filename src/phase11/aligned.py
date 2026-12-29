"""Make the compulsory random readout explicit in the fixed BB288 loss envelopes."""
from collections import Counter
from functools import lru_cache
from geometry11 import ROOT
from arena_data7 import read
import numpy as np

def responses(t):
    out=[]
    for a in (0,1):
        offset=0 if a==0 else len(t['det0'])
        ids,ptr=t['idx'+str(a)],t['ptr'+str(a)]
        for j in range(len(ptr)-1):
            sig=sum(1<<(int(i)+offset) for i in ids[ptr[j]:ptr[j+1]])
            if not a:sig |= int(t['labels'][j])<<5184
            out.append(sig)
    assert len(out)==len(set(out))==65748 and min(out)>0
    return out

def span(components):
    r={0}
    for a in components:r.update([x^a for x in r])
    return r-{0}

@lru_cache(None)
def align():
    t=read(288)
    cols=responses(t)
    known={sig:i for i,sig in enumerate(cols)}
    pool=set(known)
    found,new=[],[]
    sizes=Counter()
    missing=0
    different=0
    edges=np.searchsorted(t['meas'],np.arange(5473))
    for i,j in zip(edges,edges[1:]):
        lists=[t['mask'][t['ptr'][a]:t['ptr'][a+1]] for a in range(i,j)]
        spans=[span(cols[k] for k in group) for group in lists]
        common=set.intersection(*spans)
        if len(common)!=1:raise ValueError('unexpected readout space')
        rd=common.pop()
        found.append(known[rd])
        missing+=int(any(known[rd] not in group for group in lists))
        sizes[(rd&((1<<5184)-1)).bit_count()]+=1
        support=[s & pool for s in spans]
        freq=Counter(k for group in support for k in group)
        def priority(k):
            return -freq[k],(k&((1<<5184)-1)).bit_count(),-t['base'][known[k]],known[k]
        for group,sp,allowed in zip(lists,spans,support):
            current={0}
            basis=[]
            for k in sorted(allowed,key=priority):
                if k in current:continue
                basis.append(known[k])
                current.update([x^k for x in current])
            if (current-{0}!=sp or len(basis)!=len(group) or basis[0]!=known[rd]):
                raise ValueError('changed a detector or logical response')
            different+=set(basis)!=set(group)
            new.extend(basis)
    assert len(new)==len(t['mask']) and len(found)==5472
    return dict(t,mask=np.array(new,dtype=t['mask'].dtype),readout=np.array(found)),dict(
        windows=len(found),implicit=missing,positions=len(t['meas']),changed=int(different),
        readout_degrees=dict(sizes))

def install():
    from fast11 import native
    native().t=align()[0]

if __name__=='__main__':
    import json
    from geometry11 import dev
    from midswap7 import mid_clock
    t,stats=align()
    d,l=dev()
    for mask in l[:10]:
        p=mid_clock(t,mask).conditional(None)[0]
        np.testing.assert_allclose(p[t['readout'][mask]],.5,atol=1e-12,rtol=0)
    print(stats)
    (ROOT/'results/alignment.json').write_text(json.dumps(stats,indent=2)+'\n')
