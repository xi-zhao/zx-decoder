"""Probe the two highest-scoring logical alternatives with their own companion."""
from branch import branch,unique,shortlist,order,cross_scores
from rank7 import valley,mask
from dual import score
import numpy as np

def expand(api,dz,dx,xx,l,p,pi,paths):
    z,x=api.sectors
    main,bank,helpers,prior,w=branch(api,dz,dx,xx,l,p,pi,paths)
    f=valley(api,0,prior,bank,passes=2)
    labels=order(f)[:5]
    joint=cross_scores(api,w,dx,xx,helpers,f,labels)
    starting=sorted(labels,key=lambda k:-f[k].score-joint[k])[:2]
    # Independently recondition on each of the two best classes. Use their
    # posterior only as a proposal. Compete under the original mixture.
    extra=[]
    for j,k in enumerate(starting):
        q,_=w.conditional((0,mask(z.n,f[k].path)))
        other=[]
        for a in range(3):
            new,_=x.generate(q,dx,24,750+3*j+a)
            other.extend(new)
        helpers.extend(other)
        _,xc,_=score(x,q,dx,other,xx)
        h,_=w.conditional((1,xc))
        for a,rate in enumerate([h,(p+h)*.5]):
            new,_=z.generate(rate,dz,64,760+2*j+a)
            extra.extend(new)
    extra=unique(extra)
    bank=unique(bank+[f[k].path for k in labels]+shortlist(extra,prior,128)+shortlist(extra,p,64))
    return main+extra,bank,unique(helpers),prior,w
