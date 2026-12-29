"""Counterfactual cross-sector proposals for BB288 Z memory."""
from prefix13 import prefix
from midswap7 import mid_clock
from rank7 import mask,valley
from dual import score
import numpy as np

def unique(paths):
    return list({a.tobytes():a for a in paths}.values())

def shortlist(paths,pi,n):
    if len(paths)<=n:return list(paths)
    field=np.log((1.-pi)/pi)
    cost=np.array([field[a].sum() for a in paths])
    return [paths[i] for i in np.argsort(cost,kind='stable')[:n]]

def order(entries):
    return sorted(entries,key=lambda k:-entries[k].score)

def branch(api,dz,dx,xx,l,p,pi,paths):
    z,x=api.sectors
    w=mid_clock(api.t,l)
    # The helper has no observed logical bits. A single chosen correction
    # may hide viable loss windows for another Z logical class.
    choices=paths[:3]
    hs=[]
    main=[]
    helpers=[]
    for j,a in enumerate(choices):
        q,_=w.conditional((0,mask(z.n,a)))
        bank=[]
        for r in range(2):
            trial,_=x.generate(q,dx,24,710+2*j+r)
            bank.extend(trial)
        helpers.extend(bank)
        _,b,_=score(x,q,dx,bank,xx)
        h,_=w.conditional((1,b))
        hs.append(h)
        # A hard companion for one branch, softer alternatives for the others.
        rates=(h if j==0 else .5*(p+h))
        new,_=z.generate(rates,dz,64,721+j)
        main.extend(new)
    prior=.5*p+.5*np.mean(hs,axis=0)
    main=unique(main)
    old=paths[:48]
    bank=unique(old+shortlist(main,prior,128)+shortlist(main,pi,96)+shortlist(main,p,96))
    return main,bank,unique(helpers),prior,w

def cross_scores(api,w,dx,xx,helpers,entries,labels):
    z,x=api.sectors
    bank=list(helpers)
    priors=[]
    for j,k in enumerate(labels):
        q,evidence=w.conditional((0,mask(z.n,entries[k].path)))
        new,_=x.generate(q,dx,24,731+j)
        bank.extend(new)
        priors.append((q,evidence))
    bank=unique(bank)
    ans={}
    for k,(q,evidence) in zip(labels,priors):
        _,_,prob=score(x,q,dx,bank,xx)
        ans[k]=float(evidence+np.log1p(-q).sum()+prob[0].score+entries[k].entropy)
    return ans

def finalists(api,dz,dx,xx,l,p,pi,paths):
    """Mix the original paths, alternative clocks and partially pinned serial walks."""
    from layered import proposals
    primary,bank,helpers,prior,w=branch(api,dz,dx,xx,l,p,pi,paths)
    serial,_=proposals(api.sector(0),dz,pi,(p+pi)/2,paths[0],groups=8,iters=42)
    shared=unique(bank+shortlist(serial,prior,96)+shortlist(serial,pi,48)+shortlist(serial,p,48))
    f=valley(api,0,prior,shared,passes=2)
    k=order(f)
    labels=k[:5]
    joint=cross_scores(api,w,dx,xx,helpers,f,labels)
    return primary,serial,f,k,joint
