"""BB288 Z memory. Let more than five logical hypotheses propose companion repairs."""
from replay import verify
from rank7 import valley,mask
from branch import order,unique,shortlist
from midswap7 import mid_clock
from policy13 import measure
import numpy as np

def check(z,dz,f):
    keys=list(f)
    if measure(z,dz,[f[k].path for k in keys],np.full(z.n,.01))[0]!=keys:
        raise ValueError('BB288 response changed')

def top(z,f,t,n):
    """Rank distinct Z words under a weighted combination of two physical estimates."""
    keys=list(t)
    return sorted(keys,key=lambda k:-(1-n)*f[k].score-n*t[k])

def companion(api,w,dx,xx,helpers,f,keys,seed,restarts=1):
    # Get physical X proposals from *all* competing Z classes before comparing
    # their evidence. Fragment exchange is also allowed on the X side.
    z,x=api.sectors
    rates={}
    for j,k in enumerate(keys):
        q,e=w.conditional((0,mask(z.n,f[k].path)))
        rates[k]=(q,e)
        for a in range(restarts):
            pool,_=x.generate(q,dx,24,seed+3*j+a)
            helpers.extend(pool)
    helpers[:]=unique(helpers)
    paths={}
    score={}
    for k,(q,e) in rates.items():
        u=valley(api,1,q,helpers,passes=2)[0]
        verify(x,dx,xx,u,0)
        paths[k]=u.path
        score[k]=float(e+np.log1p(-q).sum()+u.score+f[k].entropy)
    helpers.extend(paths.values())
    return score,paths

def dual_prior(w,x,support):
    h,e=w.conditional((1,mask(x.n,support)))
    return h,e+float(np.log1p(-h).sum())

def evidence(paths,models):
    # At fixed X the Z log likelihood is a sum over the proposed physical
    # mechanisms. Keep the strongest joint explanation for each Z path.
    idx=np.concatenate(paths)
    start=np.cumsum([0]+list(map(len,paths)))[:-1]
    if any(len(a)==0 for a in paths):
        return np.array([max(e+np.log(h[a]/(1-h[a])).sum() for h,e in models) for a in paths])
    return np.maximum.reduce([e+np.add.reduceat(np.log(h/(1-h))[idx],start) for h,e in models])

def choose(t,paths,limit):
    # The same X mechanism set may explain different classes. Do not spend
    # a second proposal on an identical companion.
    used=set()
    out=[]
    for k in t:
        b=paths[k].tobytes()
        if b not in used:
            out.append(k)
            used.add(b)
            if len(out)>=limit:break
    return out

def rank_stage(api,dz,dx,xx,w,p,prior,helpers,bank,parents,flips,level,width=12,branches=3):
    z,x=api.sectors
    seed=14000+level*200
    selected=choose(parents,flips,branches)
    models=[dual_prior(w,x,flips[k]) for k in selected]
    extra=[]
    for j,(h,_) in enumerate(models):
        # Different views of the same loss windows are proposals, never votes.
        for a,r in enumerate((h,(h+p)*.5)):
            fresh,_=z.generate(r,dz,64,seed+2*j+a)
            extra.extend(fresh)
    extra=unique(extra)
    mix=.5*p+.5*np.mean([h for h,_ in models],axis=0)
    # Keep paths preferred by the joint estimate even if they are expensive
    # under the averaged prior. Recombine in a common physical energy.
    v=evidence(extra,models)
    new=unique(bank+shortlist(extra,mix,160)+shortlist(extra,prior,64)
               +[extra[i] for i in np.argsort(-v,kind='stable')[:128]])
    f=valley(api,0,mix,new,passes=2)
    check(z,dz,f)
    common=order(f)
    e=evidence([f[k].path for k in common],models)
    wide=sorted(range(len(common)),key=lambda i:-(f[common[i]].score+e[i]+f[common[i]].entropy))
    review=list(dict.fromkeys(common[:width]+[common[i] for i in wide[:width]]))
    joint,support=companion(api,w,dx,xx,helpers,f,review,seed+40)
    ordered=top(z,f,joint,.5)
    elite=[f[k].path for k in list(dict.fromkeys(ordered[:16]+common[:16]))]
    preserve=unique(elite+shortlist(new,mix,96)+shortlist(new,prior,64))
    return f,joint,support,ordered,preserve,len(extra)

def run(data,depth=2,width=12,branches=3):
    meta,api,dz,dx,zz,xx,l,p,pi,prior,helpers,f,keys,joint=data
    z,x=api.sectors
    w=mid_clock(api.t,l)
    helpers=list(helpers)
    bank=[f[k].path for k in keys[:80]]
    first=keys[:width]
    votes,flips=companion(api,w,dx,xx,helpers,f,first,14000)
    parents=top(z,f,votes,.5)
    yield f,votes,parents,0
    for t in range(1,depth+1):
        f,votes,flips,parents,bank,n=rank_stage(api,dz,dx,xx,w,p,prior,helpers,bank,parents,flips,t,width,branches)
        yield f,votes,parents,n
