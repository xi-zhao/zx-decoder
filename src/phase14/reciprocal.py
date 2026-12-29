"""Keep different physical representatives for a logical class under different X repairs."""
from exchange import companion,dual_prior,check,choose
from replay import verify
from rank7 import mask,valley
from branch import order,unique,shortlist
from midswap7 import mid_clock
from soft11 import belief
from collections import defaultdict
import numpy as np

def soft_helper(api,dz,dx,zz,l,w,helpers,horizon,seed):
    z,x=api.sectors
    if zz: D=np.r_[dz,dx]
    else:
        D=np.empty(5184,bool)
        D[api.t['det0']]=dz
        D[api.t['det1']]=dx
    a,b,_=belief(D,l,n=horizon,api=api)
    for i in range(4):
        new,_=x.generate(b,dx,24,seed+i)
        helpers.extend(new)
    support=valley(api,1,b,helpers,passes=2)[0]
    return a,support.path

def evaluate(api,dz,dx,zz,xx,w,helpers,entries,default,seed):
    # Compare both conditional factorizations of the joint path likelihood.
    # No two paths of a given logical label are counted as independent votes.
    z,x=api.sectors
    rates={}
    for j,(k,u) in enumerate(entries):
        q,e=w.conditional((0,mask(z.n,u.path)))
        rates[j]=(q,e+float(np.log1p(-q).sum()))
        if j<24:
            a,_=x.generate(q,dx,24,seed+j)
            helpers.extend(a)
    helpers[:]=unique(helpers)
    result=[]
    llr=np.log(default/(1-default))
    for j,(k,u) in enumerate(entries):
        q,e=rates[j]
        v=valley(api,1,q,helpers,passes=2)[0]
        verify(x,dx,xx,v,0)
        h,t=dual_prior(w,x,v.path)
        prior=float(llr[u.path].sum()+u.entropy)
        joint=e+v.score+u.entropy
        reverse=t+float(np.log(h[u.path]/(1-h[u.path])).sum())+u.entropy+v.entropy
        result.append((int(k),prior,float(joint),float(reverse),u,v.path))
    return result

def rank(result,weight=(.25,.5,.25)):
    best={}
    for i,(k,a,b,c,_,_) in enumerate(result):
        s=a*weight[0]+b*weight[1]+c*weight[2]
        if k not in best or s>best[k][0]:best[k]=(s,i)
    return [best[k][1] for k in sorted(best,key=lambda k:-best[k][0])]

def run_pairs(data,depth=2,beam=3):
    meta,api,dz,dx,zz,xx,l,p,pi,prior,helpers,f,keys,joint=data
    z,x=api.sectors
    helpers=list(helpers)
    w=mid_clock(api.t,l)
    bank=[f[k].path for k in keys[:96]]
    archive=[(k,f[k]) for k in keys[:10]]
    result=evaluate(api,dz,dx,zz,xx,w,helpers,archive,prior,15200)
    yield result,0
    for t in range(depth):
        seed=15300+100*t
        ids=rank(result)
        archive=[(result[j][0],result[j][4]) for j in ids[:10]]
        seen=set()
        models=[]
        for j in ids:
            path=result[j][5]
            if path.tobytes() not in seen:
                seen.add(path.tobytes())
                models.append(dual_prior(w,x,path)[0])
                if len(models)==beam-1:break
        soft,s=soft_helper(api,dz,dx,zz,l,w,helpers,40 if t==0 else 76,seed)
        models.append(dual_prior(w,x,s)[0])
        mixture=.5*p+.5*np.mean(models,axis=0)
        extra=[]
        for j,h in enumerate(models):
            for u,rate in enumerate([h,.5*(h+soft)]):
                fresh,_=z.generate(rate,dz,64,seed+8+2*j+u)
                extra.extend(fresh)
        extra=unique(extra)
        saved=unique(bank+shortlist(extra,prior,96)+shortlist(extra,mixture,144))
        picked=[]
        next_bank=[]
        for h in [mixture,*models]:
            sub=unique(saved+shortlist(extra,h,80))
            r=valley(api,0,h,sub,passes=2)
            check(z,dz,r)
            slots=order(r)
            picked.append([(k,r[k]) for k in slots[:7]])
            next_bank.extend(r[k].path for k in slots[:16])
        # Round-robin admission avoids a single prior filling the entire shortlist.
        import itertools
        options={}
        for group in itertools.zip_longest(*picked,archive):
            for item in group:
                if item is not None:options.setdefault(item[1].path.tobytes(),item)
        bank=unique(next_bank+shortlist(saved,prior,72)+[a.path for k,a in archive])
        result=evaluate(api,dz,dx,zz,xx,w,helpers,list(options.values()),mixture,seed+20)
        yield result,len(extra)
