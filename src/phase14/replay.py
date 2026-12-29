"""Return the frozen phase 13 outcome and its physically verified candidate witnesses."""
import sys
from pathlib import Path
from time import thread_time as cpu
from cohort14 import ROOT
P13=ROOT.parent/'phase13'
sys.path.insert(0,str(P13))
import numpy as np
from policy13 import trigger,measure
from prefix13 import prefix
from branch import order,cross_scores
from expand import expand
from rank7 import Entry,mask,valley

def verify(z,dz,zz,entry,k):
    v=mask(z.n,entry.path)
    if z.problem.logical_class(v)!=k or not np.array_equal(z.problem.syndrome_of(v),dz):
        raise ValueError('BB288 correction mismatch')
    return zz.verify(v,k) if zz else int(k)

def follow(d,l,observer):
    """Instrument the expand-only v13 path. Do not change the frozen source."""
    start=cpu()
    def previous(row,api,dz,zz,p,pi,zs,entries,seen,dx,xx):
        z=api.sector(0)
        shift=zz.shift if zz else 0
        keys=order(entries)
        if (keys[0]^shift)!=row['final']:raise ValueError('v11')
        active=trigger(row)
        f,prior,helpers,joint,gap=entries,pi,[],{},row['gap_final']
        if active:
            paths=[entries[k].path for k in keys]
            main,bank,helpers,prior,w=expand(api,dz,dx,xx,l,p,pi,paths)
            f=valley(api,0,prior,bank,passes=2)
            elite=list(f)
            if measure(z,dz,[f[k].path for k in elite],prior)[0]!=elite:raise ValueError('v13 elite')
            for pool in (paths,main):
                labels,costs=measure(z,dz,pool,prior)
                for k,c,a in zip(labels,costs,pool):
                    if k not in f or -c>f[k].score:f[k]=Entry(-c,c,0.,1,a)
            ranked=order(f)
            top=ranked[:5]
            joint=cross_scores(api,w,dx,xx,helpers,f,top)
            total={k:.5*f[k].score+.5*joint[k] for k in top}
            top.sort(key=lambda k:-total[k])
            gap=total[top[0]]-total[top[1]] if len(top)>1 else 9999.
            keys=top+ranked[5:]
        result=verify(z,dz,zz,f[keys[0]],keys[0])
        meta={'v11':int(row['final']),'v13':int(result),'active13':int(active),'stages':int(row['stages']),
              'gap13':float(gap),'gap11':float(row['gap_final']),'base_cpu_s':cpu()-start}
        return observer(meta,api,dz,dx,zz,xx,l,p,pi,prior,helpers,f,keys,joint)
    return prefix(d,l,previous)
