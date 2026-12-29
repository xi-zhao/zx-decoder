"""Physics-only inference on one Z-memory detector record and its loss flags."""
import json
from functools import lru_cache
from time import thread_time as cpu
from cohort14 import R
from replay import follow,verify
from ranking14 import METHODS,merge,gated
from exchange import run
from reciprocal import run_pairs

@lru_cache(None)
def selected():
    s=json.loads((R/'selection.json').read_text())['selected']
    return s['policy'],int(s['depth'])

def review(data,policy,depth):
    meta,api,dz,dx,zz,xx,l,p,pi,prior,helpers,f,keys,joint=data
    z=api.sector(0)
    histories={}
    paths={}
    for mode in METHODS[policy]:
        stages=[]
        if mode=='A':
            for candidates,votes,ordered,count in run(data,depth):
                rows=[]
                for k in ordered:
                    a=candidates[k]
                    rows.append([int(k),float(a.score),float(votes[k])])
                    paths[k]=a
                stages.append(rows)
        elif mode=='B':
            for candidates,count in run_pairs(data,depth):
                stages.append([list(v[:4]) for v in candidates])
                for k,_,_,_,a,_ in candidates:paths[k]=a
        histories[mode]=stages
    trace=[merge(histories,policy,j) for j in range(depth+1)]
    # A logical class may have different representatives at different levels.
    # Independently lift a checked witness for every reported class.
    off=zz.shift if zz else 0
    for k in set().union(*map(set,trace)):
        if verify(z,dz,zz,paths[k],k)!=(k^off):raise ValueError('shift')
    return trace

def decide(*data):
    meta,api,dz,dx,zz,xx,l,p,pi,prior,helpers,f,keys,joint=data
    start=cpu()
    active=gated(meta['active13'],meta['gap13'],len(keys))
    off=zz.shift if zz else 0
    def lift(a):return [int(k)^off for k in a]
    baseline=lift(keys)
    if baseline[0]!=meta['v13']:raise ValueError('v13 baseline')
    trace=[]
    if active:trace=[lift(v) for v in review(data,*selected())]
    final=trace[-1] if trace else baseline[:5]
    out=dict(meta,v14=final[0],active14=int(active),extra_cpu_s=cpu()-start)
    return out,baseline,final,trace

def decode(d,l):
    return follow(d,l,decide)
