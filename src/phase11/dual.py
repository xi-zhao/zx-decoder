"""BB288 local pilots with known missing readouts integrated out before soft conditioning."""
from geometry11 import ROOT,dev
from fast11 import native
from readouts import reduce_shot,AmbiguousReadout
from soft11 import belief
from aligned import install
from midswap7 import mid_clock
from cascade import top
from time import thread_time as cpu
from concurrent.futures import ProcessPoolExecutor
import argparse,json
import numpy as np

def system(d,l,project):
    if project:
        try:
            api,z,x=reduce_shot(d,l)
            return api,z.s,x.s,z,x
        except AmbiguousReadout:pass
    install()
    api=native()
    t=api.t
    return api,d[t['det0']],d[t['det1']],None,None

def score(s,pi,syn,paths,orig):
    k,v,rows=s.estimate(pi,syn,paths)
    if orig is not None:k=orig.verify(v,k)
    return k,v,rows

def explore(d,l,project=True):
    tic=cpu()
    api,dz,dx,zz,xx=system(d,l,project)
    w=mid_clock(api.t,l)
    z,x=api.sectors
    prep=cpu()-tic
    p,q,L=belief(np.r_[dz,dx] if zz else d,l,api=api)
    bp=cpu()-tic-prep
    zs,xs=[],[]
    recs=[]
    def decide(pi,name,runs):
        k,v,entries=score(z,pi,dz,zs,zz)
        offset=zz.shift if zz else 0
        keys=sorted(entries,key=lambda t:-entries[t].score)
        recs.append(dict(name=name,word=k,gap=top(entries),classes=len(keys),runs=runs,
                         scores=[[int(a)^offset,entries[keys[0]].score-entries[a].score] for a in keys[:12]],
                         cumulative_s=cpu()-tic))
        return v
    new,n=z.generate(p,dz,32)
    zs.extend(new)
    decide(p,'soft',n)
    for j in range(3):
        new,m=x.generate(q,dx,24,j)
        xs.extend(new)
        _,xc,_=score(x,q,dx,xs,xx)
        cond,_=w.conditional((1,xc))
        new,n=z.generate(cond,dz,48,j)
        zs.extend(new)
        zc=decide(cond,'pass'+str(j+1),n)
        q,_=w.conditional((0,zc))
    decide(p,'rescore',0)
    return dict(projected=bool(zz),setup=prep,belief=bp,stages=recs)

def batch(arg):
    folder,j,end,project=arg
    path=folder/f'{j:03d}.json'
    if path.exists():return
    d,l=dev()
    install()
    t=cpu()
    rows=[]
    for k in range(j,end):
        rec=explore(d[k],l[k],project)
        rec['shot']=k
        rows.append(rec)
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(rows))
    tmp.replace(path)
    print(folder.name,j,end,'CPU',round(cpu()-t,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--full',action='store_true')
    a=p.parse_args()
    folder=ROOT/'cache'/('fulldual' if a.full else 'reduced')
    folder.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as pool:
        list(pool.map(batch,[(folder,j,j+5,not a.full) for j in range(0,200,5)]))
