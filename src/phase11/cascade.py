"""BB288 adaptive alternation. Restart with a different companion prior only if needed."""
from geometry11 import ROOT,dev
from fast11 import native
from midswap7 import mid_clock
import numpy as np
from time import thread_time as cpu
import argparse
from concurrent.futures import ProcessPoolExecutor

def top(entries):
    scores=sorted([q.score for q in entries.values()],reverse=True)
    return scores[0]-scores[1] if len(scores)>1 else 9999.

def decode(d,l,*,rounds=5,start=None,early=1e5,extra=False):
    api=native()
    t=api.t
    z,x=api.sectors
    w=mid_clock(t,l)
    ds,aux=d[t['det0']],d[t['det1']]
    p=np.maximum(w.conditional(None)[0],np.exp(-512))
    q=p[w.nz:] if start is None else start
    xs,zs=[],[]
    trace=[]
    prev=None
    comp=None
    for j in range(rounds):
        tic=cpu()
        new,xr=x.generate(q,aux,24,j)
        xs.extend(new)
        _,xc,_=x.estimate(q,aux,xs)
        if j and comp is not None and np.array_equal(xc,comp) and not extra:break
        cond,mass=w.conditional((1,xc))
        cand,zr=z.generate(cond,ds,48,j)
        zs.extend(cand)
        word,zc,rows=z.estimate(cond,ds,zs)
        gap=top(rows)
        q,rev=w.conditional((0,zc))
        fixed=prev is not None and np.array_equal(prev,zc)
        trace.append((word,gap,len(rows),xr,zr,cpu()-tic,fixed))
        if (fixed and not extra) or (j>=1 and word==trace[-2][0] and gap>=early):break
        prev,comp=zc,xc
    return trace

def batch(job):
    start,stop,kind=job
    dest=ROOT/'cache'/kind/f'pilot{start:03d}.csv'
    if dest.exists():return
    d,l=dev()
    native()
    if kind.startswith('aligned'):
        from aligned import install
        install()
    tic=cpu()
    tmp=dest.with_suffix('.part')
    with tmp.open('w') as f:
        for j in range(start,stop):
            opts={}
            if kind.endswith('soft'):
                from soft11 import belief
                opts['start']=belief(d[j],l[j])[1]
            trace=decode(d[j],l[j],**opts)
            for k,row in enumerate(trace):
                print(j,k,*row,sep=',',file=f)
            f.flush()
    tmp.replace(dest)
    print(kind,start,stop,'s',round(cpu()-tic,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--kind',choices=['regular','soft','aligned','alignedsoft'],default='regular')
    p.add_argument('--n',type=int,default=200)
    args=p.parse_args()
    (ROOT/'cache'/args.kind).mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(batch,[(j,min(j+10,args.n),args.kind) for j in range(0,args.n,10)]))
    folder=ROOT/'cache'/args.kind
    text='shot,step,word,gap,classes,x_runs,z_runs,step_cpu_s,fixed\n'+''.join(
        (folder/f'pilot{j:03d}.csv').read_text() for j in range(0,args.n,10))
    (ROOT/'results'/(args.kind+'.csv')).write_text(text)
