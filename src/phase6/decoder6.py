"""Run the archived phase-5 decoder on a single selected memory and noise point."""
import sys
from plan6 import ROOT,CELLS
_bound=None

def bind(basis,rate):
    global _bound
    if (basis,rate) not in CELLS:raise ValueError('unknown BB144 configuration')
    if _bound is None:
        path=ROOT/f'build/{basis}{rate}/phase5'
        if not (path/'build/libbbfeed.so').exists():raise RuntimeError('run python build6.py first')
        sys.path.insert(0,str(path))
        import decode5
        if decode5.ROOT!=path:raise RuntimeError('unexpected decoder import')
        _bound=(basis,rate)
    if _bound!=(basis,rate):raise RuntimeError('select one configuration per process')
    import decode5
    return decode5

if __name__=='__main__':
    import argparse,numpy as np
    p=argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('--basis',choices=['X','Z'],required=True)
    p.add_argument('--per-mille',type=int,choices=[4,5,6],required=True)
    p.add_argument('--limit',type=int)
    p.add_argument('--threads',type=int,default=1,choices=[1,4])
    p.add_argument('--output')
    args=p.parse_args()
    api=bind(args.basis,args.per_mille)
    with np.load(args.input) as v:
        if 'basis' in v and v['basis'].item()!=args.basis:raise ValueError('mismatched basis')
        if 'p' in v and float(v['p'])!=args.per_mille/1000:raise ValueError('mismatched p')
        bits=api.decode(v['det'][:args.limit],v['lost'][:args.limit],threads=args.threads)
    if args.output:np.save(args.output,bits)
    else:
        for rec in bits:print(''.join(str(int(k)) for k in rec))
