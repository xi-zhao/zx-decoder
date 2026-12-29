"""Local manifests of the frozen policy, inputs and decisions."""
import json,os
from pathlib import Path
from cohort14 import ROOT,R,CELL,digest

LOCK=R/'frozen.sha256'
SEAL=R/'seal.sha256'
OLD=ROOT.parent/'phase13'

def write(dest,items):
    with dest.open('x') as f:
        for p in items:f.write(f'{digest(p)}  {os.path.relpath(p,ROOT)}\n')

def verify(path):
    rows=path.read_text().splitlines()
    if not rows:raise ValueError('empty seal')
    for row in rows:
        sha,name=row.split(None,1)
        if digest(ROOT/name)!=sha:raise ValueError('changed '+name)

def native():
    m=json.loads((OLD/'results/native.json').read_text())
    if any(digest(OLD/f)!=sha for f,sha in m['binaries'].items()):
        print('Different native build. Treat as a numerical replication.',flush=True)
    folder=Path(os.environ.get('QA_PRACTICE',ROOT.parent/'phase7/practice'))/(CELL+'-dev')
    if digest(folder/'table.npz')!=m['geometry_table']:raise ValueError('circuit table changed')

def freeze():
    from visible14 import inputs
    inputs()
    native()
    dep=OLD/'results/frozen.sha256'
    prior=[]
    for line in dep.read_text().splitlines():
        sha,name=line.split(None,1)
        if digest(OLD/name)!=sha:raise ValueError('v13 drift')
        prior.append(OLD/name)
    files=[ROOT/'protocol.md',ROOT/'design.md',*sorted(ROOT.glob('*.py')),
           *sorted((ROOT/'tests').glob('*.py')),R/'inputs.json',R/'selection.json',
           *sorted((R/'development').glob('*.jsonl')),dep,*prior]
    write(LOCK,files)
    print('Locked',digest(LOCK))
if __name__=='__main__':freeze()
