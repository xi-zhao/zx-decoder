"""Version, integrity and disjointness checks for detector and loss-flag records."""
import json,os,hashlib
from pathlib import Path
import numpy as np
from cohort14 import ROOT,R,REF,CELL,N,TOTAL,SEEDS,digest,source,tool

FILE=R/'inputs.json'
NAMES=('Z.dets.b8','Z.loss.b8')

def visible(folder,sums):
    chunks=[]
    for key,width in zip(NAMES,(648,684)):
        f=folder/key
        if f.stat().st_size!=N*width or digest(f)!=sums[key]:raise ValueError('visible stream changed')
        chunks.append(np.fromfile(f,np.uint8).reshape(N,width))
    return chunks

def signatures(blocks):
    return {hashlib.sha256(row).digest() for row in np.hstack(blocks)}

def inputs():
    old=json.loads(FILE.read_text())
    groups=[visible(source(s),old['visible'][str(s)]) for s in SEEDS]
    return tuple(np.unpackbits(np.vstack(v),axis=1,bitorder='little').astype(bool) for v in zip(*groups))

def audit():
    from replay import P13
    from geometry11 import public,dev,PRACTICE
    import stim
    tool()
    prev=json.loads((P13/'results/inputs.json').read_text())
    if (stim.__version__,np.__version__)!=(prev['stim'],prev['numpy']):raise ValueError('versions')
    geom=public()
    if any(digest(geom[k])!=v for k,v in prev['geometry'].items()):raise ValueError('physical geometry')
    if digest(PRACTICE/'table.npz')!=json.loads((P13/'results/native.json').read_text())['geometry_table']:
        raise ValueError('compiled responses')
    if digest(Path(os.environ['QA_KIT'])/'verifiers/lossdec_format.py')!=prev['format_sha256']:
        raise ValueError('official scoring script')
    archive=signatures([np.packbits(x,axis=1,bitorder='little') for x in dev()])
    second=json.loads((ROOT.parent/'phase12/results/inputs.json').read_text())
    for var,m in [('QA_LOCAL',REF),('QA_SECOND',second)]:
        archive.update(signatures(visible(Path(os.environ[var]),m['visible'])))
    for file in sorted((ROOT.parent/'phase11/cache/28846011').glob('raw*.npz')):
        with np.load(file) as data:
            archive.update(signatures([np.packbits(data[k],axis=1,bitorder='little') for k in ['det','lost']]))
    for seed,files in prev['visible'].items():
        archive.update(signatures(visible(Path(os.environ.get('QA_13',P13/'cache/sample'))/seed,files)))
    if len(archive)!=16200:raise ValueError('prior data')
    hashes={}
    current=set()
    for seed in SEEDS:
        sums={key:digest(source(seed)/key) for key in NAMES}
        current.update(signatures(visible(source(seed),sums)))
        hashes[str(seed)]=sums
    if len(current)!=TOTAL or archive&current:raise ValueError('repeat')
    prev.update(visible=hashes,seeds=list(SEEDS),unique=len(current),development_unique=len(archive),
                development_overlap=0)
    content=json.dumps(prev,indent=2)+'\n'
    if FILE.exists() and FILE.read_text()!=content:raise ValueError('input manifest changed')
    FILE.write_text(content)
    print(len(current),'unique fresh pairs, disjoint from',len(archive),'earlier pairs')

if __name__=='__main__':audit()
