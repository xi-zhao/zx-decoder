"""Fixed public BB288 Mid-SWAP memory only. No leaderboard API or user credentials."""
import os,sys,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
P7=ROOT.parent/'phase7'
sys.path.insert(0,str(P7))
CELL='bb288-midswap-corr-p4e-3-q6e-3-v1'
PRACTICE=Path(os.environ.get('QA_PRACTICE',P7/'practice'))/(CELL+'-dev')

def public():
    m=json.loads((PRACTICE/'meta.json').read_text())
    if (m['instance'],m['mode'],m['shots'],m['rounds'])!=(CELL+'-dev','debug',200,18):
        raise ValueError('BB288 practice geometry')
    source=m['experiments'][0]['files']
    files={}
    for k in ('circuit','dem_base','envelopes','dets','loss'):
        f=PRACTICE/source[k]['name']
        if hashlib.sha256(f.read_bytes()).hexdigest()!=source[k]['sha256']:raise ValueError(k)
        files[k]=f
    return files

def dev():
    f=public()
    return tuple(np.unpackbits(np.fromfile(f[k],np.uint8).reshape(200,-1),axis=1,bitorder='little').astype(bool)
                 for k in ['dets','loss'])
