"""Create five fresh local filesets with the original v1 simulator. No network calls."""
import os,sys,hashlib,subprocess,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
REF=json.loads((ROOT.parent/'phase11/results/local.json').read_text())
CELL=REF['instance']
SEEDS=tuple(range(14028801,14028806))
N=2000
TOTAL=N*len(SEEDS)
R=ROOT/'results'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def source(s):
    return Path(os.environ.get('QA_14',ROOT/'cache'/'sample'))/str(s)
def tool():
    kit=Path(os.environ['QA_KIT']).resolve()
    f=kit/'verifiers/lossdec_sim.py'
    if digest(f)!=REF['simulator_sha256'] or digest(kit/'instances/lossdec'/(CELL+'.json'))!=REF['instance_sha256']:
        raise ValueError('unrecognized lossdec kit')
    return f

def sample(s):
    dest=source(s)
    if dest.exists():raise FileExistsError(dest)
    cmd=[sys.executable,'-I',str(tool()),'sample',CELL,str(s),str(dest)]
    out=subprocess.run(cmd,capture_output=True,text=True,check=True)
    meta=json.loads(out.stdout)
    if meta['stim']!=REF['stim'] or meta['shots']!=N:raise ValueError('simulator')
    print(s,meta['stim'],meta['shots'],flush=True)

if __name__=='__main__':
    import numpy,stim
    if numpy.__version__!=REF['numpy'] or stim.__version__!=REF['stim']:raise ValueError('environment')
    with ThreadPoolExecutor(1) as pool:list(pool.map(sample,SEEDS))
