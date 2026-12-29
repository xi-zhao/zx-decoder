"""QArena public practice cells only. No ranked batch, loss gates or logical targets."""
import os,sys,json,hashlib,urllib.request
from pathlib import Path
import numpy as np
from plan7 import ROOT
from arena7 import CELLS as ARENA
def directory(n):
    if n not in (144,288):raise ValueError('only the two fixed Mid-SWAP practice circuits')
    return Path(os.environ.get('QA_PRACTICE',ROOT/'practice'))/(ARENA[0 if n==288 else 2]+'-dev')

def data(n):
    root=directory(n)
    root.mkdir(parents=True,exist_ok=True)
    def obtain(url,file):
        if not file.exists():
            with urllib.request.urlopen(url,timeout=120) as x:blob=x.read()
            tmp=file.with_suffix('.part')
            tmp.write_bytes(blob)
            tmp.replace(file)
        return file
    meta=json.loads(obtain('https://qarena.ai/instances/lossdec/'+root.name+'.json',root/'meta.json').read_text())
    assert meta['mode']=='debug' and meta['instance']==root.name and meta['parameters']['n']==n
    trial=meta['experiments'][0]
    paths={}
    for role in ('circuit','dem_base','envelopes','dets','loss'):
        f=trial['files'][role]
        file=obtain('https://qarena.ai/files/lossdec/'+root.name+'/'+f['name'],root/f['name'])
        if hashlib.sha256(file.read_bytes()).hexdigest()!=f['sha256']:raise ValueError(role)
        paths[role]=file
    def bits(role,num):
        v=np.fromfile(paths[role],dtype=np.uint8).reshape(meta['shots'],-1)
        return np.unpackbits(v,axis=1,bitorder='little',count=num).astype(bool)
    return (paths,meta['parameters'],bits('dets',trial['detectors']),bits('loss',trial['lossable']))

def compile_circuit(n):
    import stim
    paths,p,_,_=data(n)
    env=json.loads(paths['envelopes'].read_text())
    coords=stim.Circuit.from_file(paths['circuit']).get_detector_coordinates()
    groups=[{},{}]
    obs=[];dem={}
    def index(ds,o):
        ids=[]
        for a,g in enumerate(groups):
            sig=tuple(sorted(d for d in ds if axis[d]==a))
            idx=g.setdefault(sig,len(g)) if sig else -1
            if a==0:
                if not sig: assert o==0
                elif idx==len(obs):obs.append(o)
                else: assert obs[idx]==o
            ids.append(idx)
        return tuple(ids)
    axis=[int(coords[j][-1]) for j in range(len(coords))]
    for line in paths['dem_base'].read_text().splitlines():
        if not line.startswith('error('):continue
        v,*els=line.split()
        prob=float(v[6:-1]);ds=[];o=0
        for k in els:
            if k.startswith('D'):ds.append(int(k[1:]))
            elif k.startswith('L'):o^=1<<int(k[1:])
            else:raise ValueError(k)
        key=index(ds,o)
        x=dem.get(key,0.)
        dem[key]=x+prob-2*x*prob
    meas=[];masks=[];ptr=[0];prior=[];slot={}
    q,c=p['q'],p['c']
    for idx,w in enumerate(env['windows']):
        assert idx==w['wid']
        for j,gate in enumerate(w['gates']):
            slot[idx,gate]=len(meas)
            meas.append(idx);prior.append(q*(1.-q)**j)
            for ds,o in env['envelopes'][f'{idx}:{gate}']:
                a,b=index(ds,o)
                if (a>=0)==(b>=0):raise ValueError('response projection')
                masks.append((a,b))
            ptr.append(len(masks))
    nz,nx=map(len,groups)
    mask=np.array([a if a>=0 else nz+b for a,b in masks])
    ptr=np.asarray(ptr)
    corr=np.array([[slot[g['wid_c'],g['gid']],slot[g['wid_t'],g['gid']]] for g in env['gates']])
    pair=c*q+(1.-c)*q*q
    F=np.array([[1.,1.,1.],[1.,pair/(q*q),1.-c],[1.,1.-c,(1.-2*q+pair)/(1.-q)**2]])
    logF=np.tile(np.log(F),(len(corr),1,1))
    iz,ix=np.asarray(list(dem)).T
    both=(iz>=0)&(ix>=0)
    prob=np.array(list(dem.values()))
    def marginal(k,size):
        ok=k>=0
        return -.5*np.expm1(np.bincount(k[ok],np.log1p(-2*prob[ok]),minlength=size))
    solo_z=np.zeros(nz);solo_x=np.zeros(nx)
    solo_z[iz[ix<0]]=prob[ix<0];solo_x[ix[iz<0]]=prob[iz<0]
    t=dict(nz=nz,nx=nx,mask=mask,meas=np.asarray(meas),ptr=ptr,labels=np.array(obs),
           corr=corr,logF=logF,shift=F[:,2],share=np.asarray(prior),iz=iz[both],ix=ix[both],joint=prob[both],
           zbase=marginal(iz,nz),xbase=marginal(ix,nx),zsolo=solo_z,xsolo=solo_x)
    for a,g in enumerate(groups):
        sector=np.flatnonzero(np.array(axis)==a)
        t['det'+str(a)]=sector
        t['ptr'+str(a)]=np.cumsum([0]+list(map(len,g)),dtype=np.int32)
        t['idx'+str(a)]=np.searchsorted(sector,[k for row in g for k in row]).astype(np.int32)
    dest=directory(n)/'table.npz'
    np.savez_compressed(dest,**t)
    print(n,nz,nx,len(t['iz']),len(mask),len(corr),flush=True)

def read(n):
    with np.load(directory(n)/'table.npz') as file:t=dict(file)
    t['pairw']=t['meas'][t['corr']]
    t['occ']=np.repeat(np.arange(len(t['meas'])),np.diff(t['ptr']))
    t['mwire']=t['meas'][t['occ']]
    t['base']=np.r_[t['zbase'],t['xbase']]
    other=np.empty(len(t['meas']),int)
    other[t['corr'].ravel()]=t['pairw'][:,::-1].ravel()
    t['other']=other
    return t
if __name__=='__main__':
    for n in (144,288):compile_circuit(n)
