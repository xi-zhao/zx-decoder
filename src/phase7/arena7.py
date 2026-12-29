"""Snapshot of public leaderboards. No accounts, submissions or ranked batches."""
import csv,json,urllib.request
from pathlib import Path
DEST=Path(__file__).resolve().parent/'comparison'
CELLS=['bb288-midswap-corr-p4e-3-q6e-3-v1','bb288-midswap-corr-p4e-3-q8e-3-v1',
       'bb144-midswap-corr-p4e-3-q6e-3-v1','bb144-midswap-jila-v1','bb144-midswap-corr-q3p5e-3-v1',
       'bb72-midswap-indep-q5e-3-v1','bb288-midswap-corr-q3p5e-3-v1']

def gather():
    out=[]
    for cell in CELLS:
        url='https://qarena.ai/api/v0/leaderboard/lossdec/'+cell
        with urllib.request.urlopen(url,timeout=25) as stream: ranking=json.load(stream)
        if ranking['instance']!=cell:raise ValueError(cell)
        for entry in ranking['best_per_user']:
            sc=entry['score']
            out.append(dict(cell=cell,user=entry['user'],submission=entry['number'],created=entry['created'],
                errors=sc['errors'],shots=sc['shots'],rounds=sc['rounds'],source=url))
    return out

if __name__=='__main__':
    rows=gather()
    with (DEST/'arena.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for c in CELLS:
        print(c,[(v['user'],v['errors'],v['shots']) for v in rows if v['cell']==c])
