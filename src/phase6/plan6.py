"""Fixed design. All counts concern failures of a whole 12-round shot."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
RES=ROOT/'results'
P5=ROOT.parent/'phase5'
SETS=('X','Z')
BLOCKS={4:96,5:16,6:8}
STREAMS=4
SIZE=1024
CELLS=[(b,r) for r in BLOCKS for b in SETS]
def seed(b,r,s):
    if b not in SETS or r not in BLOCKS or s not in range(STREAMS):raise ValueError('unknown stream')
    return 6100000+10000*r+1000*SETS.index(b)+s
def name(b,r,i):
    return f'{b}{r}_{i:03d}'
def all_blocks():
    return [(b,r,i) for b,r in CELLS for i in range(BLOCKS[r])]
