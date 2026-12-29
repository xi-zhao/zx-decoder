"""Independent balanced trial of BB144 memory readout for the same neutral-atom circuits."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
P6=ROOT.parent/'phase6'
sys.path.insert(0,str(P6))
from plan6 import SIZE,STREAMS,SETS,CELLS,name
DATA=ROOT/'data'
BASE=ROOT/'base'
RES=ROOT/'results'
DEV=ROOT/'dev'
BLOCKS={4:96,5:16,6:16}
def seed(b,r,s):
    if (b,r) not in CELLS or s not in range(STREAMS): raise ValueError('unknown stream')
    return 7100000+10000*r+1000*SETS.index(b)+s
def blocks():
    return [(b,r,i) for b,r in CELLS for i in range(BLOCKS[r])]
