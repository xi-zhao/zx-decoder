"""Distinct logical shortlist from the reviewed, detector-compatible BB288 paths."""
# A and B use the same log evidence for Z followed by X. B also checks the
# opposite factorization. Each distinct logical word may keep its best path.
METHODS={'exchange':('A',),'pairs':('B',),'archive-a':('A',),'archive-b':('B',),'archive-ab':('A','B')}

def scores(rows,mode):
    result={}
    cap=max(r[1] for r in rows)
    for k,energy,joint,*other in rows:
        if mode=='exchange':
            value=.5*(energy+joint)
        elif mode=='pairs':
            value=.25*energy+.5*joint+.25*other[0]
        else:
            # The additive origin of the mean-prior Z score depends on the
            # current ensemble. Only a within-round regret is comparable.
            value=joint+(energy-cap)/3.
        if k not in result or result[k]<value:result[k]=value
    return result

def merge(histories,method,depth):
    best={}
    for generator in METHODS[method]:
        stages=histories[generator][:depth+1]
        if not method.startswith('archive'):stages=stages[-1:]
        for rows in stages:
            for k,s in scores(rows,method).items():
                if k not in best or s>best[k]:best[k]=s
    return sorted(best,key=lambda k:-best[k])[:5]

def gated(active,gap,count):
    return active and (gap<=12. or count>=2000)
