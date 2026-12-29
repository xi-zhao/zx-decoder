"""One frozen BB288 physical search. Both ranking policies receive the same records."""
from time import thread_time as cpu

from cohort import P14
from policy14 import selected, gated, run, run_pairs
from replay import follow, verify
from aligned import install


def capture(*data):
    """Trace v14's review before taking a maximum. No extra inference calls."""
    meta, api, dz, dx, zz, xx, lost, p, pi, prior, helpers, f, keys, joint = data
    offset = int(zz.shift) if zz else 0
    old = [int(k) ^ offset for k in keys]
    if old[0] != meta['v13']:
        raise ValueError('prefix disagreement')
    if not gated(meta['active13'], meta['gap13'], len(keys)):
        return old, None
    method, depth = selected()
    if (method, depth) != ('archive-ab', 2):
        raise ValueError('v14 physical search changed')
    # Identical Z supports receive a single identifier across generators/rounds.
    # Only distinct observed supports can contribute additional physical mass.
    ids = {}
    witnesses = {}

    def row(k, entry, score, forward, reverse):
        k = int(k)
        raw = entry.path.tobytes()
        ident = ids.setdefault(raw, len(ids))
        if ident not in witnesses:
            if verify(api.sector(0), dz, zz, entry, k) != (k ^ offset):
                raise ValueError('invalid physical representative')
            witnesses[ident] = k
        if witnesses[ident] != k:
            raise ValueError('conflicting logical labels')
        return [k ^ offset, float(score), float(forward), reverse, ident,
                float(entry.entropy), float(entry.count)]

    h = {'A': [], 'B': []}
    for candidates, votes, order, _ in run(data, depth):
        h['A'].append([row(k, candidates[k], candidates[k].score, votes[k], None) for k in order])
    for candidates, _ in run_pairs(data, depth):
        h['B'].append([row(k, entry, score, forward, float(reverse))
                       for k, score, forward, reverse, entry, _ in candidates])
    if any(len(v) != depth + 1 or not all(v) for v in h.values()):
        raise ValueError('truncated physical search')
    return old, h


def generate(det, lost):
    start = cpu()
    old, h = follow(det, lost, capture)
    return old, h, cpu() - start
