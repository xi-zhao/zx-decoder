"""Shared physics, two measured final rankers, no truth files or interim scoring."""
import argparse
import csv
import gzip
import io
import json
import struct
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from time import thread_time_ns

import numpy as np

from cohort import CACHE, R, N, TOTAL, SEEDS, MANIFEST, source, digest
from common import generate, install
from locks15 import verify, LOCK, SEAL, manifest, native, save
from visible14 import visible
from ranking14 import merge
from rank15 import rank, choice

BATCH = 10
BLIND = CACHE / 'blind'
FIELDS = ['seed', 'shot', 'trigger', 'classes', 'v14', 'v15', 'shared_s', 'v14_ns', 'v15_ns']


@lru_cache(maxsize=1)
def batch_inputs(seed):
    reference = json.loads(MANIFEST.read_text())['visible'][str(seed)]
    blocks = visible(source(seed), reference)
    return tuple(np.unpackbits(x, axis=1, bitorder='little').view(bool) for x in blocks)


def initialize():
    verify(LOCK)
    install()
    choice()


def decide(old, h, common_time, method):
    if h is None:
        return [common_time, 0, 0, old[:5], old[:5], old, None]
    tic = thread_time_ns()
    previous = merge(h, 'archive-ab', 2)
    mid = thread_time_ns()
    current = rank(h, method)[:5]
    end = thread_time_ns()
    labels = sorted({r[0] for stages in h.values() for stage in stages for r in stage})
    return [common_time, mid-tic, end-mid, previous, current, labels, h]


def decode(det, lost):
    """After initialize(), consume one detector vector and one loss flag vector."""
    return decide(*generate(det, lost), choice())


def work(start):
    path = BLIND / f'{start:06d}.json'
    if path.exists():
        return
    seed, first = divmod(start, N)
    d, l = batch_inputs(SEEDS[seed])
    items = [decode(d[i], l[i]) for i in range(first, first + BATCH)]
    save(path, json.dumps([start, items], separators=(',', ':'), allow_nan=False))


def valid(v):
    return (0 < len(v) <= 4096 and len(v) == len(set(v)) and
            all(type(i) is int and 0 <= i < 4096 for i in v))


def validate(item):
    shared, t14, t15, a, b, labels, h = item
    if not (valid(a) and valid(b) and valid(labels) and shared > 0 and
            min(5, len(labels)) == len(a) == len(b) and set(a+b) <= set(labels)):
        raise ValueError('invalid ranking or CPU time')
    if h is None:
        if not (a == b == labels[:5] and t14 == t15 == 0):
            raise ValueError('inactive disagreement')
    else:
        if min(t14, t15) <= 0 or set(h) != {'A', 'B'} or not all(len(s) == 3 for s in h.values()):
            raise ValueError('incomplete review')
        old = merge(h, 'archive-ab', 2)
        new = rank(h, choice())
        if a != old or b != new[:5] or sorted(new) != labels:
            raise ValueError('non-reproducible ranking')


def seal():
    verify(LOCK)
    table = io.StringIO()
    writer = csv.writer(table, lineterminator='\n')
    writer.writerow(FIELDS)
    payloads = [io.BytesIO(), io.BytesIO()]
    classes = io.BytesIO()
    records = io.BytesIO()
    for start in range(0, TOTAL, BATCH):
        idx, rows = json.loads((BLIND/f'{start:06d}.json').read_text())
        if idx != start or len(rows) != BATCH:
            raise ValueError('wrong checkpoint')
        for i, item in enumerate(rows, start):
            validate(item)
            shared, t14, t15, a, b, labels, h = item
            writer.writerow([SEEDS[i//N], i % N, int(h is not None), len(labels),
                             a[0], b[0], shared, t14, t15])
            for group in [a, b, labels]:
                classes.write(struct.pack(f'<{len(group)+1}H', len(group), *group))
            for pr, lst in zip(payloads, [a, b]):
                pr.write(struct.pack('<H', lst[0]))
            if h is not None:
                records.write((json.dumps([i, h], separators=(',', ':'), allow_nan=False)+'\n').encode())
    files = {'decisions.csv': table.getvalue().encode(),
             'classes.u16.gz': gzip.compress(classes.getvalue(), mtime=0, compresslevel=5),
             'evidence.jsonl.gz': gzip.compress(records.getvalue(), mtime=0, compresslevel=5),
             'v14.b8': payloads[0].getvalue(), 'v15.b8': payloads[1].getvalue()}
    for name, content in files.items():
        save(R/name, content)
    save(SEAL, manifest([LOCK, *[R/name for name in files]]))
    verify(SEAL)
    print('sealed', TOTAL, digest(SEAL), flush=True)


def run(workers):
    if SEAL.exists():
        raise FileExistsError(SEAL)
    verify(LOCK)
    native()
    BLIND.mkdir(exist_ok=True, parents=True)
    save(BLIND/'frozen', digest(LOCK))
    if TOTAL % BATCH or N % BATCH:
        raise ValueError('bad batch size')
    pending = [i for i in range(0, TOTAL, BATCH) if not (BLIND/f'{i:06d}.json').exists()]
    done = TOTAL - len(pending)*BATCH
    start = time.monotonic()
    print('start', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
          'workers', workers, 'previous', done, digest(LOCK), flush=True)
    with ProcessPoolExecutor(workers, initializer=initialize) as pool:
        for job in as_completed([pool.submit(work, i) for i in pending]):
            job.result()
            done += BATCH
            if done == BATCH or done % 100 == 0:
                print('completed', done, 'wall_s', round(time.monotonic() - start, 2), flush=True)
    seal()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    run(parser.parse_args().workers)
