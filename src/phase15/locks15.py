"""Check every archived dependency and freeze the inputs to the paired comparison."""
import json
import os
from pathlib import Path

from cohort import ROOT, R, P14, MANIFEST, CELL, digest, SEEDS, TOTAL
from locks14 import LOCK as V14_LOCK, SEAL as V14_SEAL, verify as verify14

LOCK = R / 'frozen.sha256'
SEAL = R / 'seal.sha256'
NATIVE = P14.parent / 'phase13/results/native.json'


def manifest(files):
    names = sorted({os.path.relpath(f.resolve(), ROOT) for f in files})
    return ''.join(f'{digest(ROOT / name)}  {name}\n' for name in names)


def save(path, payload):
    if isinstance(payload, str):
        payload = payload.encode()
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f'result disagrees with existing {path.name}')
        return
    tmp = path.with_suffix(path.suffix + '.part')
    tmp.write_bytes(payload)
    tmp.replace(path)


def verify(path):
    names = set()
    for line in path.read_text().splitlines():
        h, name = line.split(None, 1)
        f = (ROOT/name).resolve()
        if f in names or not f.is_relative_to(ROOT.parent) or digest(f) != h:
            raise ValueError(f'manifest mismatch for {name}')
        names.add(f)
    if not names:
        raise ValueError('empty manifest')
    return names


def native():
    from geometry11 import PRACTICE, public
    from cohort import REF
    import numpy
    import stim
    if (stim.__version__, numpy.__version__) != (REF['stim'], REF['numpy']):
        raise ValueError('dependency drift')
    public()
    arch = json.loads(NATIVE.read_text())
    for rel, code in arch['binaries'].items():
        if digest(NATIVE.parents[1]/rel) != code:
            raise ValueError(f'native binary drift {rel}')
    if digest(PRACTICE/'table.npz') != arch['geometry_table']:
        raise ValueError('response table drift')


def freeze():
    import common
    from rank15 import choice
    native()
    verify14(V14_LOCK)
    verify14(V14_SEAL)
    spec = json.loads(MANIFEST.read_text())
    if (spec['unique'], spec['seeds'], spec['instance']) != (TOTAL, list(SEEDS), CELL):
        raise ValueError('unexpected BB288 trial')
    deps = [P14 / line.split(None, 1)[1] for line in V14_LOCK.read_text().splitlines()]
    files = [V14_LOCK, V14_SEAL, NATIVE, MANIFEST, *deps, ROOT/'protocol.md', ROOT/'design.md',
             R/'selection.json', R/'historical.jsonl.gz', *ROOT.glob('*.py'), *(ROOT/'tests').glob('*.py')]
    save(LOCK, manifest(files))
    print(choice(), 'frozen', digest(LOCK))


if __name__ == '__main__':
    freeze()
