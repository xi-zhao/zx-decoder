"""Only visible inputs may be read here. Use the original local lossdec simulator."""
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
P14 = ROOT.parent / 'phase14'
sys.path.insert(0, str(P14))
from cohort14 import CELL, REF, N, digest, tool

R = ROOT / 'results'
CACHE = ROOT / 'cache'
SEEDS = tuple(range(15028801, 15028851))
TOTAL = N * len(SEEDS)
VISIBLE = ('Z.dets.b8', 'Z.loss.b8')
MANIFEST = R / 'inputs.json'


def source(seed):
    if seed not in SEEDS:
        raise ValueError('unknown cohort')
    return Path(os.environ.get('QA_15', CACHE / 'sample')) / str(seed)


def sample(seed):
    dest = source(seed)
    if dest.exists():
        for name, width in zip(VISIBLE, (648, 684)):
            if (dest / name).stat().st_size != N * width:
                raise ValueError('partial batch')
        return
    staging = dest.with_suffix('.part')
    if staging.exists():
        raise FileExistsError(staging)
    cmd = [sys.executable, '-I', str(tool()), 'sample', CELL, str(seed), str(staging)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    meta = json.loads(out.stdout)
    if meta['stim'] != REF['stim'] or meta['shots'] != N:
        raise ValueError('wrong simulator')
    staging.rename(dest)
    print(seed, meta['shots'], flush=True)


def audit():
    import numpy as np
    import stim
    import visible14
    from cohort14 import source as old_source
    # Repeat the previous geometry and 16,200-record uniqueness check. Keep
    # v14's frozen manifest read-only and recompute old hashes directly here.
    from replay import P13
    from geometry11 import public, dev, PRACTICE
    tool()
    old = json.loads(visible14.FILE.read_text())
    if (stim.__version__, np.__version__) != (old['stim'], old['numpy']):
        raise ValueError('versions')
    geom = public()
    if any(digest(geom[k]) != v for k, v in old['geometry'].items()):
        raise ValueError('BB288 geometry')
    if digest(PRACTICE / 'table.npz') != json.loads((P13/'results/native.json').read_text())['geometry_table']:
        raise ValueError('BB288 response table')
    fmt = Path(os.environ['QA_KIT']) / 'verifiers/lossdec_format.py'
    if digest(fmt) != old['format_sha256']:
        raise ValueError('verifier version')
    def signatures(values):
        return visible14.signatures([np.packbits(v, axis=1, bitorder='little') for v in values])
    archive = signatures(dev())
    other = json.loads((ROOT.parent/'phase12/results/inputs.json').read_text())
    for var, m in [('QA_LOCAL', REF), ('QA_SECOND', other)]:
        archive.update(visible14.signatures(visible14.visible(Path(os.environ[var]), m['visible'])))
    for f in sorted((ROOT.parent/'phase11/cache/28846011').glob('raw*.npz')):
        with np.load(f) as data:
            archive.update(signatures([data['det'], data['lost']]))
    prev = json.loads((P13/'results/inputs.json').read_text())
    for seed, files in prev['visible'].items():
        folder = Path(os.environ.get('QA_13', P13/'cache/sample')) / seed
        archive.update(visible14.signatures(visible14.visible(folder, files)))
    for seed, files in old['visible'].items():
        archive.update(visible14.signatures(visible14.visible(old_source(int(seed)), files)))
    if len(archive) != 26200:
        raise ValueError('historical cohorts')
    current, hashes = set(), {}
    for seed in SEEDS:
        sums = {name: digest(source(seed) / name) for name in VISIBLE}
        current.update(visible14.signatures(visible14.visible(source(seed), sums)))
        hashes[str(seed)] = sums
    if len(current) != TOTAL or archive & current:
        raise ValueError('input repetition')
    old.update(visible=hashes, seeds=list(SEEDS), unique=len(current),
               development_unique=len(archive), development_overlap=0)
    content = json.dumps(old, indent=2) + '\n'
    if MANIFEST.exists():
        if MANIFEST.read_text() != content:
            raise ValueError('manifest drift')
    else:
        MANIFEST.write_text(content)
    print(len(current), 'new input pairs, disjoint from', len(archive), 'older pairs', flush=True)


if __name__ == '__main__':
    if '--generate' in sys.argv:
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(sample, SEEDS))
    audit()
