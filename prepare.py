"""Compile V15 geometry from the five pinned, public QArena practice files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / "practice.json").read_text())
CACHE = ROOT / "build" / "practice"
DATA = CACHE / SPEC["instance"]


def obtain(spec, source):
    name = spec["name"]
    dest = DATA / name
    if dest.exists():
        raw = dest.read_bytes()
    elif source is not None:
        raw = (source / name).read_bytes()
    else:
        url = f"https://qarena.ai/files/lossdec/{SPEC['instance']}/{name}"
        print(f"Downloading {name}", flush=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            raw = response.read(spec["bytes"] + 1)
    if len(raw) != spec["bytes"] or hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError(f"Unexpected size or SHA-256 for {name}. Check the source and cache.")
    if not dest.exists():
        dest.write_bytes(raw)


def prepare(source=None):
    DATA.mkdir(parents=True, exist_ok=True)
    for spec in SPEC["experiments"][0]["files"].values():
        obtain(spec, source)
    # The compiler uses the public file descriptors and physical parameters only.
    (DATA / "meta.json").write_text(json.dumps(SPEC))
    os.environ["QA_PRACTICE"] = str(CACHE)
    sys.path.insert(0, str(ROOT / "src" / "phase7"))
    from arena_data7 import compile_circuit
    compile_circuit(288)
    print("Ready", DATA / "table.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Read the five public files from this directory offline")
    prepare(parser.parse_args().source)
