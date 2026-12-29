"""ZX Decoder V15 for BB288 Z memory. Decoding is local and requires no account."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import os
from pathlib import Path
import struct
import sys

from prepare import ROOT, CACHE, DATA

# Each process has its own mutable FEED work buffers.
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["QA_PRACTICE"] = str(CACHE)
sys.path.insert(0, str(ROOT / "src" / "phase15"))

import numpy as np
import run15


def initialize():
    if not (DATA / "table.npz").is_file():
        raise RuntimeError("Run python prepare.py first.")
    if run15.choice() != [0, 0.5, 0, 1]:
        raise ValueError("V15 ranking parameters changed")
    run15.install()


def decode_shot(pair):
    det, loss = pair
    item = run15.decode(det, loss)
    run15.validate(item)
    return {"word": item[4][0], "top5": item[4],
            "classes": len(item[5]), "review": item[6] is not None}


def load_inputs(dets, losses, limit=None):
    """Unpack little-endian detector and window bits in their original order."""
    lengths = []
    for path, width in ((dets, 648), (losses, 684)):
        n, extra = divmod(path.stat().st_size, width)
        if extra or not n:
            raise ValueError(f"Expected nonempty records of {width} bytes in {path}")
        lengths.append(n)
    if lengths[0] != lengths[1]:
        raise ValueError("Mismatched detector and loss record counts")
    if limit is not None and not 1 <= limit <= lengths[0]:
        raise ValueError("The requested limit must fit the input")
    n = limit or lengths[0]

    def unpack(path, width):
        raw = np.fromfile(path, dtype=np.uint8, count=n * width).reshape(n, width)
        return np.unpackbits(raw, axis=1, bitorder="little").view(bool)

    return unpack(dets, 648), unpack(losses, 684)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Use QArena practice inputs")
    parser.add_argument("--dets", type=Path, help="Z.dets.b8")
    parser.add_argument("--loss", type=Path, help="Z.loss.b8")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Create a raw little-endian uint16 file")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.demo:
        if args.dets or args.loss:
            parser.error("Use --demo or a pair of input paths")
        args.dets, args.loss = DATA / "Z.dev.dets.b8", DATA / "Z.dev.loss.b8"
    elif args.dets is None or args.loss is None:
        parser.error("Supply --demo or both --dets and --loss")
    if args.output and args.output.exists():
        parser.error("Choose a new output path")
    try:
        det, loss = load_inputs(args.dets, args.loss, args.limit)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    workers = min(len(det), args.workers)
    context = (ProcessPoolExecutor(workers, initializer=initialize)
               if workers > 1 else nullcontext())
    words = bytearray()
    with context as pool:
        if pool is None:
            initialize()
        predict = pool.map if pool else map
        for i, row in enumerate(predict(decode_shot, zip(det, loss))):
            print(json.dumps({"shot": i, **row}), flush=True)
            words.extend(struct.pack("<H", row["word"]))
    if args.output:
        with args.output.open("xb") as stream:
            stream.write(words)


if __name__ == "__main__":
    main()
