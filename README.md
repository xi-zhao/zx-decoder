# ZX Decoder · V15

**Two sectors. One physical history. No neural networks.**

ZX is a CPU decoder for delayed atom loss in neutral-atom quantum LDPC memories.
It uses the X and Z detector records to infer when atoms were lost, then compares
physical explanations for each candidate logical word.

This release contains the inference code used for [QArena lossdec submission #56](https://qarena.ai/b/lossdec/s/56).
It targets the **[[288, 12, 18]] BB code**, 18 rounds of Mid-SWAP Z memory,
with correlated loss at `p = 0.004`, `q = 0.006`, `c = 0.368`.
The layout, search budgets and ranking are specific to this instance.

| Evaluation | Incorrect 12-bit words | Error per shot |
| --- | ---: | ---: |
| [QArena #56](https://qarena.ai/b/lossdec/s/56), accepted | 9 / 2,000 | 0.45% |
| Separate local blind test with the official simulator | 42 / 10,000 | 0.42% |

Every shot received a prediction. One or more wrong logical bits count as one
failed shot. The local result has a one-sided 95% Clopper–Pearson upper bound
of **0.5429%**. The two evaluations used different samples. Both are simulations.

## Quick start

Tested on Linux x86-64 with Python 3.12, GCC 14 and GNU Make.
Use a C++20 compiler and build on the CPU where you plan to run the decoder.
From a fresh checkout, run the following commands.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make -j2
python prepare.py
python decode.py --demo --limit 3
make test
```

Preparation downloads about 24 MB of public QArena practice files, verifies
their SHA-256 digests and compiles the geometry locally. No account, ranked
batch, true loss times or answer key is required. To prepare offline, place the
five files named in [practice.json](practice.json) in one directory and use
`python prepare.py --source /path/to/files`. Decoding runs offline.

The demo prints one JSON object per shot. The first three reference words are
`2811`, `2654` and `2045`. A typical line looks like this.

```json
{"shot": 0, "word": 2811, "top5": [2811, 3941, 3464, 2238, 2812], "classes": 5, "review": false}
```

`word` is the top prediction. `top5` lists up to five distinct logical words
in ranking order. `classes` counts the final candidates. `review` indicates
whether V15 used the additional two-generator search and free-energy ranking.

## Decode your own records

Supply matching records for [this exact QArena instance](https://qarena.ai/b/lossdec/leaderboard?i=bb288-midswap-corr-p4e-3-q6e-3-v1).
Each row has 5,184 detector bits (648 bytes) and 5,472 loss flags (684 bytes).
Bits are packed least significant bit first in the original detector and loss-window
order. The output file holds one little-endian unsigned 16-bit integer per shot,
with bit *i* representing logical observable *i* in bits 0–11.

```sh
python decode.py --dets Z.dets.b8 --loss Z.loss.b8 --workers 2 --output words.b8
```

Use a new output path. Increase the worker count only if memory allows.
The CLI preserves shot order. The raw words file does not include a competition
batch identifier or a submission envelope. No command contacts a submission API.

## What the decoder computes

1. **Eliminate shared random readout bits.** For each flagged window, find
   the common response across possible loss times. Project that response out
   of the detector constraints and track its logical offset. Check the lifted
   physical representative against the original record.
2. **Infer loss times.** A flag identifies a missing atom. Its loss time is
   latent. Message passing uses the gate order, joint loss law and correlated
   Pauli responses to estimate which faults remain plausible.
3. **Exchange X and Z evidence.** Candidate explanations in one sector change
   the conditional priors in the other. Difficult cases retain competing
   explanations across two search strategies and two rounds of refinement.
4. **Rank logical classes.** FEED estimates local free energies. V15 combines
   forward and reverse scores and sums the weight of distinct observed Z
   supports within each class. Repeated sightings of a support contribute once.

See [the implementation guide](METHOD.md) for the equations, source map,
test conditions and limits of the approximation.

## Credits and licensing

Developed by [xi-zhao](https://github.com/xi-zhao) with AI assistance.
The loss treatment draws on the public descriptions of
[PauliSieve-Loss by yuxinyang2000](https://qarena.ai/b/lossdec/s/41) and
[Loss-aware Guided Frontier by anthony-leverrier](https://qarena.ai/b/lossdec/s/40).
The physical model follows the [QArena loss-decoding benchmark](https://qarena.ai/b/lossdec)
and its [Pauli-envelope description](https://arxiv.org/abs/2612.35183).

The [original research license](LICENSE) limits the covered QEC-BLT-derived
software to academic and other non-commercial use. The [FEED](https://github.com/fault-intolerant/feed/tree/a86bf522c92e5542a1a5532525832b35542c8459)
sources and local adaptations under [native/feed](native/feed) retain their
[MIT notice](native/feed/LICENSE). See also the [FEED paper](https://arxiv.org/abs/2612.35012)
and [QEC-BLT](https://github.com/caltech-practical-qec/QEC-BLT).
QArena's license for the submitted predictions is separate from the source licenses.
