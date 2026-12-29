# Inside ZX Decoder V15

The target is the whole logical word. For detector record $D$ and loss flags $F$,
the ideal decision sums over physical histories $E$ that induce the same logical word.

$$
\hat L=\arg\max_L\sum_{E\in\mathcal C_L}P(E\mid D,F).
$$

The implementation searches a finite set of plausible histories. Its scores
approximate relative evidence for ranking. They are not calibrated posteriors.

## What survives a loss

If one random readout bit $r$ flips three detectors, then $d_i=s_i\oplus r$.
The pairwise parity $d_1\oplus d_2=s_1\oplus s_2$ still carries information.
In the BB288 practice geometry, window 5184 has a shared readout response on
D2597, D2606, D2618 and L3, L4, L6, L11. These seven changes share one bit.

[aligned.py](src/phase11/aligned.py) intersects the binary response spaces
for the possible onset gates. All 5,472 windows have exactly one common
nonzero response in this geometry. In 4,632 windows at least one supplied
basis leaves it implicit. [readouts.py](src/phase11/readouts.py) performs
the elimination and tracks the logical shift. If elimination leaves a pure
logical ambiguity, [dual.py](src/phase11/dual.py) keeps the full graph.

[window7.py](src/phase7/window7.py) and [soft11.py](src/phase11/soft11.py)
treat the first loss time as a hidden variable. If both atoms enter a gate
alive and A is lost there, B is lost at that gate with probability
$c+(1-c)q=0.371792$ under this instance's noise law. This shared history gives
the complementary detector sector information about the requested logical word.

## Search and ranking

[replay.py](src/phase14/replay.py) builds the initial pool and checks the
physical witnesses. The [review gate](src/phase14/ranking14.py) requires
an active V13 search and either a score gap of at most 12 or at least 2,000
candidate classes. Unreviewed shots retain the prefix ranking. For reviewed
shots, [common.py](src/phase15/common.py) archives the initial and two
refinement stages of [exchange](src/phase14/exchange.py) and
[paired search](src/phase14/reciprocal.py).

For the paired generator, let $m$ be the median of $R-J$ over distinct Z
supports, using the first occurrence of each support. Here $J$ and $R$ are the
forward and reverse joint scores. With the frozen parameters
`[0, 0.5, 0, 1]`, [rank15.py](src/phase15/rank15.py) assigns the row score

$$
s=J+\tfrac12(R-J-m)
$$

when reverse evidence exists, and $s=J$ otherwise. Each distinct support $z$
keeps its best row score. The final class score is

$$
S(L)=\log\sum_{z\in L}\exp\left(\max_{i:z_i=z}s_i\right).
$$

Different supports can still have overlapping local FEED neighborhoods.
A missing class cannot win. Of the 42 failures in the local 10,000-shot
test, 31 lacked the correct class in the final pool. V14 failed on 43 of
the same records. V15 fixed two and introduced one error, so this comparison
does not establish a statistically reliable improvement over V14.

## Reproducing the inference path

The [CLI](decode.py) calls the same `run15.decode` and `run15.validate`
functions as the ranked entry and selects `item[4][0]`. [V15.sha256](V15.sha256)
covers the frozen Python and C++ source files and four small configuration files.
The numbered source directories preserve the original module layout. Only
the inference entry point is supported here. Historical research scripts may
refer to datasets and experiments outside this release.

- The 61 Python and C++ source files are byte-for-byte copies from the V15
  inference deployment, with the native sources regrouped for the Makefile.
  The JSON configurations retain just the relevant instance and selections.
- The standalone build, CLI, practice-data preparation and tests are release
  adapters. The original deployment manifest digest is
  `931f39e85bb13bd213a821dc69936c5830221242ad7e1921a7beaed43d2c4edf`.
  The original research freeze manifest digest is
  `465207bd29cdfa0a134ea9b0691ae4d09a0ba79df1f706b80afa4c5c08451177`.
- The reference deployment used Python 3.11.5, GCC 13.3, NumPy 2.2.6,
  SciPy 1.15.3 and FEED 0.2.0. The Python wheel supplies FEED's problem
  representation. The native bridge uses a locally adapted CPU implementation
  including the single-class free-energy report in [free7.cpp](native/feed/free7.cpp).
- Floating-point and search ordering can affect results. In a historical
  cross-environment comparison, 2 of 1,370 top predictions differed. The
  public demo checks execution and bit order. It does not reproduce the
  private ranked batch or independently establish the reported error rate.

## Checks on this release

Before publication, the release build reconstructed all 23 arrays of the
original geometry table byte for byte from the public practice files. On ten
historical regression records, including four entering the extra review,
the ordered V14 and V15 top-five lists matched all ten archived digests.
These records are a compatibility check, separate from the accuracy evaluations.
The public tests use only the practice inputs and synthetic score examples.
