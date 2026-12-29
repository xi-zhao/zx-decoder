"""Checks for the frozen estimator, physical response and public b8 interface."""
import hashlib
import math
from pathlib import Path
import tempfile
import unittest

import decode
import numpy as np
from aligned import align
from fast11 import native
from rank15 import choice, partition, rank, scores
from readouts import reduce_shot


class ReleaseTests(unittest.TestCase):
    def test_source_hashes(self):
        for row in (decode.ROOT / "V15.sha256").read_text().splitlines():
            expected, rel = row.split(maxsplit=1)
            self.assertEqual(hashlib.sha256((decode.ROOT / rel).read_bytes()).hexdigest(),
                             expected, rel)

    def test_b8(self):
        with tempfile.TemporaryDirectory() as folder:
            d, f = (Path(folder) / name for name in ("d", "l"))
            d.write_bytes(bytes([5]) + bytes(647))
            f.write_bytes(bytes(683) + bytes([128]))
            det, lost = decode.load_inputs(d, f)
            self.assertEqual(np.flatnonzero(det).tolist(), [0, 2])
            self.assertEqual(np.flatnonzero(lost).tolist(), [5471])
            f.write_bytes(bytes(1368))
            with self.assertRaises(ValueError):
                decode.load_inputs(d, f)
            f.write_bytes(bytes(683))
            with self.assertRaises(ValueError):
                decode.load_inputs(d, f)

    def test_free_energy(self):
        self.assertEqual(choice(), [0, 0.5, 0, 1])
        self.assertAlmostEqual(partition([-901., -901.], 1), -901 + math.log(2))
        self.assertEqual(partition([-901., -899.], 0), -899.)
        self.assertAlmostEqual(partition([0, -800], .25), 0.)

    def test_only_distinct_supports_add_mass(self):
        a = [3, -4., -80., None, 0, 1., 3.]
        b = [5, -4., -80.25, None, 1, 1., 3.]
        h = dict(A=[[a, b], [a, b], [a, b]], B=[])
        self.assertEqual(scores(h, choice()), {3: -80., 5: -80.25})
        self.assertEqual(rank(h, choice()), [3, 5])
        c = b.copy()
        c[4] = 2
        h["A"][-1].append(c)
        self.assertEqual(rank(h, choice()), [5, 3])
        self.assertAlmostEqual(scores(h, choice())[5], -80.25 + math.log(2))

    def test_bidirectional_offset(self):
        # A common offset in the reverse factorization must not change the scores.
        a, b = [3, 0., -4., -7., 0, 1., 1.], [5, 0., -5., -3., 1, 1., 1.]
        h = dict(A=[], B=[[a, b]])
        before = scores(h, choice())
        self.assertGreater(before[5], before[3])
        a[3] += 26.
        b[3] += 26.
        self.assertEqual(scores(h, choice()), before)


class PracticeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        decode.initialize()
        cls.d, cls.lost = decode.load_inputs(decode.DATA / "Z.dev.dets.b8",
                                             decode.DATA / "Z.dev.loss.b8", 3)

    def test_projection_covariance(self):
        table, stats = align()
        self.assertEqual((stats["windows"], stats["positions"], stats["implicit"]),
                         (5472, 62208, 4632))
        det, lost = self.d[0], self.lost[0]
        _, z, x = reduce_shot(det, lost)
        # Flip the random readout bits for the flagged windows. Only the logical
        # offset may change, by the observable response of the same flips.
        flip = np.zeros(len(table["base"]), dtype=bool)
        flip[table["readout"][lost]] = True
        changed = det.copy()
        shift = 0
        for axis, v in enumerate(np.split(flip, [int(table["nz"])])):
            problem = native().sector(axis).problem
            changed[table[f"det{axis}"]] ^= problem.syndrome_of(v).astype(bool)
            shift ^= problem.logical_class(v)
        _, rz, rx = reduce_shot(changed, lost)
        np.testing.assert_array_equal(z.s, rz.s)
        np.testing.assert_array_equal(x.s, rx.s)
        self.assertEqual(rz.shift, z.shift ^ shift)

    def test_first_three_practice_shots(self):
        predictions = [decode.decode_shot(pair) for pair in zip(self.d, self.lost)]
        self.assertEqual([p["word"] for p in predictions], [2811, 2654, 2045])
        for p in predictions:
            self.assertEqual(p["top5"][0], p["word"])
            self.assertEqual(len(p["top5"]), min(5, p["classes"]))
