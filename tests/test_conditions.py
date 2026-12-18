"""Tests for A-4000's patient-free condition encoding. No weights needed."""

import unittest

import numpy as np

from hsgen.conditions import HR_MAX, HR_MIN, encode, support_count


class TestConditions(unittest.TestCase):
    def test_tokens_and_missing_values(self):
        for args, expected in [
            (("AV", "Absent"), [1, 1, 0, 0, 0]),
            (("PV", "Present"), [2, 2, 0, 0, 0]),
            (("MV", "Present", "Holosystolic", "III/VI", None), [4, 2, 2, 3, 0]),
            (("TV", "Present", "Early-systolic", "II/VI", "Decrescendo"), [3, 2, 1, 2, 2]),
            (("AV", "Present", "Mid-systolic", "I/VI", "Diamond"), [1, 2, 3, 1, 3]),
            (("PV", "Present", "Late-systolic", None, "Crescendo"), [2, 2, 4, 0, 4]),
        ]:
            with self.subTest(args=args):
                attrs, _, _ = encode(80, *args)
                self.assertEqual(attrs.dtype, np.int64)
                np.testing.assert_array_equal(attrs, expected)

    def test_reject_invalid_values(self):
        for hr in (59, 151, -10, 0, True, None, "80", float("inf"), float("nan")):
            with self.subTest(hr=hr), self.assertRaises(ValueError):
                encode(hr, "MV", "Absent")
        for args in [
            ("missing", "Present"),
            ("AR", "Present"),
            ("MV", "Unknown"),
            ("PV", "Absent", None, "I/VI"),
            ("TV", "Absent", "Holosystolic"),
            ("AV", "Absent", None, None, "Diamond"),
            ("AV", "Present", "Diastolic"),
            ("TV", "Present", None, "IV/VI"),
            ("TV", "Present", None, None, []),
        ]:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    encode(80, *args)
                with self.assertRaises(ValueError):
                    support_count(*args)

    def test_schedule_at_every_integer_rate(self):
        for hr in range(HR_MIN, HR_MAX + 1):
            with self.subTest(hr=hr):
                _, phase, progress = encode(hr, "MV", "Absent")
                self.assertEqual(phase.shape, (401,))
                self.assertEqual(progress.shape, (401,))
                self.assertEqual(phase.dtype, np.uint8)
                self.assertEqual(progress.dtype, np.float32)
                self.assertTrue(np.all((0 <= progress) & (progress <= 1)))
                changes = phase[1:] != phase[:-1]
                np.testing.assert_array_equal(
                    phase[1:][changes], (phase[:-1][changes] + 1) % 4
                )
                self.assertTrue(np.all(np.diff(progress)[~changes] > 0))
                beats = 1 + np.flatnonzero(changes & (phase[1:] == 0))
                self.assertGreaterEqual(beats.size, 4)
                # A 10 ms frame grid quantizes the displayed transition times.
                np.testing.assert_allclose(np.diff(beats) / 100, 60 / hr, atol=0.0101)

    def test_partial_phases_and_fixed_schedule(self):
        _, phase, progress = encode(80, "AV", "Absent")
        # At 80 bpm, S1 starts at 175 ms and S2 at 455 ms.
        np.testing.assert_array_equal(
            phase[[0, 17, 18, 29, 30, 45, 46, 57, 58, 400]],
            [3, 3, 0, 0, 1, 1, 2, 2, 3, 0],
        )
        self.assertAlmostEqual(progress[0], 0.5)
        self.assertAlmostEqual(progress[400], 300 / 493)
        _, p, u = encode(80, "TV", "Present", "Holosystolic", "III/VI", "Plateau")
        np.testing.assert_array_equal(p, phase)
        np.testing.assert_array_equal(u, progress)
        # Here the next S1 onset rounds to exactly sample 16000, outside the crop.
        _, p, u = encode(64.041, "MV", "Absent")
        self.assertEqual(p[-1], 3)
        self.assertEqual(u[-1], 1.0)

    def test_unique_patient_counts(self):
        self.assertEqual(support_count("AV", "Absent"), 449)
        self.assertEqual(support_count("MV", "Present"), 95)
        args = ("MV", "Present", "Holosystolic", "III/VI")
        self.assertEqual(support_count(*args), 3)
        self.assertEqual(support_count(*args, "Plateau"), 2)
        self.assertEqual(support_count(*args, "Decrescendo"), 1)
        self.assertEqual(support_count(*args, "Diamond"), 0)
        # A patient with repeat visits can appear with two shapes.
        args = ("PV", "Present", "Early-systolic", "II/VI")
        self.assertEqual(support_count(*args), 9)
        self.assertEqual(support_count(*args, "Plateau"), 7)
        self.assertEqual(support_count(*args, "Decrescendo"), 3)


if __name__ == "__main__":
    unittest.main()
