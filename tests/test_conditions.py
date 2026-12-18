"""Tests for A-4000's patient-free condition encoding. No weights needed."""

import unittest

import numpy as np

from hsgen.conditions import (
    DURATION_MAX,
    DURATION_MIN,
    HR_MAX,
    HR_MIN,
    encode,
    support_count,
    window_starts,
)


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

    def test_duration_limits_and_window_coverage(self):
        self.assertEqual((DURATION_MIN, DURATION_MAX), (4, 16))
        for duration in (3, 17, -1, 0, 4.5, 6.0, False, None, "8", float("inf")):
            with self.subTest(duration=duration):
                with self.assertRaises(ValueError):
                    window_starts(duration)
                with self.assertRaises(ValueError):
                    encode(80, "MV", "Absent", duration=duration)
        for duration in range(4, 17):
            starts = window_starts(duration)
            self.assertEqual(starts[0], 0)
            self.assertEqual(starts[-1] + 4, duration + duration % 2)
            self.assertTrue(all(b - a == 2 for a, b in zip(starts, starts[1:])))

    def test_first_four_seconds_and_overlaps_are_preserved(self):
        for hr in (60, 64.041, 77, 80, 103.5, 150):
            request = (hr, "TV", "Present", "Holosystolic", "I/VI", "Plateau")
            attrs, p, u = encode(*request, duration=16)
            original = encode(*request)
            np.testing.assert_array_equal(original[0], attrs)
            np.testing.assert_array_equal(original[1], p[:401])
            np.testing.assert_array_equal(original[2], u[:401])
            for duration in range(4, 17):
                n = duration * 100 + 1
                _, phase, progress = encode(*request, duration=duration)
                np.testing.assert_array_equal(phase, p[:n])
                np.testing.assert_array_equal(progress, u[:n])
            starts = window_starts(16)
            windows = [encode(*request, duration=s + 4) for s in starts]
            for i, start in enumerate(starts[1:], 1):
                for channel in (1, 2):
                    prev = windows[i - 1][channel][-401:]
                    curr = windows[i][channel][100 * start:]
                    np.testing.assert_array_equal(prev[200:], curr[:201])

    def test_no_phase_restart_over_sixteen_seconds(self):
        for hr in range(HR_MIN, HR_MAX + 1):
            _, phase, progress = encode(hr, "MV", "Absent", duration=16)
            changes = phase[1:] != phase[:-1]
            np.testing.assert_array_equal(
                phase[1:][changes], (phase[:-1][changes] + 1) % 4
            )
            self.assertTrue(np.all(np.diff(progress)[~changes] > 0))
            self.assertTrue(np.all((0 <= progress) & (progress <= 1)))
            beats = 1 + np.flatnonzero(changes & (phase[1:] == 0))
            # Limiting cumulative error catches drift from rounding each period.
            np.testing.assert_allclose(
                (beats - beats[0]) / 100, np.arange(len(beats)) * 60 / hr, atol=0.0101
            )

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
