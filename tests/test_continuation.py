"""Verify continuation, prefix constraints, total duration and file-wide gain."""

import io
import math
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from hsgen.conditions import encode
from hsgen.engine import DDIM_STEPS, Engine, initial_noise
from hsgen.spectral import decode, wav_bytes

MODEL = Path(__file__).resolve().parents[1] / "models" / "A-4000.pt"


class Continuation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(4, torch.get_num_threads()))

    def setUp(self):
        self.net = object.__new__(Engine)
        self.net.device = torch.device("cpu")
        self.net.mean, self.net.scale = -32.0, 12.0

    def test_overlap_at_every_noise_level(self):
        # Inspect the input to both CFG branches at every DDIM step.
        previous = initial_noise(55)[0]
        seed, key = 123, "test-window"
        noise = torch.from_numpy(initial_noise(seed, key))
        history = []

        def inspect(x, t, attrs, hr, condition):
            angle = t[0] * (math.pi / 2)
            known = torch.from_numpy(previous[:, -201:])
            expected = angle.cos() * known + angle.sin() * noise[0, :, :201]
            for branch in x:
                torch.testing.assert_close(branch[0, :, :201], expected, rtol=0, atol=0)
            history.append(float(t[0]))
            return torch.zeros_like(x)

        self.net.model = inspect
        out = self.net._sample_window(80, *encode(80, "MV", "Absent"), seed, key, previous)
        self.assertEqual(len(history), DDIM_STEPS)
        np.testing.assert_array_equal(out[:, :201], previous[:, -201:])
        self.assertFalse(np.array_equal(out[:, 201:], previous[:, 201:]))

    def test_windows_share_a_single_clock_and_never_repeat_the_overlap(self):
        _, phases, fractions = encode(83, "MV", "Absent", duration=16)
        generated = []
        keys = []

        def sample(hr, attrs, phase, progress, seed, identifier, previous):
            begin = len(generated) * 200
            np.testing.assert_array_equal(phase, phases[begin:begin + 401])
            np.testing.assert_array_equal(progress, fractions[begin:begin + 401])
            self.assertIs(previous, generated[-1] if generated else None)
            self.assertNotIn(identifier, keys)
            keys.append(identifier)
            # Each frequency row records the absolute frame index.
            window = np.broadcast_to(np.arange(begin, begin + 401), (97, 401))
            generated.append(window)
            return window

        def reconstruct(db, device, *, prefix=None):
            n = 401 if prefix is None else 1601
            expected = np.arange(n) * self.net.scale + self.net.mean
            np.testing.assert_array_equal(db, np.broadcast_to(expected, (97, n)))
            if prefix is not None:
                np.testing.assert_array_equal(prefix, np.arange(16000))
            return np.arange((n - 1) * 40, dtype=np.float64)

        with patch.object(self.net, "_sample_window", sample), patch(
            "hsgen.engine.decode", side_effect=reconstruct
        ) as decoder:
            output = self.net.synthesize(83, "MV", "Absent", duration=15)
        self.assertEqual(len(keys), 7)
        self.assertEqual(keys[0], "hsgen_4s")
        self.assertEqual(decoder.call_count, 2)
        np.testing.assert_array_equal(output, np.arange(60000))

    def test_fixed_waveform_prefix_and_repeatability(self):
        db = np.random.default_rng(42).normal(-35, 5, (97, 801))
        opening = np.sin(np.arange(16000) * 0.1)
        with patch("hsgen.spectral.PHASE_ITERATIONS", 3):
            a = decode(db, prefix=opening)
            b = decode(db, prefix=opening)
            unconstrained = decode(db)
        self.assertEqual(a.shape, (32000,))
        np.testing.assert_array_equal(a[:16000], opening)
        np.testing.assert_array_equal(a, b)
        # The constraint affects the next frames during phase estimation.
        self.assertFalse(np.array_equal(a[16000:16100], unconstrained[16000:16100]))
        for bad in (opening[1:], np.full(16000, np.nan)):
            with self.assertRaises(ValueError):
                decode(db, prefix=bad)

    def test_duration_and_single_gain(self):
        for seconds in range(4, 17):
            samples = np.ones(4000 * seconds)
            samples[8000:] *= 2
            with wave.open(io.BytesIO(wav_bytes(samples))) as wav:
                self.assertEqual(wav.getparams()[:4], (1, 2, 4000, 4000 * seconds))
                pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
                self.assertLessEqual(abs(int(pcm[0]) * 2 - int(pcm[-1])), 1)
        for n in (15999, 16001, 64001, 68000):
            with self.assertRaises(ValueError):
                wav_bytes(np.ones(n))
        for seconds in (3, 5.2, 17, True, None):
            with self.assertRaises(ValueError):
                self.net.synthesize(80, "MV", "Absent", duration=seconds)

    @unittest.skipUnless(MODEL.is_file(), "Local A-4000 checkpoint is not installed")
    def test_model_keeps_original_four_seconds(self):
        model = Engine(MODEL, MODEL.with_suffix(".json"), "cpu")
        original = model.generate(80, *encode(80, "MV", "Absent"), seed=1009)
        extended = model.synthesize(80, "MV", "Absent", duration=8)
        np.testing.assert_array_equal(original, extended[:16000])
        self.assertEqual(extended.shape, (32000,))
        self.assertGreater(float(extended[16000:].std()), 0)
        self.assertFalse(np.array_equal(extended[:16000], extended[16000:]))


if __name__ == "__main__":
    unittest.main()
