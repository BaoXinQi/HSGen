"""Check acoustic summaries with known signals, without patient data."""
import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("scipy"), "Install research requirements for metrics")
class AcousticChecks(unittest.TestCase):
    def test_spectral_band_and_patient_averaging(self):
        from research.evaluate import population_spectrum, spectrum
        t = np.arange(16000) / 4000
        low = np.sin(2*np.pi*100*t)
        high = np.sin(2*np.pi*300*t)
        f, p = spectrum(low)
        self.assertEqual(len(f), 97)
        self.assertEqual(f[p.argmax()], 100)
        cohort = population_spectrum([low, low*10, high], ["a", "a", "b"])
        self.assertEqual(cohort["patients"], 2)
        self.assertAlmostEqual(cohort["low_band_percentiles"][1], 50.0, places=6)

    def test_relative_level_is_invariant_to_gain(self):
        from research.evaluate import relative_power
        rng = np.random.default_rng(42)
        x = rng.normal(size=16000)
        bounds = [[0, 400, 900, 1280], [3000, 3400, 3990, 4400]]
        v = relative_power([x, 7*x], bounds)
        self.assertEqual(v.shape, (2, 2))
        np.testing.assert_allclose(v[0], v[1], atol=1e-7)
        with self.assertRaises(ValueError):
            relative_power(x, [[0, 400, 500, 930]])
