"""Input, file format and HTTP boundary checks. Real-model tests run if installed."""
import http.client
import io
import json
import threading
import unittest
import wave

import numpy as np
import torch

from hsgen.app import Engine, META, MODEL, Server, config, parameters
from hsgen.engine import initial_noise
from hsgen.spectral import wav_bytes

REQUEST = dict(hr=80, site="MV", presence="Present", timing="Holosystolic",
               grade="III/VI", shape="Plateau", seed=1009)


class Controls(unittest.TestCase):
    def test_population(self):
        rows = config("cpu")["support"]
        settings = config("cpu")
        self.assertEqual((settings["duration_min"], settings["duration"], settings["duration_max"]),
                         (4, 4, 16))
        self.assertEqual(len(rows), 400)
        for shape, count in [(None, 3), ("Plateau", 2), ("Decrescendo", 1), ("Diamond", 0)]:
            selected = {k: REQUEST[k] for k in ("site", "timing", "grade")}
            self.assertIn(dict(**selected, shape=shape, n=count), rows)

    def test_request(self):
        hr, labels, phase, progress, seed = parameters(REQUEST)
        self.assertEqual((hr, seed), (80, 1009))
        np.testing.assert_array_equal(labels, [4, 2, 2, 3, 1])
        self.assertEqual(phase.shape, progress.shape)
        for patch in (dict(hr=True), dict(hr=59), dict(hr=151), dict(seed=1.5),
                      dict(presence="Absent"), dict(site="X"), dict(hr="80"),
                      dict(grade="IV/VI"), dict(seed=-1), dict(extra=0)):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                parameters({**REQUEST, **patch})
        no_murmur = dict(hr=150, site="PV", presence="Absent", seed=0)
        np.testing.assert_array_equal(parameters(no_murmur)[1], [2, 1, 0, 0, 0])

    def test_diffusion_noise(self):
        self.assertTrue(np.array_equal(initial_noise(9), initial_noise(9)))
        self.assertFalse(np.array_equal(initial_noise(9), initial_noise(10)))

    def test_wav_validation(self):
        for v in [np.zeros(16000), np.ones(4000), np.full(16000, np.nan)]:
            with self.assertRaises(ValueError):
                wav_bytes(v)


class HttpContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Fixture:
            device = "cpu"

            @staticmethod
            def synthesize(duration, **kwargs):
                return np.sin(np.arange(duration * 4000) * 0.1)

        cls.service = Server(Fixture(), 0)
        cls.thread = threading.Thread(target=cls.service.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.service.shutdown()
        cls.thread.join()
        cls.service.server_close()

    def request(self, path, body=None, headers=None):
        client = http.client.HTTPConnection("127.0.0.1", self.service.server_port, timeout=5)
        try:
            client.request("GET" if body is None else "POST", path,
                           None if body is None else json.dumps(body),
                           {"Content-Type": "application/json", **(headers or {})})
            resp = client.getresponse()
            return resp.status, resp.read()
        finally:
            client.close()

    def test_routes(self):
        for path in ["/", "/style.css", "/app.js", "/api/config"]:
            self.assertEqual(self.request(path)[0], 200)
        for path in ["/models/A-4000.pt", "/../models/A-4000.pt", "/.git/config"]:
            self.assertEqual(self.request(path)[0], 404)
        self.assertEqual(self.request("/api/config", headers={"Host": "invalid.local"})[0], 403)

    def test_generate(self):
        path = "/api/generate"
        self.assertEqual(self.request(path, REQUEST, {"Origin": "https://example.org"})[0], 403)
        self.assertEqual(self.request(path, {**REQUEST, "hr": 999})[0], 400)
        self.assertEqual(self.request(path, REQUEST, {"Content-Type": "text/plain"})[0], 415)
        with self.service.lock:
            self.assertEqual(self.request(path, REQUEST)[0], 429)
        status, wav = self.request(path, REQUEST)
        self.assertEqual(status, 200)
        with wave.open(io.BytesIO(wav), "rb") as f:
            self.assertEqual(f.getparams()[:4], (1, 2, 4000, 16000))

    def test_duration(self):
        path = "/api/generate"
        for value in (True, 3, 17, 4.5, None, "8"):
            self.assertEqual(self.request(path, {**REQUEST, "duration": value})[0], 400)
        for duration in (4, 5, 8, 15, 16):
            status, data = self.request(path, {**REQUEST, "duration": duration})
            self.assertEqual(status, 200)
            with wave.open(io.BytesIO(data), "rb") as f:
                self.assertEqual(f.getparams()[:4], (1, 2, 4000, 4000 * duration))


@unittest.skipUnless(MODEL.exists(), "Local A-4000 checkpoint is not installed")
class RealModel(unittest.TestCase):
    def test_repeat_and_change_condition(self):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        net = Engine(MODEL, META, "cpu")
        pcm = wav_bytes(net.generate(*parameters(REQUEST)))
        self.assertEqual(pcm, wav_bytes(net.generate(*parameters(REQUEST))))
        self.assertNotEqual(pcm, wav_bytes(net.generate(*parameters({**REQUEST, "grade": "I/VI"}))))
        self.assertEqual(len(pcm), 32044)
        audio = np.frombuffer(pcm[44:], dtype="<i2")
        self.assertGreater(float(audio.std()), 10)
        self.assertLess(float(np.max(np.abs(audio.astype(float)))), 32767)
