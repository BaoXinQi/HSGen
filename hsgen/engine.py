"""Inference for HSGen's four-second full-spectrum diffusion model."""

import hashlib
import io
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from .network import ATTR_SIZES, N_FREQ, N_TIME, UNet
from .spectral import decode

DDIM_STEPS = 32
GUIDANCE = 1.5


def initial_noise(seed: int, identifier: str = "hsgen_4s") -> np.ndarray:
    """Draw noise independent of all conditions, using a local RNG.

    The GUI uses a fixed identifier. A study can pass distinct window keys
    and reuse each key and seed for every member of a paired comparison.
    """
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError("The diffusion seed must be an integer.")
    digest = hashlib.sha256(f"{seed}|{identifier}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    return rng.standard_normal((1, N_FREQ, N_TIME), dtype=np.float32)


def _validate(hr, attrs, phase, progress):
    if not math.isfinite(hr) or hr <= 0:
        raise ValueError("Heart rate must be a positive finite number.")
    if (
        attrs.shape != (len(ATTR_SIZES),)
        or attrs.dtype.kind not in "iu"
        or np.any(attrs < 0)
        or np.any(attrs >= ATTR_SIZES)
    ):
        raise ValueError("Expected five valid integer condition codes.")
    if phase.shape != (N_TIME,) or phase.dtype.kind not in "iu" or np.any(
        (phase < 0) | (phase > 3)
    ):
        raise ValueError("Expected 401 integer phase codes in [0, 3].")
    if progress.shape != (N_TIME,) or not np.all((progress >= 0) & (progress <= 1)):
        raise ValueError("Expected 401 within-phase progress values in [0, 1].")


class Engine:
    """Load one EMA checkpoint and synthesize from labels and timing alone."""

    def __init__(
        self,
        checkpoint: str | Path,
        metadata: str | Path | Mapping,
        device: str | torch.device = "auto",
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Select auto, cpu or cuda.")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use the CPU device.")

        if not isinstance(metadata, Mapping):
            metadata = json.loads(Path(metadata).read_text(encoding="utf-8-sig"))
        if metadata.get("arm", "A") != "A":
            raise ValueError("This engine requires a full-spectrum (A) checkpoint.")
        if tuple(metadata["attr_sizes"]) != ATTR_SIZES:
            raise ValueError("Condition vocabularies do not match this network.")
        self.mean = float(metadata["mean"])
        self.scale = float(metadata["scale"])
        if not (math.isfinite(self.mean) and math.isfinite(self.scale) and self.scale > 0):
            raise ValueError("Invalid training spectrum normalization.")

        raw = Path(checkpoint).read_bytes()
        self.checkpoint_sha256 = hashlib.sha256(raw).hexdigest()
        expected = metadata.get("checkpoint_sha256")
        if expected is not None and self.checkpoint_sha256 != expected.lower():
            raise ValueError("Checkpoint SHA-256 does not match the model metadata.")
        saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if saved.get("arm", "A") != "A":
            raise ValueError("Residual checkpoints require a separate prior and sampler.")
        if saved.get("step") != metadata.get("step", 4000):
            raise ValueError("Checkpoint step does not match the requested model.")
        self.step = saved["step"]
        with torch.random.fork_rng(devices=[]):
            self.model = UNet()
        self.model.load_state_dict(saved["state"], strict=True)
        if any(not torch.isfinite(t).all() for t in self.model.state_dict().values()):
            raise ValueError("Checkpoint contains non-finite weights.")
        self.model.eval().requires_grad_(False)
        self.model.to(device=self.device, memory_format=torch.channels_last)

    @torch.inference_mode()
    def predict_db(
        self,
        hr: float,
        attrs: Sequence[int],
        phase: np.ndarray,
        progress: np.ndarray,
        seed: int,
        *,
        identifier: str = "hsgen_4s",
    ) -> np.ndarray:
        """Return a 97 × 401 log-magnitude spectrum on the training dB scale."""
        attrs = np.asarray(attrs)
        phase = np.asarray(phase)
        progress = np.asarray(progress, dtype=np.float32)
        _validate(hr, attrs, phase, progress)

        # Both CFG branches keep site, rate and frame timing. Only the
        # four murmur attributes are masked in the second branch.
        device = self.device
        labels = torch.tensor(attrs, device=device, dtype=torch.long).repeat(2, 1)
        labels[1, 1:] = 0
        rates = torch.full((2,), float(hr), device=device, dtype=torch.float32)
        states = torch.tensor(phase, device=device, dtype=torch.long)
        phases = F.one_hot(states, 4).T.float()
        fraction = torch.tensor(progress, device=device).unsqueeze(0)
        # The sixth conditioning map is zero. No spectral basis is supplied.
        seq = torch.cat([phases, fraction, torch.zeros_like(fraction)], dim=0)
        maps = seq[None, :, None, :].expand(2, -1, N_FREQ, -1)

        noise = initial_noise(seed, identifier)
        x = torch.from_numpy(noise).to(device).unsqueeze(0)
        times = torch.linspace(0.9999, 0.0, DDIM_STEPS + 1, device=device)
        for t, next_t in zip(times[:-1], times[1:]):
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
            ):
                prediction = self.model(
                    torch.cat([x, x]), t.expand(2), labels, rates, maps
                ).float()
            full, masked = prediction.chunk(2)
            velocity = masked + GUIDANCE * (full - masked)

            # Recover x0 and epsilon from v, then take one deterministic DDIM step.
            angle = t * (math.pi / 2)
            alpha, sigma = angle.cos(), angle.sin()
            clean = alpha * x - sigma * velocity
            epsilon = sigma * x + alpha * velocity
            next_angle = next_t * (math.pi / 2)
            x = next_angle.cos() * clean + next_angle.sin() * epsilon

        db = x[0, 0].cpu().numpy() * self.scale + self.mean
        if not np.isfinite(db).all():
            raise RuntimeError("Denoising returned an invalid spectrum.")
        return db

    def generate(
        self,
        hr: float,
        attrs: Sequence[int],
        phase: np.ndarray,
        progress: np.ndarray,
        seed: int,
        *,
        identifier: str = "hsgen_4s",
    ) -> np.ndarray:
        """Return 16,000 float samples. No reference waveform or spectrum is used."""
        spectrum = self.predict_db(hr, attrs, phase, progress, seed, identifier=identifier)
        return decode(spectrum, self.device)
