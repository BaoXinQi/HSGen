"""Four-second HSGen inference and overlapping, context-conditioned continuation."""

import hashlib
import io
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from .conditions import STRIDE_SECONDS, encode, window_starts
from .network import ATTR_SIZES, N_FREQ, N_TIME, UNet
from .spectral import HOP, SAMPLE_RATE, decode

DDIM_STEPS = 32
GUIDANCE = 1.5
FRAMES_PER_SECOND = SAMPLE_RATE // HOP
CONTEXT = N_TIME - STRIDE_SECONDS * FRAMES_PER_SECOND  # Both endpoints count.


def initial_noise(seed: int, identifier: str = "hsgen_4s") -> np.ndarray:
    """Draw noise independent of all conditions, using a local RNG.

    The GUI uses a fixed identifier per window. A study can pass distinct keys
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
        spectrum = self._sample_window(hr, attrs, phase, progress, seed, identifier)
        return spectrum * self.scale + self.mean

    @torch.inference_mode()
    def _sample_window(
        self, hr, attrs, phase, progress, seed, identifier, previous=None
    ) -> np.ndarray:
        """Return one normalized model window, optionally reusing its left half."""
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
        if previous is not None:
            known = torch.as_tensor(previous[:, -CONTEXT:], device=device)[None, None]
            prefix_noise = x[..., :CONTEXT].clone()
        times = torch.linspace(0.9999, 0.0, DDIM_STEPS + 1, device=device)
        for t, next_t in zip(times[:-1], times[1:]):
            angle = t * (math.pi / 2)
            alpha, sigma = angle.cos(), angle.sin()
            if previous is not None:
                # Present the overlap at the same noise level as the new frames.
                x[..., :CONTEXT] = alpha * known + sigma * prefix_noise
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
            ):
                prediction = self.model(
                    torch.cat([x, x]), t.expand(2), labels, rates, maps
                ).float()
            full, masked = prediction.chunk(2)
            velocity = masked + GUIDANCE * (full - masked)

            # Recover x0 and epsilon from v, then take one deterministic DDIM step.
            clean = alpha * x - sigma * velocity
            epsilon = sigma * x + alpha * velocity
            next_angle = next_t * (math.pi / 2)
            x = next_angle.cos() * clean + next_angle.sin() * epsilon

        if previous is not None:
            x[..., :CONTEXT] = known
        spectrum = x[0, 0].cpu().numpy()
        if not np.isfinite(spectrum).all():
            raise RuntimeError("Denoising returned an invalid spectrum.")
        return spectrum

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

    def synthesize(
        self,
        hr: float,
        site: str,
        presence: str,
        timing: str | None = None,
        grade: str | None = None,
        shape: str | None = None,
        seed: int = 1009,
        duration: int = 4,
    ) -> np.ndarray:
        """Generate 4–16 whole seconds using one continuous beat schedule.

        Each continuation receives two seconds of generated spectral context.
        For an odd duration, finish the last stride and trim the waveform.
        Playback gain is applied separately, once per complete WAV.
        """
        starts = window_starts(duration)
        attrs, phase, progress = encode(
            hr, site, presence, timing, grade, shape, duration=starts[-1] + 4
        )
        if duration == 4:
            return self.generate(hr, attrs, phase, progress, seed)

        previous = None
        parts = []
        for start in starts:
            first = start * FRAMES_PER_SECOND
            frames = slice(first, first + N_TIME)
            key = "hsgen_4s" if start == 0 else f"hsgen_window_{start}s"
            window = self._sample_window(
                hr, attrs, phase[frames], progress[frames], seed, key, previous
            )
            parts.append(window if start == 0 else window[:, CONTEXT:])
            previous = window

        # Reconstruct the assembled spectrum as one signal. Constrain its first
        # four seconds to the original waveform throughout phase estimation.
        opening = decode(parts[0] * self.scale + self.mean, self.device)
        db = np.concatenate(parts, axis=1) * self.scale + self.mean
        audio = decode(db, self.device, prefix=opening)
        return audio[:duration * SAMPLE_RATE]
