"""Reconstruct the native 4 kHz waveform from band-limited STFT magnitudes."""

import io
import wave

import numpy as np
import torch
from torch.nn import functional as F

from .conditions import DURATION_MAX, DURATION_MIN, FRAME_HOP, SAMPLE_RATE, WINDOW_SAMPLES
from .network import N_FREQ

SAMPLES = WINDOW_SAMPLES
WINDOW = 400
HOP = FRAME_HOP
FFT_SIZE = 800
PHASE_ITERATIONS = 192
PHASE_SEED = 2022


def _overlap_add(frames: torch.Tensor) -> torch.Tensor:
    """Sum the centered, overlapping Hann-windowed frames on one time axis."""
    padded = F.fold(
        frames.transpose(1, 2),
        output_size=(1, (frames.shape[1] - 1) * HOP + WINDOW),
        kernel_size=(1, WINDOW),
        stride=(1, HOP),
    )
    edge = WINDOW // 2
    return padded[:, 0, 0, edge:-edge]


def _valid_length(n: int) -> bool:
    return n % SAMPLE_RATE == 0 and DURATION_MIN <= n // SAMPLE_RATE <= DURATION_MAX


@torch.inference_mode()
def decode(
    db: np.ndarray,
    device: str | torch.device = "cpu",
    *,
    prefix: np.ndarray | None = None,
) -> np.ndarray:
    """Invert one 20–500 Hz log-magnitude spectrum by Griffin–Lim.

    The 4 kHz synthesis grid and 2 kHz training grid have identical 5 Hz
    frequency spacing and 10 ms frame spacing. Bins outside the model band
    are zero. A fixed phase initialization makes paired comparisons possible.
    For continuation, the opening waveform is restored after every inverse STFT.
    """
    db = np.asarray(db, dtype=np.float64)
    if db.ndim != 2 or db.shape[0] != N_FREQ or not np.isfinite(db).all():
        raise ValueError("Expected a finite 97-bin spectrum in dB.")
    n_frames = db.shape[1]
    n_samples = (n_frames - 1) * HOP
    if not _valid_length(n_samples):
        raise ValueError("Expected a spectrum spanning 4–16 whole seconds.")
    if prefix is not None:
        prefix = np.asarray(prefix, dtype=np.float64)
        if n_samples <= SAMPLES or prefix.shape != (SAMPLES,) or not np.isfinite(prefix).all():
            raise ValueError("Continuation requires a finite four-second opening waveform.")
        locked = torch.as_tensor(prefix, device=device)

    hann = torch.hann_window(WINDOW, periodic=True, dtype=torch.float64, device=device)
    envelope = _overlap_add(hann.square()[None, None, :].expand(1, n_frames, -1))
    bins = FFT_SIZE // 2 + 1
    amplitude = torch.zeros((1, n_frames, bins), dtype=torch.float64, device=device)
    magnitudes = 10 ** (np.clip(db, -80.0, 18.0) / 20.0)
    amplitude[:, :, 4:101] = torch.as_tensor(magnitudes.T, device=device)
    rng = np.random.default_rng(PHASE_SEED)
    init = rng.uniform(-np.pi, np.pi, size=(bins, n_frames))
    phase = torch.as_tensor(np.exp(1j * init).T, device=device)
    normalization = WINDOW / 2  # Sum of the periodic Hann window.
    synthesis_window = hann * normalization

    for iteration in range(PHASE_ITERATIONS + 1):
        frames = torch.fft.irfft(amplitude * phase, n=FFT_SIZE, dim=-1)[..., :WINDOW]
        samples = _overlap_add(frames * synthesis_window) / envelope
        if prefix is not None:
            samples[:, :SAMPLES] = locked
        if iteration == PHASE_ITERATIONS:
            break
        padded = F.pad(samples, (WINDOW // 2, WINDOW // 2), mode="reflect")
        windowed = padded.unfold(-1, WINDOW, HOP) * hann
        spectrum = torch.fft.rfft(windowed, n=FFT_SIZE, dim=-1) / normalization
        magnitude = spectrum.abs()
        phase = torch.where(magnitude > 1e-15, spectrum / magnitude.clamp_min(1e-15), 1.0)

    audio = samples[0].cpu().numpy()
    if not np.isfinite(audio).all() or not np.any(audio):
        raise RuntimeError("The decoder returned an invalid signal.")
    return audio


def wav_bytes(samples: np.ndarray) -> bytes:
    """Use one gain for a complete mono PCM16 file, targeting 0.04 RMS."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or not _valid_length(x.size) or not np.isfinite(x).all():
        raise ValueError("Expected 4–16 whole seconds of finite mono samples at 4 kHz.")
    rms = np.sqrt(np.mean(x * x))
    if rms <= 0 or not np.isfinite(rms):
        raise ValueError("Cannot normalize a silent or invalid signal.")
    gain = min(0.04 / rms, 0.999 / np.max(np.abs(x)))
    pcm = np.rint(x * gain * 32767).astype("<i2")
    stream = io.BytesIO()
    with wave.open(stream, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes(pcm.tobytes())
    return stream.getvalue()
