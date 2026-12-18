"""Reconstruct the native 4 kHz waveform from band-limited STFT magnitudes."""

import io
import wave

import numpy as np
import torch
from torch.nn import functional as F

from .network import N_FREQ, N_TIME

SAMPLE_RATE = 4_000
SAMPLES = SAMPLE_RATE * 4
WINDOW = 400
HOP = 40
FFT_SIZE = 800
PHASE_ITERATIONS = 192
PHASE_SEED = 2022


def _overlap_add(frames: torch.Tensor) -> torch.Tensor:
    """Sum 401 centered, overlapping Hann-windowed frames."""
    padded = F.fold(
        frames.transpose(1, 2),
        output_size=(1, SAMPLES + WINDOW),
        kernel_size=(1, WINDOW),
        stride=(1, HOP),
    )
    edge = WINDOW // 2
    return padded[:, 0, 0, edge:-edge]


@torch.inference_mode()
def decode(db: np.ndarray, device: str | torch.device = "cpu") -> np.ndarray:
    """Invert one 20–500 Hz log-magnitude spectrum by Griffin–Lim.

    The 4 kHz synthesis grid and 2 kHz training grid have identical 5 Hz
    frequency spacing and 10 ms frame spacing. Bins outside the model band
    are zero. A fixed phase initialization makes paired comparisons possible.
    """
    db = np.asarray(db, dtype=np.float64)
    if db.shape != (N_FREQ, N_TIME) or not np.isfinite(db).all():
        raise ValueError("Expected a finite 97 × 401 spectrum in dB.")

    hann = torch.hann_window(WINDOW, periodic=True, dtype=torch.float64, device=device)
    envelope = _overlap_add(hann.square()[None, None, :].expand(1, N_TIME, -1))
    bins = FFT_SIZE // 2 + 1
    amplitude = torch.zeros((1, N_TIME, bins), dtype=torch.float64, device=device)
    magnitudes = 10 ** (np.clip(db, -80.0, 18.0) / 20.0)
    amplitude[:, :, 4:101] = torch.as_tensor(magnitudes.T, device=device)
    rng = np.random.default_rng(PHASE_SEED)
    init = rng.uniform(-np.pi, np.pi, size=(bins, N_TIME))
    phase = torch.as_tensor(np.exp(1j * init).T, device=device)
    normalization = WINDOW / 2  # Sum of the periodic Hann window.
    synthesis_window = hann * normalization

    for iteration in range(PHASE_ITERATIONS + 1):
        frames = torch.fft.irfft(amplitude * phase, n=FFT_SIZE, dim=-1)[..., :WINDOW]
        samples = _overlap_add(frames * synthesis_window) / envelope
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
    """Encode four seconds as mono PCM16, targeting 0.04 RMS without clipping."""
    x = np.asarray(samples, dtype=np.float64)
    if x.shape != (SAMPLES,) or not np.isfinite(x).all():
        raise ValueError("Expected four seconds of finite mono samples at 4 kHz.")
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
