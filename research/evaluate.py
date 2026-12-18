"""Acoustic checks for matched 4 s signals. Run the demonstration with --output."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import signal

from hsgen.conditions import SAMPLE_RATE as FS, WINDOW_SAMPLES, _phase_edges


def _audio(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 0 or x.shape[-1] != WINDOW_SAMPLES or not np.isfinite(x).all():
        raise ValueError("Expected finite four-second waveforms sampled at 4 kHz.")
    return x


def spectrum(x):
    """Return frequencies and RMS-normalized Welch PSD for one or more signals."""
    x = _audio(x)
    x = x - x.mean(axis=-1, keepdims=True)
    rms = np.sqrt(np.mean(x*x, axis=-1, keepdims=True))
    if (rms <= 0).any():
        raise ValueError("Cannot analyze a constant signal.")
    f, p = signal.welch(x / rms, fs=FS, window="hann", nperseg=800,
                        noverlap=400, nfft=800, detrend=False, scaling="density", axis=-1)
    keep = (f >= 20) & (f <= 500)
    return f[keep], p[..., keep]


def population_spectrum(audio, patient_keys):
    """One linear PSD per patient before computing across-patient quantiles.

    For generated sounds, keys refer to the subjects providing conditioning
    schedules. Call separately for each seed. Keys are never returned.
    """
    f, p = spectrum(audio)
    keys = np.asarray(patient_keys)
    if p.ndim != 2 or keys.shape != (len(p),) or len(np.unique(keys)) < 2:
        raise ValueError("Provide one patient key per clip and at least two people.")
    levels = np.stack([p[keys == key].mean(0) for key in np.unique(keys)])
    shares = 100 * levels[:, f < 200].sum(1) / levels.sum(1)
    q25, q50, q75 = np.quantile(10 * np.log10(np.maximum(levels, 1e-14)),
                                [.25, .50, .75], axis=0)
    width = np.median(q75 - q25)
    return dict(patients=len(levels), frequency_hz=f, median_db_hz=q50,
                spectral_iqr_db=q75-q25, median_iqr_db=float(width),
                power_ratio=float(10**(width/10)),
                low_band_percentiles=np.quantile(shares, [.25, .50, .75]))


def relative_power(x, bounds):
    """Per-beat systolic power, dB relative to S1/S2, using supplied sample bounds.

    Each row in bounds is [S1 start, S1 end, S2 start, S2 end]. Durations
    below 80 ms between S1 and S2 are excluded. This does not detect events.
    """
    x = _audio(x)

    def power(low, high):
        sos = signal.butter(3, (low, high), fs=FS, output="sos", btype="bandpass")
        return signal.sosfiltfilt(sos, x, axis=-1)**2

    hi, broad = power(150, 400), power(25, 500)
    beats = []
    for a, b, c, d in bounds:
        if not (0 <= a < b < c < d <= WINDOW_SAMPLES):
            raise ValueError("Expected a complete S1, systole and S2.")
        if c-b < round(.080*FS):
            continue
        i, j = b + np.rint(np.array([2, 18]) * (c-b) / 20).astype(int)
        reference = (broad[..., a:b].mean(-1) + broad[..., c:d].mean(-1))/2
        systole = hi[..., i:j].mean(-1)
        if (reference <= 0).any() or (systole <= 0).any():
            raise ValueError("Zero power in an analysis interval.")
        beats.append(10*np.log10(systole / reference))
    if not beats:
        raise ValueError("No complete beat with a sufficient systolic interval.")
    return np.stack(beats, axis=-1)


def demo(output: Path, seed: int):
    """Change one label at a time with the same starting noise and schedule."""
    import torch
    from hsgen.app import Engine, MODEL, META, parameters
    from hsgen.spectral import wav_bytes

    torch.set_num_threads(min(4, torch.get_num_threads()))
    engine = Engine(MODEL, META)
    req = dict(hr=80, site="MV", presence="Present", timing="Holosystolic",
               shape="Plateau", seed=seed)
    prompts = [{"hr": 80, "site": "MV", "presence": "Absent", "seed": seed}]
    prompts += [{**req, "grade": grade} for grade in ("I/VI", "II/VI", "III/VI")]
    edges = _phase_edges(req["hr"]).reshape(-1, 4)
    beats = edges[(edges[:, 0] >= 0) & (edges[:, 3] <= WINDOW_SAMPLES)]
    parameters(prompts[0])
    output.mkdir(parents=True, exist_ok=False)
    report = []
    for name, prompt in zip(("absent", "I", "II", "III"), prompts):
        x = engine.generate(*parameters(prompt))
        filename = f"MV80_{name}_{seed}.wav"
        (output / filename).write_bytes(wav_bytes(x))
        f, p = spectrum(x)
        row = dict(file=filename, target=prompt,
                   power_below_200_pct=float(100*p[f < 200].sum()/p.sum()),
                   relative_systolic_db=float(relative_power(x, beats).mean()))
        report.append(row)
        print(json.dumps(row), flush=True)
    (output / "measures.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True, help="New directory for four WAVs and JSON")
    cli.add_argument("--seed", type=int, default=1009)
    args = cli.parse_args()
    demo(args.output, args.seed)
