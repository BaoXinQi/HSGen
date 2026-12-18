"""Build the HSGen A training cache from screened, annotated 4 s windows."""

import argparse
import csv
import json
import tempfile
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import signal

from hsgen.conditions import FRAME_HOP, SAMPLE_RATE, TOKEN_MAPS, WINDOW_SAMPLES, _attributes

N_FRAMES = WINDOW_SAMPLES // FRAME_HOP + 1
N_FREQ = 97
ATTR_SIZES = [len(mapping) for mapping in TOKEN_MAPS.values()]
ARRAYS = {
    "spectra": (np.float32, (N_FREQ, N_FRAMES)),
    "phase": (np.uint8, (N_FRAMES,)),
    "phase_progress": (np.float32, (N_FRAMES,)),
    "attrs": (np.int64, (len(ATTR_SIZES),)),
    "hr": (np.float32, ()),
}
BANDPASS = signal.butter(3, (20, 500), btype="bandpass", fs=2000, output="sos")


def spectra_from_audio(audio):
    """Match A-4000's original 4 kHz PCM to log-STFT training transform."""
    x = np.asarray(audio, dtype=np.float64)
    if x.shape != (WINDOW_SAMPLES,) or not np.isfinite(x).all():
        raise ValueError("Expected 16,000 finite mono samples")
    x = signal.resample_poly(x, 1, 2)
    x = signal.sosfiltfilt(BANDPASS, x)
    rms = np.sqrt(np.mean(x * x))
    if not np.isfinite(rms) or rms <= 1e-12:
        raise ValueError("Silent or invalid training window")
    f, _, z = signal.stft(
        x / rms, fs=2000, window="hann", nperseg=200, noverlap=180,
        nfft=400, boundary="even", padded=False,
    )
    magnitude = np.abs(z[(f >= 20) & (f <= 500)])
    return (20 * np.log10(np.maximum(magnitude, 1e-4))).astype(np.float32)


def read_phases(tsv: Path, n_samples: int):
    """Load full-recording 1-based phase intervals in native sample units."""
    segments = []
    with tsv.open(encoding="utf-8-sig", newline="") as stream:
        for i, cells in enumerate(csv.reader(stream, delimiter="\t"), 1):
            if not any(cell.strip() for cell in cells):
                continue
            try:
                begin, end, phase = map(float, cells)
                a, b = round(begin * SAMPLE_RATE), round(end * SAMPLE_RATE)
            except (ValueError, OverflowError) as error:
                raise ValueError(f"Invalid phase annotation on TSV line {i}") from error
            if phase not in (0, 1, 2, 3, 4) or not 0 <= a < b <= n_samples:
                raise ValueError(f"Invalid phase or bounds on TSV line {i}")
            if segments:
                _, prev_end, prev_phase = segments[-1]
                # Match the original parser's one-sample boundary correction.
                if prev_phase and phase == prev_phase % 4 + 1 and abs(a - prev_end) <= 1:
                    a = prev_end
                if a < prev_end or a >= b:
                    raise ValueError(f"Overlapping or empty segments on TSV line {i}")
            segments.append((a, b, int(phase)))
    return np.asarray(segments, dtype=np.int64).reshape(-1, 3)


def phase_frame_arrays(segments, start):
    """Return phase IDs, within-phase progress and observed median-interval HR."""
    stop = start + WINDOW_SAMPLES
    rows = segments[(segments[:, 0] < stop) & (segments[:, 1] > start)]
    if not len(rows) or rows[0, 0] > start or rows[-1, 1] < stop:
        raise ValueError("Incomplete phase coverage")
    a, b, label = rows.T
    if (
        np.any(label == 0)
        or np.any(a[1:] != b[:-1])
        or np.any(label[1:] != label[:-1] % 4 + 1)
    ):
        raise ValueError("Expected contiguous S1, systole, S2, diastole cycles")
    s1 = a[(label == 1) & (a >= start)]
    # An annotated S1 onset at exactly 4.00 s completes the last interval.
    if label[-1] == 4 and b[-1] == stop and np.any(
        (segments[:, 0] == stop) & (segments[:, 2] == 1)
    ):
        s1 = np.append(s1, stop)
    if len(s1) < 4:
        raise ValueError("At least three complete S1 intervals are required")
    hr = float(60 * SAMPLE_RATE / np.median(np.diff(s1)))
    centers = start + np.arange(N_FRAMES) * FRAME_HOP
    which = np.minimum(np.searchsorted(b, centers, side="right"), len(b) - 1)
    phase = (label[which] - 1).astype(np.uint8)
    progress = (centers - a[which]) / (b[which] - a[which])
    return phase, progress.astype(np.float32), hr


def _manifest(path: Path):
    """Group windows by recording in the same order used by the sampler."""
    recordings, windows = {}, defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix.lower() == ".csv":
            rows = csv.DictReader(stream)
        elif path.suffix.lower() == ".jsonl":
            rows = (json.loads(line) for line in stream if line.strip())
        else:
            raise ValueError("Use a .csv or .jsonl manifest")
        for number, row in enumerate(rows, 1):
            try:
                if not isinstance(row, dict):
                    raise ValueError("Expected an object per row")
                for name in ("patient_id", "recording_id", "wav_path", "tsv_path", "start_sample"):
                    if type(row[name]) not in (int, str) or not str(row[name]).strip():
                        raise ValueError(f"Invalid {name}")
                rid, pid = str(row["recording_id"]).strip(), str(row["patient_id"]).strip()
                start = int(row["start_sample"])
                if start < 0 or start in windows[rid]:
                    raise ValueError("Negative or duplicate start_sample")
                wav = (path.parent / str(row["wav_path"])).resolve()
                tsv = (path.parent / str(row["tsv_path"])).resolve()
                fine = [None if row.get(k) in ("", None) else row[k]
                        for k in ("timing", "grade", "shape")]
                attrs = _attributes(row["site"], row["presence"], *fine)
                source = pid, wav, tsv, attrs
                if recordings.setdefault(rid, source) != source:
                    raise ValueError("Inconsistent patient, file or label for one recording")
                windows[rid].add(start)
            except (ValueError, KeyError) as error:
                raise ValueError(f"Manifest row {number}: {error}") from error
    if not recordings:
        raise ValueError("Empty manifest")
    return recordings, windows


def _read_recording(wav: Path, tsv: Path):
    with wave.open(str(wav), "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (
            SAMPLE_RATE, 1, 2
        ):
            raise ValueError("Expected a 4 kHz mono PCM16 WAV")
        n_samples = stream.getnframes()
        audio = np.frombuffer(stream.readframes(n_samples), dtype="<i2")
        if audio.size != n_samples:
            raise ValueError("Truncated WAV")
    return audio, read_phases(tsv, n_samples)


def _build(folder, recordings, windows):
    size = sum(len(starts) for starts in windows.values())
    arrays = {
        name: np.lib.format.open_memmap(
            folder / f"{name}.npy", mode="w+", dtype=dtype, shape=(size, *shape)
        )
        for name, (dtype, shape) in ARRAYS.items()
    }
    rows = []
    moments = defaultdict(lambda: np.zeros(3, dtype=np.float64))
    try:
        for rid in sorted(recordings):
            pid, wav, tsv, attrs = recordings[rid]
            audio, segments = _read_recording(wav, tsv)
            for start in sorted(windows[rid]):
                try:
                    phase, progress, hr = phase_frame_arrays(segments, start)
                    db = spectra_from_audio(audio[start:start + WINDOW_SAMPLES])
                except ValueError as error:
                    raise ValueError(f"{rid} at sample {start}: {error}") from error
                i = len(rows)
                arrays["spectra"][i] = db
                arrays["phase"][i] = phase
                arrays["phase_progress"][i] = progress
                arrays["attrs"][i] = attrs
                arrays["hr"][i] = hr
                rows.append(dict(index=i, patient_id=pid, recording_id=rid, start_sample=start))
                # Sum over all bins and frames first, then weight patients equally.
                values = db.astype(np.float64)
                moments[pid] += (values.sum(), np.square(values).sum(), values.size)
        for key in arrays:
            arrays[key].flush()
    finally:
        arrays.clear()  # Release file mappings before renaming the cache on Windows.
    total, squares, counts = np.asarray(list(moments.values())).T
    mean = float(np.mean(total / counts))
    scale = float(np.sqrt(max(np.mean(squares / counts) - mean**2, 0.0)))
    if not np.isfinite(scale) or scale <= 1e-8:
        raise ValueError("Invalid training spectrum scale")
    meta = dict(
        status="complete", mean=mean, scale=scale, attr_sizes=ATTR_SIZES,
        train_windows=size, train_recordings=len(recordings), train_patients=len(moments),
        patient_balanced=True,
    )
    (folder / "train_rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def prepare(manifest: Path, cache: Path):
    """Publish a new cache directory only after all inputs pass validation."""
    if cache.exists() or cache.is_symlink():
        raise FileExistsError("Choose a new cache directory")
    recordings, windows = _manifest(manifest)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.parent, prefix=".hsgen-") as tmp:
        folder = Path(tmp) / "prepared"
        folder.mkdir()
        meta = _build(folder, recordings, windows)
        folder.rename(cache)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Screened CSV or JSONL")
    parser.add_argument("--cache", type=Path, required=True, help="New cache directory")
    args = parser.parse_args()
    print(json.dumps(prepare(args.manifest, args.cache), indent=2))


if __name__ == "__main__":
    main()
