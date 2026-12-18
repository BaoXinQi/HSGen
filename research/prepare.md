# Prepare an A-model training cache

Run these commands from the repository root in an environment with the
project dependencies and SciPy installed. Use a fresh cache path. The
example paths point to a local dataset you supply.

```sh
python -m pip install "scipy>=1.11,<2"
python -m research.prepare --manifest private/train.csv --cache private/cache-A
python -m research.train --cache private/cache-A --output private/run-A --arm A
```

This step converts **screened training windows** and their original phase
annotations into the tensors consumed by the trainer. Prepare a manifest
for the training patients of each split. Exclude evaluation recordings and
reserved regions before running this command. Window screening, linking
repeat visits, and choosing which sites have valid labels belong upstream.
The [conditioning notes](../docs/conditioning.md) summarize these decisions
for the original A-4000 development model.

## Input manifest

Use a UTF-8 CSV with a header, or a UTF-8 JSONL file with the same keys in
one object per line. Each row specifies one four-second window. For example,
the following illustrative records refer to two source recordings.

```csv
patient_id,recording_id,wav_path,tsv_path,start_sample,site,presence,timing,grade,shape
p001,r001,audio/r001.wav,annotations/r001.tsv,0,MV,Absent,,,
p002,r002,audio/r002.wav,annotations/r002.tsv,4000,TV,Present,Holosystolic,I/VI,Plateau
```

- Use pseudonymous patient and recording identifiers. Assign repeat visits
  the same patient ID. A recording must map to a single patient, file pair
  and label set. Different windows within a recording may overlap.
- File paths are resolved relative to the manifest directory. The source
  WAV must be uncompressed 4 kHz mono PCM16. The zero-based `start_sample`
  is in the original recording. A value of 4,000 begins at one second.
- Use `AV`, `PV`, `TV` or `MV` and an explicit `Absent` or `Present`.
  Only assign `Present` to an annotated audible site. Fill in `timing`,
  `grade` and `shape` only at the annotated most audible site, using the
  [exact label names](../docs/conditioning.md). Otherwise omit those fields,
  use blank CSV cells, or use JSON null. The balanced sampler needs both
  presence classes in the training set.

## Phase annotations

Each TSV contains the full recording's phase boundaries in seconds, with
three tab-separated columns and no header. The example below covers the
beginning of a recording. Actual files must cover every requested window.

```text
0.000	0.120	1
0.120	0.280	2
0.280	0.390	3
0.390	0.750	4
0.750	0.870	1
```

Labels 1–4 mean S1, systole, S2 and diastole in order. Intervals include
their start and exclude their end. Times are rounded to the closest 4 kHz
sample. A one-sample discrepancy between consecutive phases is corrected
by aligning the next start to the previous end. Use clean, ordered files
without overlaps or malformed lines. Label 0 and coverage gaps are allowed
outside selected windows.

Each window must span uninterrupted valid phases and at least three complete
S1-to-S1 intervals. HR equals 60 divided by the median interval in seconds.
An observed S1 onset at exactly the right window boundary completes the
preceding interval. The GUI's 60–150 bpm range does not filter training
windows. Preserve full phase boundaries near each crop edge so that the
within-phase progress channel remains correct.

## Cache contents

The program sorts windows by recording ID and start sample. It writes one
row per window to each array. These tensors depend on the supplied data
and should remain private along with the source files.

| File | Shape | Contents |
|---|---|---|
| `spectra.npy` | N × 97 × 401 | float32 STFT magnitudes in dB |
| `phase.npy` | N × 401 | uint8 phase codes 0–3 |
| `phase_progress.npy` | N × 401 | float32 fraction of the current phase |
| `attrs.npy` | N × 5 | int64 site, presence, timing, grade and shape codes |
| `hr.npy` | N | float32 heart rates in bpm |
| `train_rows.json` | N records | index, patient ID, recording ID and sample offset |
| `meta.json` | one object | mean, scale, vocabulary sizes, counts and completion status |

The target transform resamples each crop to 2 kHz, applies a forward and
reverse third-order Butterworth bandpass from 20 to 500 Hz and scales the
result to unit RMS. It uses 100 ms Hann windows, a 10 ms hop, even reflection
at the edges and a 400-point FFT. The 97 retained bins span 20 through 500 Hz.
Magnitudes are floored at 0.0001 before the 20 log₁₀ conversion. The 401
phase samples share the STFT time grid, including the final frame at 4 s.

For normalization the program computes the mean and second moment over all
bins, frames and windows of each patient. It averages both moments across
patients with equal weights and derives a single standard deviation from
them. The trainer applies this normalization when loading each batch.

The cache uses roughly 158 kB per window. It supports the full-spectrum
model (arm A). Training the residual model (arm B) additionally requires
a separately prepared site-specific spectral prior. The GUI uses arm A.
