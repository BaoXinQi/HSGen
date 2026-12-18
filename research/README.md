# Training HSGen from a local spectrogram cache

Run the commands below from the repository root. The training code uses the same
U-Net as the app. It requires NumPy and PyTorch 2.4 or newer. CPU training works
for small checks. CUDA enables mixed precision and fused AdamW for full runs.

## Check the training loop

```bash
python -m research.train --smoke
python -m research.train --smoke --arm B
```

Each command creates temporary artificial tensors, performs one CPU update,
reloads the resulting weights and discards the temporary directory. These tests
need no patient data and provide no information about synthesis quality.

## Train the two research models

```bash
python -m research.train --cache data/cache --output runs/A --arm A
python -m research.train --cache data/cache --output runs/B --arm B
```

Each run needs a new or empty output directory. Model A learns the entire
standardized spectrogram and uses a zero prior channel. The web app runs A.
Model B is an experimental comparison. It learns the residual after subtracting
a site- and phase-specific spectral prior, which is also passed into the U-Net.
B therefore requires its own prior during training and synthesis. The app
rejects B checkpoints.

The default settings are 4,000 updates, eight examples per update, seed 31649,
an AdamW target learning rate of 0.0002, weight decay of 0.01, 100 warmup
updates and a gradient norm limit of 1. The loss is the mean squared error for
diffusion velocity on a cosine–sine schedule. Training masks all four murmur
fields together with probability 0.12. Weights for synthesis follow an
exponential moving average with decay capped at 0.995.

Sampling alternates murmur presence labels, then selects a patient, a recording
and a window uniformly at each level within the selected class. The sampler
shuffles each batch. Run both arms with identical cache order, seed, batch size,
device and software versions for paired comparisons. Compare the initialization,
order and sampled-noise digests in `pairing.json`. Hardware and library changes
can affect floating-point results even when digests agree.

## Cache format

Place the following files directly in the directory supplied to `--cache`.
All arrays share the same order of training windows, with N windows total.
Use non-pickled NumPy arrays. Keep the cache, patient identifiers, training
orders and local model files outside source control.

| File | Shape or structure | Contents |
|---|---|---|
| `meta.json` | Object | Scalar `mean`, positive `scale` and `attr_sizes` equal to `[5, 3, 5, 4, 5]`. Optional `status` must be `complete`. |
| `train_rows.json` | Array of N objects | Each row has `patient_id` and `recording_id`. An optional `index` must equal the zero-based row number. Use stable local pseudonyms. |
| `spectra.npy` | N × 97 × 401, float32 | STFT magnitude in dB before global standardization. |
| `phase.npy` | N × 401, uint8 | S1, systole, S2 or diastole encoded as 0, 1, 2 or 3. |
| `phase_progress.npy` | N × 401, float32 | Fraction of the current phase elapsed at each frame, clipped to [0, 1]. |
| `attrs.npy` | N × 5, int64 | Site, presence, systolic timing, grade and shape in this order. |
| `hr.npy` | N, float32 | Heart rate in beats per minute. |
| `prior.npy` | 5 × 4 × 97 × 8, float32 | B only. Site, phase, frequency and within-phase node, expressed in unstandardized dB. |

| Field | Positive codes in order, starting at 1 |
|---|---|
| Site | AV, PV, TV, MV |
| Presence | Absent, present |
| Timing | Early systolic, holosystolic, mid systolic, late systolic |
| Grade | I/VI, II/VI, III/VI |
| Shape | Plateau, decrescendo, diamond, crescendo |

Zero means missing. The balanced sampler requires a known presence label on every
row and at least one example per class. For an absent murmur, set timing, grade
and shape to zero. Set individual descriptors to zero wherever labels are
unavailable. The existence of a category code does not establish that there was
enough training data for that category.

## Signal conventions

The reference training representation uses four-second waveforms, resampled
from 4 kHz to 2 kHz, bandpassed at 20–500 Hz and normalized to unit RMS. Use a
200-sample Hann window, a 20-sample hop and a 400-point FFT with reflected
edges. Keep bins 4 through 100 inclusive. Express magnitudes as
`20 * log10(max(abs(STFT), 1e-4))` using spectrum scaling. The 401 frame centers
run from 0 to 4 seconds in 10 ms increments. Compute phase progress using full
annotation boundaries, including those outside the crop. Assign the last frame
to the final phase of the crop.

Calculate mean and second moment within each training patient over all their
selected spectrogram values. Average each statistic equally across training
patients. Use the resulting mean and the square root of the second moment
minus the squared mean as the scalar normalization parameters. Derive these
statistics independently within each training fold.

For model B, the original prior uses training recordings without a murmur.
Site index 0 pools sites, followed by AV, PV, TV and MV. Each phase has eight
nodes centered at `(i + 0.5) / 8` for `i = 0, ..., 7`. The loader interpolates
between nodes and applies a seven-frame smoothing kernel before standardization.
If the cache lacks this prior, model A can still train. Exclude evaluation
patients when building all training statistics and prototypes.

## Run artifacts

`model.pt` and `model.json` contain the final EMA weights and inference settings.
Keep each checkpoint paired with its JSON file. The model A files can be
loaded with `Engine("runs/A/model.pt", "runs/A/model.json")`.
Intermediate EMA checkpoints default to updates 2,000 and 3,000. Pass
`--previews` followed by alternate steps to change them. The optional
`--save-training-state` flag additionally records optimizer, scaler, random
generator, network and EMA state for analysis at each saved step. The training
CLI starts a new run each time.

The training cache determines the included population, label availability
and overlap between windows. Document those choices and the patient split
separately when reporting a result. The CLI fits a model only. It does not
perform clinical validation or estimate performance on held-out patients.
