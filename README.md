# HSGen

**A Diffusion-Based Generator for Controllable Heart Sound Synthesis**

Generate a four-second phonocardiogram (PCG) in a browser using a local PyTorch model. Change the target heart rate, auscultation site and systolic murmur labels. Play the result, inspect its waveform or spectrogram, and download the original 4 kHz mono PCM16 WAV.

[中文使用说明](docs/quickstart-zh.md) · [Conditions and patient counts](docs/conditioning.md) · [Data preparation](research/prepare.md) · [Training](research/README.md)

![HSGen generating an 80 bpm mitral-area example with grade III, holosystolic and plateau targets](docs/hsgen.png)

## Run the app

1. Use Python 3.11–3.13 with NumPy and PyTorch. The development app was checked on Windows with Python 3.13, NumPy 2.2.3 and CPU PyTorch 2.8.
2. Place the separately supplied **A-4000.pt** file in `models/`, beside `A-4000.json`. The app checks its SHA-256 digest before loading. The local demo bundle already includes this file. The Git repository excludes model weights, training records and audio.
3. From the project root, run the commands below. On a configured Windows machine you can double-click **Start HSGen.cmd**.

```bash
python -m pip install -r requirements.txt
python -m hsgen.app
```

Open [the local app](http://127.0.0.1:8765/) if your browser does not open automatically. The server binds to the loopback interface and handles one inference at a time. Use `--device cpu`, `--port 8766` or `--no-open` as needed. Stop a foreground instance with Ctrl+C. The GitHub repository hosts the source code. It does not host a public inference endpoint.

## Compare two sounds

Choose **80 bpm**, **MV**, a **holosystolic plateau** murmur and seed **1009**. Generate grade I, then change only the grade to III and generate again. Switch between the results under **Recent clips**. Use **Use settings** to restore a clip's parameters. Leaving the seed empty draws fresh noise for each generation.

The page keeps the last ten clips in memory. Download anything you want to keep before refreshing or closing the tab. WAV names record the selected settings and seed. The live waveform is scaled per clip, so peak height across displays is not an absolute amplitude comparison.

| Input | Available choices |
|---|---|
| Heart rate | 60–150 bpm, integer |
| Site | Aortic, pulmonary, tricuspid, mitral |
| Murmur | Absent or present |
| Grade | I, II, III or unspecified |
| Timing | Early, mid, late, holosystolic or unspecified |
| Shape | Plateau, diamond, crescendo, decrescendo or unspecified |
| Diffusion seed | Random or an integer in [0, 2147483647] |

**Interpretation.** These are generation targets. The output can miss its requested rate or murmur descriptors. Counts describe distinct eligible patients matching the site and selected labels across all heart rates. A small or zero count indicates a weakly supported or unseen combination. The model has no disease input and has not been validated for diagnosis or clinical grading.

## How synthesis works

The browser supplies a heart rate and labels. The app builds a regular beat schedule from population timing summaries derived from the screened CirCor DigiScope v1.0.3 training pool. It uses no individual reference trace. A single conditional U-Net generates a log-magnitude spectrum from noise using 32 DDIM steps and classifier-free guidance of 1.5. The decoder uses 192 Griffin–Lim iterations. The model uses a 20–500 Hz band and a 10 ms frame spacing.

A fixed seed keeps the initial noise constant across condition changes on the same setup. Different devices or library versions can give different numerical results. This interface currently uses regular beats and fixed four-second clips.

## Research and testing

Install the research dependencies to run the preparation and acoustic evaluation tools.

```bash
python -m pip install -r research/requirements.txt
python -m unittest discover -s tests -v
python -m research.train --smoke
python -m research.evaluate --output outputs/mv80 --seed 1009
```

The smoke test uses synthetic tensors. The real inference check and acoustic demo use A-4000 weights. The test suite skips the real-model check when weights are missing. The evaluation demo creates four WAVs and a JSON summary for absent, I, II and III. Choose a new output directory for each run. It measures the fraction of in-band power below 200 Hz and relative systolic power using the requested timing. These measurements do not establish clinical grading or generalization. The separate `population_spectrum` function aggregates linear spectra by patient before calculating variation across patients.

Training starts from a locally screened manifest. The repository provides cache construction, full-spectrum model A training, an experimental residual model B training path requiring a separate prior, and selected acoustic analyses. It excludes patient manifests, cluster launchers, legacy experiments and study-specific evaluation archives. The GUI is tied to A-4000 and its aggregate counts. For a newly trained model A, use `Engine("runs/A/model.pt", "runs/A/model.json")` with that run's own metadata.
