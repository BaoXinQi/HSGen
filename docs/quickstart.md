# HSGen quick start

The [GitHub ZIP](https://github.com/BaoXinQi/HSGen/archive/refs/heads/main.zip) and Git clones include the pretrained A-4000 weights. Extract the ZIP before use. For the first run, follow the [setup instructions](#command-line). Once dependencies are installed, Windows users can double-click **Start HSGen.cmd** to open [the local app](http://127.0.0.1:8765/).

## Make your first recording

1. Set **Target heart rate** to **80 BPM** and select **MV** for the mitral area.
2. Switch **Systolic murmur** on. Choose **Grade I**, **Holosystolic** and **Plateau**.
3. Pick **15 s** under **Duration** and enter **1009** under **Seed**.
4. Select **Generate**. The elapsed time shows how long synthesis has been running. Longer recordings require more model passes.
5. Press **Play**, seek to any point, switch between the waveform and spectrogram, or choose **Save WAV**.

For a matched comparison, keep all settings and change only the grade to III. Generate again. Switch between the two recordings under **Recent clips**. Select **Use settings** to restore the values from any saved clip. Leaving **Seed** blank requests a fresh draw each time.

The browser holds the last ten clips in memory. Save recordings before closing or refreshing the page. Audio is exported as one mono PCM16 WAV at 4 kHz. The browser resamples audio for playback. The waveform display scales each clip to its own peak.

## Interpreting the controls

- **Heart rate** ranges from 60 to 150 bpm. This covers 99.3% of the eligible training windows. The demo uses regular intervals and estimates S1 and S2 timing from aggregate training data.
- **Duration** ranges from 4 to 16 whole seconds. A four-second request uses one model window. An eight-second request uses three overlapping windows. A 15-second request uses seven windows and trims the final second.
- **Murmur off** disables grade, timing and shape. **Any** leaves a specific condition unspecified.
- **Patient counts** describe people with eligible recordings matching the chosen site and labels across all heart rates. For example, MV, grade III and holosystolic match three patients. Adding plateau reduces that count to two.
- The requested heart rate and labels describe the intended sound. Outputs can vary, particularly for rare combinations. HSGen has no disease input. Use generated recordings for research only.

## Command line

Install Python 3.11–3.13 and run these commands from the project directory containing `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python -m hsgen.app
```

The app runs offline after setup and listens only on this computer. Press Ctrl+C to stop a foreground server or pass `--port 8766` to select another port. If you have an older copy without `models/A-4000.pt`, download and extract the current ZIP or update your clone. Keep the weights and `models/A-4000.json` together.

## Python example

```python
from pathlib import Path
import torch
from hsgen.engine import Engine
from hsgen.spectral import wav_bytes

torch.set_num_threads(min(4, torch.get_num_threads()))
model = Engine("models/A-4000.pt", "models/A-4000.json")
samples = model.synthesize(
    hr=80, site="MV", presence="Present", timing="Holosystolic",
    grade="III/VI", shape="Plateau", seed=1009, duration=15,
)
Path("HSGen_MV80_15s.wav").write_bytes(wav_bytes(samples))
```
