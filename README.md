# Accent Transfer
**_A comparative study of accent transfer techniques._**

This project turns Spanish-accented English speech into American-accented speech by working on the audio directly, and compares three methods (details in [DESIGN.md](DESIGN.md); agents working on the repo: see [AGENTS.md](AGENTS.md)):

- **A: Signal processing** (`methods/signal_processing.py`): gives the speaker the timing and intonation of an American recording of the same sentence (DTW + WORLD vocoder). No training.
- **B: kNN-VC** (`methods/knn_vc.py`): rebuilds the speech from the nearest-matching pieces of an American speaker's recordings (WavLM features + nearest neighbours + HiFi-GAN). No training.
- **C: Learned mapping** (`methods/learned_mapping.py`): B plus a small network, trained on CPU, that corrects the features before matching.

Run all commands from the repo root. `utils.py` holds the speakers, the train/test split and the evaluation metrics; `main.ipynb` runs and scores all three methods.

## Setup

Create a conda environment from `environment.yml` (any name), activate it, and download the data:

```bash
conda env create -f environment.yml -n <your-env>
conda activate <your-env>
python download_data.py          # ~1.3 GB download, ~0.7 GB in data/; takes 5-15 min
```

Pretrained models (WavLM, HiFi-GAN, accent/speaker models, Whisper, UTMOS; ~2 GB) download automatically on first use into `cache/resources/`.

## Data

- **Spanish-accented input:** EBVS, ERMS (male), MBMPS, NJS (female) from [L2-ARCTIC](https://psi.engr.tamu.edu/l2-arctic-corpus/) (CC BY-NC 4.0), via a [Hugging Face mirror](https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0).
- **American target:** bdl (male), slt (female) from [CMU ARCTIC](http://festvox.org/cmu_arctic/), via [Hugging Face](https://huggingface.co/datasets/MikhailT/cmu-arctic). Each Spanish speaker is paired with the American speaker of the same gender.

The 1,006 sentences all six speakers share are split once, 80/20, into training and test sentences (`utils.split()`, fixed seed). **No method trains on a test sentence.**

## Method C: training

```bash
python -m methods.learned_mapping   # caches WavLM features in features/, then trains 4 models + a final model
```

- **Leave-one-speaker-out:** each of the 4 models leaves one Spanish speaker out and is only used on that speaker, so every result is on an unseen voice.
- **Final model** (`final_<fraction>.pt`): trained on all 4 speakers, for recordings outside the dataset.
- **Training sentences:** each Spanish speaker uses a different subset. `FRACTION` in `methods/learned_mapping.py` sets the share used:
  - `0.1`: ~15-20 min on CPU, ~0.2 GB in `features/`
  - `0.5`: ~45-90 min on CPU, ~0.85 GB in `features/`

Trained models are committed in `checkpoints/<speaker or final>_<fraction>.pt`, so evaluation works without retraining. Training is seeded; delete `features/` to rebuild the feature cache.

## Evaluation

Open `main.ipynb` with your environment's kernel and run all cells:

1. **Setup:** downloads the data and trains Method C if they are missing (~20-35 min on the first run).
2. **Scoring:** runs A, B and C on 4 speakers x the first 15 test sentences (~30 min; change `test[:15]` for more).
3. **Listening:** plays one example of every method.
4. **Results:** a mean ± std table over all clips.
5. **Demo:** upload your own recording and convert it with the final model.

Pool features and results are cached in `cache/` (delete `cache/results*` to recompute; keep `cache/resources/`).

Each clip gets four scores:

- **P(American)** (higher is better): the accent detector's probability of a US accent.
- **Voice sim** (higher is better): speaker similarity to the input recording.
- **WER** (lower is better): word error rate of Whisper's transcript against the true sentence.
- **MOS** (higher is better): predicted naturalness (UTMOS), 1-5.

## Examples
(Spanish-accented male → bdl). Audio from L2-ARCTIC (CC BY-NC 4.0) and CMU ARCTIC.
Sample sentence, taken from "Lavender Kiss", by The Licks:

_"Take me back to this, 
I just want you to want me, 
I don't need any other hand to hold so near. 
Make me scream for this, 
I just want you to want me, 
I need your lavender kiss"_

**Input (Spanish accent)**


https://github.com/user-attachments/assets/41142cbc-225e-4a1b-abc7-7a2a9ed983ac


**Output from our final model**


https://github.com/user-attachments/assets/6ffcef80-d5b7-49fc-b945-7562b30e4831


