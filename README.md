# Accent Transfer (Audio-Only Draft)

Turns Spanish-accented English speech into American-accented speech by working on the audio directly.
Three methods are compared; see [DESIGN.md](DESIGN.md). Agents working on the repo: see [AGENTS.md](AGENTS.md).

| Method | File | Training |
|---|---|---|
| A: signal processing (DTW + WORLD) | `methods/signal_processing.py` | None |
| B: kNN-VC (WavLM features + nearest neighbours + HiFi-GAN) | `methods/knn_vc.py` | None |
| C: learned mapping (small network before kNN-VC) | `methods/learned_mapping.py` | Yes, CPU |

The methods live in `methods/`; run commands from the repo root. `utils.py` holds the speakers, the train/test split and the evaluation metrics. `main.ipynb` runs and scores all three.

## Setup

```bash
conda env create -f environment.yml
conda activate accentdraftenv
python download_data.py          # ~1.3 GB download, ~0.7 GB in data/; takes 5-15 min
```

Pretrained models (WavLM, HiFi-GAN, accent/speaker models, Whisper, UTMOS; ~2 GB) download automatically on first use into `cache/resources/`.

## Data

| Role | Speakers | Source |
|---|---|---|
| Spanish-accented input | EBVS, ERMS (male), MBMPS, NJS (female) | [L2-ARCTIC](https://psi.engr.tamu.edu/l2-arctic-corpus/) (CC BY-NC 4.0), via a [Hugging Face mirror](https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0) |
| American target | bdl (male), slt (female) | [CMU ARCTIC](http://festvox.org/cmu_arctic/), via [Hugging Face](https://huggingface.co/datasets/MikhailT/cmu-arctic) |

The 1,006 sentences all six speakers share are split once, 80/20, into training and test sentences (`utils.split()`, fixed seed). No method trains on a test sentence.

## Method C: training

```bash
python -m methods.learned_mapping   # caches WavLM features in features/, then trains 4 models + a final model
```

Each model leaves one Spanish speaker out and is only used on that speaker (leave-one-speaker-out), so every result is on an unseen voice. Each Spanish speaker uses a different subset of the training sentences. The final model (`final_<fraction>.pt`) is trained on all 4 speakers, for recordings outside the dataset.
`FRACTION` in `methods/learned_mapping.py` sets the share of training sentences used:

| FRACTION | Time on CPU (approx.) | features/ |
|---|---|---|
| 0.1 | ~15-20 min | ~0.2 GB |
| 0.5 | ~45-90 min | ~0.85 GB |

Trained models are committed in `checkpoints/<speaker or final>_<fraction>.pt`, so evaluation works without retraining. Training is seeded; delete `features/` to rebuild the feature cache.

## Evaluation

Open `main.ipynb` with the `accentdraftenv` kernel and run all cells. The first cell downloads the data and trains Method C if they are missing (~20-35 min on the first run). It then scores A, B and C on 4 speakers x the first 15 test sentences (~30 min; change `test[:15]` in cell 2 for more), plays the first sentence, and shows a mean ± std table. Pool features and results are cached in `cache/` (delete `cache/results*` to recompute; keep `cache/resources/`). Each clip gets four scores:

| Score | Meaning | Better |
|---|---|---|
| P(American) | Accent detector's probability of a US accent | Higher |
| voice sim | Speaker similarity to the input recording | Higher |
| WER | Word error rate of Whisper's transcript vs the true sentence | Lower |
| MOS | Predicted naturalness (UTMOS), 1-5 | Higher |
