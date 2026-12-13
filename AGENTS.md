# AGENTS.md

Guidance for AI agents (and humans) working in this repository. Read [DESIGN.md](DESIGN.md) first for the methods and [README.md](README.md) for setup.

## Goal
University project: convert Spanish-accented English speech to American-accented speech **while keeping the words and the speaker's voice**, and compare three methods (A signal processing, B kNN-VC, C learned mapping) fairly. Results must be reproducible by teammates and the professor on a CPU-only laptop.

## Structure
```
methods/              one file per method, each exposing convert(...) -> 16 kHz numpy array
  signal_processing.py   A: convert(src, ref)
  knn_vc.py              B: convert(src, pool, transform=None)
  learned_mapping.py     C: convert(src, pool, spk); training entry point (python -m methods.learned_mapping)
utils.py              shared: speakers (PAIRS), train/test split, load/save, evaluate()
download_data.py      rebuilds data/ from public sources
main.ipynb            sets up data + Method C if missing, runs A, B, C on 4 speakers x 15 test sentences, plays one, shows a mean ± std table
checkpoints/          trained Method C models, <speaker>_<fraction>.pt + final_<fraction>.pt (committed)
data/                 audio + text.json (per-speaker transcripts), rebuilt by download_data.py (never committed)
features/             WavLM feature cache, rebuilt by training (never committed)
cache/                American pool features + results (output wavs, results.json), rebuilt by main.ipynb; pretrained models in cache/resources/ (never committed)
```
Run everything from the repo root (imports are `from methods import ...` and `from utils import ...`).

## Reproducibility rules
- **Environment**: use `environment.yml` (env `accentdraftenv`, Python 3.10, CPU torch). If you add a dependency, pin its exact version there.
- **Never change the split**: `utils.split()` (seed 0, 80/20 over shared sentence IDs) defines the test set every result is reported on. Changing it invalidates all results and checkpoints.
- **No test leakage**: test sentences are never used for training, validation, or as an American pool. Pools come from training sentences only (`utils.pool`).
- **Leave-one-speaker-out**: the Method C model for speaker X must be one that never saw X (`checkpoints/X_<fraction>.pt`). Do not evaluate a speaker with a model trained on it.
- **Seeds and pins**: training is seeded (`train(seed=0)`); kNN-VC is pinned to a commit (`KNN_VC_COMMIT`); SpeechMOS to `v1.2.0`. Keep them pinned; change only deliberately and say so.
- **Checkpoints**: name by data fraction; never overwrite another fraction's models. Commit checkpoints that results depend on.
- **Stale caches**: `cache/` is keyed by speaker, sentence and method (C includes the fraction). Delete `cache/results*` (and `cache/pool_*.pt` for a pool change) after changing a method, the pool or a checkpoint; keep `cache/resources/`.
- **Do not commit** audio, `features/`, `cache/`, model caches, or notebook outputs (clear outputs before committing).
- **Data**: L2-ARCTIC is CC BY-NC 4.0 (non-commercial). Do not redistribute audio in the repo; use `download_data.py`.

## Conventions
- Audio everywhere is mono float32 at 16 kHz (`utils.load`). Every method's `convert` returns the same.
- Shared logic belongs in `utils.py`; method-specific logic in its file in `methods/`. A new method gets its own file with a `convert` function and a line in `main.ipynb`.
- Evaluation uses `utils.evaluate(y, src, utt, spk)` (WER against the transcript of the speaker who read it, from `data/text.json`) for every method so scores are comparable. Report accent (P(American)) together with voice similarity.
- Keep changes minimal and code short; the maintainers prefer small, readable diffs.

## Practical notes
- **CPU only**: feature caching and training take minutes to an hour (see README). Run long jobs in the background and do not rerun them unnecessarily; `prepare()` only adds missing features.
- **First runs download ~2 GB** of pretrained models (WavLM, HiFi-GAN, speechbrain, Whisper, UTMOS) into `cache/resources/`.
- **Windows**: conda may not be on PATH (use the env's `python.exe` directly); speechbrain models use `LocalStrategy.COPY` because symlinks fail without developer mode.
- kNN-VC's silence trimming (VAD) is disabled on purpose: it trims some clips to nothing and crashes.
- After editing a module, restart the notebook kernel; it keeps the old import.
