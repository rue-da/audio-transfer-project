# Accent Transfer (Audio-Only Draft)

## Goal
Change the accent of an English recording while keeping the words and the speaker's voice, working on the audio directly (no transcribing and re-speaking).

## Two methods, compared

| | A – Signal processing | B – kNN-VC |
|---|---|---|
| Idea | Change pitch, rhythm and timing to match native speech | Replace each frame's features with the closest target-accent frame |
| Tools | librosa / WORLD | Pretrained WavLM + vocoder (no training) |
| Changes | Prosody only | Prosody + pronunciation |
| Risk | Accent change too weak | Voice drifts toward the target speaker |

A is the simple "no AI" comparison; B is the main method.

## Data
- L2-ARCTIC: accented inputs (~100 clips).
- CMU ARCTIC: native recordings of the same sentences. A uses them as the prosody source (aligned with DTW); B uses them as the pool of frames to match.

## Method A steps
1. Align input and native clip of the same sentence (DTW).
2. Transfer the native pitch contour and timing onto the input (WORLD resynthesis).

## Method B steps
1. Extract WavLM features from input and target-accent pool.
2. Replace each input frame with the average of its k nearest pool frames.
3. Turn the result back into audio with the vocoder.
4. Voice fix: build the pool from target speakers close to the input voice.

## Evaluation (same for both)
- Accent: pretrained accent detector on outputs.
- Words: Whisper transcription vs original sentence (WER).
- Voice: speaker-similarity score input vs output.
- Naturalness: 5–10 listeners, 1–5 rating.

## To decide
- Starting accents (2–3) and target accent (American recommended, since CMU ARCTIC covers it).
