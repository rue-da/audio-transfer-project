# Accent Transfer (Audio-Only)

## Goal
Change the accent of an English recording from **Spanish-accented** to **American** while keeping the words and the speaker's voice, working on the audio directly (no transcribing and re-speaking).

## Three methods, compared

| | A – Signal processing | B – kNN-VC | C – Learned mapping |
|---|---|---|---|
| Idea | Change pitch, rhythm and timing to match native speech | Replace each frame's features with the closest American frames | A small network nudges each frame toward American, then B's matching and vocoder |
| Tools | librosa / WORLD | Pretrained WavLM + HiFi-GAN vocoder | B's models + a trained 1.9M-parameter network |
| Training | None | None | Yes, minutes to an hour on CPU |
| Needs at inference | American recording of the **same sentence** | Pool of any American clips | Pool of any American clips |
| Changes | Prosody only | Prosody + pronunciation | Prosody + pronunciation (learned) |
| Risk | Accent change too weak | Voice drifts toward the American speaker | Same as B; small training data |

A is the simple "no AI" comparison; B is the no-training baseline; C tests whether training adds anything on top of B.

## Data
- **L2-ARCTIC**, Spanish speakers: EBVS, ERMS (male), MBMPS, NJS (female). Inputs.
- **CMU ARCTIC**, American speakers: bdl (male), slt (female). Each Spanish speaker is paired with the American speaker of the same gender.
- Both datasets read the same sentences. The 1,006 sentences all six speakers share are split once, 80/20 (805 train, 201 test), with a fixed seed. No method uses a test sentence for training or as its American pool.

## Method A steps
1. Align input and native clip of the same sentence (DTW).
2. Transfer the native pitch contour and timing onto the input (WORLD resynthesis).

## Method B steps
1. Extract WavLM features from the input and from 100 American training-sentence clips (the pool).
2. Replace each input frame with the average of its k nearest pool frames.
3. Turn the result back into audio with the vocoder.

## Method C steps
**Training** (once):
1. Extract WavLM features of the training sentences for all six speakers.
2. Align each Spanish clip with the American clip of the same sentence (DTW on the features), giving pairs of (Spanish frame, American frame).
3. Train the network to predict the American frame from the Spanish frame and its neighbours. Each Spanish speaker uses a different subset of the training sentences (more distinct sentences for the same cost); 10% of each subset decides when to stop.
4. Leave-one-speaker-out: 4 models, each trained on 3 Spanish speakers and only used on the 4th. This measures how C works on an unseen voice.

**Inference** (per clip): WavLM features → network → B's steps 2–3.

## Evaluation (same for all methods)
Scored on test sentences only, with the unchanged input and the American reference as lower and upper bounds.

| Question | Metric | Better |
|---|---|---|
| Did the accent change? | Accent detector's P(American) | Higher |
| Same speaker? | Speaker similarity, input vs output | Higher |
| Are the words intact? | Whisper word error rate vs the true sentence | Lower |
| Natural? | Predicted MOS (UTMOS), 1–5 | Higher |

Accent change and speaker similarity are read together: sounding American by becoming the American speaker is not an accent change.
Listening tests (accentedness 1–9, naturalness 1–5, 5–10 listeners) are planned on a subset.

## TODO
- [x] **Final Method C model for external use**: train one model on all 4 Spanish speakers (no held-out speaker), saved separately from the leave-one-speaker-out models, for converting recordings outside the dataset.
- [ ] **Demo with B and C**: upload a Spanish-accented recording of any sentence, pick the American voice (male/female), and hear B's and C's conversions side by side. A is left out because it needs an American recording of the same sentence.
