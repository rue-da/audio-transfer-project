# Accent Transfer: What Our System Does

## The goal

Our system takes a recording of someone speaking English **with one accent** (the *starting accent*) and produces **the same sentence, in the same person's voice, with a different accent** (the *target accent*).

**Example:**
- **In:** Maria, whose first language is not English, says *"Please call Stella"* with her accent.
- **Out:** Maria's voice says *"Please call Stella"* with the target accent.

## The key idea

Every voice recording mixes three things. We change one of them and keep the other two.

| What's in a recording | What it means | What we do |
|---|---|---|
| **Words** | What is said | Keep |
| **Accent** | How the sounds are pronounced | **Change** |
| **Voice** | What makes a person sound like themselves | Keep |

## Two parts

The project has **two parts**:
- **Part 1 – Baseline:** the working system, built only from ready-made tools. **We build this first.**
- **Part 2 – Trained accent detector:** added on top of Part 1 once it works. It does **not** change what the system produces. It only gives us a better way to check the results.

---

## Part 1 – Baseline (no training)

### How it works

We use three ready-made AI tools, one after the other:

| Step | What it does | Tool |
|---|---|---|
| 1. **Listen** | Writes down the words from the recording | [Whisper](https://github.com/openai/whisper) |
| 2. **Re-speak** | A computer voice says those words with the target accent | [MeloTTS](https://github.com/myshell-ai/MeloTTS) |
| 3. **Re-voice** | Changes that computer voice so it sounds like the original speaker, using the original recording as a sample | [OpenVoice V2](https://huggingface.co/myshell-ai/OpenVoiceV2) |

### How we check that it works

| Question | How we check |
|---|---|
| Did the accent change? | A ready-made [accent detector](https://huggingface.co/Jzuluaga/accent-id-commonaccent_ecapa) should hear the target accent in the output |
| Are the words still right? | Whisper writes down the words in the output, and we compare them with the original sentence |
| Does it still sound like the same person? | A voice-comparison tool scores how similar the input and output voices are |
| Does it sound natural? | 5–10 people listen and rate clips from 1 (robotic) to 5 (fully natural) |

---

## Part 2 – Trained accent detector (added later)

**The system stays exactly the same as in Part 1.** Only the first check ("Did the accent change?") gets better.

### What we train

We take the ready-made accent detector and **teach it our accents**: each starting accent plus the target accent. We do this by showing it labelled example recordings (this is called *fine-tuning*).

**Why:** the ready-made detector mostly knows accents by country or region (US, England, India…). It can say whether an output sounds like the target accent, but it can't say whether it **still sounds like the starting accent**. After training, it can.

### What changes

| | Part 1 – Baseline | Part 2 – Trained |
|---|---|---|
| The system (steps 1–3) | Whisper → MeloTTS → OpenVoice | **Same** |
| Accent check | Ready-made detector: "Is it the target accent?" | Our trained detector: "Which of our accents is it?" |
| What we can show | How many outputs sound like the target accent | **Before vs after:** how many inputs sound like their starting accent, and how many outputs sound like the target accent |

### The one rule to follow

**Train and test on different people.** For example, train on 3 of the 4 speakers of an accent and test on the 4th, and do the same for every accent. Otherwise the detector can cheat by recognizing **who** is talking instead of **how** they pronounce things.

---

## Data

| Dataset | What's inside | Part 1 – Baseline | Part 2 – Trained | Link |
|---|---|---|---|---|
| **L2-ARCTIC** | 24 non-native speakers reading English sentences (6 first languages, 4 speakers each) | **Needed:** our inputs (a small sample, about 100 clips, is enough) | **Needed:** also examples of the starting accents for training (more clips) | [L2 Artic simplified HuggingFace copy](https://huggingface.co/datasets/KoelLabs/L2Arctic) [L2 Artic full HuggingFace copy](https://huggingface.co/datasets/KoelLabs/L2Arctic) 
| **CMU ARCTIC** | Native English speakers, mostly American, reading **the same sentences** | **Optional:** real examples of the target accent to listen to next to our outputs | **Needed:** examples of the target accent for training | [CMU Artic HuggingFace copy](https://huggingface.co/datasets/MikhailT/cmu-arctic) |

Notes:
- Both datasets use the same sentences. For almost every input, we have a native speaker saying the exact same thing to compare with.
- We only use public recordings from people who agreed to share their voice.

---

## To decide: which accents

**We need to choose 2 to 3 starting accents to transfer from, and 1 target accent.** This choice affects the design as follows:

| Choice | Options | What it means for the design |
|---|---|---|
| **Starting accents** (2–3) | The first languages in L2-ARCTIC: Arabic, Hindi, Korean, Mandarin, Spanish, Vietnamese | Each accent gives us 4 speakers (2 men, 2 women). Every extra accent means more clips to process, and more training in Part 2 |
| **Target accent** (1) | The English accents MeloTTS can speak: American, British, Indian, Australian | The ready-made accent detector already knows all four. Pick one that is clearly different from the starting accents (for example, not Indian if Hindi is a starting accent) |

**The target accent also decides the data we need:**
- **American:** CMU ARCTIC covers it, with the same sentences as our inputs. No extra data needed.
- **Any other target:** CMU ARCTIC doesn't have enough of it. For Part 2, we need another dataset with that accent (for example, [VCTK](https://datashare.ed.ac.uk/handle/10283/3443) for British accents). We also lose the same-sentence comparison, because the other dataset uses different sentences.