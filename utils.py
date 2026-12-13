"""Shared helpers: speakers, train/test split, audio I/O, evaluation."""
import json
import random
from functools import cache
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

SR = 16000
DATA = Path(__file__).parent / "data"
CACHE = Path(__file__).parent / "cache"  # American pool features and results; delete those to recompute
RESOURCES = CACHE / "resources"  # pretrained models (WavLM, HiFi-GAN, evaluators), ~2 GB; keep
torch.hub.set_dir(str(RESOURCES / "torch"))
# Spanish-accented input speaker -> American target speaker of the same gender
PAIRS = {"EBVS": "bdl", "ERMS": "bdl", "MBMPS": "slt", "NJS": "slt"}


def load(path, sr=SR):
    return librosa.load(path, sr=sr)[0]


def save(path, y, sr=SR):
    sf.write(path, y, sr)


def _ids(folder):
    return {p.stem for p in folder.glob("*.wav")}


def split(test=0.2, seed=0):
    """Sentence IDs every speaker has, split once into (train, test). Same split for all speakers and methods."""
    folders = [DATA / "l2arctic" / s for s in PAIRS] + [DATA / "cmuarctic" / a for a in set(PAIRS.values())]
    ids = sorted(set.intersection(*map(_ids, folders)))
    random.Random(seed).shuffle(ids)
    n = int(len(ids) * test)
    return sorted(ids[n:]), sorted(ids[:n])


def pair(spk, utt):
    """Accented input and American reference of the same sentence, e.g. ('EBVS', 'arctic_a0001')."""
    return load(DATA / "l2arctic" / spk / f"{utt}.wav"), load(DATA / "cmuarctic" / PAIRS[spk] / f"{utt}.wav")


def pool(spk, n=100):
    """kNN-VC matching set: n training-sentence clips of the American speaker matched to spk."""
    return [load(DATA / "cmuarctic" / PAIRS[spk] / f"{u}.wav") for u in split()[0][:n]]


@cache
def _models():
    """Pretrained evaluators, loaded once (first call downloads ~0.6 GB)."""
    import whisper
    from speechbrain.inference.classifiers import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    def sb(src):
        return EncoderClassifier.from_hparams(source=src, local_strategy=LocalStrategy.COPY,
                                              savedir=RESOURCES / "speechbrain" / src.split("/")[1])

    return (sb("Jzuluaga/accent-id-commonaccent_ecapa"), sb("speechbrain/spkrec-ecapa-voxceleb"),
            whisper.load_model("base.en", download_root=str(RESOURCES / "whisper")),
            torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True))


def evaluate(y, src, utt, spk):
    """The 4 headline scores for output y, made from input src (sentence utt, as read by speaker spk)."""
    import jiwer
    from whisper.normalizers import EnglishTextNormalizer

    accent, speaker, asr, mos = _models()
    t = torch.from_numpy(np.asarray(y, dtype=np.float32))[None]
    s = torch.from_numpy(np.asarray(src, dtype=np.float32))[None]
    norm = EnglishTextNormalizer()
    with torch.inference_mode():
        probs = (30 * accent.classify_batch(t)[0][0]).softmax(0)  # outputs are cosine scores; AAM training scale 30
        return {
            "P(American)": probs[accent.hparams.label_encoder.encode_label("us")].item(),  # accent, higher = better
            "voice sim": torch.cosine_similarity(speaker.encode_batch(t)[0, 0], speaker.encode_batch(s)[0, 0], dim=0).item(),
            "WER": jiwer.wer(norm(json.load(open(DATA / "text.json"))[spk][utt]), norm(asr.transcribe(t[0].numpy(), fp16=False)["text"])),
            "MOS": mos(t, SR).item(),  # predicted naturalness, 1-5
        }


def run(key, fn, src, utt, spk):
    """Output audio of fn() and its scores (WER against spk's transcript), cached in cache/results/<key>.wav and cache/results.json."""
    wav, js = CACHE / "results" / f"{key}.wav", CACHE / "results.json"
    scores = json.loads(js.read_text()) if js.exists() else {}
    if wav.exists() and key in scores:
        return load(wav), scores[key]
    y = fn()
    wav.parent.mkdir(parents=True, exist_ok=True)
    save(wav, y)
    scores[key] = evaluate(y, src, utt, spk)
    js.write_text(json.dumps(scores, indent=1))
    return y, scores[key]
