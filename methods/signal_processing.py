"""Method A: give accented speech the native speaker's timing and intonation (DTW + WORLD)."""
import librosa
import numpy as np
import pyworld as pw

FRAME_MS = 5.0


def _world(x, sr):
    f0, t = pw.harvest(x, sr, frame_period=FRAME_MS)
    return f0, pw.cheaptrick(x, f0, t, sr), pw.d4c(x, f0, t, sr)


def _align(src, ref, sr, n_src, n_ref):
    """For each ref frame, the matching src frame."""
    hop = int(sr * FRAME_MS / 1000)
    a = librosa.feature.mfcc(y=src, sr=sr, n_mfcc=13, hop_length=hop)[:, :n_src]
    b = librosa.feature.mfcc(y=ref, sr=sr, n_mfcc=13, hop_length=hop)[:, :n_ref]
    wp = librosa.sequence.dtw(X=a, Y=b)[1][::-1]
    _, first = np.unique(wp[:, 1], return_index=True)
    return wp[first, 0]


def _match_range(f0_ref, f0_src):
    """Ref pitch contour, shifted into the source speaker's pitch range (keeps the voice)."""
    lr, ls = np.log(f0_ref[f0_ref > 0]), np.log(f0_src[f0_src > 0])
    out = np.zeros_like(f0_ref)
    v = f0_ref > 0
    out[v] = np.exp((np.log(f0_ref[v]) - lr.mean()) / lr.std() * ls.std() + ls.mean())
    return out


def convert(src, ref, sr=16000):
    """src: accented clip. ref: native clip of the same sentence. Both mono at sr."""
    src, ref = src.astype(np.float64), ref.astype(np.float64)
    f0_s, sp, ap = _world(src, sr)
    f0_r = pw.harvest(ref, sr, frame_period=FRAME_MS)[0]

    idx = _align(src, ref, sr, len(f0_s), len(f0_r))  # native timing
    f0 = _match_range(f0_r[: len(idx)], f0_s) * (f0_s[idx] > 0)  # native intonation
    return pw.synthesize(f0, sp[idx], ap[idx], sr, frame_period=FRAME_MS)
