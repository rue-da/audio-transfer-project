"""Method C: a small network learns to map Spanish-accented WavLM frames to American ones.
Trained on aligned pairs of the same sentence; inference reuses kNN-VC (snap to real frames + vocoder).

Run `python -m methods.learned_mapping` (from the repo root) to cache features and train one model per held-out speaker."""
import random
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from methods import knn_vc
from utils import DATA, PAIRS, load, split

ROOT = Path(__file__).parent.parent  # repo root
FEATS, CKPT = ROOT / "features", ROOT / "checkpoints"
FRACTION = 0.1  # share of training sentences used (0.1 = quick check, 0.5 = main run)


def _train_ids(fraction):
    """A fixed random subset of the training sentences. Smaller fractions are subsets of larger ones."""
    ids = split()[0]
    random.Random(1).shuffle(ids)
    return sorted(ids[: int(len(ids) * fraction)])


class Mapper(nn.Module):
    """Looks at each frame plus 4 neighbours (2 convs of width 5) and predicts the change to make it American."""

    def __init__(self, d=1024, h=256, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(d, h, k, padding=k // 2), nn.GELU(),
            nn.Conv1d(h, h, k, padding=k // 2), nn.GELU(),
            nn.Conv1d(h, d, 1),
        )

    def forward(self, x):  # x: (frames, 1024)
        return x + self.net(x.T[None])[0].T


def prepare(fraction=FRACTION):
    """Cache WavLM features of the training sentences for all 6 speakers. Slow; only adds missing sentences."""
    FEATS.mkdir(exist_ok=True)
    m = knn_vc._load()
    ids = _train_ids(fraction)
    for spk in [*PAIRS, *sorted(set(PAIRS.values()))]:
        out = FEATS / f"{spk}.pt"
        feats = torch.load(out) if out.exists() else {}
        todo = [u for u in ids if u not in feats]
        if not todo:
            continue
        folder = DATA / ("l2arctic" if spk in PAIRS else "cmuarctic") / spk
        feats.update({u: m.get_features(knn_vc._t(load(folder / f"{u}.wav"))).cpu().half() for u in todo})
        torch.save(feats, out)
        print("cached", spk, len(feats), "sentences", flush=True)


def _align(x, y):
    """For each Spanish frame, the index of the American frame saying the same sound (DTW, cosine)."""
    wp = librosa.sequence.dtw(X=x.float().numpy().T, Y=y.float().numpy().T, metric="cosine")[1][::-1]
    _, first = np.unique(wp[:, 0], return_index=True)
    return torch.from_numpy(wp[first, 1].copy())


def _pairs(speakers, ids):
    out = []
    for spk in speakers:
        S, A = torch.load(FEATS / f"{spk}.pt"), torch.load(FEATS / f"{PAIRS[spk]}.pt")
        out += [(S[u], A[u][_align(S[u], A[u])]) for u in ids]
    return out


def _ckpt(spk, fraction):
    return CKPT / f"{spk}_{fraction}.pt"


def train(heldout, fraction=FRACTION, epochs=20, patience=3, lr=1e-3, seed=0):
    """Train on the 3 other Spanish speakers' training sentences; save the best model for `heldout`."""
    CKPT.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    train_ids = _train_ids(fraction)
    val_ids = train_ids[::10]  # 10% of training sentences decide when to stop
    fit_ids = [u for u in train_ids if u not in set(val_ids)]
    speakers = [s for s in PAIRS if s != heldout]
    fit, val = _pairs(speakers, fit_ids), _pairs(speakers, val_ids)

    def val_loss(f):
        with torch.no_grad():
            return np.mean([F.l1_loss(f(x.float()), y.float()).item() for x, y in val])

    model = Mapper()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, bad = val_loss(lambda x: x), 0  # baseline: no change at all
    print(f"[{heldout}] no-change loss {best:.4f}", flush=True)
    for ep in range(epochs):
        model.train()
        rng.shuffle(fit)
        for x, y in fit:
            loss = F.l1_loss(model(x.float()), y.float())
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        v = val_loss(model)
        print(f"[{heldout}] epoch {ep + 1} val {v:.4f}", flush=True)
        if v < best:
            best, bad = v, 0
            torch.save(model.state_dict(), _ckpt(heldout, fraction))
        elif (bad := bad + 1) >= patience:
            break


def convert(src, pool, spk, fraction=FRACTION, topk=4):
    """src: clip of Spanish speaker `spk` (uses the model that never saw spk). pool: American clips."""
    model = Mapper()
    model.load_state_dict(torch.load(_ckpt(spk, fraction)))
    model.eval()

    def transform(q):
        with torch.inference_mode():
            return model(q.float())

    return knn_vc.convert(src, pool, topk=topk, transform=transform)


if __name__ == "__main__":
    prepare()
    for spk in PAIRS:
        train(spk)
