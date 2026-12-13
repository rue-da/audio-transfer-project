"""Method B: kNN-VC. Replace each WavLM frame of the input with its nearest target-accent frames."""
import torch

from utils import CACHE, PAIRS, pool

KNN_VC_COMMIT = "c616845c4e309e24d5927f15adbdf277a3d65358"  # pinned for reproducibility
_model = None


def _load():
    global _model
    if _model is None:  # first call downloads WavLM-Large + HiFi-GAN
        _model = torch.hub.load(f"bshall/knn-vc:{KNN_VC_COMMIT}", "knn_vc", prematched=True, trust_repo=True,
                                skip_validation=True, pretrained=True, device="cpu")
    return _model


def _t(y):
    return torch.from_numpy(y).float()[None]


def pool_features(spk):
    """WavLM features of spk's American pool (utils.pool), cached in cache/pool_<american>.pt."""
    f = CACHE / f"pool_{PAIRS[spk]}.pt"
    if not f.exists():
        CACHE.mkdir(exist_ok=True)
        torch.save(_load().get_matching_set([_t(y) for y in pool(spk)], vad_trigger_level=0), f)  # VAD trims some clips to nothing
    return torch.load(f)


def convert(src, pool, topk=4, transform=None):
    """src: accented clip. pool: list of target-accent clips, or their features (pool_features). All mono 16 kHz.
    transform: optional function applied to the input features before matching (Method C)."""
    m = _load()
    query = m.get_features(_t(src))
    if transform:
        query = transform(query)
    matching = pool if torch.is_tensor(pool) else m.get_matching_set([_t(y) for y in pool], vad_trigger_level=0)
    return m.match(query, matching, topk=topk).numpy()
