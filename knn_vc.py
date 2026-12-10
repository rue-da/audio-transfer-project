"""Method B: kNN-VC. Replace each WavLM frame of the input with its nearest target-accent frames."""
import torch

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


def convert(src, pool, topk=4, transform=None):
    """src: accented clip. pool: list of target-accent clips. All mono 16 kHz.
    transform: optional function applied to the input features before matching (Method C)."""
    m = _load()
    query = m.get_features(_t(src))
    if transform:
        query = transform(query)
    matching = m.get_matching_set([_t(y) for y in pool], vad_trigger_level=0)  # VAD trims some clips to nothing
    return m.match(query, matching, topk=topk).numpy()
