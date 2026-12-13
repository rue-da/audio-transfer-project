"""Rebuild data/: 4 Spanish L2-ARCTIC speakers + 2 American CMU ARCTIC speakers, all 16 kHz mono, plus data/text.json
({speaker: {sentence: what that speaker read}}; transcripts differ slightly between speakers).

Usage: python download_data.py [zip_cache_dir]   (L2-ARCTIC zips, ~1.3 GB, are kept outside the repo)
"""
import io
import json
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import librosa
import soundfile as sf

from utils import DATA, PAIRS, SR

L2_URL = "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/{}.zip"  # mirror of the official release
CMU_API = "https://datasets-server.huggingface.co/rows?dataset=MikhailT/cmu-arctic&config=default&split={}&offset={}&length=100"
ZIPS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / ".cache" / "l2arctic"


def spanish(spk):
    ZIPS.mkdir(parents=True, exist_ok=True)
    zf = ZIPS / f"{spk}.zip"
    if not zf.exists():
        urllib.request.urlretrieve(L2_URL.format(spk), zf)
    out = DATA / "l2arctic" / spk
    out.mkdir(parents=True, exist_ok=True)
    text = {}
    with zipfile.ZipFile(zf) as z:
        for n in z.namelist():
            if "/wav/" in n and n.endswith(".wav"):
                sf.write(out / Path(n).name, librosa.load(io.BytesIO(z.read(n)), sr=SR)[0], SR)
            elif "/transcript/" in n and n.endswith(".txt"):
                text[Path(n).stem] = z.read(n).decode().strip()
    return spk, len(list(out.glob("*.wav"))), text


def american(spk):
    out = DATA / "cmuarctic" / spk
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    while True:
        page = json.load(urllib.request.urlopen(CMU_API.format(spk, len(rows))))["rows"]
        rows += page
        if len(page) < 100:
            break

    def get(r):
        dst = out / ("arctic_" + r["row"]["file"].split("-")[1])  # bdl-a0001.wav -> arctic_a0001.wav
        if not dst.exists():
            urllib.request.urlretrieve(r["row"]["audio"][0]["src"], dst)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(get, rows))
    return spk, len(list(out.glob("*.wav"))), {"arctic_" + r["row"]["file"].split("-")[1][:-4]: r["row"]["text"] for r in rows}


if __name__ == "__main__":
    text = {}
    with ThreadPoolExecutor(6) as ex:
        jobs = [ex.submit(spanish, s) for s in PAIRS] + [ex.submit(american, a) for a in sorted(set(PAIRS.values()))]
        for j in jobs:
            spk, n, t = j.result()
            text[spk] = dict(sorted(t.items()))
            print(spk, n, "clips", flush=True)
    json.dump(text, open(DATA / "text.json", "w"), indent=1)
