"""학습용 외부 잡음 캐시: cache/noise_<name>_32000.npy (float16, [M, 32000], 구간마다 RMS 0.05로 정규화).

val-OOD 예약분(Zeroth test 화자, ESC-50 fold 5, DEMAND PCAFETER·PRESTO·PSTATION·SPSQUARE)은 절대 쓰지 않는다.
- babble: Zeroth train 화자 중 splits/zeroth_babble_speakers.txt의 25명. 화자 수 80% U{3..20}, 20% U{20..100}
- esc50 : ESC-50 fold 1~4, 50개 범주 전부. 소리 있는 부분만 이어 붙여 2초씩 자른다
- demand: DEMAND 16 kHz ch01, 예약 4곳을 뺀 13곳
- fsd50k: FSD50K eval 중 splits/fsd50k_noise_clips.txt(사람 목소리·음악·ESC-50 출처·NOISEX 제외),
          splits/fsd50k_overlap_hits.txt(학습 잡음과 파형 일치)도 뺀다. 클립당 2초 구간 최대 4개
처음 실행할 때 Zeroth 화자를 25(babble)/80(clean)으로 나눠 splits/에 저장한다(seed 고정).

예) python scripts/build_ext_noise.py babble esc50 demand
"""
import argparse
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import src.audio  # noqa: F401  conda DLL 경로 설정(soundfile보다 먼저)

import numpy as np
import pandas as pd
import soundfile as sf

from scripts.make_val_ood import DEMAND_RESERVED, to16k

SEG, TARGET_RMS = 32000, 0.05
EXT, SPLITS = REPO / "external", REPO / "splits"


def norm(c):
    return c / (np.sqrt((c ** 2).mean(-1, keepdims=True)) + 1e-8) * TARGET_RMS


def active(x, sr=16000, drop_db=35):
    """100 ms 프레임 중 최대보다 drop_db 이상 작은 프레임(무음)을 빼고 이어 붙인다."""
    f = sr // 10
    fr = x[: len(x) // f * f].reshape(-1, f)
    if not len(fr):
        return x
    e = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
    return fr[e > e.max() - drop_db].reshape(-1)


def chunks(x):
    if len(x) < SEG:
        x = np.tile(x, SEG // max(len(x), 1) + 1)
    n = len(x) // SEG
    return x[: n * SEG].reshape(n, SEG)


def zeroth_speakers(seed=1234):
    babble_f, clean_f = SPLITS / "zeroth_babble_speakers.txt", SPLITS / "zeroth_clean_speakers.txt"
    if not babble_f.exists():
        spk = sorted(p.name for p in (EXT / "zeroth/train_data_01/003").iterdir() if p.is_dir())
        rng = np.random.default_rng(seed)
        b = sorted(rng.choice(spk, 25, replace=False).tolist())
        SPLITS.mkdir(exist_ok=True)
        babble_f.write_text("\n".join(b) + "\n", encoding="utf-8")
        clean_f.write_text("\n".join(s for s in spk if s not in b) + "\n", encoding="utf-8")
    return babble_f.read_text(encoding="utf-8").split()


def build_babble(m=12000, seed=7):
    rng = np.random.default_rng(seed)
    pool = []
    for s in zeroth_speakers():
        for f in sorted((EXT / "zeroth/train_data_01/003" / s).glob("*.flac")):
            x, sr = sf.read(f, dtype="float32")
            pool.append(active(to16k(x, sr)).astype(np.float16))
    pool = np.concatenate(pool)
    out = np.empty((m, SEG), np.float32)
    for i in range(m):
        k = int(rng.integers(3, 21)) if rng.random() < 0.8 else int(rng.integers(20, 101))
        st = rng.integers(0, len(pool) - SEG, size=k)
        w = pool[st[:, None] + np.arange(SEG)].astype(np.float32)
        out[i] = (norm(w) * rng.uniform(0.5, 1.5, (k, 1))).sum(0)
    return out


def build_esc50():
    z = zipfile.ZipFile(EXT / "esc50/ESC-50-master.zip")
    meta = pd.read_csv(z.open("ESC-50-master/meta/esc50.csv"))
    meta = meta[meta.fold != 5]  # fold 5는 val-OOD 예약
    out = []
    for fn in meta.filename:
        x, sr = sf.read(z.open(f"ESC-50-master/audio/{fn}"), dtype="float32")
        out.append(chunks(active(to16k(x, sr))))
    return np.concatenate(out)


def build_demand():
    out = []
    for f in sorted((EXT / "demand").glob("*_16k.zip")):
        env = f.name.split("_")[0]
        if env in DEMAND_RESERVED:
            continue
        with zipfile.ZipFile(f) as z:
            x, sr = sf.read(z.open(next(n for n in z.namelist() if n.endswith("ch01.wav"))), dtype="float32")
        out.append(chunks(to16k(x, sr)))
    return np.concatenate(out)


def build_fsd50k(per_clip=4):
    keep = set((SPLITS / "fsd50k_noise_clips.txt").read_text(encoding="utf-8").split())
    hits = SPLITS / "fsd50k_overlap_hits.txt"
    if hits.exists():
        keep -= {l.split("	")[0] for l in hits.read_text(encoding="utf-8").splitlines() if l}
    out = []
    for fn in sorted(keep, key=int):
        x, sr = sf.read(EXT / "fsd50k/FSD50K.eval_audio" / f"{fn}.wav", dtype="float32", always_2d=True)
        out.append(chunks(active(to16k(x.mean(1), sr)))[:per_clip].astype(np.float16))
    return np.concatenate(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+", choices=["babble", "esc50", "demand", "fsd50k"])
    a = p.parse_args()
    for name in a.names:
        c = norm(globals()[f"build_{name}"]().astype(np.float32))
        assert np.isfinite(c).all() and c.shape[1] == SEG
        path = REPO / "cache" / f"noise_{name}_{SEG}.npy"
        np.save(path, c.astype(np.float16))
        print(f"{name}: {len(c)}개 2초 구간 ({len(c) * 2 / 3600:.2f}시간) → {path}", flush=True)
