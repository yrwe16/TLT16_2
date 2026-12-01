"""val-OOD: 검증 화자 clean 164개에 학습에 절대 넣지 않을 '예약 잡음'을 섞은 검증셋.

예약 잡음(학습 쪽에서는 이 부분을 빼고 쓴다):
- babble: Zeroth test_data_01 화자 10명(학습 clean·학습 babble에는 train_data_01만 쓴다). 화자 수 80% U{3..20}, 20% U{20..60}
- ESC-50 fold 5의 사람 소리: coughing, laughing, snoring, crying_baby, sneezing, breathing, clapping, drinking_sipping
- DEMAND 16 kHz ch01: PCAFETER, PRESTO, PSTATION, SPSQUARE (사람이 많은 장소)
비율 babble 40% / 사람 소리 30% / DEMAND 30%, SNR {0,5,10,15} dB 균등, seed 고정.
결과: data/val_ood/{clean,noisy}/*.wav, samples.csv (data/는 .gitignore)
평가: python evaluate.py --model mpsenet --ckpt <ckpt> --data-root data --split val_ood
"""
import argparse
import sys
import zipfile
from math import gcd
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import src.audio  # noqa: F401  conda DLL 경로 설정(soundfile보다 먼저)

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

SR, L = 16000, 48000
ESC_HUMAN = ["coughing", "laughing", "snoring", "crying_baby", "sneezing", "breathing", "clapping", "drinking_sipping"]
DEMAND_RESERVED = ["PCAFETER", "PRESTO", "PSTATION", "SPSQUARE"]


def to16k(x, sr):
    g = gcd(sr, SR)
    return x if sr == SR else resample_poly(x, SR // g, sr // g).astype(np.float32)


def loudest_window(x, n=L):
    """가장 에너지가 큰 3초 구간. 짧으면 반복해서 채운다."""
    if len(x) < n:
        x = np.tile(x, n // len(x) + 1)
    e = np.convolve(x ** 2, np.ones(1600), "valid")[::1600]
    s = int(np.argmax([e[i:i + n // 1600].sum() for i in range(max(1, len(e) - n // 1600 + 1))])) * 1600
    return x[s:s + n]


def babble(rng, files):
    k = int(rng.integers(3, 21)) if rng.random() < 0.8 else int(rng.integers(20, 61))
    out = np.zeros(L, np.float32)
    for f in rng.choice(files, size=k, replace=True):
        x, sr = sf.read(f, dtype="float32")
        x = to16k(x, sr)
        if len(x) < L:
            x = np.pad(x, (0, L - len(x)))
        s = int(rng.integers(0, len(x) - L + 1))
        seg = x[s:s + L]
        out += seg / (np.sqrt((seg ** 2).mean()) + 1e-6) * rng.uniform(0.5, 1.5)
    return out, f"babble{k}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=Path(r"C:\deep_learning_noise_reduction_challenge"))
    p.add_argument("--per-clean", type=int, default=2)
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    ext = REPO / "external"

    zeroth = sorted((ext / "zeroth/test_data_01").rglob("*.flac"))
    esc_zip = zipfile.ZipFile(ext / "esc50/ESC-50-master.zip")
    meta = pd.read_csv(esc_zip.open("ESC-50-master/meta/esc50.csv"))
    esc = meta[(meta.fold == 5) & meta.category.isin(ESC_HUMAN)].reset_index(drop=True)
    demand = {}
    for env in DEMAND_RESERVED:
        with zipfile.ZipFile(ext / f"demand/{env}_16k.zip") as z:
            name = next(n for n in z.namelist() if n.endswith("ch01.wav"))
            x, sr = sf.read(z.open(name), dtype="float32")
            demand[env] = to16k(x, sr)
    assert len(zeroth) and len(esc) and len(demand) == 4, (len(zeroth), len(esc), len(demand))

    va = pd.read_csv(a.data_root / "validation/samples.csv", encoding="utf-8-sig")
    d = REPO / "data" / "val_ood"
    (d / "clean").mkdir(parents=True, exist_ok=True)
    (d / "noisy").mkdir(parents=True, exist_ok=True)
    n = len(va) * a.per_clean
    snrs = rng.permutation(np.tile([0.0, 5.0, 10.0, 15.0], n // 4 + 1)[:n])
    kinds = rng.permutation(np.array(["babble"] * round(n * 0.4) + ["human"] * round(n * 0.3) +
                                     ["demand"] * (n - round(n * 0.4) - round(n * 0.3))))
    rows = []
    for i, r in enumerate(va.itertuples()):
        clean, _ = sf.read(a.data_root / r.clean_path, dtype="float32")
        for j in range(a.per_clean):
            k = i * a.per_clean + j
            if kinds[k] == "babble":
                nz, code = babble(rng, zeroth)
                cat, col = "babble", "Zeroth-test"
            elif kinds[k] == "human":
                e = esc.iloc[int(rng.integers(len(esc)))]
                x, sr = sf.read(esc_zip.open(f"ESC-50-master/audio/{e.filename}"), dtype="float32")
                nz, code, cat, col = loudest_window(to16k(x, sr)), e.filename, e.category, "ESC-50"
            else:
                env = DEMAND_RESERVED[int(rng.integers(4))]
                s = int(rng.integers(0, len(demand[env]) - L))
                nz, code, cat, col = demand[env][s:s + L], env, env.lower(), "DEMAND"
            snr = snrs[k]
            scale = np.sqrt((clean ** 2).mean() / ((nz ** 2).mean() * 10 ** (snr / 10) + 1e-12))
            sid = f"{r.segment_id}_ood{j}"
            sf.write(d / "clean" / f"{sid}.wav", clean, SR, subtype="FLOAT")
            sf.write(d / "noisy" / f"{sid}_noisy.wav", (clean + scale * nz).astype(np.float32), SR, subtype="FLOAT")
            rows.append({"segment_id": sid, "clean_path": f"val_ood/clean/{sid}.wav",
                         "noisy_path": f"val_ood/noisy/{sid}_noisy.wav", "sample_rate_hz": SR, "num_samples": L,
                         "noise_category": cat, "noise_collection": col, "noise_code": code,
                         "noise_difficulty": "", "target_snr_db": snr, "split": "val_ood"})
    df = pd.DataFrame(rows)
    df.to_csv(d / "samples.csv", index=False)
    assert np.isfinite([sf.read(d / "noisy" / f"{rows[0]['segment_id']}_noisy.wav")[0]]).all()
    print(f"val-OOD {len(df)}쌍 | 출처별 {df.noise_collection.value_counts().to_dict()} | "
          f"SNR별 {df.target_snr_db.value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main()
