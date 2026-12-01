"""val-unseen 분할: 잡음 코드 단위로 약 20%를 통째로 떼어 내고, 검증 화자 파일 중 그 코드만 모은다.

- 코드가 3개 이상인 범주에서 round(20%)개(최소 1개)를 고른다. 검증셋에 나오는 코드 중에서 고른다.
  코드가 1~2개뿐인 범주는 떼어 내면 학습에서 범주가 사라지므로 그대로 둔다.
- 화자: 검증 화자 5명은 val 쪽, 학습 화자는 학습 쪽(원래 분할 그대로라 겹치지 않음).
- 결과(data/는 .gitignore):
    splits/heldout_codes.txt, splits/train_codes.txt         코드 목록(개인정보 없음)
    data/val_unseen/{clean,noisy}/*.wav, samples.csv          검증 화자 clean × held-out 잡음 합성 쌍
  평가: python evaluate.py --model mpsenet --ckpt <ckpt> --data-root data --split val_unseen
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import src.audio  # noqa: F401  conda DLL 경로 설정(soundfile보다 먼저)

import numpy as np
import pandas as pd
import soundfile as sf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=Path(r"C:\deep_learning_noise_reduction_challenge"))
    p.add_argument("--frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--per-clean", type=int, default=2)
    a = p.parse_args()

    tr = pd.read_csv(a.data_root / "train/samples.csv", encoding="utf-8-sig")
    va = pd.read_csv(a.data_root / "validation/samples.csv", encoding="utf-8-sig")
    allc = pd.concat([tr, va])
    rng = np.random.default_rng(a.seed)
    held = []
    for cat, g in allc.groupby("noise_category"):
        codes = sorted(g.noise_code.unique())
        if len(codes) < 3:
            continue
        k = max(1, round(a.frac * len(codes)))
        pool = sorted(set(codes) & set(va[va.noise_category == cat].noise_code))
        held += list(rng.choice(pool, size=min(k, len(pool)), replace=False))
    held = sorted(str(c) for c in held)
    train_codes = sorted(set(allc.noise_code) - set(held))
    assert not set(held) & set(train_codes)

    out = REPO / "splits"
    out.mkdir(exist_ok=True)
    (out / "heldout_codes.txt").write_text("\n".join(held) + "\n", encoding="utf-8")
    (out / "train_codes.txt").write_text("\n".join(train_codes) + "\n", encoding="utf-8")

    # 검증 clean 164개 × 2에 held-out 코드 잡음(noisy − clean)을 SNR 0/5/10/15 dB로 섞는다(기존 36쌍만으로는 너무 적음).
    src = allc[allc.noise_code.isin(held)]
    noise = {c: [] for c in held}
    for r in src.itertuples():
        n, _ = sf.read(a.data_root / r.noisy_path, dtype="float32")
        c, _ = sf.read(a.data_root / r.clean_path, dtype="float32")
        noise[r.noise_code].append(n - c)
    d = REPO / "data" / "val_unseen"
    (d / "clean").mkdir(parents=True, exist_ok=True)
    (d / "noisy").mkdir(parents=True, exist_ok=True)
    rows, snrs = [], np.tile([0.0, 5.0, 10.0, 15.0], len(va) * a.per_clean // 4 + 1)
    rng.shuffle(snrs)
    cat_of = src.drop_duplicates("noise_code").set_index("noise_code").noise_category
    for i, r in enumerate(va.itertuples()):
        clean, _ = sf.read(a.data_root / r.clean_path, dtype="float32")
        for j in range(a.per_clean):
            k = i * a.per_clean + j
            code = held[rng.integers(len(held))]
            nz = noise[code][rng.integers(len(noise[code]))]
            snr = snrs[k]
            scale = np.sqrt((clean ** 2).mean() / ((nz ** 2).mean() * 10 ** (snr / 10) + 1e-12))
            sid = f"{r.segment_id}_vu{j}"
            sf.write(d / "clean" / f"{sid}.wav", clean, 16000, subtype="FLOAT")
            sf.write(d / "noisy" / f"{sid}_noisy.wav", clean + scale * nz, 16000, subtype="FLOAT")
            rows.append({"segment_id": sid, "clean_path": f"val_unseen/clean/{sid}.wav",
                         "noisy_path": f"val_unseen/noisy/{sid}_noisy.wav", "sample_rate_hz": 16000,
                         "num_samples": len(clean), "noise_category": cat_of[code], "noise_collection": "heldout",
                         "noise_code": code, "noise_difficulty": "", "target_snr_db": snr, "split": "val_unseen"})
    vu = pd.DataFrame(rows)
    vu.to_csv(d / "samples.csv", index=False)

    n_train_left = (~tr.noise_code.isin(held)).sum()
    print(f"held-out 코드 {len(held)}개 / 전체 {allc.noise_code.nunique()}개: {held}")
    print(f"val-unseen {len(vu)}쌍 (검증 화자 clean × held-out 잡음) | SNR별 {vu.target_snr_db.value_counts().sort_index().to_dict()}")
    print(f"새 학습에 쓸 학습셋 쌍 {n_train_left}/{len(tr)} (held-out 코드 제외, 검증셋 전체 제외)")


if __name__ == "__main__":
    main()
