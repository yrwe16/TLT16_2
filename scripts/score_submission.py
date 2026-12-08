"""제출 설정(config의 TTA·PCS 포함) 그대로 임의 분할을 채점한다. infer.enhance를 그대로 쓴다.

예) python scripts/score_submission.py --config weights/mpsenet_trval.json --data-root data --split val_ood
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.audio import pesq_wb_many, snr_db  # DLL 경로 설정 포함

import numpy as np
import torch

import infer
from src.data import PairedSpeech

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=REPO / "data")
    p.add_argument("--split", default="val_ood")
    p.add_argument("--no-tta-pcs", action="store_true", help="1회 복원, PCS 없이")
    p.add_argument("--csv", type=Path, help="파일별 PESQ 저장 경로(부트스트랩 비교용, scripts/bootstrap_ci.py)")
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, cfg = infer.load_model(a.config, dev)
    pcs, tta = (None, None) if a.no_tta_pcs else (cfg.get("pcs_alpha"), cfg.get("tta"))
    d = PairedSpeech(a.data_root, a.split, REPO / "cache")
    noisy, clean = d.waveforms[:, 0].numpy(), d.waveforms[:, 1].numpy()
    blend = () if a.no_tta_pcs else cfg["blend_models"]
    domain = cfg.get("blend_domain", "wave")
    out = np.stack([infer.enhance(models, x, dev, pcs, tta, blend, domain, cfg["fusion_model"], cfg["postnet_model"]) for x in noisy])
    s = np.array(pesq_wb_many(clean, out))
    m = d.manifest.assign(pesq=s)
    if a.csv:
        m[["segment_id", "noise_collection", "target_snr_db", "pesq"]].to_csv(a.csv, index=False)
    print(f"{a.config.name} | {a.split} {len(s)}쌍 | TTA {tta} PCS {pcs} | PESQ-WB {s.mean():.4f} | "
          f"SNR {np.mean([snr_db(c, o) for c, o in zip(clean, out)]):.2f} dB")
    print("  출처별:", m.groupby("noise_collection").pesq.mean().round(3).to_dict())
    print("  SNR별:", m.groupby("target_snr_db").pesq.mean().round(3).to_dict())
