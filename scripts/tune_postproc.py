"""6단계: 후처리 재선택. TTA 설정마다 한 번 복원하고, 그 출력에 PCS alpha를 바꿔 가며 PESQ-WB를 잰다.

예) python scripts/tune_postproc.py --config weights/mpsenet_gen.json --splits val_ood validation
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.audio import pesq_wb_many  # DLL 경로 설정 포함

import numpy as np
import torch

import infer
from evaluate import DEFAULT_DATA_ROOT
from src.data import PairedSpeech
from src.pcs import apply_pcs

TTAS = {
    "off": None,
    "flip2": {"shifts": [0], "flip": True},
    "shift4": {"shifts": [0, 25, 50, 75], "flip": False},
    "tta8": {"shifts": [0, 25, 50, 75], "flip": True},
}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["val_ood", "validation"])
    p.add_argument("--alphas", type=float, nargs="+", default=[0, 0.1, 0.2, 0.3, 0.4, 0.5])
    a = p.parse_args()
    dev = torch.device("cuda")
    models, _ = infer.load_model(a.config, dev)
    print("split | tta | " + " | ".join(f"pcs {x}" for x in a.alphas), flush=True)
    for s in a.splits:
        d = PairedSpeech(DEFAULT_DATA_ROOT if s == "validation" else REPO / "data", s, REPO / "cache")
        noisy, clean = d.waveforms[:, 0].numpy(), d.waveforms[:, 1].numpy()
        for name, tta in TTAS.items():
            base = [infer.enhance(models, x, dev, None, tta) for x in noisy]
            scores = []
            for alpha in a.alphas:
                out = np.stack([apply_pcs(y, alpha) if alpha else y for y in base])
                scores.append(np.mean(pesq_wb_many(clean, out)))
            print(f"{s} | {name} | " + " | ".join(f"{x:.4f}" for x in scores), flush=True)
