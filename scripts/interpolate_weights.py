"""WiSE-FT 가중치 보간: θ(α) = (1−α)·θ_DNS + α·θ_FT. 정수 버퍼는 θ_FT 것을 그대로 쓴다.

α 탐색(저장 없이 1회 복원 PESQ-WB):
    python scripts/interpolate_weights.py --ft weights/mpsenet_final.pt --sweep --splits val_ood validation
하나 저장(average_checkpoints.py와 같은 {"generator": ...} 형식):
    python scripts/interpolate_weights.py --ft weights/mpsenet_final.pt --alpha 0.7 --out weights/x.pt
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.audio import pesq_wb_many  # DLL 경로 설정 포함

import numpy as np
import torch

from evaluate import DEFAULT_DATA_ROOT, enhance_all
from src.data import PairedSpeech
from src.mpsenet import MPSENet


def gen_state(path):
    s = torch.load(path, map_location="cpu", weights_only=True)
    return s["generator"] if "generator" in s else s


def interpolate(dns, ft, alpha):
    return {k: ((1 - alpha) * dns[k].float() + alpha * v.float()).to(v.dtype) if v.is_floating_point() else v
            for k, v in ft.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dns", type=Path, default=REPO / "external/MP-SENet/best_ckpt/g_best_dns")
    p.add_argument("--ft", type=Path, required=True)
    p.add_argument("--alpha", type=float)
    p.add_argument("--out", type=Path)
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--alphas", type=float, nargs="+", default=[round(0.1 * i, 1) for i in range(11)])
    p.add_argument("--splits", nargs="+", default=["val_ood", "validation"])
    a = p.parse_args()
    dns, ft = gen_state(a.dns), gen_state(a.ft)
    assert dns.keys() == ft.keys()
    assert all(torch.equal(interpolate(dns, ft, 1.0)[k], ft[k]) for k in ft)  # α=1이면 미세조정 가중치 그대로

    if a.out:
        torch.save({"generator": interpolate(dns, ft, a.alpha)}, a.out)
        print(f"α={a.alpha} → {a.out}")
    if a.sweep:
        dev = torch.device("cuda")
        roots = {s: (DEFAULT_DATA_ROOT if s == "validation" else REPO / "data") for s in a.splits}
        sets = {s: PairedSpeech(roots[s], s, REPO / "cache") for s in a.splits}
        model = MPSENet().to(dev).eval()
        print("alpha | " + " | ".join(a.splits), flush=True)
        for alpha in a.alphas:
            model.generator.load_state_dict(interpolate(dns, ft, alpha))
            scores = []
            for s, d in sets.items():
                out = enhance_all(model, d.waveforms[:, 0], dev)
                scores.append(np.mean(pesq_wb_many(d.waveforms[:, 1].numpy(), out)))
            print(f"{alpha:.1f} | " + " | ".join(f"{x:.4f}" for x in scores), flush=True)
