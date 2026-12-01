"""7단계: 탐욕적 모델 수프(Wortsman et al., 2022). 재료를 단독 val-OOD 점수 순으로 정렬하고,
평균에 넣었을 때 val-OOD(1회 복원)가 떨어지지 않을 때만 남긴다. 모두 legacy 어텐션 MP-SENet이어야 한다.

예) python scripts/greedy_soup.py --out weights/soup.pt runs/gen_initft/g_ep06_ema runs/soup_s1/g_ep06_ema ...
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.audio import pesq_wb_many  # DLL 경로 설정 포함

import numpy as np
import torch

from evaluate import enhance_all
from scripts.interpolate_weights import gen_state
from src.data import PairedSpeech
from src.mpsenet import MPSENet


def average(states):
    return {k: (sum(s[k].float() for s in states) / len(states)).to(v.dtype) if v.is_floating_point() else v
            for k, v in states[0].items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", default="val_ood")
    a = p.parse_args()
    dev = torch.device("cuda")
    d = PairedSpeech(REPO / "data", a.split, REPO / "cache")
    model = MPSENet().to(dev).eval()

    def score(state):
        model.generator.load_state_dict(state)
        return float(np.mean(pesq_wb_many(d.waveforms[:, 1].numpy(), enhance_all(model, d.waveforms[:, 0], dev))))

    states = {str(x): gen_state(x) for x in a.inputs}
    single = {k: score(v) for k, v in states.items()}
    order = sorted(single, key=single.get, reverse=True)
    for k in order:
        print(f"단독 {single[k]:.4f}  {k}", flush=True)
    soup, best = [order[0]], single[order[0]]
    for k in order[1:]:
        s = score(average([states[x] for x in soup + [k]]))
        keep = s >= best
        print(f"+ {k}: {s:.4f} ({'추가' if keep else '제외'})", flush=True)
        if keep:
            soup, best = soup + [k], s
    uniform = score(average(list(states.values())))
    print(f"균등 수프(전부) {uniform:.4f}", flush=True)
    print(f"탐욕적 수프 {best:.4f} ({len(soup)}개): {soup}", flush=True)
    torch.save({"generator": average([states[x] for x in soup])}, a.out)
    print(f"저장 → {a.out}")
