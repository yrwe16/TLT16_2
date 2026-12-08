"""3-5 채택 판단: 미세조정한 TF-Locoformer 체크포인트를 val-OOD에서 단독·혼합으로 채점한다.
혼합은 2단계에서 정한 방식(Loco 반전 x2, 크기 영역 w0.4, PCS 0.4)이고, 주 모델 출력은 캐시(TTA8)를 쓴다.
기준(미세조정 전 DNS 가중치)과 뒤 절반 차이 + paired bootstrap CI를 출력한다.
사용: python scripts/eval_loco_blend.py <주 모델 TTA8 캐시 .npy> <체크포인트 .pt> [...]
예) python scripts/eval_loco_blend.py runs/session_1205/cache/mpsenet_gen_tta8.npy runs/loco_fair/g_ep03_ema.pt
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.audio import pesq_wb_many  # DLL 경로 설정 포함

import numpy as np
import torch

import infer
from src.data import PairedSpeech

W, TTA = 0.4, {"shifts": [0], "flip": True}


def loco_outputs(ckpt, noisy, device):
    model = infer.load_one("tflocoformer", ckpt, device)
    with torch.no_grad():
        return torch.cat([infer.tta_average([model], noisy[i:i + 1].to(device), TTA).cpu() for i in range(len(noisy))])


def blend(main, loco):
    gain = (loco * main).sum(1, keepdim=True) / (loco * loco).sum(1, keepdim=True).clamp_min(1e-12)
    win = torch.hann_window(infer.MAG_N_FFT)
    s0 = torch.stft(main, infer.MAG_N_FFT, infer.MAG_HOP, window=win, return_complex=True)
    sl = torch.stft(gain * loco, infer.MAG_N_FFT, infer.MAG_HOP, window=win, return_complex=True)
    mag = (1 - W) * s0.abs() + W * sl.abs()
    y = torch.istft(torch.polar(mag, ((1 - W) * s0 + W * sl).angle()), infer.MAG_N_FFT, infer.MAG_HOP, window=win, length=main.shape[-1])
    return infer.apply_pcs(y.float(), 0.4)


def ci(d):
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return f"{d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]"


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = PairedSpeech(REPO / "data", "val_ood", REPO / "cache")
    noisy, clean = d.waveforms[:, 0], d.waveforms[:, 1].numpy()
    half_a = set((REPO / "splits" / "val_ood_half_a.txt").read_text().split())
    ib = ~np.array([i in half_a for i in d.manifest.segment_id.tolist()])
    main = torch.from_numpy(np.load(sys.argv[1])).float()
    base = None
    for ckpt in [REPO / "weights" / "tflocoformer_dns.pt", *map(Path, sys.argv[2:])]:
        loco = loco_outputs(ckpt, noisy, device)
        solo = np.array(pesq_wb_many(clean, loco.numpy()))
        mix = np.array(pesq_wb_many(clean, blend(main, loco).numpy()))
        msg = f"{ckpt.name:28s} solo {solo.mean():.4f} | blend {mix.mean():.4f} (half b {mix[ib].mean():.4f})"
        if base is None:
            base = (solo, mix)
        else:
            msg += f" | vs DNS half b: solo {ci(solo[ib] - base[0][ib])}, blend {ci(mix[ib] - base[1][ib])}"
        print(msg, flush=True)
