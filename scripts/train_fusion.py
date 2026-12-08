"""학습형 융합망 최종 학습: val-OOD 전체(328쌍)로 lt2의 두 출력을 섞는 비율 CNN을 학습한다.
설정은 교차 평가(runs/session_1205/fusion_cv.py, +0.0243 [+0.0152, +0.0348])와 같게 미리 고정: Adam 1e-3, 80 epoch, batch 8,
손실 = PESQ 손실(혼합 → PCS 0.4 뒤). 입력 출력은 캐시(주 모델 TTA8, TF-Locoformer 반전 x2)를 쓴다.
사용: python scripts/train_fusion.py <캐시 폴더> <저장 경로> [주 모델 캐시 파일명, 기본 mpsenet_v3_tta8.npy] [Loco 시프트 쉼표 목록, 기본 0]
예) python scripts/train_fusion.py runs/session_1205/cache weights/fusion_lt2.pt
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
from src.fusion import FusionNet, fuse
from src.pcs import apply_pcs
from src.torch_pesq import PesqLoss

EPOCHS, BATCH, LR, SEED = 80, 8, 1e-3, 0

if __name__ == "__main__":
    cache, dst = Path(sys.argv[1]), Path(sys.argv[2])
    main_npy = sys.argv[3] if len(sys.argv) > 3 else "mpsenet_v3_tta8.npy"
    shifts = sys.argv[4].split(",") if len(sys.argv) > 4 else ["0"]  # Loco TTA: 시프트마다 반전 x2 평균
    dev = torch.device("cuda")
    torch.manual_seed(SEED)
    d = PairedSpeech(REPO / "data", "val_ood", REPO / "cache")
    noisy, clean = d.waveforms[:, 0].float(), d.waveforms[:, 1].float()
    a = torch.from_numpy(np.load(cache / main_npy)).float()
    b = torch.from_numpy(np.mean([np.load(cache / f"loco_s{s}_{q}.npy") for s in shifts for q in "pn"], 0)).float()
    b = b * (a * b).sum(1, keepdim=True) / (b * b).sum(1, keepdim=True).clamp_min(1e-12)
    win = torch.hann_window(infer.MAG_N_FFT)
    stft = lambda x: torch.stft(x, infer.MAG_N_FFT, infer.MAG_HOP, window=win, return_complex=True).to(dev)
    S0, SL, SN = stft(a), stft(b), stft(noisy)
    clean_d, L = clean.to(dev), a.shape[-1]
    win_d = win.to(dev)
    render = lambda w, i: apply_pcs(torch.istft(fuse(w, S0[i], SL[i]), infer.MAG_N_FFT, infer.MAG_HOP, window=win_d, length=L), 0.4)
    pesq_loss = PesqLoss(1.0, sample_rate=16000).to(dev)

    net = FusionNet().to(dev)
    opt = torch.optim.Adam(net.parameters(), LR)
    for ep in range(EPOCHS):
        perm = np.random.default_rng(SEED * 100 + ep).permutation(len(a))
        tot = 0.0
        for i in range(0, len(perm), BATCH):
            idx = torch.from_numpy(perm[i:i + BATCH]).to(dev)
            per = pesq_loss(clean_d[idx], render(net(S0[idx], SL[idx], SN[idx]), idx)).float()
            loss = per[torch.isfinite(per)].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if ep % 20 == 19:
            print(f"ep {ep + 1} train pesqL {tot / len(a):.4f}", flush=True)
    net = net.cpu().eval()
    torch.save(net.state_dict(), dst)
    with torch.no_grad():
        idx = torch.arange(len(a))
        y = torch.cat([render(net.to(dev)(S0[i], SL[i], SN[i]), i).cpu() for i in idx.split(41)])
    s = np.array(pesq_wb_many(clean.numpy(), y.numpy()))
    print(f"저장 {dst} | 학습 데이터 val-OOD PESQ-WB {s.mean():.4f} (학습한 데이터라 참고값)")
