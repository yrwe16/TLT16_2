"""치팅 점검: 우리 학습셋 잡음 녹음(Nonspeech·NOISEX-92, noisy - clean)이 FSD50K eval 클립 안에 그대로 있는지 정규화 상호상관으로 찾는다.
있다면 Hu Nonspeech·NOISEX 원본이 Freesound에 올라와 있다는 뜻이라, 같은 출처의 히든 잡음 원본도 섞였을 수 있다.
잡음 코드마다 학습 쌍 4개에서 에너지가 가장 큰 0.5초를 뽑아, 클립 전체(16 kHz)와 GPU FFT로 비교한다. 최대 상관 0.9 이상이면 일치로 본다.
사용: python scripts/check_fsd50k_overlap.py [--data-root 배포 데이터] [--audio-dir 검사할 WAV 폴더]
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import torch  # OpenMP 런타임 중복 로드(OMP Error #15) 방지: 다른 무엇보다 먼저
import src.audio  # noqa: F401  DLL 경로

import numpy as np
import soundfile as sf

from scripts.make_val_ood import to16k
from src.data import PairedSpeech

SNIP = 8000
FSD_EVAL = REPO / "external" / "fsd50k" / "FSD50K.eval_audio"


def max_corr(x, S, dev):
    """x: 16 kHz 1차원, S: [K, SNIP] 단위 노름 조각 -> 조각별 최대 |정규화 상관| [K]."""
    xt = torch.tensor(x, device=dev)
    nfft = 1 << int(np.ceil(np.log2(len(x) + SNIP)))
    X = torch.fft.rfft(xt, nfft)
    energy = torch.nn.functional.pad(torch.cumsum(xt.double() ** 2, 0), (1, 0))
    win = (energy[SNIP:] - energy[:-SNIP]).clamp_min(1e-12).sqrt().float()  # 창마다 클립 노름
    # 거의 무음인 창(최대보다 60 dB 아래)은 FFT 반올림 오차를 작은 노름으로 나눠 상관이 1을 넘으므로 제외
    win = torch.where(win < win.max() * 1e-3, torch.full_like(win, float('inf')), win)
    best = torch.zeros(len(S), device=dev)
    for k in range(0, len(S), 64):
        # 뒤집은 조각과의 선형 합성곱 = 상호상관, 조각이 완전히 들어가는 구간만
        c = torch.fft.irfft(X[None] * torch.fft.rfft(S[k:k + 64].flip(-1), nfft), nfft)
        best[k:k + 64] = (c[:, SNIP - 1:SNIP - 1 + len(win)] / win).abs().max(1).values
    return best


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=Path(r"C:\deep_learning_noise_reduction_challenge"))
    p.add_argument("--audio-dir", type=Path, default=FSD_EVAL)
    a = p.parse_args()
    dev = torch.device("cuda")
    tr = PairedSpeech(a.data_root, "train", REPO / "cache")
    noise = (tr.waveforms[:, 0] - tr.waveforms[:, 1]).numpy()
    m = tr.manifest.reset_index(drop=True)
    snips, tags = [], []
    for code, g in m.groupby("noise_code"):
        for i in g.index:  # 코드의 모든 쌍: 쌍마다 원본의 다른 구간
            x = noise[i]
            e = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])  # np.convolve는 torch와 OpenMP 충돌
            j = int((e[SNIP:] - e[:-SNIP]).argmax())
            s = x[j:j + SNIP]
            snips.append(s / (np.linalg.norm(s) + 1e-9))
            tags.append(f"{m.noise_collection[i]}:{code}")
    S = torch.tensor(np.stack(snips), dtype=torch.float32, device=dev)
    print(f"학습 잡음 조각 {len(S)}개(코드 {m.noise_code.nunique()}개)", flush=True)

    files = sorted(a.audio_dir.glob("*.wav"))
    hits, top, near = [], 0.0, []
    for n, f in enumerate(files):
        x, sr = sf.read(f, dtype="float32", always_2d=True)
        x = to16k(x.mean(1), sr).astype(np.float32)
        if len(x) >= SNIP:
            best = max_corr(x, S, dev)
            v, j = best.max(0)
            v = float(v)
            if v > 0.9:
                hits.append((f.stem, tags[int(j)], v))
                print(f"  일치: {f.stem} ↔ {tags[int(j)]} ({v:.3f})", flush=True)
            else:
                top = max(top, v)
                near.append((v, f.stem, tags[int(j)]))
        if n % 1000 == 0:
            print(f"{n}/{len(files)} 처리, 일치 아닌 것 중 최대 상관 {top:.3f}, 일치 {len(hits)}", flush=True)
    print(f"끝: 클립 {len(files)}개, 일치 {len(hits)}개, 일치 아닌 것 중 최대 상관 {top:.3f}")
    for v, stem, tag in sorted(near, reverse=True)[:5]:
        print(f"  근접: {stem} ↔ {tag} ({v:.3f})")
    if a.audio_dir == FSD_EVAL:
        lines = "".join(f"{x}\t{y}\t{z:.3f}\n" for x, y, z in hits)
        (REPO / "splits" / "fsd50k_overlap_hits.txt").write_text(lines, encoding="utf-8")
