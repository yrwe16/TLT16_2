"""학습형 융합망(4차 로드맵 4단계): 크기 영역 혼합에서 STFT 칸마다 두 번째 모델의 비율 w(0~1)를 정하는 작은 CNN.

입력은 주 모델 출력 S0, 섞을 모델 출력 SL(이득 맞춤 후), noisy SN의 STFT(400/100, hann) 크기 0.3승. 정답은 쓰지 않는다.
학습: scripts/train_fusion.py (val-OOD, PESQ 손실). 교차 평가: runs/session_1205/fusion_cv.py.
"""
import math

import torch
from torch import nn


class FusionNet(nn.Module):
    """[B, F, T] 복소 스펙트럼 셋 -> 섞을 모델 비율 w [B, F, T]."""

    def __init__(self, ch=16, init_w=0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, ch, 3, padding=1), nn.PReLU(ch),
            nn.Conv2d(ch, ch, 3, padding=(2, 2), dilation=2), nn.PReLU(ch),
            nn.Conv2d(ch, ch, 3, padding=(4, 4), dilation=4), nn.PReLU(ch),
            nn.Conv2d(ch, 1, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, math.log(init_w / (1 - init_w)))  # 시작은 균일 init_w

    def forward(self, s0, sl, sn):
        x = torch.stack([s.abs().pow(0.3) for s in (s0, sl, sn)], 1)
        return torch.sigmoid(self.net(x))[:, 0]


class PostNet(nn.Module):
    """잔차형 후처리망: |S0|,|SL|,|SN|,|SF|(0.3승) -> 융합 출력 SF에 곱할 칸별 실수 이득 exp(tanh(z)·k), |이득| <= max_db.
    시작은 항등(z=0). 외부 혼합에 PESQ 손실로만 학습(runs/session_1206/postnet.py). 위상은 SF 그대로."""

    def __init__(self, ch=32, max_db=6.0206):  # 6.0206 dB = 2배(첫 학습 pn.pt와 같은 식)
        super().__init__()
        layers, c_in = [], 4
        for dil in (1, 2, 4, 8, 1):
            layers += [nn.Conv2d(c_in, ch, 3, padding=dil, dilation=dil), nn.PReLU(ch)]
            c_in = ch
        self.net = nn.Sequential(*layers, nn.Conv2d(ch, 1, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.k = max_db / 20 * math.log(10)

    def forward(self, s0, sl, sn, sf):
        x = torch.stack([s.abs().pow(0.3) for s in (s0, sl, sn, sf)], 1)
        return sf * torch.exp(torch.tanh(self.net(x)[:, 0]) * self.k)


def fuse(w, s0, sl):
    """칸별 비율로 크기는 크기끼리, 위상은 복소 가중합의 위상으로 섞는다(infer.py 크기 영역 혼합과 같은 식)."""
    mag = (1 - w) * s0.abs() + w * sl.abs()
    return torch.polar(mag, ((1 - w) * s0 + w * sl).angle())
