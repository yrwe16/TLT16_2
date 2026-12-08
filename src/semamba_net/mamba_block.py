"""SEMamba의 TFMambaBlock을 mamba_ssm(CUDA 커널) 없이 순수 PyTorch로 다시 쓴 것.
mamba_ssm 1.2.0 Mamba(v1)의 참조 경로(selective_scan_ref)와 같은 계산이고, 매개변수 이름이 같아 원본 체크포인트를 그대로 읽는다.
원본: SEMamba models/mamba_block.py (MIT, Rong Chao), mamba_ssm modules/mamba_simple.py (Apache-2.0, Tri Dao, Albert Gu).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Mamba(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_state, self.d_inner = d_state, int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self.A_log = nn.Parameter(torch.zeros(self.d_inner, d_state))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, h):  # [B, L, D]
        L = h.shape[1]
        x, z = self.in_proj(h).chunk(2, -1)  # [B, L, di]
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., :L]).transpose(1, 2)
        dt, Bm, Cm = self.x_proj(x).split([self.dt_rank, self.d_state, self.d_state], -1)
        delta = F.softplus(self.dt_proj(dt))  # dt_proj 편향 = 원본 delta_bias
        A = -torch.exp(self.A_log.float())  # [di, n]
        s = x.new_zeros(x.shape[0], self.d_inner, self.d_state)
        ys = []
        for t in range(L):  # 선택적 상태 공간 순차 주사(참조 구현과 같은 점화식)
            d_t = delta[:, t, :, None]
            s = torch.exp(d_t * A) * s + d_t * Bm[:, t, None, :] * x[:, t, :, None]
            ys.append((s * Cm[:, t, None, :]).sum(-1))
        y = torch.stack(ys, 1) + x * self.D
        return self.out_proj(y * F.silu(z))


class Block(nn.Module):
    """mamba_ssm Block(fused_add_norm=False), 층 1개라 residual은 항상 입력 그대로."""

    def __init__(self, d_model, cfg):
        super().__init__()
        m = cfg["model_cfg"]
        self.mixer = Mamba(d_model, m["d_state"], m["d_conv"], m["expand"])
        self.norm = RMSNorm(d_model, eps=m["norm_epsilon"])

    def forward(self, x):
        return self.mixer(self.norm(x)) + x


class MambaBlock(nn.Module):
    def __init__(self, in_channels, cfg):
        super().__init__()
        self.forward_blocks = nn.ModuleList([Block(in_channels, cfg)])
        self.backward_blocks = nn.ModuleList([Block(in_channels, cfg)])

    def forward(self, x):
        y_f = self.forward_blocks[0](x)
        y_b = torch.flip(self.backward_blocks[0](torch.flip(x, [1])), [1])
        return torch.cat([y_f, y_b], -1)


class TFMambaBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c = cfg["model_cfg"]["hid_feature"]
        self.time_mamba = MambaBlock(c, cfg)
        self.freq_mamba = MambaBlock(c, cfg)
        self.tlinear = nn.ConvTranspose1d(c * 2, c, 1, stride=1)
        self.flinear = nn.ConvTranspose1d(c * 2, c, 1, stride=1)

    def forward(self, x):
        b, c, t, f = x.size()
        x = x.permute(0, 3, 2, 1).contiguous().view(b * f, t, c)
        x = self.tlinear(self.time_mamba(x).permute(0, 2, 1)).permute(0, 2, 1) + x
        x = x.view(b, f, t, c).permute(0, 2, 1, 3).contiguous().view(b * t, f, c)
        x = self.flinear(self.freq_mamba(x).permute(0, 2, 1)).permute(0, 2, 1) + x
        return x.view(b, t, f, c).permute(0, 3, 1, 2)
