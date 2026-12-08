"""SEMamba (Chao et al., SLT 2024, MIT) 추론 래퍼. MPSENet과 같은 인터페이스(n_fft, enhance, load_original_checkpoint).

원본 inference.py와 같은 처리: 진폭 정규화 -> hann 400/100 STFT -> 크기 0.3제곱 압축 -> SEMamba -> iSTFT -> 정규화 해제.
Mamba 블록은 src/semamba_net/mamba_block.py의 순수 PyTorch 판(mamba_ssm 불필요, CPU 가능).
"""
import torch
from torch import nn

from src.semamba_net.generator import SEMamba as _Net

N_FFT, HOP, COMPRESS = 400, 100, 0.3
CFG = {"model_cfg": {"hid_feature": 64, "compress_factor": COMPRESS, "num_tfmamba": 4, "d_state": 16, "d_conv": 4,
                     "expand": 4, "norm_epsilon": 1e-5, "beta": 2.0, "input_channel": 2, "output_channel": 1},
       "stft_cfg": {"sampling_rate": 16000, "n_fft": N_FFT, "hop_size": HOP, "win_size": N_FFT}}


class SEMamba(nn.Module):
    n_fft = N_FFT

    def __init__(self):
        super().__init__()
        self.net = _Net(CFG)

    def enhance(self, noisy):
        """noisy: [B, N] -> [B, N]."""
        n = noisy.shape[-1]
        norm = torch.sqrt(n / noisy.pow(2).sum(-1, keepdim=True).clamp_min(1e-12))
        win = torch.hann_window(N_FFT, device=noisy.device)
        spec = torch.stft(noisy * norm, N_FFT, HOP, N_FFT, window=win, center=True, pad_mode="reflect", return_complex=True)
        amp, pha, _ = self.net(spec.abs().pow(COMPRESS), spec.angle())
        out = torch.polar(amp.pow(1 / COMPRESS), pha)
        return torch.istft(out, N_FFT, HOP, N_FFT, window=win, center=True, length=n) / norm

    def load_original_checkpoint(self, path, map_location="cpu"):
        state = torch.load(path, map_location=map_location, weights_only=True)
        self.net.load_state_dict(state.get("generator", state))
        return self
