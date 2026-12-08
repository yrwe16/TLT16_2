"""MossFormerGAN_SE_16K (ClearerVoice-Studio, Apache-2.0) 추론 래퍼. MPNet과 같은 인터페이스(n_fft, enhance, load_original_checkpoint).

원본 clearvoice/utils/decode.py의 _decode_one_audio_mossformergan_se_16k와 같은 처리:
진폭 정규화 -> hamming 400/100 STFT -> 크기 0.3제곱 압축 -> SyncANet -> 복원 -> iSTFT -> 정규화 해제.
"""
import torch
from torch import nn

from src.mossformer_gan.generator import SyncANet

WIN, HOP = 400, 100


class MossFormerGAN(nn.Module):
    n_fft = WIN

    def __init__(self):
        super().__init__()
        self.net = SyncANet(num_channel=64, num_features=WIN // 2 + 1)

    def enhance(self, noisy):
        """noisy: [B, N] -> [B, N]."""
        n = noisy.shape[-1]
        norm = torch.sqrt(n / noisy.pow(2).sum(-1, keepdim=True).clamp_min(1e-12))
        pad = -n % HOP  # 원본처럼 앞부분을 이어 붙여 hop 배수로 맞춘다
        x = torch.cat([noisy, noisy[:, :pad]], -1) * norm
        window = torch.hamming_window(WIN, periodic=True, device=x.device)
        spec = torch.stft(x, WIN, HOP, WIN, window=window, center=True, onesided=True, return_complex=True)
        c = spec.abs().pow(0.3) * torch.exp(1j * spec.angle())
        real, imag = self.net(torch.stack([c.real, c.imag], 1).permute(0, 1, 3, 2))
        out = torch.complex(real, imag).permute(0, 1, 3, 2).squeeze(1)
        out = out.abs().pow(1 / 0.3) * torch.exp(1j * out.angle())
        wave = torch.istft(out, WIN, HOP, WIN, window=window, center=True, onesided=True)
        return wave[:, :n] / norm

    def load_original_checkpoint(self, path, map_location="cpu"):
        state = torch.load(path, map_location=map_location, weights_only=True)
        state = state.get("model", state)
        self.net.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
        return self
