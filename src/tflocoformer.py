"""TF-Locoformer (MERL, Apache-2.0) DNS-Interspeech2020 사전학습 모델 추론 래퍼. MossFormerGAN과 같은 인터페이스(n_fft, enhance, load_original_checkpoint).

원본 ESPnet 설정(egs2/dns_ins20/.../config.yaml)과 같은 처리:
입력 표준편차로 정규화(normalize_variance) -> hann 256/128 STFT -> 분리기(스펙트럼 직접 출력) -> iSTFT -> 정규화 해제.
"""
import torch
from torch import nn

from src.tf_locoformer.tflocoformer_separator import TFLocoformerSeparator

N_FFT, HOP = 256, 128
DNS_CONF = dict(num_spk=1, n_layers=6, emb_dim=128, norm_type="rmsgroupnorm", num_groups=4, tf_order="ft",
                n_heads=4, flash_attention=False, ffn_type=["swiglu_conv1d", "swiglu_conv1d"],
                ffn_hidden_dim=[384, 384], conv1d_kernel=4, conv1d_shift=1, dropout=0.0, eps=1e-5)


class TFLocoformer(nn.Module):
    n_fft = N_FFT

    def __init__(self):
        super().__init__()
        self.net = TFLocoformerSeparator(**DNS_CONF)

    def enhance(self, noisy):
        """noisy: [B, N] -> [B, N]."""
        n = noisy.shape[-1]
        std = noisy.std(-1, keepdim=True).clamp_min(1e-8)
        window = torch.hann_window(N_FFT, device=noisy.device)
        spec = torch.stft(noisy / std, N_FFT, HOP, N_FFT, window=window, center=True, return_complex=True)
        out = self.net(spec.transpose(1, 2))[:, 0].transpose(1, 2)  # [B, F, T]
        return torch.istft(out, N_FFT, HOP, N_FFT, window=window, center=True, length=n) * std

    def load_original_checkpoint(self, path, map_location="cpu"):
        state = torch.load(path, map_location=map_location, weights_only=True)
        self.net.load_state_dict({k.removeprefix("separator."): v for k, v in state.items()}, strict=True)
        return self
