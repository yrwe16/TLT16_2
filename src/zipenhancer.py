"""ZipEnhancer (Alibaba, Apache-2.0) DNS 사전학습 모델 추론 래퍼. TFLocoformer와 같은 인터페이스(n_fft, enhance, load_original_checkpoint).

ModelScope ZipenhancerDecorator.forward와 같은 처리: 입력 RMS를 1로 정규화 -> hann 400/100 STFT, 크기 0.3승 압축
-> 크기·위상 예측 -> iSTFT -> 정규화 해제. 설정은 ModelScope iic/speech_zipenhancer_ans_multiloss_16k_base configuration.json.
"""
import torch
from torch import nn

from src.zip_enhancer.model import AttrDict, ZipEnhancer as _ZipEnhancer, mag_pha_istft, mag_pha_stft

N_FFT, HOP = 400, 100
CONF = dict(num_tsconformers=4, dense_channel=64, batch_first=True, model_num_spks=1,
            former_conf=dict(num_encoder_layers=[1, 1, 1, 1], downsampling_factor=[1, 2, 2, 1],
                             f_downsampling_factor=[1, 2, 2, 1], encoder_dim=[64, 64, 64, 64], pos_dim=24,
                             num_heads=4, query_head_dim=12, pos_head_dim=4, value_head_dim=8,
                             feedforward_dim=[256, 256, 256, 256], cnn_module_kernel=15, causal=False,
                             encoder_unmasked_dim=64, warmup_batches=4000.0))


class ZipEnhancer(nn.Module):
    n_fft = N_FFT

    def __init__(self):
        super().__init__()
        self.model = _ZipEnhancer(AttrDict(CONF))

    def enhance(self, noisy):
        """noisy: [B, N] -> [B, N]."""
        norm = torch.sqrt(noisy.shape[1] / (noisy ** 2).sum(1, keepdim=True).clamp_min(1e-10))
        mag, pha, _ = mag_pha_stft(noisy * norm, N_FFT, HOP, N_FFT, compress_factor=0.3, center=True)
        amp_g, pha_g, *_ = self.model(mag, pha)
        wav = mag_pha_istft(amp_g, pha_g, N_FFT, HOP, N_FFT, compress_factor=0.3, center=True)
        wav = torch.nn.functional.pad(wav, (0, max(0, noisy.shape[1] - wav.shape[1])))[:, :noisy.shape[1]]
        return wav / norm

    def load_original_checkpoint(self, path, map_location="cpu"):
        state = torch.load(path, map_location=map_location, weights_only=True)
        self.model.load_state_dict(state["generator"], strict=True)
        return self
