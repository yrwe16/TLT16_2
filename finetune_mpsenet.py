"""MP-SENet 미세조정: 공개 가중치(기본 DNS)에서 시작해 우리 학습셋으로 이어서 학습한다.

손실은 원본 train.py와 같다: 크기 0.9, 위상 0.3, 복소 0.1, 일관성 0.1, 시간 0.2, 메트릭 0.05.
- --remix-prob: 배치 샘플마다 이 확률로 동적 리믹싱(학습셋 clean + 다른 학습 쌍의 잡음(noisy-clean),
  SNR U[--snr-low, --snr-high]). 나머지는 원래 쌍. 검증셋은 리믹싱에 쓰지 않는다.
- --ext-speech: build_ext_speech.py로 만든 외부 clean 음성 배열(.npy). 배치 샘플마다 --ext-prob 확률로
  외부 clean + 우리 학습셋 잡음(noisy-clean)을 SNR U[--snr-low, --snr-high]로 섞어 쓴다(리믹싱보다 먼저 결정).
- --metric-weight 0 이면 판별기를 쓰지 않는다.
- --sisdr-weight: 음의 SI-SDR(dB) 손실 가중치(0이면 끔).
- --pesq-loss-weight: 미분 가능한 PESQ 손실(src/torch_pesq, torch-pesq 이식본) 가중치(0이면 끔).
  무음 등으로 값이 유한하지 않은 샘플은 그 배치에서 제외한다.
- 잡음 일반화(HANDOFF 4단계) 옵션. 모두 기본값이면 꺼져 있고 기존 동작과 같다.
  --exclude-noise-codes FILE: 이 잡음 코드의 학습 쌍을 학습·리믹싱 잡음 원천에서 모두 뺀다.
  --ext-noise PATH:W ...: build_ext_noise.py 캐시와 가중치. 리믹싱 샘플마다 --ext-noise-prob 확률로
    강의 잡음 대신 외부 잡음(가중치대로 고름)을 쓴다.
  --noise-aug: 잡음에만 무작위 EQ(±9 dB 완만한 곡선), 속도 0.9~1.1, 두 잡음 합산(30%), 이득 포락선(50%).
  --l2sp-weight λ: λ·Σ‖θ−θ_init‖² 로 시작 가중치 쪽으로 당긴다.
  --grad-accum K: K개 micro-batch의 기울기를 모아 한 번 갱신한다. --batch-size 1과 함께 쓰면
    legacy 어텐션(batch_first=False)에서 생기는 학습/추론 불일치(batch 4가 한 시퀀스로 이어짐)가 없어진다.
  --val-data-root/--val-split: 조기 종료·g_best 선택용 검증셋. --monitor-split: 기록만 하는 검증셋(선택에 안 씀).
- 3회차 3단계 옵션(기본 0이면 꺼짐, 기존 난수 흐름 그대로).
  --colored-noise-prob P: 리믹싱 잡음을 P 확률로 합성 유색 잡음(분홍·갈색·청색·무작위 대역 통과 백색, 50%는 느린 진폭 변조)으로 바꾼다.
  --noise-balance-power a: 학습셋 잡음을 고를 때 쌍마다 (noise_category 빈도)^-a 가중치로 뽑는다(1이면 범주 균등).
매 epoch 끝에 검증셋 전체(batch 1)의 PESQ-WB를 계산해 최고 가중치를 runs/<name>/g_best 에 저장.

예) python finetune_mpsenet.py --run-name ft_dns_remix --remix-prob 0.5
"""
import argparse
import copy
import json
import math
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from time import perf_counter

from src.audio import pesq_pair_or_nan, pesq_wb_many  # DLL 경로 설정을 위해 가장 먼저 import

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.data import PairedSpeech
from src.discriminator import MetricDiscriminator
from src.mpsenet import MPSENet

REPO = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = Path(r"C:\deep_learning_noise_reduction_challenge")  # 개인 PC 경로: --data-root로 변경


def parse_args():
    return build_parser().parse_args()


def build_parser():
    """finetune_tflocoformer.py가 같은 데이터 옵션을 쓰도록 parser만 따로 둔다."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--init", type=Path, default=REPO / "external/MP-SENet/best_ckpt/g_best_dns")
    p.add_argument("--run-name", required=True)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--segment", type=int, default=32000, help="학습 구간 길이(표본), 원본 2초")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--lr-decay", type=float, default=0.98, help="epoch마다 곱함")
    p.add_argument("--remix-prob", type=float, default=0.0)
    p.add_argument("--ext-speech", type=Path, default=None)
    p.add_argument("--ext-prob", type=float, default=0.0)
    p.add_argument("--steps-per-epoch", type=int, default=None, help="기본: 학습 쌍 수 / batch")
    p.add_argument("--snr-low", type=float, default=-5.0)
    p.add_argument("--snr-high", type=float, default=20.0)
    p.add_argument("--metric-weight", type=float, default=0.05)
    p.add_argument("--sisdr-weight", type=float, default=0.0)
    p.add_argument("--pesq-loss-weight", type=float, default=0.0)
    p.add_argument("--ema-decay", type=float, default=0.0, help="0이면 끔. 매 step 가중치 지수이동평균, 검증·저장 후보에 포함")
    p.add_argument("--save-every-epoch", action="store_true", help="epoch마다 g_ep<N>(원본)·g_ep<N>_ema 저장")
    p.add_argument("--train-on-validation", action="store_true",
                   help="6단계: 검증셋도 학습에 넣는다. 이때 검증 점수는 학습한 데이터로 잰 것이라 참고용일 뿐이다")
    p.add_argument("--exclude-noise-codes", type=Path, default=None)
    p.add_argument("--ext-noise", nargs="+", default=[], help="cache/noise_x.npy:가중치 ...")
    p.add_argument("--ext-noise-prob", type=float, default=0.0)
    p.add_argument("--noise-aug", action="store_true")
    p.add_argument("--colored-noise-prob", type=float, default=0.0)
    p.add_argument("--noise-balance-power", type=float, default=0.0)
    p.add_argument("--l2sp-weight", type=float, default=0.0)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--val-data-root", type=Path, default=None, help="기본: --data-root")
    p.add_argument("--val-split", default="validation")
    p.add_argument("--monitor-data-root", type=Path, default=REPO / "data")
    p.add_argument("--monitor-split", default=None, help="예: val_ood (기록만)")
    p.add_argument("--patience", type=int, default=8, help="검증 PESQ 개선 없이 기다릴 epoch")
    p.add_argument("--pesq-workers", type=int, default=12)
    return p


def neg_si_sdr(ref, est, eps=1e-8):
    ref = ref - ref.mean(-1, keepdim=True)
    est = est - est.mean(-1, keepdim=True)
    target = (est * ref).sum(-1, keepdim=True) / (ref.pow(2).sum(-1, keepdim=True) + eps) * ref
    ratio = target.pow(2).sum(-1) / ((est - target).pow(2).sum(-1) + eps)
    return -10 * torch.log10(ratio + eps).mean()


def anti_wrap(x):
    return torch.abs(x - torch.round(x / (2 * math.pi)) * 2 * math.pi)


def phase_loss(pha_r, pha_g):
    ip = anti_wrap(pha_r - pha_g).mean()
    gd = anti_wrap(torch.diff(pha_r, dim=1) - torch.diff(pha_g, dim=1)).mean()
    iaf = anti_wrap(torch.diff(pha_r, dim=2) - torch.diff(pha_g, dim=2)).mean()
    return ip + gd + iaf


class Sampler:
    """GPU에 올린 학습 파형에서 2초 구간 배치를 만든다(원래 쌍 또는 동적 리믹싱)."""

    def __init__(self, waveforms, device, args, generator, noise_weights=None):
        self.noise_w = None if noise_weights is None else noise_weights.to(device)
        self.noisy = waveforms[:, 0].to(device)
        self.clean = waveforms[:, 1].to(device)
        self.noise = self.noisy - self.clean
        self.n, self.length = self.clean.shape
        self.args, self.g, self.device = args, generator, device
        self.ext = None
        if args.ext_speech is not None and args.ext_prob > 0:
            ext = np.load(args.ext_speech, mmap_mode="r")
            if ext.shape[1] < args.segment:
                raise ValueError(f"외부 음성 구간({ext.shape[1]})이 --segment보다 짧습니다.")
            self.ext = torch.from_numpy(np.ascontiguousarray(ext)).pin_memory()  # CPU float16 [M, L]
            self.ext_g = torch.Generator().manual_seed(args.seed + 1)
        self.noise_g = torch.Generator().manual_seed(args.seed + 2)
        self.ext_noise = []
        for item in args.ext_noise:
            path, w = item.rsplit(":", 1)
            arr = np.load(path, mmap_mode="r")
            if arr.shape[1] < args.segment:
                raise ValueError(f"외부 잡음 구간({arr.shape[1]})이 --segment보다 짧습니다: {path}")
            self.ext_noise.append(torch.from_numpy(np.ascontiguousarray(arr)).pin_memory())
        self.ext_w = torch.tensor([float(i.rsplit(":", 1)[1]) for i in args.ext_noise])

    def _lecture_noise(self, B):
        rand = lambda *s: torch.rand(*s, generator=self.g, device=self.device)
        if self.noise_w is None:
            n_idx = torch.randint(0, self.n, (B,), generator=self.g, device=self.device)
        else:
            n_idx = torch.multinomial(self.noise_w, B, replacement=True, generator=self.g)
        n_start = (rand(B) * (self.length - self.args.segment + 1)).long()
        return self._crop(self.noise, n_idx, n_start)

    def _ext_noise(self, B):
        out = []
        for src in torch.multinomial(self.ext_w, B, replacement=True, generator=self.noise_g).tolist():
            pool = self.ext_noise[src]
            row = int(torch.randint(0, len(pool), (1,), generator=self.noise_g))
            s = int(torch.randint(0, pool.shape[1] - self.args.segment + 1, (1,), generator=self.noise_g))
            out.append(pool[row, s:s + self.args.segment])
        return torch.stack(out).to(self.device, non_blocking=True).float()

    def _draw_noise(self, B):
        noise = self._lecture_noise(B)
        if self.ext_noise and self.args.ext_noise_prob > 0:
            use = torch.rand(B, 1, generator=self.g, device=self.device) < self.args.ext_noise_prob
            if use.any():
                noise = torch.where(use, self._ext_noise(B), noise)
        if self.args.colored_noise_prob > 0:
            use = torch.rand(B, 1, generator=self.g, device=self.device) < self.args.colored_noise_prob
            if use.any():
                noise = torch.where(use, self._colored(B), noise)
        return noise

    def _colored(self, B):
        """합성 유색 잡음 [B, segment], 표준편차 1. 학습 잡음 원천에 없는 정상 광대역 잡음을 보강한다."""
        L = self.args.segment
        u = lambda lo, hi: lo + (hi - lo) * float(torch.rand(1, generator=self.noise_g))
        f = torch.fft.rfftfreq(L, 1 / 16000)
        out = []
        for _ in range(B):
            spec = torch.fft.rfft(torch.randn(L, generator=self.noise_g))
            kind = int(torch.randint(0, 4, (1,), generator=self.noise_g))
            if kind < 3:  # 전력 ∝ f^beta: 분홍 -1, 갈색 -2, 청색 +1
                spec = spec * f.clamp_min(20.0).pow((-1.0, -2.0, 1.0)[kind] / 2)
            else:  # 무작위 대역 통과 백색 (하한 50 Hz~4 kHz, 폭 2~30배)
                lo = 10 ** u(math.log10(50), math.log10(4000))
                spec = spec * ((f >= lo) & (f <= min(8000.0, lo * 10 ** u(0.3, 1.5))))
            x = torch.fft.irfft(spec, n=L)
            if u(0, 1) < 0.5:  # 느린 진폭 변조 0.1~2 Hz
                t = torch.arange(L) / 16000
                x = x * (1 + u(0.1, 0.5) * torch.sin(2 * math.pi * u(0.1, 2.0) * t + u(0, 2 * math.pi)))
            out.append(x / x.std().clamp_min(1e-8))
        return torch.stack(out).to(self.device)

    def _aug(self, noise):
        """잡음에만 거는 증강(샘플마다 따로). 길이는 그대로 둔다."""
        u = lambda lo, hi: lo + (hi - lo) * float(torch.rand(1, generator=self.noise_g))
        L, out = noise.shape[-1], []
        for x in noise:
            r = u(0.9, 1.1)  # 속도(피치 함께 바뀜)
            x = F.interpolate(x[None, None], size=max(2, round(L / r)), mode="linear", align_corners=False)[0, 0]
            x = x.repeat(L // len(x) + 1)[:L]
            spec = torch.fft.rfft(x)
            f = torch.linspace(0, math.pi, spec.shape[-1], device=x.device)
            gain_db = sum(u(-3, 3) * torch.cos(k * f + u(0, 2 * math.pi)) for k in (1, 2, 3)).clamp(-9, 9)
            x = torch.fft.irfft(spec * 10 ** (gain_db / 20), n=L)
            if u(0, 1) < 0.3:  # 다른 잡음 하나 더
                y = self._draw_noise(1)[0]
                x = x + y * (x.pow(2).mean() / y.pow(2).mean().clamp_min(1e-10)).sqrt() * u(0.3, 1.0)
            if u(0, 1) < 0.5:  # 완만한 이득 포락선
                pts = torch.tensor([u(0.3, 1.0) for _ in range(6)], device=x.device)
                x = x * F.interpolate(pts[None, None], size=L, mode="linear", align_corners=True)[0, 0]
            out.append(x)
        return torch.stack(out)

    def _ext_clean(self, B):
        rows = torch.randint(0, len(self.ext), (B,), generator=self.ext_g)
        L = self.ext.shape[1]
        start = int(torch.randint(0, L - self.args.segment + 1, (1,), generator=self.ext_g))
        x = self.ext[rows, start:start + self.args.segment].to(self.device, non_blocking=True).float()
        return x

    def _crop(self, source, idx, start):
        offsets = start[:, None] + torch.arange(self.args.segment, device=self.device)[None, :]
        return torch.gather(source[idx], 1, offsets)

    def batch(self):
        a, B, dev = self.args, self.args.batch_size, self.device
        rand = lambda *s: torch.rand(*s, generator=self.g, device=dev)
        idx = torch.randint(0, self.n, (B,), generator=self.g, device=dev)
        start = (rand(B) * (self.length - a.segment + 1)).long()
        clean = self._crop(self.clean, idx, start)
        noisy = self._crop(self.noisy, idx, start)
        use_ext = torch.zeros(B, dtype=torch.bool, device=dev)
        if self.ext is not None:
            use_ext = rand(B) < a.ext_prob
            if use_ext.any():
                clean = torch.where(use_ext[:, None], self._ext_clean(B), clean)
        remix = (rand(B) < a.remix_prob) | use_ext
        if remix.any():
            noise = self._draw_noise(B)
            noise = torch.where(rand(B, 1) < 0.5, noise, noise.flip(-1))  # 시간 뒤집기
            if a.noise_aug:
                noise = self._aug(noise)
            snr = a.snr_low + (a.snr_high - a.snr_low) * rand(B, 1)
            p_clean = clean.pow(2).mean(-1, keepdim=True)
            p_noise = noise.pow(2).mean(-1, keepdim=True).clamp_min(1e-10)
            scale = torch.sqrt(p_clean / (p_noise * 10 ** (snr / 10)))
            remixed = clean + scale * noise
            ok = remix & (p_clean.squeeze(-1) > 1e-6)  # 거의 무음 구간은 원래 쌍 유지
            noisy = torch.where(ok[:, None], remixed, noisy)
            bad = use_ext & ~ok  # 외부 clean이 무음이면 원래 쌍으로 되돌린다
            if bad.any():
                clean = torch.where(bad[:, None], self._crop(self.clean, idx, start), clean)
                noisy = torch.where(bad[:, None], self._crop(self.noisy, idx, start), noisy)
        norm = torch.sqrt(a.segment / noisy.pow(2).sum(-1, keepdim=True).clamp_min(1e-8))
        return clean * norm, noisy * norm


class RobustPool:
    """PESQ 작업 프로세스가 외부 요인으로 죽어도(BrokenProcessPool, 12/5 세 학습이 같은 초에 중단) 새 풀로 다시 시도한다."""

    def __init__(self, workers):
        self.workers, self.pool = workers, ProcessPoolExecutor(workers)

    def map(self, fn, items, **kw):
        items = list(items)
        for attempt in range(1, 4):
            try:
                return list(self.pool.map(fn, items, **kw))
            except BrokenProcessPool:
                print(f"PESQ 풀이 깨져 새로 만든다 ({attempt}/3)", flush=True)
                self.pool.shutdown(wait=False, cancel_futures=True)
                self.pool = ProcessPoolExecutor(self.workers)
        raise RuntimeError("PESQ 풀이 3번 연속 깨졌습니다")

    def shutdown(self):
        self.pool.shutdown()


@torch.inference_mode()
def validate(model, noisy, clean, device, pool):
    model.eval()
    outs = [model.enhance(noisy[i:i + 1].to(device)).float().cpu() for i in range(len(noisy))]
    enhanced = torch.cat(outs).numpy()
    if not np.all(np.isfinite(enhanced)):
        raise FloatingPointError("검증 출력에 NaN/Inf")
    scores = list(pool.map(pesq_pair_or_nan, list(zip(clean.numpy(), enhanced)), chunksize=4))
    if np.isnan(scores).any():
        raise RuntimeError("검증 PESQ 계산 실패")
    model.train()
    return float(np.mean(scores))


def main():
    args = parse_args()
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    run_dir = REPO / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    log_file = open(run_dir / "train.log", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    train_set = PairedSpeech(args.data_root, "train", REPO / "cache")
    val_set = PairedSpeech(args.val_data_root or args.data_root, args.val_split, REPO / "cache")
    val_noisy, val_clean = val_set.waveforms[:, 0], val_set.waveforms[:, 1]
    monitor = None
    if args.monitor_split:
        m = PairedSpeech(args.monitor_data_root, args.monitor_split, REPO / "cache")
        monitor = (m.waveforms[:, 0], m.waveforms[:, 1])
    g = torch.Generator(device=device).manual_seed(args.seed)
    train_waves = train_set.waveforms
    categories = train_set.manifest.noise_category
    if args.exclude_noise_codes:
        held = set(args.exclude_noise_codes.read_text(encoding="utf-8").split())
        keep = ~train_set.manifest.noise_code.isin(held).values
        train_waves = train_waves[torch.from_numpy(keep)]
        categories = categories[keep]
        log(f"held-out 잡음 코드 {len(held)}개 제외: 학습 쌍 {int(keep.sum())}/{len(keep)}")
    if args.train_on_validation:
        if train_waves.shape[-1] != val_set.waveforms.shape[-1]:
            raise ValueError("학습·검증 표본 수가 달라 합칠 수 없습니다.")
        orig_val = PairedSpeech(args.data_root, "validation", REPO / "cache")
        train_waves = torch.cat([train_waves, orig_val.waveforms])
        categories = pd.concat([categories, orig_val.manifest.noise_category])
    noise_w = None
    if args.noise_balance_power > 0:
        counts = categories.map(categories.value_counts()).to_numpy(dtype=np.float64)
        noise_w = torch.from_numpy(counts ** -args.noise_balance_power).float()
        assert len(noise_w) == len(train_waves)
        share = pd.Series(noise_w.numpy(), index=categories.values).groupby(level=0).sum() / float(noise_w.sum())
        log(f"범주 균형 a={args.noise_balance_power}: 범주별 비중 {share.min():.3f}~{share.max():.3f} ({len(share)}개)")
    sampler = Sampler(train_waves, device, args, g, noise_w)

    model = MPSENet().load_original_checkpoint(args.init, map_location=device).to(device)
    gen = model.generator
    disc = MetricDiscriminator().to(device)
    opt_g = torch.optim.AdamW(gen.parameters(), args.lr, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(disc.parameters(), args.lr * 10, betas=(0.8, 0.99))
    sched_g = torch.optim.lr_scheduler.ExponentialLR(opt_g, args.lr_decay)
    steps_per_epoch = args.steps_per_epoch or len(train_set) // args.batch_size
    pool = RobustPool(args.pesq_workers)
    use_disc = args.metric_weight > 0
    pesq_loss_fn = None
    if args.pesq_loss_weight > 0:
        from src.torch_pesq import PesqLoss
        pesq_loss_fn = PesqLoss(1.0, sample_rate=16000).to(device)

    init_params = [prm.detach().clone() for prm in gen.parameters()] if args.l2sp_weight > 0 else None
    K = args.grad_accum

    ema = None
    if args.ema_decay > 0:
        ema = copy.deepcopy(model).eval()
        for prm in ema.parameters():
            prm.requires_grad_(False)

    if args.train_on_validation:
        log(f"학습 데이터: train + validation = {len(train_waves)}쌍 "
            "(검증 점수는 학습 데이터로 잰 참고값)")
    log(f"start | init {args.init.name} | args {vars(args)}")
    best = validate(model, val_noisy, val_clean, device, pool)
    torch.save({"generator": gen.state_dict()}, run_dir / "g_best")
    best_epoch, stale, history = 0, 0, [{"epoch": 0, "val_pesq_wb": best}]
    log(f"epoch   0 | val PESQ {best:.4f} (초기 가중치)")
    started = perf_counter()
    model.train()
    for epoch in range(1, args.epochs + 1):
        t0 = perf_counter()
        sums = {"gen": 0.0, "disc": 0.0, "mag": 0.0, "pha": 0.0, "time": 0.0, "sisdr": 0.0, "pesq": 0.0, "l2sp": 0.0}
        for step in range(steps_per_epoch):
            opt_g.zero_grad()
            opt_d.zero_grad()
            for micro in range(K):
                clean, noisy = sampler.batch()
                clean_mag, clean_pha = model.mag_pha(clean)
                clean_com = torch.stack((clean_mag * torch.cos(clean_pha), clean_mag * torch.sin(clean_pha)), -1)
                noisy_mag, noisy_pha = model.mag_pha(noisy)
                mag_g, pha_g, com_g = gen(noisy_mag, noisy_pha)
                audio_g = model.to_wave(mag_g, pha_g, clean.shape[-1])
                mag_hat, pha_hat = model.mag_pha(audio_g)
                com_hat = torch.stack((mag_hat * torch.cos(pha_hat), mag_hat * torch.sin(pha_hat)), -1)

                if use_disc:
                    pairs = list(zip(clean.detach().cpu().numpy(), audio_g.detach().cpu().numpy()))
                    scores = np.array(list(pool.map(pesq_pair_or_nan, pairs)))
                    one = torch.ones(args.batch_size, device=device)
                    loss_d = F.mse_loss(disc(clean_mag, clean_mag).flatten(), one)
                    if not np.isnan(scores).any():
                        target = torch.tensor((scores - 1) / 3.5, dtype=torch.float32, device=device)
                        loss_d = loss_d + F.mse_loss(disc(clean_mag, mag_hat.detach()).flatten(), target)
                    (loss_d / K).backward()
                    if micro == K - 1:  # K=1이면 기존과 같이 판별기를 먼저 갱신한 뒤 생성기 손실을 계산
                        opt_d.step()
                    sums["disc"] += loss_d.item() / K

                loss_mag = F.mse_loss(clean_mag, mag_g)
                loss_pha = phase_loss(clean_pha, pha_g)
                loss_com = F.mse_loss(clean_com, com_g) * 2
                loss_stft = F.mse_loss(com_g, com_hat) * 2
                loss_time = F.l1_loss(clean, audio_g)
                loss = loss_mag * 0.9 + loss_pha * 0.3 + loss_com * 0.1 + loss_stft * 0.1 + loss_time * 0.2
                if args.sisdr_weight > 0:
                    loss_sisdr = neg_si_sdr(clean, audio_g)
                    loss = loss + args.sisdr_weight * loss_sisdr
                    sums["sisdr"] += loss_sisdr.item() / K
                if pesq_loss_fn is not None:
                    per = pesq_loss_fn(clean, audio_g).float()
                    finite = torch.isfinite(per)
                    if finite.any():
                        loss_pesq = per[finite].mean()
                        loss = loss + args.pesq_loss_weight * loss_pesq
                        sums["pesq"] += loss_pesq.item() / K
                if use_disc:
                    disc.requires_grad_(False)  # 생성기 손실의 기울기가 판별기에 쌓이지 않게
                    loss_metric = F.mse_loss(disc(clean_mag, mag_hat).flatten(), torch.ones(args.batch_size, device=device))
                    disc.requires_grad_(True)
                    loss = loss + args.metric_weight * loss_metric
                if init_params is not None:
                    l2sp = sum((prm - p0).pow(2).sum() for prm, p0 in zip(gen.parameters(), init_params))
                    loss = loss + args.l2sp_weight * l2sp
                    sums["l2sp"] += l2sp.item() / K
                if not torch.isfinite(loss):
                    log(f"loss 발산: epoch {epoch} step {step} loss {loss.item()} → 중단")
                    raise SystemExit(1)
                (loss / K).backward()
                for k, v in (("gen", loss), ("mag", loss_mag), ("pha", loss_pha), ("time", loss_time)):
                    sums[k] += v.item() / K
            opt_g.step()
            if ema is not None:
                with torch.no_grad():
                    for pe, pm in zip(ema.generator.parameters(), gen.parameters()):
                        pe.lerp_(pm, 1 - args.ema_decay)
                    for be, bm in zip(ema.generator.buffers(), gen.buffers()):
                        be.copy_(bm)
        sched_g.step()
        train_s = perf_counter() - t0
        val_raw = validate(model, val_noisy, val_clean, device, pool)
        val_ema = validate(ema, val_noisy, val_clean, device, pool) if ema is not None else float("nan")
        if ema is not None:
            ema.eval()  # validate()가 train()으로 되돌리므로 EMA 모델은 다시 eval
        if args.save_every_epoch:
            torch.save({"generator": gen.state_dict()}, run_dir / f"g_ep{epoch:02d}")
            if ema is not None:
                torch.save({"generator": ema.generator.state_dict()}, run_dir / f"g_ep{epoch:02d}_ema")
        use_ema = ema is not None and val_ema > val_raw
        val = val_ema if use_ema else val_raw
        mon = float("nan")
        if monitor is not None:  # 기록만 한다(선택에 쓰지 않음)
            mon = validate(ema if use_ema else model, *monitor, device, pool)
            if ema is not None:
                ema.eval()
        if val > best:
            best, best_epoch, stale = val, epoch, 0
            src = ema.generator if use_ema else gen
            torch.save({"generator": src.state_dict(), "ema": use_ema}, run_dir / "g_best")
        else:
            stale += 1
        avg = {k: v / steps_per_epoch for k, v in sums.items()}
        history.append({"epoch": epoch, "val_pesq_wb": val, "val_raw": val_raw, "val_ema": val_ema, "monitor": mon, **{f"train_{k}": v for k, v in avg.items()},
                        "lr": opt_g.param_groups[0]["lr"], "elapsed": perf_counter() - started})
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        log(f"epoch {epoch:3d} | gen {avg['gen']:.4f} mag {avg['mag']:.4f} pha {avg['pha']:.3f} disc {avg['disc']:.4f} sisdr {avg['sisdr']:.2f} pesqL {avg['pesq']:.3f} | "
            f"val PESQ raw {val_raw:.4f} ema {val_ema:.4f} | monitor {mon:.4f} | l2sp {avg['l2sp']:.3g} | best {best:.4f} (ep {best_epoch}) | train {train_s:.0f}s total {perf_counter() - started:.0f}s")
        if stale >= args.patience:
            log("조기 종료")
            break

    summary = {"run_name": args.run_name, "best_epoch": best_epoch, "best_validation_pesq_wb": best,
               "initial_validation_pesq_wb": history[0]["val_pesq_wb"], "epochs_completed": epoch,
               "elapsed_seconds": perf_counter() - started, "args": {k: str(v) for k, v in vars(args).items()}}
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"done | best epoch {best_epoch} PESQ-WB {best:.4f}")
    pool.shutdown()


if __name__ == "__main__":
    main()
