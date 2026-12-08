"""TF-Locoformer 미세조정(4차 로드맵 3단계): DNS 공개 가중치에서 시작해 MP-SENet과 같은 데이터 파이프라인으로 학습한다.

데이터·증강 옵션은 finetune_mpsenet.py와 같다(학습 잡음, 리믹싱, Zeroth clean, 외부 잡음, 잡음 증강, 유색 잡음, 범주 균형).
손실: 시간 L1 + 다중 해상도 STFT 크기 L1(512/1024/2048, 25% 홉) + 선택: PESQ 손실, L2-SP. 판별기는 쓰지 않는다.
저장 형식은 원본 체크포인트와 같은 "separator." 접두사 state_dict라 infer.py의 "tflocoformer" 설정에 그대로 쓸 수 있다.
매 epoch: --val-split(선택용)과 --monitor-split(기록만) 단독 PESQ-WB, runs/<name>/g_epNN·g_epNN_ema 저장.

예) python finetune_tflocoformer.py --run-name loco_smoke --epochs 1 --steps-per-epoch 100 ...(run_gen.sh와 같은 데이터 옵션)
"""
import copy
import json
from pathlib import Path
from time import perf_counter

from finetune_mpsenet import REPO, RobustPool, Sampler, build_parser, validate  # src.audio(DLL 설정)를 먼저 import함

import pandas as pd
import torch
import torch.nn.functional as F

from src.data import PairedSpeech
from src.tflocoformer import TFLocoformer

RESOLUTIONS = (512, 1024, 2048)


def mrstft_l1(clean, est):
    loss = 0.0
    for n in RESOLUTIONS:
        win = torch.hann_window(n, device=clean.device)
        mag = lambda x: torch.stft(x, n, n // 4, window=win, return_complex=True).abs()
        loss = loss + F.l1_loss(mag(est), mag(clean))
    return loss / len(RESOLUTIONS)


def save(model, path):
    torch.save({"separator." + k: v for k, v in model.net.state_dict().items()}, path)


def main():
    p = build_parser()
    p.set_defaults(init=REPO / "weights" / "tflocoformer_dns.pt", metric_weight=0.0)
    p.add_argument("--stft-weight", type=float, default=1.0)
    p.add_argument("--warmup-steps", type=int, default=0, help="처음 N 갱신 동안 lr을 0에서 선형으로 올린다")
    args = p.parse_args()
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

    # 데이터 준비는 finetune_mpsenet.main과 같다
    train_set = PairedSpeech(args.data_root, "train", REPO / "cache")
    val_set = PairedSpeech(args.val_data_root or args.data_root, args.val_split, REPO / "cache")
    val = (val_set.waveforms[:, 0], val_set.waveforms[:, 1])
    monitor = None
    if args.monitor_split:
        m = PairedSpeech(args.monitor_data_root, args.monitor_split, REPO / "cache")
        monitor = (m.waveforms[:, 0], m.waveforms[:, 1])
    g = torch.Generator(device=device).manual_seed(args.seed)
    train_waves, categories = train_set.waveforms, train_set.manifest.noise_category
    if args.exclude_noise_codes:
        held = set(args.exclude_noise_codes.read_text(encoding="utf-8").split())
        keep = ~train_set.manifest.noise_code.isin(held).values
        train_waves, categories = train_waves[torch.from_numpy(keep)], categories[keep]
        log(f"held-out 잡음 코드 {len(held)}개 제외: 학습 쌍 {int(keep.sum())}/{len(keep)}")
    if args.train_on_validation:
        orig_val = PairedSpeech(args.data_root, "validation", REPO / "cache")
        train_waves = torch.cat([train_waves, orig_val.waveforms])
        categories = pd.concat([categories, orig_val.manifest.noise_category])
        log(f"학습 데이터: train + validation = {len(train_waves)}쌍")
    noise_w = None
    if args.noise_balance_power > 0:
        counts = categories.map(categories.value_counts()).to_numpy(dtype="float64")
        noise_w = torch.from_numpy(counts ** -args.noise_balance_power).float()
    sampler = Sampler(train_waves, device, args, g, noise_w)

    model = TFLocoformer().load_original_checkpoint(args.init, map_location=device).to(device)
    opt = torch.optim.AdamW(model.parameters(), args.lr, betas=(0.9, 0.99))
    steps = args.steps_per_epoch or len(train_waves) // args.batch_size
    pool = RobustPool(args.pesq_workers)
    pesq_loss_fn = None
    if args.pesq_loss_weight > 0:
        from src.torch_pesq import PesqLoss
        pesq_loss_fn = PesqLoss(1.0, sample_rate=16000).to(device)
    init_params = [q.detach().clone() for q in model.parameters()] if args.l2sp_weight > 0 else None
    ema = None
    if args.ema_decay > 0:
        ema = copy.deepcopy(model).eval()
        ema.requires_grad_(False)
    K = args.grad_accum

    @torch.no_grad()  # validate()는 기울기를 끄지 않는다(TFLocoformer.enhance는 학습에도 쓰므로 여기서 끈다)
    def evaluate(net):
        v = validate(net, *val, device, pool)
        mon = validate(net, *monitor, device, pool) if monitor else float("nan")
        net.eval() if net is ema else net.train()
        return v, mon

    log(f"start | init {args.init.name} | params {sum(q.numel() for q in model.parameters()) / 1e6:.1f}M | args {vars(args)}")
    v0, m0 = evaluate(model)
    history = [{"epoch": 0, "val": v0, "monitor": m0}]
    log(f"epoch   0 | val {v0:.4f} | monitor {m0:.4f} (초기 가중치)")
    started = perf_counter()
    model.train()
    for epoch in range(1, args.epochs + 1):
        t0 = perf_counter()
        sums = dict(loss=0.0, time=0.0, stft=0.0, pesq=0.0, l2sp=0.0)
        for step in range(steps):
            done_steps = (epoch - 1) * steps + step
            lr = args.lr * args.lr_decay ** (epoch - 1) * min(1.0, (done_steps + 1) / max(1, args.warmup_steps))
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad()
            for _ in range(K):
                clean, noisy = sampler.batch()
                est = model.enhance(noisy)
                l_time, l_stft = F.l1_loss(est, clean), mrstft_l1(clean, est)
                loss = l_time + args.stft_weight * l_stft
                if pesq_loss_fn is not None:
                    per = pesq_loss_fn(clean, est).float()
                    if torch.isfinite(per).any():
                        l_pesq = per[torch.isfinite(per)].mean()
                        loss = loss + args.pesq_loss_weight * l_pesq
                        sums["pesq"] += l_pesq.item() / K
                if init_params is not None:
                    l2sp = sum((q - q0).pow(2).sum() for q, q0 in zip(model.parameters(), init_params))
                    loss = loss + args.l2sp_weight * l2sp
                    sums["l2sp"] += l2sp.item() / K
                if not torch.isfinite(loss):
                    log(f"loss 발산: epoch {epoch} step {step} → 중단")
                    raise SystemExit(1)
                (loss / K).backward()
                for k, x in (("loss", loss), ("time", l_time), ("stft", l_stft)):
                    sums[k] += x.item() / K
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if ema is not None:
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.lerp_(pm, 1 - args.ema_decay)
            if step % 100 == 0:
                log(f"  ep {epoch} step {step} loss {sums['loss'] / (step + 1):.4f}")
        train_s = perf_counter() - t0
        v_raw, m_raw = evaluate(model)
        v_ema, m_ema = evaluate(ema) if ema is not None else (float("nan"), float("nan"))
        save(model, run_dir / f"g_ep{epoch:02d}.pt")
        if ema is not None:
            save(ema, run_dir / f"g_ep{epoch:02d}_ema.pt")
        avg = {k: x / steps for k, x in sums.items()}
        history.append({"epoch": epoch, "val": v_raw, "monitor": m_raw, "val_ema": v_ema, "monitor_ema": m_ema,
                        **{f"train_{k}": x for k, x in avg.items()}, "lr": opt.param_groups[0]["lr"], "train_s": train_s})
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        log(f"epoch {epoch:3d} | loss {avg['loss']:.4f} time {avg['time']:.4f} stft {avg['stft']:.4f} pesqL {avg['pesq']:.3f} l2sp {avg['l2sp']:.3g} | "
            f"val raw {v_raw:.4f} ema {v_ema:.4f} | monitor raw {m_raw:.4f} ema {m_ema:.4f} | train {train_s:.0f}s total {perf_counter() - started:.0f}s")
    log("done")
    pool.shutdown()


if __name__ == "__main__":
    main()
