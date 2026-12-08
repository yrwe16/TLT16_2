"""제출용 추론: input/ 의 모든 WAV를 처리해 output/ 에 같은 파일명으로 저장한다.

- noisy 입력과 저장된 가중치만 사용한다(추가 다운로드 없음).
- GPU가 없으면 자동으로 CPU에서 실행한다(map_location).
- 설정 JSON의 "model"이 mpsenet이면 MP-SENet(파일당 batch 1), "pcs_alpha"가 있으면 PCS 후처리를 붙인다.
- "weights"가 목록이면 여러 가중치의 출력을 평균한다(앙상블).
- "tta"가 있으면 입력을 몇 표본 늦춘 것("shifts")과 부호를 뒤집은 것("flip")도 복원해 되돌린 뒤 평균한다.
- "blend"가 있으면 구조가 다른 모델(예: TF-Locoformer)을 한 번씩 돌려, 출력 크기를 주 모델 출력에 맞춘 뒤
  (1 − Σw)·주 모델 + Σ w·다른 모델로 섞고 그다음 PCS를 적용한다.
  blend 항목에 "tta"가 있으면 그 모델에도 같은 형식의 TTA를 적용한다.
  "blend_domain"이 "mag"이면 파형 대신 STFT 크기를 같은 비율로 섞고 위상은 복소 평균의 위상을 쓴다.
  모두 noisy 입력만 쓰는 결정적 처리다.
- 저장 후 파일명 일치, 16 kHz 모노, 표본 수 일치, 유한값 여부를 검사하고
  하나라도 어긋나면 0이 아닌 종료 코드로 끝난다.

예) python infer.py
    python infer.py --input input --output output --config weights/mpsenet_v5_fusion_lt4_joint.json --device cpu
"""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

from src.audio import SAMPLE_RATE, read_wav, write_wav  # DLL 경로 설정을 위해 가장 먼저 import

import numpy as np
import soundfile as sf
import torch

from src.models import build_model
from src.pcs import N_FFT as PCS_N_FFT, apply_pcs

REPO = Path(__file__).resolve().parent
MAG_N_FFT, MAG_HOP = 400, 100  # 크기 영역 혼합용 STFT(val-OOD에서 고른 값)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=REPO / "input")
    p.add_argument("--output", type=Path, default=REPO / "output")
    p.add_argument("--config", type=Path, default=REPO / "weights" / "mpsenet_v5_fusion_lt4_joint.json")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    return p.parse_args()


def list_wavs(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".wav")


def weight_list(config):
    w = config["weights"]
    return [w] if isinstance(w, str) else list(w)


def load_one(kind, weights, device, kwargs=None):
    if kind == "mpsenet":
        from src.mpsenet import MPSENet
        model = MPSENet(**(kwargs or {})).load_original_checkpoint(weights, map_location=device)
    elif kind == "tflocoformer":
        from src.tflocoformer import TFLocoformer
        model = TFLocoformer().load_original_checkpoint(weights, map_location=device)
    elif kind == "semamba":
        from src.semamba import SEMamba
        model = SEMamba().load_original_checkpoint(weights, map_location=device)
    elif kind == "zipenhancer":
        from src.zipenhancer import ZipEnhancer
        model = ZipEnhancer().load_original_checkpoint(weights, map_location=device)
    else:
        model = build_model(kind, **(kwargs or {}))
        model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    return model.to(device).eval()


def load_model(config_path, device):
    """설정의 가중치(하나 또는 목록)를 모두 읽어 모델 목록과 설정을 돌려준다.
    "blend"가 있으면 config["blend_models"]에 (모델, 비율, tta) 목록을 넣는다."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    models = [load_one(config["model"], config_path.parent / name, device, config.get("model_kwargs"))
              for name in weight_list(config)]
    config["blend_models"] = [(load_one(b["model"], config_path.parent / b["weights"], device), b["weight"],
                               b.get("tta")) for b in config.get("blend", [])]
    config["fusion_model"] = None
    if config.get("fusion"):  # 학습형 융합망: 크기 영역 혼합의 고정 비율 대신 칸별 비율(blend 모델 하나일 때)
        from src.fusion import FusionNet
        if len(config["blend_models"]) != 1 or config.get("blend_domain") != "mag":
            raise ValueError('"fusion"은 blend 모델 하나와 "blend_domain": "mag"에서만 씁니다.')
        net = FusionNet()
        net.load_state_dict(torch.load(config_path.parent / config["fusion"], map_location=device, weights_only=True))
        config["fusion_model"] = net.to(device).eval()
    config["postnet_model"] = None
    if config.get("postnet"):  # 융합 출력에 칸별 이득을 곱하는 후처리망(PESQ 손실로 학습, "fusion"이 있을 때만)
        from src.fusion import PostNet
        if config["fusion_model"] is None:
            raise ValueError('"postnet"은 "fusion"과 함께만 씁니다.')
        pn = PostNet(max_db=config.get("postnet_max_db", 6.0206))
        pn.load_state_dict(torch.load(config_path.parent / config["postnet"], map_location=device, weights_only=True))
        config["postnet_model"] = pn.to(device).eval()
    return models, config


def tta_average(models, wave, tta):
    """모든 (모델, shift, 부호) 조합의 출력을 같은 시간축으로 되돌려 평균한다."""
    tta = tta or {}
    signs = [1.0, -1.0] if tta.get("flip") else [1.0]
    outs = []
    for model in models:
        for shift in tta.get("shifts", [0]):
            for sign in signs:
                x = torch.nn.functional.pad(wave * sign, (shift, 0))
                outs.append(model.enhance(x).float()[..., shift:shift + wave.shape[-1]] * sign)
    return sum(outs) / len(outs)


@torch.inference_mode()
def enhance(models, noisy, device, pcs_alpha=None, tta=None, blend=(), blend_domain="wave", fusion=None, postnet=None):
    """임의 길이의 1차원 파형을 복원하고 입력과 같은 길이로 돌려준다.

    models: 모델 하나 또는 목록. tta: {"shifts": [0, 25, ...], "flip": bool} 또는 None.
    blend: [(다른 모델, 비율, tta 또는 None), ...]. 각 모델에 자기 tta를 적용한다.
    blend_domain: "wave"(파형 가중 평균) 또는 "mag"(STFT 크기 가중 평균 + 복소 평균 위상).
    fusion: src.fusion.FusionNet 또는 None. 있으면 "mag" 혼합의 비율을 칸마다 이 망이 정한다(blend 모델 하나).
    postnet: src.fusion.PostNet 또는 None. 있으면 융합 스펙트럼에 칸별 이득을 곱한다(PCS 앞).
    주 모델 TTA 평균에 blend를 섞은 뒤 PCS를 적용한다.
    """
    models = models if isinstance(models, (list, tuple)) else [models]
    length = noisy.shape[0]
    n_fft = max(m.n_fft for m in [*models, *(b[0] for b in blend)])
    pad = max(0, max(n_fft, PCS_N_FFT) - length)  # 아주 짧은 입력도 STFT가 가능하도록
    wave = torch.from_numpy(np.pad(noisy, (0, pad))).unsqueeze(0).to(device)
    out = tta_average(models, wave, tta)
    if blend:
        parts = [(out, 1 - sum(b[1] for b in blend))]
        for model, w, btta in blend:
            y = tta_average([model], wave, btta)
            gain = (y * out).sum() / (y * y).sum().clamp_min(1e-12)  # 크기를 주 모델 출력에 맞춤(정답 미사용)
            parts.append((gain * y, w))
        if blend_domain == "mag":
            # 크기는 크기끼리 섞고 위상은 복소 평균의 위상을 쓴다(파형 평균의 위상 상쇄 회피)
            win = torch.hann_window(MAG_N_FFT, device=out.device)
            specs = [(torch.stft(p, MAG_N_FFT, MAG_HOP, window=win, return_complex=True), w) for p, w in parts]
            if fusion is not None:
                from src.fusion import fuse
                s0, sl = specs[0][0], specs[1][0]
                sn = torch.stft(wave, MAG_N_FFT, MAG_HOP, window=win, return_complex=True)
                spec = fuse(fusion(s0, sl, sn), s0, sl)
                if postnet is not None:
                    spec = postnet(s0, sl, sn, spec)
            else:
                mag = sum(w * s.abs() for s, w in specs)
                spec = torch.polar(mag, sum(w * s for s, w in specs).angle())
            out = torch.istft(spec, MAG_N_FFT, MAG_HOP, window=win, length=out.shape[-1])
        else:
            out = sum(w * p for p, w in parts)
    if pcs_alpha:
        out = apply_pcs(out, pcs_alpha)
    out = out[0, :length].float().cpu().numpy()
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("출력에 NaN/Inf가 있습니다.")
    return out.astype(np.float32)


def verify(inputs, output_dir):
    """제출 형식 검사. 문제 목록을 돌려준다(비어 있으면 통과)."""
    problems = []
    expected = {p.name for p in inputs}
    produced = {p.name for p in list_wavs(output_dir)}
    problems += [f"누락: {name}" for name in sorted(expected - produced)]
    problems += [f"추가 WAV: {name}" for name in sorted(produced - expected)]
    for src in inputs:
        dst = output_dir / src.name
        if not dst.is_file():
            continue
        info_in, info_out = sf.info(str(src)), sf.info(str(dst))
        if info_out.samplerate != SAMPLE_RATE or info_out.channels != 1:
            problems.append(f"형식 오류 {dst.name}: {info_out.samplerate} Hz, {info_out.channels} ch")
        if info_out.frames != info_in.frames:
            problems.append(f"표본 수 불일치 {dst.name}: 입력 {info_in.frames}, 출력 {info_out.frames}")
        data, _ = sf.read(str(dst), dtype="float32")
        if not np.all(np.isfinite(data)):
            problems.append(f"NaN/Inf 포함: {dst.name}")
    return problems


def main():
    args = parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)

    if not args.input.is_dir():
        sys.exit(f"입력 폴더가 없습니다: {args.input}")
    inputs = list_wavs(args.input)
    if not inputs:
        sys.exit(f"입력 폴더에 WAV가 없습니다: {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)
    stale = [p for p in list_wavs(args.output) if p.name not in {q.name for q in inputs}]
    if stale:
        sys.exit(f"output/에 입력에 없는 WAV {len(stale)}개가 있습니다(예: {stale[0].name}). "
                 "이전 결과를 지운 뒤 다시 실행하세요.")

    models, config = load_model(args.config, device)
    pcs_alpha, tta, blend = config.get("pcs_alpha"), config.get("tta"), config["blend_models"]
    domain, fusion, postnet = config.get("blend_domain", "wave"), config["fusion_model"], config["postnet_model"]
    blend_info = ", ".join(f"{b['model']} {b['weight']} TTA {b.get('tta')}" for b in config.get("blend", [])) or None
    print(f"model {config['model']} | weights {', '.join(weight_list(config))} | PCS {pcs_alpha} | TTA {tta} | "
          f"blend {blend_info} ({domain}) | fusion {config.get('fusion')} | postnet {config.get('postnet')} | device {device} | files {len(inputs)}", flush=True)
    started = perf_counter()
    for index, src in enumerate(inputs, 1):
        noisy = read_wav(src)
        write_wav(args.output / src.name, enhance(models, noisy, device, pcs_alpha, tta, blend, domain, fusion, postnet))
        if index % 50 == 0 or index == len(inputs):
            print(f"  {index}/{len(inputs)} files", flush=True)
    print(f"추론 완료: {perf_counter() - started:.1f}s", flush=True)

    problems = verify(inputs, args.output)
    if problems:
        print(f"형식 검사 실패 ({len(problems)}건):")
        for line in problems[:50]:
            print("  " + line)
        sys.exit(1)
    print(f"형식 검사 통과: {len(inputs)}개 파일, 파일명·16 kHz 모노·표본 수 일치")


if __name__ == "__main__":
    main()
