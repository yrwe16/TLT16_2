#!/usr/bin/env bash
# 4차 로드맵 3단계: TF-Locoformer 미세조정. 데이터 옵션은 run_gen.sh의 gen 레시피와 같다(외부 잡음 75%, Zeroth 50%, 잡음 증강,
# 유색 잡음 15%, 범주 균형 0.5, held-out 코드 제외, 검증셋 미학습). 선택은 val-unseen, val-OOD는 기록만.
# 사용: bash scripts/run_loco.sh <이름> ...
cd "$(dirname "$0")/.."
PY=/c/Users/user/miniconda3/envs/denoise/python.exe
export PYTHONIOENCODING=utf-8
for name in "$@"; do
  EP=6; STEPS=1500; LR=3e-5; PESQ=0.1; L2=1e-3; SEED=21; WARM=200  # 스모크(warmup 없음)에서 raw가 초기 하락해 기본 200
  case $name in
    loco_smoke) EP=1; STEPS=100; WARM=0 ;;        # 3-3: 손실이 줄고 val-OOD가 무너지지 않는지
    loco_diag_lr3e-5) EP=1; STEPS=500; WARM=200 ;;   # 스모크에서 raw가 떨어져 warmup·lr 진단
    loco_diag_lr1e-5) EP=1; STEPS=500; WARM=200; LR=1e-5 ;;
    loco_fair) ;;                          # 3-4: 공정 학습
    loco_fair_lr1e-5) LR=1e-5 ;;
    *) echo "unknown $name"; exit 1 ;;
  esac
  $PY -u finetune_tflocoformer.py --run-name $name \
    --batch-size 1 --grad-accum 4 --seed $SEED --epochs $EP --steps-per-epoch $STEPS --lr $LR --lr-decay 0.985 --warmup-steps $WARM \
    --exclude-noise-codes splits/heldout_codes.txt --remix-prob 1.0 \
    --ext-speech cache/zeroth80_32000.npy --ext-prob 0.5 \
    --ext-noise cache/noise_babble_32000.npy:0.4 cache/noise_esc50_32000.npy:0.25 cache/noise_demand_32000.npy:0.35 \
    --ext-noise-prob 0.75 --noise-aug --colored-noise-prob 0.15 --noise-balance-power 0.5 \
    --l2sp-weight $L2 --pesq-loss-weight $PESQ --ema-decay 0.999 \
    --val-data-root data --val-split val_unseen --monitor-split val_ood > runs/$name.out 2>&1 || echo "$name failed" >> runs/loco_failures.txt
done
