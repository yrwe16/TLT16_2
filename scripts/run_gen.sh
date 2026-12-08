#!/usr/bin/env bash
# 5단계 재미세조정: 기본 레시피 + 이름별로 하나만 바꾼 ablation. 사용: bash scripts/run_gen.sh <이름> ...(순서대로 실행)
# 기본: 공개 DNS에서 시작, batch 1 x grad-accum 4, 12 epoch x 1500 step, held-out 코드 제외, 외부 잡음 75%
#      (babble 0.4 / ESC-50 0.25 / DEMAND 0.35), 잡음 증강, L2-SP 1e-3, PESQ 손실 0.1, EMA 0.999,
#      g_best는 val-unseen으로 고르고 val-OOD는 기록만 한다.
cd "$(dirname "$0")/.."
PY=/c/Users/user/miniconda3/envs/denoise/python.exe
export PYTHONIOENCODING=utf-8
for name in "$@"; do
  INIT=external/MP-SENet/best_ckpt/g_best_dns; EXTP=0.75; PESQ=0.1; L2=1e-3; AUG=--noise-aug; SEED=1234; LR=3e-5; EP=12; PAT=6; EXCL="--exclude-noise-codes splits/heldout_codes.txt"; TRV=; COL=0; BAL=0; EXTN=
  case $name in
    gen_base) ;;
    gen_noext) EXTP=0 ;;
    gen_nopesq) PESQ=0 ;;
    gen_l2sp0) L2=0 ;;
    gen_l2sp1e-2) L2=1e-2 ;;
    gen_noaug) AUG= ;;
    gen_initft) INIT=runs/ft_ext_pesqloss/g_best ;;
    # 7단계 수프 재료: gen_initft와 같은 시작점, 6 epoch 고정(val-unseen이 오염돼 조기 종료 안 함), seed·LR·외부 잡음 비율만 바꿈
    soup_s1) INIT=runs/ft_ext_pesqloss/g_best; EP=6; PAT=100; SEED=1 ;;
    soup_s2) INIT=runs/ft_ext_pesqloss/g_best; EP=6; PAT=100; SEED=2; LR=4e-5 ;;
    soup_s3) INIT=runs/ft_ext_pesqloss/g_best; EP=6; PAT=100; SEED=3; EXTP=0.6 ;;
    soup_s4) INIT=runs/ft_ext_pesqloss/g_best; EP=6; PAT=100; SEED=4; LR=2e-5; EXTP=0.85 ;;
    # 8단계 최종: gen_initft 레시피 고정(6 epoch, 마지막 EMA), held-out 코드 포함. final_all은 기존 검증셋까지 학습
    # (val-OOD의 clean 음성이 검증셋이라 final_all의 val-OOD는 낙관적, final_heldin은 공정)
    final_heldin) INIT=runs/ft_ext_pesqloss/g_best; EP=6; PAT=100; EXCL= ;;
    final_all) INIT=runs/ft_ext_pesqloss/g_best; EP=6; PAT=100; EXCL=; TRV=--train-on-validation ;;
    # 3회차 3단계: mpsenet_gen(= gen_initft ep06 EMA)에서 6 epoch 더. s3_ctrl은 같은 조건의 이어 학습만(대조군),
    # s3_cb는 합성 유색 잡음 15% + 잡음 범주 균형(빈도^-0.5)
    s3_ctrl) INIT=weights/mpsenet_gen.pt; EP=6; PAT=100; SEED=11 ;;
    s3_cb_s1) INIT=weights/mpsenet_gen.pt; EP=6; PAT=100; SEED=11; COL=0.15; BAL=0.5 ;;
    s3_cb_s2) INIT=weights/mpsenet_gen.pt; EP=6; PAT=100; SEED=12; COL=0.15; BAL=0.5 ;;
    # 3회차 최종: 2차 제출 mpsenet_gen_all(전체 데이터)에서 s3_cb 레시피로 5 epoch(3단계 평가가 ep05), 학습셋 전체 + 검증셋
    s3_final) INIT=weights/mpsenet_gen_all.pt; EP=5; PAT=100; SEED=11; COL=0.15; BAL=0.5; EXCL=; TRV=--train-on-validation ;;
    # 4회차: s3_cb_s1과 같고 FSD50K eval 잡음(사람·음악·ESC 출처·NOISEX 제외, 학습 잡음과 파형 일치 0건)만 추가. 대조군 = s3_cb_s1
    s4_fsd) INIT=weights/mpsenet_gen.pt; EP=6; PAT=100; SEED=11; COL=0.15; BAL=0.5; EXTN=cache/noise_fsd50k_32000.npy:0.35 ;;
    # 4회차 최종: s3_final과 같고 FSD50K만 추가(s4_fsd ep05가 s3_cb_s1 ep05 대비 val-OOD +0.0076 [+0.0036, +0.0118])
    s4_final) INIT=weights/mpsenet_gen_all.pt; EP=5; PAT=100; SEED=11; COL=0.15; BAL=0.5; EXCL=; TRV=--train-on-validation; EXTN=cache/noise_fsd50k_32000.npy:0.35 ;;
    *) echo "unknown $name"; exit 1 ;;
  esac
  $PY -u finetune_mpsenet.py --run-name $name --init $INIT \
    --batch-size 1 --grad-accum 4 --seed $SEED --epochs $EP --steps-per-epoch 1500 --lr $LR --lr-decay 0.985 \
    $EXCL $TRV --remix-prob 1.0 \
    --ext-speech cache/zeroth80_32000.npy --ext-prob 0.5 \
    --ext-noise cache/noise_babble_32000.npy:0.4 cache/noise_esc50_32000.npy:0.25 cache/noise_demand_32000.npy:0.35 $EXTN \
    --ext-noise-prob $EXTP $AUG --colored-noise-prob $COL --noise-balance-power $BAL --l2sp-weight $L2 --metric-weight 0.05 --pesq-loss-weight $PESQ \
    --ema-decay 0.999 --save-every-epoch --val-data-root data --val-split val_unseen --monitor-split val_ood \
    --patience $PAT > runs/$name.out 2>&1 || echo "$name failed" >> runs/gen_failures.txt
done
