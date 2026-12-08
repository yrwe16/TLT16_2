# 실험 결과 (잡음 일반화)

한 번에 보는 요약: `experiments/2차_결과_정리.md`

비교는 TTA·PCS 없이 1회 복원 PESQ-WB로 한다. 최종 판단은 val-OOD로 한다. 기존 val은 학습 잡음과 87%가 겹치므로 참고값이다.

| 날짜 | 실험 이름 | 설정 | val-unseen | val-OOD | 기존 val(참고) | 비고 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-11-30 | mpsenet_final | 미세조정 + EMA 8~18 평균 (`c9d39c2`) | (3.4893, 참고: held-out 코드도 학습함) | 2.7745 | 3.4577 | 0단계 재현. TTA8+PCS0.3이면 3.5098 |
| 2026-11-30 | g_best_dns | MP-SENet 공개 DNS 가중치, 학습 없음 | 3.2316 | 2.7116 | 3.1757 | 0단계 재현 |
| 2026-11-30 | mpsenet_trval | 학습셋+검증셋 재학습 + EMA 8~18 평균 (`cef1abf`, 태그 submission-1) | 해당 없음 | 2.7988 | 3.5640(학습한 데이터라 무의미) | **1회차 제출 모델, 히든 3.0643**(TTA8+PCS0.3). val-OOD 보정 기준점 |

val-unseen: held-out 잡음 코드 15개(splits/heldout_codes.txt) × 검증 화자 clean 164개 × 2 = 328쌍, SNR 0/5/10/15 dB 균등 (`scripts/make_splits.py`, seed 1234). 새로 학습하는 모델만 이 점수로 비교한다.

val-OOD: 검증 화자 clean 164개 × 2 = 328쌍에 예약 잡음을 섞음(`scripts/make_val_ood.py`, seed 2026). 합성 babble(Zeroth test 화자 10명) 131쌍,
ESC-50 fold 5 사람 소리 98쌍, DEMAND PCAFETER·PRESTO·PSTATION·SPSQUARE 99쌍, SNR 0/5/10/15 dB 균등. 이 예약 잡음은 학습에 넣지 않는다.

## 보정 (2026-11-30, TTA8+PCS0.3 제출 설정 그대로, `scripts/score_submission.py`)

| 모델 | val-OOD | babble | ESC-50 | DEMAND | 히든 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| mpsenet_trval (1회차 제출) | 2.8542 | 2.489 | 3.200 | 2.996 | **3.0643** |
| mpsenet_final | 2.8351 | 2.484 | 3.174 | 2.964 | - |

- val-OOD는 히든보다 0.21 낮다(허용 기준 ±0.15 밖). 히든에는 학습에 있던 잡음도 섞여 있는 것으로 보인다.
  기준점이 하나뿐이라 구성 비율을 맞추지 않고, val-OOD는 **모델 순위를 매기는 더 어려운 대리 지표**로 쓴다.
- 1회 복원 기준 순위: trval 2.7988 > final 2.7745 > 공개 DNS 2.7116. 미세조정이 처음 듣는 잡음에서도 손해는 아니었다.
- 가장 약한 잡음은 babble(2.49)이다. 3단계 외부 잡음의 1순위가 babble인 근거.

## 2단계: WiSE-FT 가중치 보간 (2026-11-30, `scripts/interpolate_weights.py`)

θ(α) = (1−α)·θ_DNS + α·θ_FT, 1회 복원 PESQ-WB.

| α | final: val-OOD | final: 기존 val | trval: val-OOD | trval: 기존 val(학습함) |
| :--- | :--- | :--- | :--- | :--- |
| 0.0 (공개 DNS) | 2.7116 | 3.1757 | 2.7116 | 3.1757 |
| 0.3 | 2.8307 | 3.3352 | 2.8335 | 3.3420 |
| 0.5 | 2.8780 | 3.3952 | 2.8844 | 3.4097 |
| 0.6 | **2.8905** | 3.4188 | 2.9008 | 3.4389 |
| 0.7 | 2.8888 | 3.4384 | **2.9046** | 3.4655 |
| 0.8 | 2.8737 | 3.4526 | 2.8942 | 3.4900 |
| 0.9 | 2.8391 | 3.4616 | 2.8627 | 3.5096 |
| 1.0 (미세조정 그대로) | 2.7745 | 3.4577 | 2.7988 | 3.5217 |

- 보간이 두 모델 모두에서 val-OOD를 약 +0.11 올린다. 처음 듣는 잡음에 대한 공개 가중치의 강건함을 되살리는 효과.
- 히든에는 본 잡음도 섞여 있으므로, val-OOD 최고점 근처에서 기존 val 손해가 작은 α=0.7을 고른다.
- **2회차 제출 후보 1번: `weights/mpsenet_trval_wise07`** (0.3·DNS + 0.7·trval)

| 제출 설정 (val-OOD) | 전체 | babble | ESC-50 | DEMAND |
| :--- | :--- | :--- | :--- | :--- |
| 1회차 trval, TTA8+PCS0.3 (히든 3.0643) | 2.8542 | 2.489 | 3.200 | 2.996 |
| **wise07, TTA8+PCS0.3** | **2.9640** | 2.609 | 3.406 | 2.996 |
| wise07, TTA8, PCS 없음 | 2.9249 | 2.571 | 3.373 | 2.950 |

## 3단계: 외부 데이터 캐시 (2026-11-30, `scripts/build_ext_noise.py`, `build_ext_speech.py --speakers`)

| 캐시 | 2초 구간 | 시간 |
| :--- | :--- | :--- |
| zeroth80 (clean, 화자 80명) | 59,830 | 33.2 |
| noise_babble (화자 25명 합성) | 12,000 | 6.7 |
| noise_esc50 (fold 1~4) | 2,729 | 1.5 |
| noise_demand (13개 환경) | 1,950 | 1.1 |

출처·라이선스·예약분은 `experiments/DATA_SOURCES.md`. 기존 `cache/zeroth_32000.npy`는 예약 화자가 섞여 있어 새 학습에 쓰지 않는다.

## 4단계: finetune_mpsenet.py 확장 (2026-11-30)

새 옵션(기본값이면 모두 꺼짐, 기존 실행 확인): --exclude-noise-codes, --ext-noise PATH:W, --ext-noise-prob, --noise-aug,
--l2sp-weight, --grad-accum, --val-data-root/--val-split, --monitor-split.

스모크(공개 DNS에서 시작, batch 1 x grad-accum 4, 2 epoch x 50 step): val-unseen 3.2316 -> 3.2855, val-OOD 2.7116 -> 2.7778,
NaN 없음. 갱신 1회(4 micro-batch) 약 0.6초 -> 4000 step/epoch면 약 40분.

## 5단계: 잡음 일반화 재미세조정 (2026-11-30~12-01, `scripts/run_gen.sh`)

공통: batch 1 x grad-accum 4, 12 epoch x 1500 step, lr 3e-5, held-out 코드 제외, Zeroth80 clean 50%,
외부 잡음 75%(babble 0.4 / ESC-50 0.25 / DEMAND 0.35), 잡음 증강, L2-SP 1e-3, PESQ 손실 0.1, EMA 0.999, patience 6.
g_best는 val-unseen으로 고르고 val-OOD는 기록만 했다. 1회 복원 PESQ-WB.

| 실험 | 바꾼 것 | val-unseen 최고 (epoch) | 그때 val-OOD | 비고 |
| :--- | :--- | :--- | :--- | :--- |
| gen_base | - (공개 DNS에서 시작) | 3.4116 (12) | **2.9216** | 끝까지 상승 |
| gen_noext | 외부 잡음 끔 | 3.4232 (11) | 2.8181 | 본 잡음엔 강하지만 OOD −0.10 |
| gen_nopesq | PESQ 손실 끔 | 3.2938 (1) | 2.8017 | 7 epoch 조기 종료, −0.12 |
| gen_l2sp1e-2 | L2-SP 1e-2 | 3.3600 (5) | 2.86 | 11 epoch 조기 종료, −0.06 |
| gen_noaug | 잡음 증강 끔 | 3.3905 (9) | 2.91 | 차이 작음(−0.01) |
| gen_initft | ft_ext_pesqloss에서 시작 | (3.4873 ep0, 무효) | 2.9613 (ep6) | 시작 모델이 held-out 코드를 학습해 val-unseen 오염 → 마지막 epoch(6) EMA를 미리 정해 사용 |

- 기여 순서: 외부 잡음(+0.10) ≈ PESQ 손실(+0.12) > L2-SP 약하게(1e-3) > 잡음 증강(작음).
- gen_base WiSE-FT(α는 val-unseen으로 선택): α 0.7/0.8/0.9/1.0 → val-unseen 3.3918/3.4045/**3.4126**/3.4116, val-OOD 2.9029/2.9188/2.9260/2.9216.
  외부 잡음으로 학습하면 보간 이득이 거의 없다(+0.004, 2단계에서는 +0.11).

| 제출 설정 TTA8+PCS0.3 (val-OOD) | 전체 | babble | ESC-50 | DEMAND | 기존 val 1회 복원(참고) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1회차 trval (히든 3.0643) | 2.8542 | 2.489 | 3.200 | 2.996 | (학습함) |
| wise07 (2단계 후보) | 2.9640 | 2.609 | 3.406 | 2.996 | (학습함) |
| gen_base_wise09 | 2.9860 | 2.696 | 3.383 | 2.977 | 3.3799 |
| **gen_initft_ep06** | **3.0230** | **2.739** | **3.412** | **3.014** | 3.4364 |

- **2회차 제출 후보: `weights/gen_initft_ep06`** (1회차 대비 val-OOD +0.17, wise07 대비 +0.06). 가장 약하던 babble이 2.49 → 2.74.
- 히든 ≈ val-OOD + 0.21 보정을 그대로 쓰면 약 3.23으로 추정(기준점 1개라 불확실).

## 6단계: 후처리 재선택 (2026-12-01, `scripts/tune_postproc.py`, 모델 `weights/mpsenet_gen`)

| 분할 | TTA | PCS 0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| val-OOD | 끔 | 2.9613 | 2.9785 | 2.9919 | 3.0008 | 3.0055 | 3.0048 |
| val-OOD | 부호 2회 | 2.9742 | 2.9915 | 3.0046 | 3.0136 | 3.0181 | 3.0173 |
| val-OOD | shift 4회 | 2.9738 | 2.9904 | 3.0030 | 3.0120 | 3.0161 | 3.0154 |
| val-OOD | 8회 | 2.9842 | 3.0011 | 3.0141 | 3.0230 | **3.0272** | 3.0262 |
| 기존 val | 끔 | 3.4364 | 3.4582 | 3.4676 | 3.4732 | 3.4734 | 3.4682 |
| 기존 val | 부호 2회 | 3.4556 | 3.4713 | 3.4806 | 3.4862 | 3.4853 | 3.4799 |
| 기존 val | shift 4회 | 3.4595 | 3.4746 | 3.4829 | 3.4877 | 3.4871 | 3.4808 |
| 기존 val | 8회 | 3.4696 | 3.4853 | 3.4934 | **3.4978** | 3.4967 | 3.4906 |

- val-OOD 기준으로 **TTA 8회 + PCS 0.4**를 고른다(PCS 0.3 대비 +0.004, 기존 val은 −0.001). 차이가 작아 사실상 0.3~0.4 어느 쪽이든 같다.
- PCS가 TTA보다 효과가 크다(val-OOD: PCS 0.4 +0.044, TTA 8회 +0.023). 두 효과는 거의 더해진다.

CPU 추론 시간(12스레드, 3초 파일 12개 평균, PCS 포함):

| TTA | 파일당 | 483개 | val-OOD (PCS 0.4) |
| :--- | :--- | :--- | :--- |
| 끔 | 1.45초 | 약 12분 | 3.0055 |
| 부호 2회 | 2.92초 | 약 24분 | 3.0181 |
| shift 4회 | 5.86초 | 약 47분 | 3.0161 |
| 8회 | 11.70초 | 약 1시간 34분 | 3.0272 |

## 7단계: 모델 수프 (12/1 17:5x 사용자 요청으로 중단)

재료 학습 `bash scripts/run_gen.sh soup_s1 soup_s3` / `soup_s2 soup_s4` 두 줄 병렬(epoch당 약 21분).
`finetune_mpsenet.py`는 옵티마이저·판별기 상태를 저장하지 않아 **이어서 학습(resume)은 불가**. epoch별 생성기 가중치만 남는다.

| 재료 | 진행 | monitor(val-OOD, 1회 복원) ep1→ep4 | 남은 가중치 |
| --- | --- | --- | --- |
| soup_s1 (seed 1) | 4/6 epoch | 2.9085 → 2.9373 → 2.9725 → 2.9837 | `runs/soup_s1/g_ep01..04(_ema)` |
| soup_s2 (seed 2, LR 4e-5) | 4/6 epoch | 2.9165 → 2.9450 → 2.9550 → 2.9451 | `runs/soup_s2/g_ep01..04(_ema)` |
| soup_s3, soup_s4 | 중단 실패로 18:09에 자동 시작돼 계속 학습 (빠른 길로 이어감) | | `runs/soup_s3`, `runs/soup_s4` |

다시 시작하는 방법(둘 중 하나):
- 빠른 길(약 2시간 10분): `soup_s3`, `soup_s4`만 두 줄로 학습하고, s1·s2는 `g_ep04_ema`를 재료로 쓴다(6 epoch 고정 레시피와 다름을 기록).
- 레시피 그대로(약 4시간 15분): `runs/soup_s1`, `runs/soup_s2`를 다른 이름으로 옮긴 뒤 원래 명령 두 줄을 처음부터 다시 실행.
이후: `python scripts/greedy_soup.py --out weights/soup.pt runs/gen_initft/g_ep06_ema runs/soup_s1/g_ep04_ema runs/soup_s2/g_ep04_ema runs/soup_s3/g_ep06_ema runs/soup_s4/g_ep06_ema` (재료별 마지막 epoch만) →
TTA8+PCS0.4로 val-OOD 채점 → 3.0272보다 높을 때만 `mpsenet_gen` 교체. `greedy_soup.py`는 아직 한 번도 실행하지 않았다.

### 7단계 결과 (12/1 20:47)

soup_s3·s4는 6 epoch 완료(monitor 2.9755 / 2.9545). 재료별 val-OOD(1회 복원):

| 재료 | 단독 |
| --- | --- |
| soup_s1 ep04 | 2.9628 |
| gen_initft ep06 (현재 제출) | 2.9613 |
| soup_s3 ep06 | 2.9553 |
| soup_s4 ep06 | 2.9545 |
| soup_s2 ep04 | 2.9490 |

- 탐욕적 수프: s1 + gen_initft 2개만 남음 2.9635 (s3·s4·s2를 더하면 2.9615 / 2.9614 / 2.9597로 하락). 균등 수프(5개) 2.9592.
- 제출 설정(TTA8+PCS0.4) val-OOD: **soup 3.0280 vs mpsenet_gen 3.0272** (+0.0008). 출처별 DEMAND 3.023 / ESC-50 3.415 / babble 2.742.
- 결론: **교체하지 않음.** 차이가 측정 잡음 수준이고, 수프 선택에 같은 val-OOD를 써서 그나마도 낙관적이다. 같은 시작점·레시피의 재료들이 서로 너무 비슷해 평균 효과가 거의 없다.
  `weights/soup5.*`는 기록용으로만 두고 커밋하지 않는다.

## 8단계: 최종 학습 (12/1 20:51–23:00)

gen_initft 레시피를 그대로 고정(`ft_ext_pesqloss`에서 6 epoch, 마지막 EMA, 조기 종료 없음, seed 1234). val-OOD 예약 잡음은 학습하지 않음.
val-OOD의 clean 음성은 기존 검증셋이라, 검증셋을 학습한 모델의 val-OOD는 낙관적이다. 그래서 두 개를 같이 돌렸다.

| 모델 | 학습 데이터 | monitor ep6 (1회) | val-OOD TTA8+PCS0.4 | babble / ESC / DEMAND |
| --- | --- | --- | --- | --- |
| gen_initft (기존 `mpsenet_gen`) | held-out 코드 15개 제외 | 2.9613 | 3.0272 | |
| final_heldin | 학습셋 전체 1,296쌍 | 2.9634 | 3.0267 (공정) | 2.731 / 3.421 / 3.028 |
| **final_all** (`mpsenet_gen_all`, 2차 제출) | 학습셋 + 기존 검증셋 1,460쌍 | 2.9822 | 3.0425 (낙관적) | 2.758 / 3.417 / 3.048 |

- held-out 코드를 다시 넣어도 처음 듣는 잡음 성능은 그대로(3.0267 vs 3.0272).
- 검증셋 추가분 +0.016은 val-OOD 음성을 들은 효과가 섞여 있어 실제 이득은 이보다 작다. 1차와 같은 관행(조교 허용)대로 전체 데이터 모델을 제출한다.

## 3차 계획

로드맵: `ROADMAP_3차_제출.md` (12/2 작성). 잡음 종류 확대(LibriSpeech 영어 babble, FSD50K)와 다른 계보 모델 앙상블이 중심.

## 3회차 0단계: 기준 재현과 도구 (12/4, `HANDOFF_3회차_실험계획_수정본.md`)

| 날짜 | 실험 이름 | 설정 | val-OOD(1회) | val-OOD(TTA+PCS) | 95% CI | CPU 초/파일 | 비고 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 12/4 | mpsenet_gen (비교 기준) | 커밋 ae6bc74 = submission-2 | 2.9613 | **3.0272** | - | 11.7 | 재현 일치. babble 2.742 / ESC 3.416 / DEMAND 3.020 |
| 12/4 | mpsenet_gen_all (2차 제출) | 같음 | 2.9822 | 3.0425 | gen 대비 +0.0153 [+0.0105, +0.0201] | 11.7 | 재현 일치. 검증 음성을 학습해 낙관적인 비교라 채택 판단에는 쓰지 않음 |

- 파일별 점수: `python scripts/score_submission.py --config ... --csv runs/score/<이름>.csv`. 기준 CSV `runs/score/mpsenet_gen_tta8pcs04.csv`.
- 신뢰구간: `python scripts/bootstrap_ci.py A.csv B.csv [--subset splits/val_ood_half_b.txt]` (쌍대 부트스트랩 1만 회).
  검산: 같은 CSV 두 개 → [0, 0], 합성 데이터에 +0.05를 심으면 +0.0508로 복원.
- 구간 폭 참고: 차이 +0.015에서 전체 328쌍 ±0.005, 절반 164쌍 ±0.007. 추론 실험 기준 +0.01은 전체로 구분 가능하다.
- 절반 분할 `splits/val_ood_half_{a,b}.txt` (164쌍씩): 같은 clean 발화의 두 쌍(_ood0/_ood1)은 같은 쪽에 둔다.
  seed 2026부터 차례로 시도해 출처·SNR 칸 차이가 2 이하인 첫 seed **3010**을 썼다(라벨만 보고 고름, 점수는 보지 않음).
  a: DEMAND 50 / ESC-50 48 / babble 66, b: 49 / 50 / 65.

## 3회차 1단계: 다른 구조 모델 앙상블 — MossFormerGAN_SE_16K (12/4, 미채택)

| 날짜 | 실험 이름 | 설정 | val-OOD(1회) | val-OOD(PCS 0.4) | 95% CI (기준 TTA8+PCS 대비) | CPU 초/파일 | 비고 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 12/4 | mossformergan 단독 | 공개 가중치(ClearerVoice-Studio, Apache-2.0), 미세조정 없음 | 2.7033 | 2.7766 | - | 5.7 | babble 2.394 / ESC 3.144 / DEMAND 2.676. MP-SENet보다 −0.26 |
| 12/4 | 혼합 w=0.2 | 0.8·mpsenet_gen(TTA shift4) + 0.2·mossformergan(1회) → PCS 0.4 | - | 3.0313 | 전체 +0.0041 [−0.0056, +0.0140], half b +0.0079 [−0.0067, +0.0238] | 약 11.6 | 미채택: +0.01 미달, 하한 < 0 |

- w 탐색(PCS 0.4, all / half a / half b): 0 → 3.0161 / 3.0104 / 3.0218, 0.1 → 3.0286 / 3.0199 / 3.0373, **0.2 → 3.0313 / 3.0201 / 3.0424**, 0.3 → 3.0270 / 3.0148 / 3.0393, 0.5 → 2.9951, 1.0 → 2.7766. half a로 w=0.2를 고르고 half b로 확인.
- 같은 CPU 시간이면 MP-SENet TTA를 8회에서 4회로 줄여야 해서, 혼합 이득 대부분이 TTA 감소로 상쇄된다(w=0이 3.0161).
- 코드: `src/mossformer_gan/`(원본 7개 파일, discriminator import만 제거), `src/mossformergan.py`, `infer.py`에 `"model": "mossformergan"` 분기, `weights/mossformergan_se16k.{pt,json}`. 설치: einops 0.8.2, rotary-embedding-torch 0.9.2.
- 남은 선택지: 우리 데이터로 미세조정하면 단독 점수가 오를 수 있지만 CPU 5.7초/회가 그대로라 예산 안에서는 TTA를 더 줄여야 한다.

### 12/5 재측정: 시간 제한을 풀고 MP-SENet TTA8 + MossFormerGAN 혼합 (안 A)

`(1−w)·MP-SENet(TTA8, PCS 전) + w·g·MossFormerGAN(1회)` → PCS 0.4. g는 MP-SENet 출력에 맞춘 크기(정답 미사용). 파일별 CSV `runs/score/blend8_{gen,v3}_w*.csv`, 로그 `blend8_*.log`. w=0은 기준값(3.0272, 3.0706)을 그대로 재현.

| 시작 모델 | w=0 | w=0.1 | w=0.2 | w=0.3 | w=0.1 차이 [95% CI] 전체 / half a / half b |
| --- | --- | --- | --- | --- | --- |
| mpsenet_gen (공정) | 3.0272 | 3.0388 | **3.0403** | 3.0341 | +0.0116 [+0.008, +0.015] / +0.0079 [+0.002, +0.013] / **+0.0153 [+0.011, +0.020]** |
| mpsenet_v3 (제출, 낙관적) | 3.0706 | **3.0769** | 3.0736 | 3.0626 | +0.0063 [+0.002, +0.010] / +0.0047 [−0.002, +0.011] / +0.0080 [+0.004, +0.012] |

- half a로 고르면 두 모델 모두 w=0.1(gen은 0.1과 0.2가 3.0277 vs 3.0274로 같음).
- gen: half b +0.015, 하한 > 0 → 추론 실험 기준(+0.01, 하한 > 0) 통과. 세 출처(DEMAND, ESC-50, Zeroth babble) 모두 플러스.
- v3: half b +0.008, 하한 > 0이지만 +0.01 미달. 더 학습된 모델일수록 혼합 이득이 줄어든다.
- CPU 예상: v3 TTA8 11.4초 + MossFormerGAN 5.7초 ≈ 파일당 17초(12/4·12/5 측정 합산, 혼합 조합으로 직접 재지 않음), 히든 483개 약 2.3시간.

## 3회차 1단계-B: TF-Locoformer DNS 사전학습 모델 혼합 (12/5, 채택 후보)

- 출처: github.com/merlresearch/tf-locoformer (코드·가중치 모두 Apache-2.0, `.reuse/dep5`), `egs2/dns_ins20/.../valid.loss.ave_5best.pth` → `weights/tflocoformer_dns.pt`(60 MB). 코드 `src/tf_locoformer/`(standalone 원본 그대로), 래퍼 `src/tflocoformer.py`(ESPnet normalize_variance + hann 256/128 STFT). 15.0M 파라미터, CPU 4.0초/파일(1회). rotary-embedding-torch 0.9.2(원본 0.6.1).
- 방법은 MossFormerGAN 혼합과 같음: `(1−w)·MP-SENet TTA8 + w·g·Locoformer(1회)` → PCS 0.4. 로그 `runs/score/loco.log`, CSV `runs/score/{v3,gen}_loco*.csv`, `loco_solo_pcs04.csv`.

| 시작 모델 | w=0 | 0.1 | 0.2 | 0.3 | **0.4** | 0.5 | 0.6 | 0.7 | Locoformer 단독(PCS 0.4) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mpsenet_gen (공정) | 3.0272 | 3.0824 | 3.1171 | 3.1393 | **3.1496** | 3.1481 | 3.1366 | 3.1159 | 2.9830 |
| mpsenet_v3 (제출, 낙관적) | 3.0706 | 3.1199 | 3.1508 | 3.1691 | **3.1751** | 3.1698 | 3.1559 | 3.1298 | |

- half a로 고르면 두 모델 모두 w=0.4. half b 확인: gen **+0.127 [+0.108, +0.146]**, v3 **+0.109 [+0.092, +0.126]** → 채택 기준(+0.01, 하한 > 0)을 크게 넘음.
- 출처별(v3, w=0.4): Zeroth babble 2.789→2.922(+0.133), ESC-50 3.465→3.575(+0.110), DEMAND 3.053→3.114(+0.061). DNS 잡음셋에 없는 babble에서 가장 크게 오름 → DNS 잡음 겹침(DEMAND)으로 생긴 이득이 아님.
- 3모델(+MossFormerGAN 0.1)은 오히려 낮음: v3 loco0.3+mfg0.1 3.1632 vs loco0.4 3.1751(−0.012, CI [−0.016, −0.008]) → MossFormerGAN 빼기.
- CPU 예상: v3 TTA8 11.4초 + Locoformer 4.0초 ≈ 파일당 15.4초(합산 추정), 히든 483개 약 2.1시간.
- 12/5 구조 변형 탐색(v3 TTA8 + Locoformer 캐시, PCS 0.4, 로그 `runs/score/struct_variants.log`). 기준은 파형 혼합 w=0.4 = 3.1751(a 3.1583 / b 3.1918).
  - **크기 영역 혼합**(STFT 400/100 크기를 0.6:0.4로 섞고 위상은 복소 혼합의 위상): 3.1826, half a에서도 w=0.4 선택, half b +0.0056 [+0.003, +0.008] → 하한 > 0이지만 +0.01 미달. 추가 CPU 비용은 거의 없음. MP-SENet 위상을 쓰면 3.1696으로 더 나쁨.
  - `infer.py`에 `"blend_domain": "mag"` 옵션으로 넣음(기본은 "wave"라 v4 동작은 그대로). 실험용 설정 `weights/mpsenet_v4_mag.json`으로 실제 추론 경로를 채점하니 3.1826으로 캐시 값과 같음. 전체 328쌍 대비 v4 +0.0075 [+0.0057, +0.0093](`runs/score/v4_mag_infer.csv`). 로드맵 2단계 묶음 판단 전까지 기본 설정은 v4 유지.
- 12/6 로드맵 2-1 TF-Locoformer TTA(크기 영역 혼합 w0.4, PCS 0.4 위, 로그 `runs/score/loco_tta.log`, 스크립트 `runs/session_1205/loco_tta.py`). 12/5 측정 도중 GPU lost로 멈췄고 재부팅 뒤 마침.

  | Loco TTA | val-OOD | half a | half b | half b vs Loco x1 |
  | :--- | ---: | ---: | ---: | :--- |
  | x1 | 3.1825 | 3.1677 | 3.1974 | — |
  | 반전 x2 | 3.1888 | 3.1724 | 3.2051 | +0.0077 [+0.0048, +0.0107] |
  | shift 0/64 x2 | 3.1875 | 3.1728 | 3.2023 | +0.0049 |
  | shift 0/64 + 반전 x4 | 3.1919 | 3.1755 | 3.2082 | +0.0108 [+0.0066, +0.0155] |
  | shift 0/32/64/96 x4 | 3.1900 | 3.1744 | 3.2055 | +0.0081 |
  | shift 4개 + 반전 x8 | 3.1926 | 3.1757 | 3.2096 | +0.0122 |

  - half a에서 x8은 x4보다 +0.0002뿐이라 x8은 제외. `infer.py` blend 항목의 `"tta"` 옵션으로 구현하고 실제 추론 경로로 다시 재서 캐시 값과 같음을 확인.
  - 현재 v4(파형 혼합 3.1751) 대비 half b: `mpsenet_v4_mag_lt2`(반전 x2) +0.0133 [+0.0100, +0.0169], `mpsenet_v4_mag_lt4`(x4) +0.0164 [+0.0120, +0.0212] → 2단계 묶음 기준(+0.01, 하한>0) 둘 다 통과.
  - CPU 시간(3초 구간 8개 평균, 이 PC): v4 15.7 / mag 15.6 / lt2 19.6 / lt4 27.5 s/file → 483개 2.1 / 2.1 / 2.6 / 3.7 h. 로드맵 CPU 상한 약 25초를 넘지 않는 **lt2를 2-1 채택안**으로 함.
- 12/6 로드맵 2-2 대역별 혼합 비율(lt2 위, 로그 `runs/score/band_weights.log`, 스크립트 `runs/session_1205/band_weights.py`). 대역 경계 0/500/1000/2000/3000/4000/6000/8000 Hz, 대역마다 w 0.1~0.7을 half a에서 좌표 하강(2회)으로 고름.
  - 고른 값 [0.5, 0.4, 0.4, 0.3, 0.5, 0.4, 0.3], half a 3.1724 → 3.1742(+0.0018).
  - half b: 균일 0.4 3.2051 → 대역별 3.2072, +0.0021 [−0.0005, +0.0046] → 하한 < 0, **채택 안 함**. 균일 w0.4가 이미 거의 최적이다. 칸 단위 학습형 융합망(4단계 1번)도 기대를 낮춰야 한다.
  - 잡음 입력 되섞기 β 0.02/0.05/0.1: 3.094/2.932/2.697 → 크게 하락. 직렬 연결 MP-SENet→Locoformer 3.041, Locoformer→MP-SENet 2.990 → 하락. 혼합에 직렬 결과 0.2 추가 +0.0007(n.s.).
  - 발화별 비율(정답 없이 추정한 SNR로 0.4/0.5 전환): half b 3.1901로 기준(3.1918)보다 낮음. 정답으로 발화마다 최적 비율을 골라도 상한 3.2059(+0.031) → 발화 단위 선택은 여지가 작다.
- 12/6 로드맵 2-3 PCS 재선정(lt2 위, 로그 `runs/score/pcs_alpha.log`, 스크립트 `runs/session_1205/pcs_alpha.py`).
  - alpha 0/0.2/0.3/0.35/0.4/0.45/0.5/0.6/0.7 → 전체 3.1478/3.1770/3.1851/3.1876/3.1888/3.1887/3.1873/3.1805/3.1694.
  - half a 최고가 0.4(3.1724)라 **그대로 0.4**. half b에서도 0.4(3.2051)와 0.45(3.2053)가 같은 수준. 2단계 묶음은 lt2(크기 영역 혼합 + Loco 반전 x2 + PCS 0.4)로 확정, v4 대비 half b +0.0133 [+0.0100, +0.0169]로 기준(+0.01, 하한>0) 통과.
- 12/6 기본 설정을 `weights/mpsenet_v4_mag_lt2.json`으로 교체. CPU 자체검증(`selftest_validation.py --device cpu`, 로그 `runs/score/selftest_lt2.log`): 형식 검사 통과, 3,315초(**20.2초/파일**, 483개 약 2.7 h), 검증 PESQ-WB 3.5797(v4 3.5652, 학습한 데이터라 참고값), SNR 8.39 dB.
- 12/6 로드맵 3-3 TF-Locoformer 미세조정 스모크(`bash scripts/run_loco.sh loco_smoke`, `runs/loco_smoke/train.log`): DNS 가중치에서 100 step(batch 1 x 4), lr 3e-5, gen 레시피 데이터, 손실 시간 L1 + MR-STFT + PESQ 0.1 + L2-SP 1e-3.
  - 손실 1.82 → 평균 1.44로 감소, 발산·오류 없음. 학습 123초/100 step → 1500 step epoch 약 31분.
  - 단독 점수(1회 복원, TTA·PCS 없음): val-unseen 3.3464 → raw 3.2404 / EMA 3.3519, val-OOD 2.9264 → raw 2.8329 / EMA 2.9306. **raw가 100 step 만에 −0.09~−0.11** 하락(EMA는 시작점과 거의 같음). 초기 충격인지 목표 불일치인지는 아직 모름.
- 12/6 3-3 진단: warmup 200 step + 500 step(`loco_diag_lr3e-5`, `loco_diag_lr1e-5`). 스모크의 하락은 초기 충격이었다.
  - lr 3e-5: 손실 1.82 → 1.17, val-unseen raw **3.4609**(+0.115), val-OOD raw **3.0336**(+0.107), EMA 3.3880/2.9681.
  - lr 1e-5: 손실 → 1.40, val-unseen raw 3.3821(+0.036), val-OOD raw 2.9598(+0.033).
  - → 공정 학습은 warmup 200 + lr 3e-5 기본(`scripts/run_loco.sh`의 WARM 기본값 200).
- 12/6 3-5 예비 판단(`scripts/eval_loco_blend.py`, 비율 탐색 `runs/score/loco_wsweep.log`): `mpsenet_gen` TTA8과 lt2 방식(Loco 반전 x2, 크기 영역, PCS 0.4)으로 혼합.
  - 단독 val-OOD: DNS 2.9299 → 진단 체크포인트(`loco_diag_lr3e-5/g_ep01.pt`) 3.0392, half b +0.0978 [+0.0601, +0.1358].
  - 혼합 w0.4: 3.1627 → 3.1422, half b **−0.0193 [−0.0314, −0.0075]**. 비율 0.2~0.6 전부 DNS보다 낮음(최고 DNS w0.5 3.1669 vs 미세조정 w0.6 3.1510).
  - 해석: 우리 데이터로 미세조정하면 TF-Locoformer가 MP-SENet과 비슷한 곳에서 틀리게 되어 혼합 이득(다양성)이 줄어든다. 로드맵 3-5의 '단독만 오르고 혼합이 그대로/하락이면 버림'에 해당.
- 12/6 4단계 2번 ZipEnhancer(ModelScope `iic/speech_zipenhancer_ans_multiloss_16k_base`, Apache-2.0, DNS-ICASSP2021, 2.04M, 코드 `src/zip_enhancer/` + 래퍼 `src/zipenhancer.py`, 가중치 `weights/zipenhancer_dns.pt`, 로그 `runs/score/zip_eval.log`).
  - 단독 val-OOD: x1 2.6543, 반전 x2 2.6715, +PCS0.4 2.7322 → 기준 2.95 미달. CPU 3초 구간 1회 1.75초.
  - 참고로 lt2에 세 번째로 섞기(크기 영역, v3/Loco/Zip 비율 6조합): 전부 lt2(3.1888)보다 낮음, 최고 (0.5, 0.4, 0.1) 3.1808. MossFormerGAN(단독 2.70) 때와 같은 양상. **채택 안 함.**
- 12/6 4단계 1번 학습형 융합망(`runs/session_1205/fusion_cv.py`, 로그 `runs/score/fusion_cv.log`): lt2의 두 출력(v3 TTA8, Loco 반전 x2)과 noisy의 STFT(400/100) 0.3승 크기를 입력으로 칸마다 Loco 비율 w를 내는 CNN(3→16→16(dil2)→16(dil4)→1, 약 5천 파라미터, 시작 w0.4), 손실 PESQ 손실(PCS 0.4 뒤), Adam 1e-3, 80 epoch, batch 8 — 미리 고정.
  - 학습 데이터가 val-OOD뿐이라 3겹 교차 평가: DEMAND·ESC-50은 잡음 범주, babble은 잡음 코드로 겹을 나눔(109/114/105). 같은 clean 구간이 다른 잡음으로 다른 겹에 있을 수 있고, babble 코드끼리 화자가 겹칠 수 있음(약한 누출).
  - 균일 0.4(lt2) 3.1888 → 융합망(교차) **3.2131, +0.0243 [+0.0152, +0.0348]**. 겹별 +0.0256/+0.0246/+0.0226 모두 하한>0. 출처별 DEMAND +0.010, ESC-50 +0.028, babble +0.032. SNR별 0 dB +0.017, 5 dB +0.046, 10 dB +0.026, 15 dB +0.007. 시험 겹 평균 w 0.27~0.42(표준편차 0.14).
  - 2-2 대역별 비율(+0.002)과 달리 칸 단위 학습은 이득이 있음. 기준(2-2 대비 +0.01, 하한>0) 통과.
- 12/6 융합망 최종 학습·통합: `scripts/train_fusion.py`로 val-OOD 328쌍 전체 학습(교차 평가와 같은 고정 설정) → `weights/fusion_lt2.pt`, 설정 `weights/mpsenet_v4_fusion.json`(lt2 + `"fusion"`). `score_submission.py`로 val-OOD 3.2406(학습한 데이터라 참고값, 캐시 계산과 일치). 기대치는 교차 평가 +0.0243. 기본 설정을 이것으로 교체.
- 12/6 융합망 기본 설정 CPU 자체검증(`runs/score/selftest_fusion.log`): 형식 검사 통과, 3,619초(**22.1초/파일**, 483개 약 3.0 h), 검증 PESQ-WB 3.5927(lt2 3.5797), SNR 8.21 dB. broadband_noise 2.94(lt2 2.89), hf_channel 2.98(2.93).
- 12/6 4회차 외부 잡음 FSD50K: eval 분할(10,231클립) 중 사람 목소리·음악 라벨, ESC-50 출처 freesound ID(전 fold), NOISEX 문구를 빼고 5,695클립
  (`scripts/select_fsd50k.py`). 학습 잡음 모든 쌍의 최고 에너지 0.5 s 조각 1,296개와 파형 정규화 상관(`scripts/check_fsd50k_overlap.py`,
  무음 창 −60 dB 제외): 일치(>0.9) 0건, 최근접 0.857(색소폰·덤벨·물 붓기 등 무관 소리). 캐시 14,810구간(8.2시간).
  공정 비교 `run_gen.sh s4_fsd`(s3_cb_s1과 같고 FSD 0.35만 추가) vs s3_cb_s1, TTA8 + PCS 0.4:
  ep05 3.0488 vs 3.0412, +0.0076 [+0.0036, +0.0118], half b +0.0088 [+0.0027, +0.0157]; ep06 +0.0057 [+0.0018, +0.0100].
  출처별(ep05) ESC-50 +0.0187 [+0.0097, +0.0287], DEMAND +0.0037, babble +0.0022(손실 없음). 단일 seed. 채택 → `s4_final`(s3_final + FSD).
- 12/6 `s4_final`(s3_final + FSD 0.35, 전체+검증, 5 epoch) ep05 EMA → `weights/mpsenet_v5.pt`. val-OOD(낙관적) TTA8+PCS 단독 3.0726 vs v3 3.0706,
  +0.0020 [−0.0025, +0.0062](구분 안 됨; ESC-50 +0.017, DEMAND +0.004, babble −0.011 [−0.017, −0.005]).
  융합망 재학습(`scripts/train_fusion.py runs/session_1206/cache weights/fusion_v5.pt mpsenet_v5_tta8.npy`) → `weights/mpsenet_v5_fusion.json`
  3.2412 vs 4회차 기본 `mpsenet_v4_fusion` 3.2406: +0.0005 [−0.0017, +0.0028], half b +0.0000 [−0.0031, +0.0032] → 구분 안 됨.
  TF-Locoformer 혼합·융합망이 단독에서의 ESC-50 이득을 대부분 흡수한다. 파일별 점수 `runs/score/s4_v5_ood.csv`, `runs/score/v5_fusion.csv`.
- 12/6 CPU 시간 제한 없음(사용자 확인) 전제로 추론 확장 측정(`runs/session_1206/`, 주 모델 v5):
  MP-SENet TTA16(시프트 0~87, 8개 × 반전) 단독 3.0723 vs TTA8 3.0726 → 효과 없음.
  융합망 교차 평가(`fusion_cv2.py`, fusion_cv.py와 같은 3겹·고정 설정), 기준 base(v5 + Loco 반전 x2) 3.2139:
  lt4(Loco 시프트 0·64 × 반전) 3.2182, +0.0043 [+0.0018, +0.0068]; lt8(0·32·64·96 × 반전) 3.2183, +0.0044 [+0.0019, +0.0070](lt4와 차이 +0.0001);
  lt2+MossFormerGAN(3출처 softmax 융합망) +0.0018 [−0.0012, +0.0052]; lt8+MossFormerGAN 3.2203, +0.0064 [+0.0029, +0.0103](lt4 대비 +0.0021 [−0.0011, +0.0055], 구분 안 됨).
  로그 `runs/score/fusion_cv2.log`, 파일별 점수 `runs/session_1206/cache/cv2_*.npy`.
- 12/6 조사 보고서(`reports/PESQ 대폭 향상 방법 탐색.md`) 후속 측정:
  lt4 적용판 `weights/mpsenet_v5_fusion_lt4.json`(융합망 `fusion_v5_lt4.pt`, `train_fusion.py ... mpsenet_v5_tta8.npy 0,64`) val-OOD 3.2444 vs v5_fusion 3.2412,
  +0.0032 [+0.0009, +0.0055], half b +0.0040 [+0.0010, +0.0070](둘 다 val-OOD로 학습한 융합망이라 같은 조건의 낙관값).
  PCS alpha 재선정(lt4, 교차 평가 `fusion_cv3.py`): 0.3 3.2147 / 0.4 3.2164 / 0.5 3.2170 / 0.6 3.2101 / 0.7 3.2004 → 0.4 유지(0.5와 +0.0006 구분 안 됨).
  같은 lt4·0.4 교차 평가가 앞선 실행(3.2182)과 0.002 차이 → 교차 평가 재실행 잡음 약 ±0.002.
  SEMamba(Chao et al., MIT) `ckpts/vd.pth`(VCTK-DEMAND + DNS-2020) zero-shot: Mamba 블록을 순수 PyTorch로 재구현(`src/semamba_net/`, `src/semamba.py`, mamba_ssm 불필요),
  원본 가중치 strict 로드. val-OOD TTA8+PCS 2.7041, 1회·PCS 없음 2.6246 → 단독 기준(Loco 2.95) 미달.
  융합망 세 번째 입력(`fusion_cv4.py`): lt4 3.2172 vs lt4+SEMamba 3.2170, −0.0002 [−0.0036, +0.0030] → 기각. 기본 설정을 `mpsenet_v5_fusion_lt4`로 교체.
  실행 계획 2·4번(12/6, `runs/session_1206/cpu_items.py`, 기준 = 교차 평가 융합 lt4 PCS 전 출력 재생성 + PCS 0.4 = 3.2158):
  oracle 선택 격차(후보 9개: 융합 PCS 유무, MP-SENet, Loco, 고정 0.4 혼합, PCS 0.3~0.7 융합) +0.0394, 융합 vs MP-SENet 둘 중 +0.0079
  → 기준 0.05 미만, 파일별 선택기 만들지 않음. 융합 출력에 MP-SENet을 크기 영역에서 다시 섞기 r 0.1/0.2/0.3/0.5: −0.002/−0.008/−0.016/−0.039,
  겹별 선택 전부 r 0 → 기각. 휴지 구간 감쇠(출력 프레임 에너지가 최대보다 30/40/50 dB 낮으면 크기 ×0.5/0.25/0.1) 9개 전부 손해
  (가장 약한 t50·×0.5 −0.0040 [−0.0067, −0.0015], 가장 강한 t30·×0.1 −0.51) → 기각.
  실행 계획 6번 잔차형 PostNet(12/6, `runs/session_1206/postnet.py`): 외부 새 혼합 3,000개(Zeroth 80명 clean + FSD50K/ESC-50 1~4/DEMAND 13/babble,
  SNR U[−2,17])에 v5 TTA8·Loco lt4를 돌리고, 동결 융합망 출력에 칸별 이득(±6 dB, tanh) CNN을 PESQ 손실만으로 학습. val-OOD 교차 평가 융합 위에서
  ep6(held-out 기준) 3.4272 vs 3.2158, **+0.2114 [+0.1959, +0.2271]**(DEMAND +0.236, ESC-50 +0.195, babble +0.205). 그러나 진단(`postnet_diag.py`):
  SI-SDR 13.21 → 3.00 dB, SNR 7.59 → 0.01 dB, 칸의 75%가 −6 dB 한계에 붙고 300~1000 Hz만 +0.6 dB, 1 kHz 이상 −5.6 dB.
  PESQ가 선형 주파수 특성을 상당 부분 보정해 주는 점을 이용한 스펙트럼 재형성(PESQetarian형 지표 악용)으로 판단 → 채택 안 함, 사용자에게 보고.
  충실도 항 추가(10 epoch, held-out SI-SDR이 융합 −0.5 dB 이내인 epoch 중 선택): SI-SDR 0.05 → val-OOD −0.0404 [−0.0486, −0.0323], SI-SDR +3.8 dB;
  SI-SDR 0.05 + 크기 0.3승 MSE 5 → −0.0493 [−0.0572, −0.0416], +3.8 dB; SI-SDR 0.01 → 매 epoch +0.19~0.20이지만 SI-SDR −9~−10 dB(악용 모드, 조건 통과 epoch 없음).
  중간 지점 없이 '충실도 모드(PESQ 손해)'와 '악용 모드' 둘로 갈림. 외부 held-out에서만 +0.02 → 학습 잡음을 v5가 이미 본 분포 차이로 추정. **6번 기각.**
  **12/6 사용자 결정: 다른 지표는 무시하고 PESQ-WB만 최대화** → PESQ 손실만 쓴 PostNet 재검토. 이득 한계(12 epoch, held-out 선택):
  ±6 dB +0.2114 / **±12 dB ep8 3.5860, +0.3702 [+0.3459, +0.3945]**(DEMAND +0.407, ESC-50 +0.323, babble +0.378) / ±24 dB ep4 +0.3443(ep10부터 붕괴).
  ±12 dB 채택: `weights/postnet_v5_lt4_12db.pt` + `weights/mpsenet_v5_fusion_lt4_pn12.json`(`infer.py` "postnet" 옵션, PCS 앞).
  `score_submission` val-OOD 3.6029 vs lt4 3.2444, **+0.3585 [+0.3339, +0.3831]**(융합망이 val-OOD로 학습돼 둘 다 낙관값, PostNet 자체는 val-OOD 미사용).
  SNR 7.62 → −1.13 dB, SI-SDR 약 −13 dB(스펙트럼 재형성). 기본 설정을 pn12로 교체.
- 12/5 `infer.py`에 `"blend"` 통합, 설정 `weights/mpsenet_v4.json`. `score_submission.py`로 val-OOD 3.1751 재현(측정과 동일). CPU 자체검증(`selftest_validation.py --device cpu`): 형식 검사 통과, 2,541초(**15.5초/파일**), 검증 PESQ-WB 3.5652(v3 3.5247, 학습한 데이터라 참고값), SNR 8.41 dB(v3 8.10).

## 3회차 2단계: 입력 음량 정규화 후 복원 (12/4, 미채택)

MP-SENet은 `enhance` 안에서 입력 RMS를 1로 맞추고 되돌리므로 음량에 영향받지 않는다(검산: 2배 입력의 출력/2와 원래 출력 차이 0.00e+00).
그래서 차이는 음량에 따라 달라지는 PCS(`log1p` 크기)에서만 생긴다. 학습 noisy 중앙값 RMS 0.0791에 맞춘 뒤 PCS를 적용하고 이득을 되돌렸다.
val-OOD 입력은 학습 중앙값보다 약 3 dB 크다(필요 이득 중앙값 −2.9 dB, 범위 −10.2 ~ +2.1 dB). 1조 관찰과 같은 방향.

| 설정 (mpsenet_gen, TTA8 + PCS 0.4) | 전체 | half a | half b |
| --- | --- | --- | --- |
| 현재 (정규화 없음) | **3.0272** | **3.0198** | **3.0345** |
| (a) 완전 복원 | 3.0260 | 3.0189 | 3.0332 |
| (b) 이득 ±1.5 dB 제한 | 3.0266 | 3.0193 | 3.0339 |

- half a에서 현재 설정이 가장 높아 그대로 둔다. 차이는 모두 0.002 이내로 사실상 효과 없음.
- 파일별 점수 `runs/score/loudnorm_{current,a_full,b_clip1.5}.txt` (manifest 순서).

## 3회차 3단계: 약한 잡음 조건 보강 학습 (12/5)

`mpsenet_gen`에서 gen_initft 레시피로 이어 학습(`scripts/run_gen.sh s3_*`). s3_ctrl은 이어 학습만(대조군), s3_cb는 합성 유색 잡음 15%
(분홍·갈색·청색·대역 통과 백색, 50% 느린 진폭 변조, `--colored-noise-prob`) + 학습 잡음 범주 균형(빈도^-0.5, `--noise-balance-power`),
seed 11·12. 범주 균형은 계획의 "빈도 역수"를 완화했다(역수면 3개짜리 범주가 264개짜리보다 88배 자주 뽑힘).
- 운영: 1차 시도는 세션 종료로, 2차는 00:42 PESQ 작업 프로세스가 외부 요인으로 동시에 죽어 중단(→ `RobustPool`로 풀 재생성).
  3차는 03:47 epoch 6 도중 내가 평가를 일찍 띄워(GPU 충돌) CUDA 오류로 세 학습이 함께 죽었다. 그래서 **epoch 5 EMA로 평가**했다.
- 확인셋 "col": val-OOD clean 328개 + 학습과 다른 seed(2026)의 합성 유색 잡음, SNR 0/5/10/15. 합성 잡음이라 학습 분포와 같은 계열(낙관적).

| 모델 (TTA8 + PCS 0.4) | val-OOD | babble / ESC-50 / DEMAND | col 확인셋 |
| --- | --- | --- | --- |
| mpsenet_gen (기준) | 3.0272 | 2.742 / 3.416 / 3.020 | 3.2626 |
| s3_ctrl ep03 | 3.0327 | 2.745 / 3.429 / 3.021 | 3.3259 |
| **s3_ctrl ep05** | **3.0436** | 2.769 / 3.425 / 3.030 | 3.2934 |
| s3_cb seed 평균 ep03 | 3.0376 | 2.756 / 3.429 / 3.022 | 3.3457 |
| s3_cb_s1 ep05 | 3.0412 | 2.758 / 3.440 / 3.021 | 3.3425 |
| s3_cb_s2 ep05 | 3.0407 | 2.752 / 3.445 / 3.023 | 3.3525 |
| **s3_cb seed 평균 ep05** | 3.0413 | 2.756 / 3.441 / 3.023 | **3.3478** |

| 비교 (B − A, 쌍대 부트스트랩) | val-OOD 전체 | val-OOD half b | col |
| --- | --- | --- | --- |
| ctrl5 − gen | +0.0164 [+0.0115, +0.0222] | +0.0186 [+0.0108, +0.0284] | +0.0308 [+0.0204, +0.0423] |
| cbavg5 − gen | +0.0141 [+0.0080, +0.0217] | +0.0155 [+0.0076, +0.0257] | +0.0852 [+0.0569, +0.1172] |
| cbavg5 − ctrl5 | −0.0023 [−0.0071, +0.0039] | −0.0031 [−0.0083, +0.0027] | +0.0544 [+0.0343, +0.0772] |

- cb − ctrl 출처별(val-OOD): ESC-50 +0.0169 [+0.0040, +0.0360], DEMAND −0.0070 [−0.0109, −0.0032], babble −0.0132 [−0.0190, −0.0079].
- 이어 학습 자체가 +0.016(하한 > 0). 새 잡음은 val-OOD 합계로는 대조군과 구분 안 되고, 정상 광대역에서 +0.054, 대신 babble·DEMAND를 조금 잃는다.
- 사전 기준(학습 실험 +0.03, 하한 > 0)은 둘 다 미달. epoch 3보다 5가 val-OOD에서 낫다.
- seed 2개의 가중치 평균은 단독과 거의 같다(3.0413 vs 3.0412 / 3.0407).
- 파일별 점수 `runs/score/s3_<이름>_{ood,col}.csv`.

## 3회차 5단계: 최종 재학습 `mpsenet_v3` (12/5)

사용자 결정(12/5): 3단계의 새 잡음 레시피 채택(사전 기준 +0.03은 미달이었으나 정상 광대역 보강을 이유로 채택).
`scripts/run_gen.sh s3_final`: 2차 제출 `mpsenet_gen_all`에서 시작, 학습셋 전체 + 검증셋(1,460쌍), 유색 잡음 15% + 범주 균형(빈도^-0.5),
5 epoch 고정(3단계가 ep05 평가), 마지막 EMA → `weights/mpsenet_v3.pt`. epoch당 약 15분(단독), 05:37 종료.

| 모델 (TTA8 + PCS 0.4) | val-OOD (낙관적) | babble / ESC-50 / DEMAND | col 확인셋 |
| --- | --- | --- | --- |
| mpsenet_gen_all (2차 제출) | 3.0425 | 2.758 / 3.417 / 3.048 | 3.3285 |
| **mpsenet_v3** | **3.0706** | 2.789 / 3.465 / 3.053 | **3.3650** |

- v3 − gen_all: val-OOD +0.0281 [+0.0203, +0.0375] (babble +0.031, ESC +0.048, DEMAND +0.005, 모두 하한 > 0), col +0.0365 [+0.0257, +0.0515].
- 두 모델 모두 검증 음성을 학습해 val-OOD가 낙관적이다. 공정한 이득 추정은 3단계의 +0.014(val-OOD), +0.085(col).
- 학습 로그 val-OOD(1회): ep1 2.9964 → ep2 3.0000 → ep3 3.0104 → ep5 3.0133.
- 12/6 PostNet 확장 시험(모두 기각, pn12 val-OOD +0.370 유지): PostNet 뒤 PCS 재조정(0.4가 최선, 0.5와 +0.0008), 채널 64+코사인(+0.359), 2단 PostNet(held-out +0.0001에서 중단), 외부 혼합 12,000개로 채널 32(+0.369)·64(+0.367) 재학습, 4개 PostNet 이득 로그평균 앙상블(held-out −0.002, val-OOD +0.007로 엇갈림). 혼합을 늘리면 2~3 epoch 뒤 학습 손실은 계속 줄어도 실제 PESQ가 급락: torch-pesq 대리 손실과 실제 PESQ의 차이를 파고드는 것이 한계로 보임.
- 12/6 융합망+PostNet 공동 미세조정 채택(`runs/session_1206/joint.py`): 외부 혼합 11,700개, PESQ 손실, lr 1e-4, 150 step마다 held-out 300개 실제 PESQ로 선택(세 겹·제출용 모두 step 300, 이후 하락). val-OOD 3겹 교차 평가 3.5884 → 3.5994 (+0.0110 [+0.0072, +0.0146]; DEMAND +0.013, ESC-50 +0.004, Zeroth-test +0.015). 제출 경로 val-OOD 3.6019 vs pn12 3.6029 (−0.0009 [−0.0056, +0.0038]) — 원래 융합망이 val-OOD로 학습돼 비공정, 교차 평가로 판단.
- 12/8 4회차로 진행한 위 결과(`mpsenet_v5_fusion_lt4_joint`)를 3차 제출로 확정. 이전 3차 후보 `mpsenet_v3`(옛 `submission-3` 태그, 커밋 0236488)는 교체. CPU 자체검증 4,742초(파일당 28.9초), 형식 통과, 검증 3.8939(참고값).
