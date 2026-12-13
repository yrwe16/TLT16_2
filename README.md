# TLT16 · 신호 및 시스템 2차 챌린지: 딥러닝 음성 잡음 제거

잡음 섞인 16 kHz 모노 음성(noisy)에서 배경 잡음을 줄이는 딥러닝 모델입니다.
`input/`의 모든 WAV를 처리해 `output/`에 **같은 파일명, 16 kHz 모노, 같은 표본 수**로 저장합니다.

## 제출 정보

| 항목 | 값 |
| :--- | :--- |
| 팀명 | 저희가왜마지막이조 |
| 제출 회차 | 4차 (1차: 태그 `submission-1`, 히든 테스트 3.0643 / 2차: 태그 `submission-2` / 3차: 태그 `submission-3`, 히든 테스트 3.7054) |
| 제출 버전 | git 태그 `submission-4` (`git checkout submission-4`) |
| 실행 | `pip install -r requirements.txt` 후 `python infer.py` (자세한 내용은 1·2절) |

## 현재 제출 모델 (4차, `e5_fusion`)

모델 구조와 추론 순서(MP-SENet TTA 8회 + TF-Locoformer TTA 4회 → 융합망 → PostNet → PCS 0.4)는 3차와 같고 **가중치만 바뀌었습니다.**
TF-Locoformer를 우리 학습 데이터로 미세조정하고, MP-SENet·융합망·PostNet을 **최종 출력의 PESQ 손실로 한꺼번에** 학습한 뒤, 새 외부 데이터 6종으로 더 학습했습니다.

| 항목 | 값 |
| :--- | :--- |
| 설정과 가중치 | `weights/e5_fusion.json` → `mpsenet_e5.pt`, `loco_v5data.pt`, `fusion_e5.pt`, `postnet_e5.pt` (Git LFS) |
| 1단계: TF-Locoformer 미세조정 | 공개 DNS 가중치에서 `mpsenet_v5`와 같은 데이터로 6 epoch(`finetune_tflocoformer.py`). 융합망과 PostNet도 새 출력에 맞춰 다시 학습. 3차 대비 독립 평가셋 +0.021 [95% CI +0.012, +0.030] |
| 2단계: 전체 PESQ 학습 | 1단계에서 이어 MP-SENet(lr 3e-5)·융합망·PostNet(lr 1e-4)을 함께 학습, TF-Locoformer는 고정. 손실은 미분 가능한 PESQ 손실 + MP-SENet 출력의 압축 복소 MSE(1.0). 외부 혼합 11,700개, held-out 300개의 실제 PESQ로 step 1100 선택. 1단계 대비 독립 평가셋 +0.038 [+0.035, +0.041] |
| 3단계: 외부 데이터 확장 | 2단계에서 같은 손실로 6시간(13,576 step, 매 step 새 혼합, SNR −2~17 dB) 추가 학습. 잡음은 CochlScene 30%·VocalSound 25%·CHiME-3 배경 15%·MIMII DG 15%·기존 외부 잡음 15%, 음성은 FLEURS-R 한국어 40%·LibriTTS-R 40%·Zeroth 20%. 새·기존 held-out 혼합 600개의 실제 PESQ 평균으로 step 9111 선택. 2단계 대비 독립 평가셋 +0.025 [+0.021, +0.030] |
| 데이터 분리 | 2·3단계는 검증셋 clean과 val-OOD 예약 잡음을 쓰지 않음. 새 잡음은 학습·검증·평가 잡음과 파형 상관을 검사했고, 독립 평가셋 잡음 하나와 0.9를 넘게 비슷한 VocalSound 화자 1명은 제외(`experiments/DATA_SOURCES.md`) |
| CPU 추론 | 파일당 약 25.8초(검증 164개 4,236초, 12스레드). 테스트 483개 약 3시간 30분. 형식 검사 통과, 검증 PESQ-WB 3.9540(3차 3.8939, 검증셋을 학습해 참고값) |

제출 설정 그대로 잰 PESQ-WB입니다(파일별 짝지은 부트스트랩 95% CI).

| 평가셋 | 3차 | 4차 | 차이 |
| :--- | :--- | :--- | :--- |
| 독립 평가셋 1,280개(LibriSpeech test-clean·Zeroth test 화자, 본 잡음과 미지 잡음 반씩) | 3.8705 | **3.9545** | +0.084 [+0.076, +0.093] |
| val-OOD 328개(미지 잡음) | 3.6019 | **3.6871** | +0.085 [+0.072, +0.099] |
| val-seen 328개(학습셋 잡음 × 검증 clean) | 3.9120 | **3.9574** | +0.045 [+0.037, +0.053] |

val-OOD는 융합망의 첫 학습에 쓰인 셋이라 점수 자체는 낙관적입니다. 3차처럼 PESQ만 최적화하므로 SNR은 입력보다 낮아집니다(검증 9.63 → 1.13 dB). 기록은 `experiments/RESULTS.md`의 12/11~12/13 항목에 있습니다.

## 3차 제출 모델 (`mpsenet_v5_fusion_lt4_joint`, 태그 `submission-3`)

`mpsenet_v3`(이전 3차 후보) MP-SENet에 **구조가 다른 사전학습 모델 TF-Locoformer**를 섞었습니다. 같은 구조끼리의 앙상블·모델 수프는 효과가 없었지만(+0.001), 구조가 다른 모델은 서로 다른 곳에서 틀리므로 섞으면 오류가 줄어듭니다.

| 항목 | 값 |
| :--- | :--- |
| 주 모델 | `weights/mpsenet_v5.pt`, TTA 8회. `mpsenet_v3` 학습(`s3_final`)과 같은 레시피에 **외부 잡음 FSD50K**(eval 분할 5,695클립, 사람 목소리·음악·ESC-50 출처·NOISEX 제외, 학습 잡음과 파형 일치 0건)를 비중 0.35로 추가해 `mpsenet_gen_all`에서 5 epoch 학습(`scripts/run_gen.sh s4_final`) |
| FSD50K 효과 | 검증셋을 학습하지 않은 공정 비교(`s4_fsd` vs `s3_cb_s1`, ep05): val-OOD +0.0076 [95% CI +0.0036, +0.0118], 주로 ESC-50 +0.019. 최종 설정에서는 이전판 `mpsenet_v4_fusion`(주 모델 v3) 3.2406 대비 3.2412로 구분되지 않음(+0.0005 [−0.0017, +0.0028]) |
| 혼합 모델 | **TF-Locoformer** (Saijo et al., IWAENC 2024, MERL). DNS-Interspeech2020으로 학습된 공개 가중치를 미세조정 없이 사용, TTA 4회(시프트 0·64 샘플 × 입력 극성 반전; 반전 2회만 쓴 판보다 val-OOD +0.0032 [+0.0009, +0.0055], 교차 평가 +0.0043). 코드 `src/tf_locoformer/`(원본 그대로), 래퍼 `src/tflocoformer.py`, 가중치 `weights/tflocoformer_dns.pt` (Git LFS). 코드·가중치 모두 Apache-2.0 |
| 섞는 방법 | TF-Locoformer 출력 크기를 MP-SENet 출력에 맞춘 뒤 **STFT 크기 영역**에서 `0.6·|MP-SENet| + 0.4·|TF-Locoformer|`(위상은 복소 가중합의 위상), 그다음 PCS 0.4. 설정 `weights/mpsenet_v4_mag_lt2.json`의 `"blend"`, `"blend_domain": "mag"` |
| 학습형 융합망 | 위 고정 비율 0.4 대신 **STFT 칸마다 비율을 정하는 작은 CNN**(`src/fusion.py`, 약 5천 파라미터, `weights/fusion_v5_lt4.pt`). 입력은 두 출력과 noisy의 STFT 크기(정답 미사용), 손실은 PESQ 손실. v5 TTA8 출력과 TF-Locoformer TTA4 출력으로 val-OOD 328쌍에서 학습(`scripts/train_fusion.py`). 설정 `weights/mpsenet_v5_fusion_lt4.json`의 `"fusion"` |
| 비율 선택 | val-OOD를 고정 seed로 반씩 나눠, 앞 절반에서 0.1~0.7 중 0.4를 고르고 뒤 절반에서 확인 |
| 잔차형 PostNet | 융합 스펙트럼에 **칸별 이득(±12 dB)을 곱하는 CNN**(`src/fusion.py` PostNet, `weights/postnet_v5_lt4_12db.pt`, PCS 앞). 입력은 두 출력·noisy·융합 출력의 STFT 크기(정답 미사용). 외부 새 혼합 3,000개(Zeroth clean + FSD50K·ESC-50 1~4·DEMAND 13곳·babble)로만 PESQ 손실 학습, val-OOD는 평가에만 씀(`runs/session_1206/postnet.py`). val-OOD 교차 평가 융합 3.2158 → **3.5860**(+0.3702 [+0.3459, +0.3945]), 제출 경로 재현 3.2444 → **3.6029**. PESQ만 최적화하므로 SI-SDR은 약 13 dB 떨어짐(음색을 PESQ에 유리하게 바꿈, 팀 결정). 설정 `"postnet"` |
| 공동 미세조정 | 융합망 + PostNet을 외부 혼합 11,700개에 PESQ 손실로 함께 미세조정(lr 1e-4), 150 step마다 외부 held-out 300개의 실제 PESQ로 step 300 선택(`runs/session_1206/joint.py`, `weights/fusion_v5_lt4_joint.pt`, `weights/postnet_v5_lt4_joint.pt`). val-OOD 3겹 교차 평가(겹별 융합망에서 같은 절차, 세 겹 모두 step 300) 3.5884 → **3.5994**(+0.0110 [+0.0072, +0.0146]). 제출 경로 val-OOD는 3.6019(pn12 3.6029와 −0.0009 [−0.0056, +0.0038]): 원래 융합망이 val-OOD로 학습돼 이 값은 원래 망에 유리하므로 교차 평가로 판단 |
| **val-OOD PESQ-WB** | 고정 비율(`mpsenet_v4_mag_lt2`) **3.1888** (`mpsenet_v3` 3.0706, 파형 혼합판 3.1751보다 뒤 절반 +0.0133 [95% CI +0.0100, +0.0169]). 융합망은 val-OOD로 학습했으므로 **잡음이 겹치지 않게 나눈 3겹 교차 평가**로 잼: 3.2131, 고정 비율보다 +0.0243 [+0.0152, +0.0348], 세 겹 모두 하한>0. 검증 음성을 학습한 3차 모델이라 낙관적인 값 |
| 공정 비교 | 검증셋을 학습하지 않은 `mpsenet_gen`에 같은 방법: 3.0272 → 3.1496 (+0.122, 뒤 절반 +0.127). 잡음 출처별로는 DNS 학습 잡음에 없는 babble에서 가장 크게 오름(+0.13) |
| 시도했지만 쓰지 않은 것 | MossFormerGAN(공개 가중치) 추가: 2개 혼합 +0.006, TF-Locoformer와 3개 혼합은 오히려 −0.012. 주파수 대역별 혼합 비율 +0.002(유의하지 않음). PCS 강도 0~0.7 재선정: 0.4 유지. TF-Locoformer 미세조정: 단독 +0.10이지만 혼합 −0.019(두 모델이 비슷해짐). ZipEnhancer(Apache-2.0) 세 번째 모델: 단독 2.67, 혼합 하락. 12/6(CPU 시간 제한 없음 확인 후): TF-Locoformer TTA 8회는 4회와 같음(+0.0001), MP-SENet TTA 16회 효과 없음, PCS 강도 0.3~0.7 재선정에서 0.4 유지, MossFormerGAN·SEMamba(MIT, `ckpts/vd.pth`, Mamba 블록을 순수 PyTorch로 재구현해 이식, 단독 2.70)를 융합망 세 번째 입력으로 넣어도 구분 안 됨 |
| CPU 추론 | 파일당 약 28.9초(검증 164개 4,742초, 융합망·PostNet 추가분은 무시할 수준; Loco TTA 2판 20.3초, `mpsenet_v3` 11.4초). 테스트 483개 약 3.9시간. 형식 검사 통과, 검증 PESQ-WB 3.8939(pn12판 3.8881, PostNet 전 3.5978, Loco TTA 2판 3.5963, v3 융합판 3.5927, `mpsenet_v3` 3.5247, 검증셋을 학습해 참고값) |

기록은 `experiments/RESULTS.md`의 "3회차 1단계-B" 절과 12/5~12/6 4차 로드맵 2단계 항목.

## 이전 3차 후보 (`mpsenet_v3`, 3차 제출로 교체됨)

2차 모델에서 이어 학습하면서 **정상 광대역 잡음**(기계음·바람·조종석처럼 꾸준한 잡음)을 보강했습니다. 다른 조들이 히든 테스트에서 가장 약한 조건으로 꼽은 잡음입니다.
모델 구조, TTA, PCS, 실행 방법은 2차와 같고 가중치만 바뀌었습니다.

| 항목 | 값 |
| :--- | :--- |
| 시작 가중치 | 2차 제출 `mpsenet_gen_all` |
| 추가 학습 | 5 epoch(미리 고정), 학습셋 전체 + 검증셋. 2차 레시피에 **합성 유색 잡음 15%**(분홍·갈색·청색·무작위 대역 통과 백색, 절반은 느린 진폭 변조)와 **잡음 범주 균형**(학습 잡음을 범주 빈도^-0.5 가중치로 뽑음)을 더함 |
| 가중치 | 마지막 EMA. `weights/mpsenet_v3.pt` (Git LFS), 설정 `weights/mpsenet_v3.json` (TTA 8회 + PCS 0.4) |
| **val-OOD PESQ-WB** | **3.0706** (2차 3.0425, 차이 +0.028 [95% CI +0.020, +0.038]). 둘 다 검증 음성을 학습해 낙관적인 값 |
| 공정 비교 | 검증셋을 학습하지 않은 조건(`mpsenet_gen`에서 같은 레시피, seed 2개 평균): val-OOD +0.014 [+0.008, +0.022], 정상 광대역 확인셋 +0.085. 이어 학습만 한 대조군 대비 val-OOD는 차이 없음(−0.002), 정상 광대역은 +0.054 |
| 시도했지만 쓰지 않은 것 | MossFormerGAN(공개 가중치) 출력 앙상블: CPU 시간 안에서 +0.004로 기준 미달. 입력 음량 정규화: MP-SENet이 내부에서 음량을 맞춰 효과 없음 |
| CPU 추론 | 파일당 약 11.4초(검증 164개 1,873초, TTA 8회). 형식 검사 통과 |

기록은 `experiments/RESULTS.md`의 "3회차" 절.

## 2차 제출 모델 (`mpsenet_gen_all`, 태그 `submission-2`)

1차 결과(히든 3.0643)가 검증 점수(3.51)보다 크게 낮았습니다. 검증셋 잡음의 87%가 학습셋과 겹쳐, 검증 점수가 처음 듣는 잡음에 대한 성능을 재지 못했기 때문입니다.
2차는 **처음 듣는 잡음에 대한 일반화**를 목표로 다시 학습했습니다.

| 항목 | 값 |
| :--- | :--- |
| 모델 | **MP-SENet** (Lu et al., 2023, MIT License): 크기·위상을 함께 복원하는 STFT 기반 모델, 2,263,372 파라미터 |
| 시작 가중치 | 1차의 `ft_ext_pesqloss` (아래 단계별 표의 PESQ 손실 단계) |
| 학습 데이터 | 학습셋 1,296쌍 + 검증셋 164쌍(조교 허용) + Zeroth Korean clean 음성 80명 + **외부 잡음**: Zeroth 화자 25명으로 합성한 babble, ESC-50 fold 1~4, DEMAND 13개 환경 (`experiments/DATA_SOURCES.md`). val-OOD용 예약 잡음은 학습하지 않음 |
| 학습 기법 | 잡음 증강(속도·EQ·두 번째 잡음·음량 변화), 시작 가중치 쪽으로 당기는 L2-SP 1e-3, PESQ 손실 0.1, EMA 0.999 |
| 가중치 | 미리 정한 6 epoch의 마지막 EMA 가중치(조기 종료 없음). `weights/mpsenet_gen_all.pt` (Git LFS), 설정 `weights/mpsenet_gen_all.json` |
| 테스트 시 증강(TTA) | 입력을 0·25·50·75 표본 늦춘 것 × 부호 반전 여부, 8회 복원해 시간축을 되돌려 평균 |
| 후처리 | PCS(Perceptual Contrast Stretching), 강도 alpha 0.4 (`src/pcs.py`, val-OOD로 다시 고름) |
| **val-OOD PESQ-WB** | **3.0425** (1차 모델 2.8542). 학습에 전혀 쓰지 않은 잡음(합성 babble·ESC-50 fold 5·DEMAND 4개 환경) × 검증 clean 328쌍, TTA+PCS 포함. 검증 음성을 학습했으므로 낙관적인 값이고, 검증셋을 빼고 같은 레시피로 학습한 모델은 3.0267 |
| 기존 검증 PESQ-WB | 검증셋을 학습해 의미 없음. 검증셋을 학습하지 않은 `mpsenet_gen`은 3.4967 (TTA+PCS) |
| 선택 기준 | 레시피는 학습에서 뺀 잡음 코드 15개로 만든 val-unseen으로 정하고(`mpsenet_gen`), 마지막에 그 코드와 검증셋까지 넣어 같은 레시피로 다시 학습했습니다. 기록은 `experiments/RESULTS.md` 5~8단계 |
| CPU 추론 | 파일당 약 11.7초(12스레드, TTA 8회). TTA를 끄면 1.45초, val-OOD 3.0055 |

### 2차 실험 요약 (val-OOD, 1회 복원)

| 모델 | val-OOD |
| :--- | :--- |
| MP-SENet 공개 DNS 가중치 | 2.7116 |
| 1차 제출 `mpsenet_trval` | 2.7988 |
| 1차 모델과 공개 가중치 보간(WiSE-FT, 0.3:0.7) | 2.9046 |
| 공개 가중치에서 외부 잡음으로 다시 학습(`gen_base`) | 2.9216 |
| 같은 레시피, 외부 잡음 없이 | 2.8181 |
| 같은 레시피, PESQ 손실 없이 | 2.8017 |
| 1차 `ft_ext_pesqloss`에서 외부 잡음으로 이어 학습 (`mpsenet_gen`) | 2.9613 (TTA+PCS 3.0272) |
| 같은 레시피, held-out 잡음 코드 포함 (`final_heldin`) | 2.9634 (TTA+PCS 3.0267) |
| 모델 수프(같은 레시피 seed·LR 다른 재료 5개, 탐욕적) | 2.9635 (TTA+PCS 3.0280), 이득 없어 미채택 |
| **같은 레시피, held-out 코드 + 검증셋 포함 (`mpsenet_gen_all`, 제출)** | **2.9822** (TTA+PCS 3.0425, 검증 음성을 학습해 낙관적) |

## 1차 제출 모델 (`mpsenet_trval`, 태그 `submission-1`)

| 항목 | 값 |
| :--- | :--- |
| 학습 데이터 | 학습셋 1,296쌍 + 검증셋 164쌍(조교 허용) + Zeroth Korean clean 음성 |
| 가중치 평균 | 마지막 학습의 8~18 epoch EMA 가중치 11개를 같은 비율로 평균(`average_checkpoints.py`) |
| 가중치 | `weights/mpsenet_trval.pt`, 설정 `weights/mpsenet_trval.json` (TTA 8회 + PCS 0.3) |
| 검증 PESQ-WB | 3.5098 (검증셋을 학습하기 전 같은 방법 `mpsenet_final`로 잰 점수), 히든 테스트 3.0643 |

### 단계별 검증 점수

| 단계 | 검증 PESQ-WB |
| :--- | :--- |
| 잡음 입력 | 1.3947 |
| 예제 MaskCNN 기준선 | 1.7255 |
| MP-SENet 공개 DNS 가중치, 학습 없이 | 3.1757 |
| + 우리 학습셋으로 미세조정(동적 리믹싱 0.5, PESQ 판별기 0.05) | 3.2936 |
| + Zeroth Korean clean 음성(46.5시간)에 우리 학습셋 잡음을 섞어 추가 학습 | 3.3356 |
| + 미분 가능한 PESQ 손실(0.1)로 추가 학습 | 3.4529 |
| + PCS 후처리 (alpha 0.3) | 3.4824 |
| + 테스트 시 증강(TTA 8회) | 3.5072 |
| **+ EMA로 이어 학습, 8~18 epoch EMA 가중치 평균** (`mpsenet_final`) | **3.5098** |
| 6단계: 같은 방법을 학습셋 + 검증셋으로 다시 학습 (`mpsenet_trval`, 1차 제출) | 3.5640 (검증셋을 학습했으므로 참고값) |

6단계 점검: 두 모델이 모두 학습한 학습셋 400개(1회 복원 + PCS)에서 `mpsenet_final` 3.6405, `mpsenet_trval` 3.6397, 출력 크기도 같아 검증셋 추가로 나빠진 곳은 없습니다. 테스트셋에서 나아졌는지는 잴 수 없습니다(학습 데이터 약 13% 증가).

미세조정 ablation: 학습셋만 3.2799, +동적 리믹싱 3.2857, +PESQ 판별기 3.2936.

시도했지만 쓰지 않은 것: SI-SDR 손실 0.01(개선 없음), 3개 모델 앙상블+TTA(3.5110, +0.001에 추론 시간 3배).
TTA만의 효과(PCS 0.3 기준): 부호 반전 2회 3.4959, shift 4회 3.4960, shift 4 × 부호 2 = 8회 3.5072.

## 1. 실행 환경

- 학습: Windows 11, NVIDIA RTX 4090, Python 3.12, PyTorch 2.15.0+cu132
- 추론: **GPU가 없으면 자동으로 CPU에서 실행**됩니다. CPU 추론도 GPU와 같은 점수를 확인했습니다.

### 설치 (추론만)

```bash
git lfs install                       # 처음 한 번
git clone https://github.com/yrwe16/TLT16_2.git
cd TLT16_2
git lfs pull                          # 가중치(*.pt) 실제 파일 받기
python -m venv .venv                  # Python 3.12 권장
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt       # torch 2.15.0(CPU), numpy 2.5.5, soundfile 0.14.0
# GPU(CUDA 13.2)로 돌리려면 torch만 다시 설치:
# pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
```

추론은 `torch`, `numpy`, `soundfile`과 TF-Locoformer용 `rotary-embedding-torch`, `einops`, `packaging`만 씁니다. `weights/*.pt`가 수백 바이트짜리 텍스트라면 LFS 파일을 아직 받지 않은 것이니 `git lfs pull`을 실행하세요.

### 설치 (학습·평가까지)

```bash
pip install -r requirements-train.txt   # + pandas 3.1.1, pesq 0.0.4
# 또는 conda: conda env create -f environment.yml && conda activate denoise
```

`pesq`는 PyPI에 소스만 있어 Windows에서는 C 컴파일러가 필요합니다. 설치가 안 되면 `conda install -c conda-forge pesq=0.0.4`를 쓰세요.

### 추론 시간 (테스트 483개 기준 추정)

| 장치 | 파일당 | 483개 |
| :--- | :--- | :--- |
| CPU (12스레드, 측정) | 약 25.8초 | 약 3시간 30분 |
| GPU (RTX 4090, 측정) | 약 0.53초 | 약 4분 20초 |

TTA(8회 복원)와 TF-Locoformer 혼합 때문에 CPU에서 오래 걸립니다. 진행 상황은 50개마다 출력됩니다.

## 2. 추론 (제출 형식)

```bash
python infer.py
```

- 기본 경로: 입력 `./input/`, 출력 `./output/`, 설정 `./weights/e5_fusion.json`
- 다른 경로: `python infer.py --input <입력 폴더> --output <출력 폴더> --device cpu`
- noisy 입력과 저장된 가중치만 사용하며, 추가 다운로드가 없습니다. 파일마다 하나씩(batch 1) 처리합니다.
- 설정 JSON의 `"tta"`를 지우면 1회 복원으로 8배 빨라집니다. `"weights"`를 목록으로 쓰면 여러 가중치의 출력을 평균합니다. `"blend"`는 구조가 다른 모델을 주어진 비율로 섞습니다. 3차 제출 모델은 `--config weights/mpsenet_v5_fusion_lt4_joint.json`, 공동 미세조정 전 PostNet판은 `--config weights/mpsenet_v5_fusion_lt4_pn12.json`, PostNet 없는 판은 `--config weights/mpsenet_v5_fusion_lt4.json`, TF-Locoformer TTA 2회판은 `--config weights/mpsenet_v5_fusion.json`, 주 모델 v3 융합판은 `--config weights/mpsenet_v4_fusion.json`, 융합망 없는 고정 비율판은 `--config weights/mpsenet_v4_mag_lt2.json`, 파형 혼합판은 `--config weights/mpsenet_v4.json`, 이전 3차 후보는 `--config weights/mpsenet_v3.json`.
- 처리 후 **파일명 일치, 누락/추가 WAV, 16 kHz 모노, 표본 수, NaN/Inf**를 자동 검사합니다. 하나라도 어긋나면 오류 목록을 출력하고 종료 코드 1로 끝납니다.
- `output/`에 입력에 없는 이전 WAV가 남아 있으면 실행을 멈춥니다. 지운 뒤 다시 실행하세요.
- 1차 제출 모델은 `--config weights/mpsenet_trval.json`, 검증셋을 학습하지 않은 1차 방법은 `--config weights/mpsenet_final.json`.
- 예제 기준선으로 돌리려면 `--config weights/mask_cnn_baseline.json`.

## 3. 검증셋 자체 검증

```bash
python selftest_validation.py --data-root <배포 데이터 폴더> --config weights/mpsenet_final.json   # 검증셋을 학습하지 않은 모델
python evaluate.py --model mpsenet --ckpt weights/mpsenet_final.pt --by-noise   # PCS·TTA 없이 모델만
```

기본 설정(`e5_fusion`)의 MP-SENet은 검증셋을 학습했으므로 이 점수는 형식 검사용 참고값이고, 처음 듣는 잡음 성능은 val-OOD(`scripts/score_submission.py`)로 봅니다.

`selftest_validation.py`는 검증 noisy 164개를 임시 `input/`에 복사하고 `infer.py`를 실행한 뒤, 저장된 `output/` WAV를 clean과 비교해 평균 PESQ-WB·SNR과 잡음 종류별 점수를 출력합니다.

## 4. 학습

### 4.1 외부 데이터 준비

1. MP-SENet 원본 코드와 공개 가중치: <https://github.com/yxlu-0102/MP-SENet> 를 `external/MP-SENet/`에 클론(`best_ckpt/g_best_dns` 사용).
2. Zeroth Korean(OpenSLR 40, CC BY 4.0): <https://www.openslr.org/40/> 의 `zeroth_korean.tar.gz`(10.3 GB)를 `external/zeroth/`에 풀기.
3. 2초 구간 캐시 만들기: `python build_ext_speech.py --src external/zeroth --name zeroth` → `cache/zeroth_32000.npy`

### 4.2 미세조정

```bash
# 1) 공개 DNS 가중치 → 우리 학습셋 (동적 리믹싱 + PESQ 판별기)
python finetune_mpsenet.py --run-name ft_dns_remix_disc --epochs 30 --remix-prob 0.5 --metric-weight 0.05
# 2) + Zeroth 외부 음성
python finetune_mpsenet.py --run-name ft_ext_zeroth --init runs/ft_dns_remix_disc/g_best --epochs 30 \
    --steps-per-epoch 1000 --ext-speech cache/zeroth_32000.npy --ext-prob 0.5 --remix-prob 0.5 \
    --metric-weight 0.05 --patience 6
# 3) + 미분 가능한 PESQ 손실 (best epoch 19)
python finetune_mpsenet.py --run-name ft_ext_pesqloss --init runs/ft_ext_zeroth/g_best --epochs 20 \
    --steps-per-epoch 1000 --lr 4e-5 --lr-decay 0.985 --ext-speech cache/zeroth_32000.npy --ext-prob 0.5 \
    --remix-prob 0.5 --metric-weight 0.05 --pesq-loss-weight 0.1 --patience 10
# 4) EMA로 이어 학습, epoch마다 저장 (18 epoch에서 조기 종료)
python finetune_mpsenet.py --run-name ft_pesq_ema --init runs/ft_ext_pesqloss/g_best --epochs 20 \
    --steps-per-epoch 1000 --lr 3e-5 --lr-decay 0.985 --ext-speech cache/zeroth_32000.npy --ext-prob 0.5 \
    --remix-prob 0.5 --metric-weight 0.05 --pesq-loss-weight 0.1 --ema-decay 0.999 --save-every-epoch --patience 10
# 5) 검증용 가중치: 8~18 epoch EMA 가중치 평균 (검증 3.5098)
python average_checkpoints.py --out weights/mpsenet_final.pt runs/ft_pesq_ema/g_ep{08..18}_ema
# 6) 제출 가중치: 4)와 같은 설정으로 학습셋 + 검증셋 학습, 18 epoch 고정(조기 종료 없음), 같은 구간 평균
python finetune_mpsenet.py --run-name final_trval --init runs/ft_ext_pesqloss/g_best --epochs 18 \
    --steps-per-epoch 1000 --lr 3e-5 --lr-decay 0.985 --ext-speech cache/zeroth_32000.npy --ext-prob 0.5 \
    --remix-prob 0.5 --metric-weight 0.05 --pesq-loss-weight 0.1 --ema-decay 0.999 --save-every-epoch \
    --train-on-validation --patience 100
python average_checkpoints.py --out weights/mpsenet_trval.pt runs/final_trval/g_ep{08..18}_ema
```

2차(잡음 일반화) 재현:

```bash
python scripts/make_splits.py                 # held-out 잡음 코드 15개, data/val_unseen
python scripts/make_val_ood.py                # data/val_ood (예약 잡음, 학습 금지)
python scripts/build_ext_noise.py babble esc50 demand
python build_ext_speech.py --src external/zeroth --name zeroth80 --speakers splits/zeroth_clean_speakers.txt
bash scripts/run_gen.sh gen_initft            # 6 epoch에서 조기 종료
python scripts/interpolate_weights.py --ft runs/gen_initft/g_ep06_ema --alpha 1.0 --out weights/mpsenet_gen.pt
bash scripts/run_gen.sh final_all              # 최종: held-out 코드 + 검증셋 포함, 6 epoch 고정
cp runs/final_all/g_ep06_ema weights/mpsenet_gen_all.pt
bash scripts/run_gen.sh s3_ctrl s3_cb_s1 s3_cb_s2   # 3차 3단계: 이어 학습 대조군 + 유색 잡음·범주 균형 seed 2개 (mpsenet_gen에서)
bash scripts/run_gen.sh s3_final             # mpsenet_v3: mpsenet_gen_all에서 5 epoch, 학습셋 전체 + 검증셋
cp runs/s3_final/g_ep05_ema weights/mpsenet_v3.pt
```

결과는 `runs/<실험 이름>/`에 저장됩니다(`g_best`, `history.csv`, `summary.json`, `train.log`). 제출할 가중치는 `weights/`로 복사하고 같은 이름의 `.json` 설정을 함께 둡니다.

| 설정 | 값 |
| :--- | :--- |
| 시작 가중치 | MP-SENet 공개 DNS 가중치(`g_best_dns`) |
| STFT | `n_fft` 400, `hop` 100, 크기 0.3 압축, 입력 RMS 정규화 |
| 손실 | 크기 MSE 0.9, anti-wrapping 위상 0.3, 복소 MSE 0.1, 일관성 0.1, 시간 L1 0.2, PESQ 판별기 0.05 |
| 최적화 | AdamW lr 5e-5, betas (0.8, 0.99), epoch마다 ×0.98, batch 4, 2초 구간 |
| 동적 리믹싱 | 학습셋 잡음(noisy − clean)을 다른 clean에 SNR U[−5, 20] dB로 섞음, 시간 뒤집기. 1~5) 단계에서는 검증셋을 쓰지 않고, 6) 제출 학습에서만 검증셋 쌍도 포함 |
| 외부 음성 | 샘플마다 50% 확률로 Zeroth clean + 학습셋 잡음 |
| 종료 | 검증 PESQ-WB가 6~8 epoch 동안 개선되지 않으면 조기 종료(6) 제출 학습은 18 epoch 고정) |
| seed | 1234 |

`--train-on-validation`은 검증셋을 학습 데이터에 더합니다(이때 epoch마다 찍히는 검증 점수는 학습 데이터로 잰 참고값).

EMA(`--ema-decay`)는 매 step 가중치의 지수이동평균을 따로 두고, epoch마다 원래 가중치와 EMA 가중치를 모두 검증합니다.

추가 손실(선택): `--pesq-loss-weight`(미분 가능한 PESQ 근사 손실, `src/torch_pesq/`), `--sisdr-weight`(음의 SI-SDR). 제출 모델은 PESQ 손실 0.1을 사용했고, SI-SDR(0.01)은 개선이 없어 쓰지 않았습니다.

공개 가중치는 원본 코드의 attention `batch_first` 설정 그대로 학습되어 있어 `legacy_attention=True`로 맞추고, 추론은 파일당 batch 1로 합니다.

예제 MaskCNN 기준선은 `python train.py --data-root <배포 데이터 폴더> --run-name <실험 이름>`(seed 1, best epoch 84, 1.7255).

## 5. 개인 PC 경로를 고쳐야 하는 위치

| 파일 | 위치 | 기본값 |
| :--- | :--- | :--- |
| `train.py`, `finetune_mpsenet.py`, `evaluate.py` | `DEFAULT_DATA_ROOT` 또는 `--data-root` | `C:\deep_learning_noise_reduction_challenge` |
| `selftest_validation.py` | `DEFAULT_DATA_ROOT` 또는 `--data-root` | 위와 같음 |

`infer.py`는 저장소 기준 상대 경로만 사용하므로 수정할 필요가 없습니다.

## 6. 폴더 구조

```
infer.py                 제출용 추론 (input/ → output/)
finetune_mpsenet.py      MP-SENet 미세조정
average_checkpoints.py   체크포인트 가중치 평균
build_ext_speech.py      외부 clean 음성 캐시 만들기
evaluate.py              검증셋 평가(SNR·잡음 종류별)
train.py                 예제 MaskCNN 기준선 학습
selftest_validation.py   검증셋으로 제출 형식·점수 자체 검증
src/audio.py             WAV 입출력, PESQ-WB, SNR
src/data.py              학습·검증 데이터셋(캐시는 cache/)
src/mpsenet.py           MP-SENet 모델(원본 MIT 코드 이식)
src/discriminator.py     PESQ 메트릭 판별기(원본 MIT 코드)
src/pcs.py               PCS 후처리
src/torch_pesq/          미분 가능한 PESQ 손실(torch-pesq 0.1.2 이식, MIT, scipy·torchaudio 의존 제거)
src/models.py            예제 MaskCNN
src/tflocoformer.py      TF-Locoformer 추론 래퍼(3·4차 혼합 모델)
src/tf_locoformer/       TF-Locoformer 모델 코드(MERL 원본, Apache-2.0)
weights/                 제출 가중치(*.pt, Git LFS)와 설정(*.json)
```

학습 데이터 WAV와 `samples.csv`는 개인 식별 정보가 있어 저장소에 포함하지 않습니다(`.gitignore`). 외부 데이터(`external/`)와 캐시(`cache/`)도 저장소에 넣지 않습니다.

## 7. 사용한 외부 자료

- MP-SENet 코드·공개 가중치: Ye-Xin Lu et al., "MP-SENet: A Speech Enhancement Model with Parallel Denoising of Magnitude and Phase Spectra", Interspeech 2023. MIT License.
- Zeroth Korean: OpenSLR 40, CC BY 4.0.
- torch-pesq: <https://github.com/audiolabs/torch-pesq> (MIT), 학습용 PESQ 손실로만 사용.
- PCS: Chao et al., "Perceptual Contrast Stretching on Target Feature for Speech Enhancement", Interspeech 2022.
- TF-Locoformer 코드·DNS-Interspeech2020 사전학습 가중치: Kohei Saijo et al., "TF-Locoformer: Transformer with Local Modeling by Convolution for Speech Separation and Enhancement", IWAENC 2024. <https://github.com/merlresearch/tf-locoformer>, Apache-2.0 (가중치 포함, 저장소 `.reuse/dep5`). 4차의 `loco_v5data.pt`는 이 가중치를 미세조정한 것.
- 4차 추가 학습 데이터: CochlScene(CC BY-SA 3.0), CHiME-3 배경 잡음(CC BY 4.0), MIMII DG(CC BY-NC-SA 4.0), VocalSound(CC BY-SA 4.0), FLEURS-R(CC BY 4.0), LibriTTS-R(CC BY 4.0). 출처 주소와 사용 범위, 이전 회차의 외부 잡음(ESC-50·DEMAND·FSD50K)은 `experiments/DATA_SOURCES.md`.
