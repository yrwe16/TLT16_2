# 실행 계획: 처음 듣는 잡음에 강한 모델 만들기 (TLT16_2)

> 이 파일은 **학습용 PC(RTX 4090)의 Claude Code**에 그대로 넘기는 작업 지시서다.
> 시작할 때 이렇게 말하면 된다:
> `HANDOFF_잡음일반화_실행계획.md를 읽고 0단계부터 순서대로 진행해줘. 단계마다 결과 표를 갱신하고, 규칙 절은 반드시 지켜.`
>
> 작성: 2026-11-27. 근거 보고서: `reports/잡음 일반화 학습 데이터와 기법.md`(같은 폴더에 있으면 함께 읽을 것).

---

## 1. 목표와 마감

- 히든 테스트 PESQ-WB(16 kHz, `pesq==0.0.4`, mode `wb`)를 **3.064 → 3.3 이상**으로 올린다.
- 파이널 마감은 약 **2026-12-16**. 남은 기간은 약 19일이다.
- 저장소: https://github.com/yrwe16/TLT16_2 (공개, 가중치는 Git LFS). 현재 HEAD는 `3cd06f2`이다.
- 원본 데이터: `C:\deep_learning_noise_reduction_challenge\{train,validation}\{clean,noisy,samples.csv}`
  - 이 PC에서 경로가 다르면 `--data-root`로 지정한다.

## 2. 지금까지 확인된 사실 (다시 확인할 필요 없음)

| 항목 | 값 |
| :--- | :--- |
| 1회차 히든 테스트 | **3.0643** |
| 검증(164개) 점수 | `mpsenet_final` 3.5098 (TTA 8회 + PCS 0.3). TTA·PCS 없이 3.4577 |
| 공개 DNS 체크포인트, 학습 없이 | 검증 3.1757 |
| 검증 잡음과 학습 잡음의 겹침 | 검증 164개 중 **142개(87%)**의 잡음 파형이 학습 파일에 그대로 있음(상관 > 0.99). 검증 잡음 코드 61개는 전부 학습에도 있음 |
| 화자 | 학습 35명, 검증 5명. 서로 겹치지 않음 |
| 학습·검증에 없는 잡음 | NOISEX-92 **babble**, Hu Nonspeech **N001–N017(모두 군중 소음)**, **N083–N093 일부(기침·박수·코골이·딸깍·웃음·하품·울음)** |
| 코드 리뷰 | 추론·평가 코드에는 점수를 깎는 버그가 없다. 단, 학습/추론 불일치가 1건 있다(아래) |

**결론:** 검증 3.51은 이미 들은 잡음에서 잰 점수다. 히든 테스트는 군중·babble·사람 소리처럼 **목소리를 닮은 처음 듣는 잡음** 위주로 보인다. 공개 DNS 가중치의 학습 데이터에도 이 범주가 없다. DNS 잡음셋은 목소리가 든 클립을 VAD로 지웠기 때문이다.

**학습/추론 불일치:** `src/mpsenet.py`의 `legacy_attention=True`(어텐션·GRU가 `batch_first=False`)에서는 batch 4로 학습하면 4개 샘플이 한 시퀀스로 이어져 계산된다. 추론은 batch 1이다.
- 해결: **legacy 어텐션은 유지**하고(공개 가중치와 호환되고, 가중치 보간도 이 조건에서만 성립), **batch 1 + gradient accumulation**으로 학습한다.

## 3. 규칙 (반드시 지킬 것)

조교 답변(2026-11-27): **"치팅 기법을 제외한 다른 모든 수단은 사용해도 된다."** 외부 데이터, 외부 사전학습 모델, 증강, 앙상블 모두 허용된다.

**치팅으로 간주하고 절대 하지 않는 것:**
1. 히든 테스트 파일(입력 포함)을 학습·적응·튜닝에 쓰는 것. 테스트 입력에 RemixIT, 자기학습, 테스트 시점 학습을 거는 것도 포함된다.
2. **히든 테스트 잡음 원본으로 의심되는 녹음**을 학습에 쓰는 것.
   - Hu 100 Nonspeech의 **N001–N017, N083–N093** 파일
   - **NOISEX-92 babble** 파일
   - 다른 묶음 데이터셋 안에 이 파일들이 섞여 있으면 걸러 낸다. 같은 범주의 *다른 녹음*은 써도 된다.
3. 추론할 때 잡음 템플릿을 검색하거나 빼는 것(학습 잡음 녹음과 맞춰 보고 차감하는 방식).

**제출 형식 규칙(그대로 유지):**
- `python infer.py`로 `input/`의 모든 WAV를 처리해 `output/`에 저장한다. 같은 파일명, 16 kHz 모노, 같은 표본 수여야 한다.
- 저장된 가중치만 쓰고, 추가 다운로드 없이 오프라인으로 돌아야 한다. 학습과 추론은 분리한다.
- 수강생 녹음 WAV와 `samples.csv`는 **절대 커밋하지 않는다**. 외부 음원, 특히 Common Voice(재배포 금지)도 커밋하지 않는다.
- README에 실행 환경, 가중치 경로, seed·epoch·주요 설정, 선택한 가중치의 검증 점수, **사용한 외부 데이터와 라이선스**를 적는다.
- 커밋·push는 사용자 확인을 받은 뒤에만 한다.

## 4. 작업 단계

각 단계가 끝나면 `experiments/RESULTS.md`(커밋해도 되는 텍스트)에 표 한 줄씩 추가한다: 날짜 | 실험 이름 | 설정 | val-unseen | val-OOD | 기존 val(참고) | 비고.
- 모든 비교는 **TTA·PCS 없이 1회 복원**으로 먼저 하고, 최종 후보만 TTA·PCS를 켜서 잰다.

### 0단계. 환경과 기준 재현 (반나절)
- `conda env create -f environment.yml` 후 GPU용 torch를 설치하고, `git lfs pull`로 가중치를 받는다.
- `external/MP-SENet/best_ckpt/g_best_dns`(공개 DNS 가중치)가 있는지 확인한다. 없으면 https://github.com/yxlu-0102/MP-SENet 에서 받는다.
- 재현 확인:
  - `python evaluate.py --model mpsenet --ckpt weights/mpsenet_final.pt` → **3.4577 ± 0.002**
  - 같은 명령에 `--ckpt external/MP-SENet/best_ckpt/g_best_dns` → **약 3.1757**
  - 두 숫자가 다르면 멈추고 원인을 보고한다.
- 1회차 제출이 어느 가중치였는지 사용자에게 확인한다. `c9d39c2`의 `mpsenet_final`로 추정된다. 이 모델이 아래 val-OOD의 보정 기준점(히든 3.064)이 된다.

### 1단계. 정직한 검증셋 두 개 만들기 (1일) ← 가장 중요
이후의 모든 선택(α, 체크포인트, 손실 가중치, TTA·PCS)은 이 두 검증셋으로만 한다. 기존 검증셋 점수는 참고로만 기록한다.

**(a) val-unseen** (`scripts/make_splits.py`)
- 학습+검증 1,460쌍을 `noise_code` 단위로 묶는다.
- 범주(`noise_category`)별로 층화해서 코드의 약 20%를 통째로 held-out 한다. 같은 녹음의 구간을 나눠 쓰지 말 것. seed를 고정한다.
- 화자도 분리한다. 기존 검증 화자 5명(speaker015 등)을 val 쪽으로 둔다.
- 결과물:
  - `splits/train_codes.txt`, `splits/heldout_codes.txt`
  - held-out 코드 × 검증 화자 파일 목록(`samples.csv` 형식)
- 주의: 기존 `mpsenet_final`은 모든 코드를 학습했으므로 val-unseen으로 평가하면 안 된다. **새로 학습하는 모델만** val-unseen으로 비교한다.

**(b) val-OOD** (`scripts/make_val_ood.py`)
- clean: 검증 화자 5명의 clean 164개(3초)를 쓴다.
- noise: 학습에 절대 넣지 않을 **예약 잡음**을 쓴다. 학습용과 겹치지 않게 예약분을 먼저 떼어 놓는다.
  - 합성 babble: 학습 babble과 다른 Zeroth 화자로 만든다.
  - WHAM! 일부(카페·식당)
  - ESC-50 사람 소리(기침·웃음·코골이·울음·재채기). 학습에 쓸 fold와 분리한다.
  - FSD50K crowd·chatter 일부
  - DEMAND 일부 환경
- SNR {0, 5, 10, 15} dB를 고르게 배정하고, 약 300~400쌍을 만든다. seed를 고정한다.
- 원본과 같은 폴더 구조로 저장해서 기존 스크립트가 그대로 돌게 한다: `clean/`, `noisy/`, `samples.csv`. `noise_category`에 출처를 적는다. `--data-root`, `--split`으로 지정한다.
- **보정 확인:** 1회차 제출 모델을 val-OOD로 채점한다(TTA·PCS 포함). 히든 3.064와 대략 비슷하면(±0.15) 좋은 대리 지표다. 차이가 크면 잡음 구성 비율을 조정하고 기록한다. 기준점이 하나뿐이니 대략적인 점검으로만 쓴다.

### 2단계. 가중치 보간 WiSE-FT (수 시간, 학습 없음)
- `scripts/interpolate_weights.py`: `θ(α) = (1−α)·θ_DNS + α·θ_FT`
  - generator state_dict 전체를 대상으로 한다. 정수 버퍼가 있으면 그대로 복사한다.
- α ∈ {0, 0.1, …, 1.0}에서 `mpsenet_final`과 `g_best_dns`를 보간하고 **val-OOD**로 평가한다. 기존 val 점수도 함께 기록한다.
- 보간된 가중치는 `average_checkpoints.py`와 같은 형식(`{"generator": ...}`)으로 저장해서 `infer.py`가 그대로 읽게 한다.
- 결과 해석:
  - α* < 1이 val-OOD에서 이기면, **2회차 제출 후보 1번**으로 삼는다(바로 제출 가능).
  - α=0이 최고면, 지금까지의 미세조정이 처음 듣는 잡음에서는 손해였다는 뜻이다. 이것도 중요한 결과로 기록한다.

### 3단계. 외부 잡음 데이터 준비 (1~2일, 다운로드와 병행)
모든 잡음은 **16 kHz 모노로 한 번만 변환**한다. 음원별로 RMS를 정규화하고, 무음 구간은 제거한다. 2초(32000 표본) 구간 캐시를 `cache/noise_<name>.npy`(float16, [M, 32000])로 만든다. `build_ext_speech.py`와 같은 방식으로 `scripts/build_ext_noise.py`를 만든다.

| 우선 | 데이터 | 채우는 빈틈 | 라이선스 | 메모 |
|---|---|---|---|---|
| 1 | **합성 babble** (Zeroth에서, clean 학습 화자와 다른 화자) | babble·군중 | CC BY 4.0 | 화자 수 N: 80%는 U{3..20}, 20%는 U{20..100}. 화자별 RMS 정규화 후 합산하고 무작위 이득을 준다. 1~2명짜리는 드물게만 |
| 2 | **WHAM! noise** (HF 미러 `nguyenvulebinh/wham` 또는 공식) | 카페·식당·바 | CC BY-NC 4.0 | 용량은 확인 필요(수십 GB 추정). 학습/예약 분리 |
| 3 | **ESC-50** (github karolpiczak/ESC-50) | 기침·웃음·코골이·울음·재채기·숨소리 등 | CC BY-NC | 작음(약 600 MB). fold 단위로 학습/예약 분리 |
| 4 | **FSD50K** (Zenodo 4060432), 사람·군중·실내 클래스만 | crowd·chatter·laughter 등 | 클립별 CC | `vocabulary.csv`로 클래스를 고른다. NC 클립이 섞여 있음 |
| 5 | **DNS-Challenge 잡음** 부분집합 20~40시간 | 150개 클래스 폭넓게, 사전학습 분포 복원(리플레이) | CC BY 4.0 / CC0 / CC BY-SA | 전체는 58 GB이니 일부만 받는다 |
| 6 | MUSAN noise | DTMF·다이얼·팩스 톤 | CC BY 4.0 | 약 6시간 |
| 7 | DEMAND (1채널) | 가정·사무실·교통 | CC BY-SA 3.0 | 일부는 val-OOD 예약 |

- 각 데이터셋의 출처, 라이선스, 사용한 부분집합을 `experiments/DATA_SOURCES.md`에 기록한다(나중에 README로 옮김).
- 다운로드 전 디스크 여유를 확인하고, 큰 데이터는 사용자에게 용량을 알린 뒤 받는다.
- 추가 clean 음성(Zeroth 등)은 WADA-SNR이나 DNSMOS로 잡음이 섞인 클립을 걸러 낸다. 잡음이 섞인 정답으로 학습하면 모델이 잡음 바닥을 남기는 법을 배운다.

### 4단계. `finetune_mpsenet.py` 확장 (1일)
기존 인자의 기본 동작은 바꾸지 않는다. 새 인자를 추가하는 방식으로만 고친다.
- `--exclude-noise-codes splits/heldout_codes.txt`: held-out 코드의 쌍을 학습 쌍과 리믹싱 잡음 원천에서 모두 뺀다.
- `--ext-noise cache/noise_babble.npy:0.25 cache/noise_wham.npy:0.15 ...`: 경로와 가중치 목록. `--ext-noise-prob`(외부 잡음을 쓸 확률)을 둔다.
  - `Sampler.batch()`의 remix 경로에서 잡음 원천을 [강의 잡음 / 외부 잡음들] 중 가중치대로 고른다.
  - 출발 비율: 강의 잡음 25%, babble·군중 25%, 사람 소리 15%, DNS·MUSAN·DEMAND 35%. 근거에서 나온 값이 아니니 val로 조정한다.
- `--noise-aug`: **잡음에만** 적용하는 증강. 무작위 EQ(biquad 필터 또는 대역통과), 속도 0.9~1.1(리샘플), 서로 다른 두 잡음 합산(30%), 무작위 이득 포락선. 하나씩 켜고 끄며 확인할 수 있게 개별 플래그로 만든다.
- `--l2sp-weight λ`: θ_DNS(초기 가중치) 쪽으로 당기는 패널티 `λ·Σ‖θ−θ_DNS‖²`. 초기 가중치를 복사해 둔다.
- `--grad-accum K`: `--batch-size 1 --grad-accum 4`로 유효 batch 4를 유지하면서 학습/추론 불일치를 없앤다. 판별기 업데이트도 같은 방식으로 누적한다.
- `--val-data-root`, `--val-split`: 조기 종료와 `g_best` 선택에 쓸 검증셋(val-unseen)을 지정한다. epoch마다 val-OOD 점수도 함께 로그에 남기면 좋다(PESQ 워커 시간 확인).
- 바꾼 뒤 1 epoch(steps 50)짜리 스모크 테스트로 손실이 감소하고 NaN이 없는지 확인한다.

### 5단계. 재미세조정 실험 (5~7일, GPU 대부분)
기본 레시피(먼저 1회):
```bash
python finetune_mpsenet.py --run-name gen_v1 --init external/MP-SENet/best_ckpt/g_best_dns \
  --batch-size 1 --grad-accum 4 --epochs 20 --steps-per-epoch 4000 --lr 3e-5 --lr-decay 0.985 \
  --exclude-noise-codes splits/heldout_codes.txt --remix-prob 1.0 \
  --ext-speech cache/zeroth_32000.npy --ext-prob 0.5 \
  --ext-noise cache/noise_babble.npy:0.25 cache/noise_human.npy:0.15 cache/noise_wham.npy:0.1 cache/noise_dns.npy:0.25 --ext-noise-prob 0.75 \
  --noise-aug --l2sp-weight 1e-3 --metric-weight 0.05 --pesq-loss-weight 0.1 \
  --ema-decay 0.999 --save-every-epoch --val-data-root <val-unseen 경로> --patience 6
```
- 위 비율과 λ는 출발값이다. 한 epoch 시간을 재서 전체 일정에 맞게 `--steps-per-epoch`를 조정한다.

ablation (우선순위 순서, 각각 기본 레시피 대비 하나만 바꿈):
1. 외부 잡음 없음 vs 있음. 효과의 크기를 확인한다.
2. `--pesq-loss-weight 0` vs `0.1`. PESQ 손실이 처음 듣는 잡음에서 역효과를 낸 보고가 있다.
3. `--l2sp-weight` {0, 1e-4, 1e-3, 1e-2}
4. 시작점: `g_best_dns` vs 기존 `runs/ft_ext_pesqloss/g_best`
5. `--noise-aug` 끔
6. 학습 잡음 비율(강의 잡음 25% → 10% / 40%)

- 각 실행의 최고점은 val-unseen으로 고르고, 결과표에는 val-OOD 점수를 함께 적는다.
- **최종 판단은 val-OOD로** 한다.
- 실행마다 마지막에 2단계와 같은 α 보간을 다시 시도해 본다(θ_DNS와 θ_new 사이).

### 6단계. 후처리 재선택 (반나절)
- 최고 모델로 PCS alpha {0, 0.1, 0.2, 0.3, 0.4}와 TTA {끔, 부호 2회, shift 4회, 8회}를 val-OOD에서 다시 고른다.
- 기존 설정(alpha 0.3, TTA 8회)은 겹치는 검증셋으로 고른 값이라 다시 확인해야 한다.
- CPU 추론 시간을 기록한다. 지금은 TTA 8회에서 파일당 약 13초다. 테스트셋 크기를 모르므로, 시간 제한 여부를 사용자에게 확인한다.

### 7단계. 모델 수프 (1~2일)
- 같은 시작점에서 seed, LR, 혼합 비율만 바꾼 미세조정 3~5개를 만든다.
- 탐욕적 수프: val-OOD 점수가 떨어지지 않을 때만 다음 모델을 평균에 추가한다.
- `average_checkpoints.py`를 그대로 사용한다. 모든 모델이 legacy 어텐션이어야 평균이 성립한다.

### 8단계. 최종 학습과 제출 준비 (1~2일)
- 고정한 레시피로 **held-out 코드와 기존 검증셋까지 포함한 전체 데이터**로 다시 학습한다.
  - epoch 수와 평균 구간은 5~7단계에서 정한 값으로 고정하고, 조기 종료는 하지 않는다. 기존 6단계 관행과 같다.
  - val-OOD 예약 잡음은 마지막까지 학습에 넣지 않는다. 최종 모델을 확인할 수단이 그것뿐이다.
- `weights/<새 이름>.pt`와 `.json`을 만든다. json의 `lineage`, `tta`, `pcs_alpha`, 검증 점수(val-OOD, val-unseen, 참고용 기존 val)를 채운다.
- `infer.py` 기본 config를 바꾸고, `python selftest_validation.py --config weights/<새 이름>.json`으로 형식 검사를 통과하는지 확인한다(CPU도 한 번).
- README를 갱신한다: 점수표(새 검증 방식 설명), 외부 데이터와 라이선스, 재현 명령, 치팅 회피 원칙(테스트 잡음 원본을 쓰지 않음).
- 커밋 목록과 메시지를 준비하고, 사용자 확인 후 commit/push 한다. AI 활용 내역서용 요약(변화, AI 활용, 검증 결과)도 함께 쓴다.

## 5. 일정 (권장)

| 기간 | 할 일 |
|---|---|
| 11/27–11/29 | 0~2단계. 보간 결과로 2회차 제출 여부를 판단한다 |
| 11/28–12/01 | 3~4단계(다운로드는 1단계와 병행) |
| 12/01–12/08 | 5단계 실험 |
| 12/08–12/11 | 6~7단계 |
| 12/11–12/14 | 8단계, 제출, 발표 자료용 표·그림 |

## 6. 발표(창의성 채점)용으로 남길 것
- 검증 누수 진단: 87% 겹침을 상관 분석으로 보인 것, 그리고 히든 테스트 잡음 범주를 추정한 근거.
- 잡음 분리 검증(val-unseen/val-OOD) 설계와 히든 점수 보정.
- 음성 잡음 제거에서 처음 시도하는 **WiSE-FT 가중치 보간** α 곡선 그림.
- babble 합성과 외부 잡음 ablation 표, L2-SP와 PESQ 손실 ablation.
- batch_first 버그를 batch 1 + gradient accumulation으로 해결한 것.

## 7. 참고 문헌 (근거 보고서에 링크 있음)
- Gonzalez et al., TASLP 2023 (arXiv 2309.06183): 잡음 DB를 1개에서 4개로 늘리자 불일치 PESQ 격차가 −71%에서 −38%로 줄었다(MANNER).
- Scale This, Not That (arXiv 2412.14890): 잡음 시간만 늘리면 효과가 없고, 종류를 늘려야 한다.
- WiSE-FT (arXiv 2109.01903), Model soups (arXiv 2203.05482), SERIL (arXiv 2005.11760).
- Hu Nonspeech 구성 (arXiv 2310.08869), ICASSP 2022 DNS (arXiv 2202.13288): DNS 잡음셋은 VAD로 음성이 든 클립을 지웠다.
- MambAttention (arXiv 2507.00966): MP-SENet이 도메인 밖에서 강한 기준선이다. 구조 교체는 CUDA 의존 때문에 보류한다.
- de Oliveira et al. (arXiv 2609.35054): PESQ 손실이 불일치 데이터에서는 역효과를 낼 수 있다.
