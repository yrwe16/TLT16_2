# 외부 데이터 출처와 사용 범위

외부 음원은 `external/`에, 2초 구간 캐시는 `cache/`에 두고 저장소에는 넣지 않는다(.gitignore).

| 데이터 | 출처 | 라이선스 | 학습에 쓰는 부분 | val-OOD 예약(학습 금지) | 캐시 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Zeroth Korean (clean) | OpenSLR 40, <https://www.openslr.org/40/> | CC BY 4.0 | train_data_01 화자 80명 (`splits/zeroth_clean_speakers.txt`), 33.2시간 | test_data_01 화자 10명 | `cache/zeroth80_32000.npy` |
| 합성 babble | 위 Zeroth에서 합성 | CC BY 4.0 | train_data_01 화자 25명 (`splits/zeroth_babble_speakers.txt`, clean 화자와 겹치지 않음). 화자 수 80% U{3..20}, 20% U{20..100}, 6.7시간 | test_data_01 화자 10명으로 만든 babble | `cache/noise_babble_32000.npy` |
| ESC-50 | <https://github.com/karolpiczak/ESC-50> (master, 2026-11-30 받음) | CC BY-NC 3.0 | fold 1~4, 50개 범주 전부, 무음 제거, 1.5시간 | fold 5의 사람 소리 8개 범주 | `cache/noise_esc50_32000.npy` |
| DEMAND | Zenodo 1227121, 16 kHz 판 | CC BY 4.0 (Zenodo 표기) | ch01, 13개 환경, 1.1시간 | PCAFETER, PRESTO, PSTATION, SPSQUARE | `cache/noise_demand_32000.npy` |
| FSD50K (eval 분할) | Zenodo 4060432, <https://zenodo.org/records/4060432> (2026-12-06 받음) | 클립별 CC0 / CC BY / CC BY-NC / Sampling+ (메타데이터 `license`) | 사람 목소리·음악 라벨, ESC-50 출처 freesound ID(전 fold), NOISEX 언급 클립을 뺀 5,695개(`splits/fsd50k_noise_clips.txt`, `scripts/select_fsd50k.py`). 학습 잡음과 파형 상관 검사(`scripts/check_fsd50k_overlap.py`) 일치 0건. 무음 제거, 클립당 2초 구간 최대 4개, 8.2시간 | ESC-50 fold 5 출처 클립은 제외 | `cache/noise_fsd50k_32000.npy` |
| CochlScene | 원본 Zenodo 7080122, 사본 <https://huggingface.co/datasets/yotarokubo/CochlScene> (2026-12-13 받음) | CC BY-SA 3.0 | train 조각 5개: 붐비는 실내·식당·지하철역, 14.8시간. 원본 FLAC 해시 일치 | - (녹음자 1/40은 held-out) | `cache/noise_cochlscene_32000.npy` |
| CHiME-3 배경 잡음 | <https://huggingface.co/datasets/chimechallenge/chime3-background-noise> (2026-12-13) | CC BY 4.0 | CH1 17개, 8.1시간 | - (2분 묶음 1/40은 held-out) | `cache/noise_chime3_32000.npy` |
| MIMII DG | 원본 Zenodo 6529888, 사본 <https://huggingface.co/datasets/ltuncay/chime-mimii-dg> (2026-12-13) | CC BY-NC-SA 4.0 | 조각 1개: 기계 5종, 8.4시간 | - (클립 1/40은 held-out) | `cache/noise_mimii_dg_32000.npy` |
| VocalSound | <https://github.com/YuanGongND/vocalsound>, 사본 <https://huggingface.co/datasets/maoxx241/audio_vocalsound_16k_subset> (2026-12-13) | CC BY-SA 4.0 (원본 표기) | 웃음·한숨·기침·목 가다듬기·재채기·코 훌쩍임, 무음 제거, 12.2시간. 독립 평가셋 잡음과 상관이 0.9를 넘은 화자 m2498 제외 | - (화자 1/40은 held-out) | `cache/noise_vocalsound_32000.npy` |
| FLEURS-R 한국어 (clean) | <https://huggingface.co/datasets/google/fleurs-r> ko_kr (2026-12-13) | CC BY 4.0 | train·test, 말소리 40% 이상인 2초 구간, 6.6시간 | - (dev는 held-out) | `cache/speech_fleurs_r_ko_32000.npy` |
| LibriTTS-R (clean) | OpenSLR 141, <https://www.openslr.org/141/> (2026-12-13) | CC BY 4.0 | train-clean-100 화자 247명, 발화당 2초 구간 최대 2개, 24.4시간. 독립 평가셋(test-clean) 화자와 겹침 0명 | - (화자 1/40은 held-out) | `cache/speech_libritts_r_32000.npy` |
| MP-SENet 공개 가중치 | <https://github.com/yxlu-0102/MP-SENet> `best_ckpt/g_best_dns` | MIT | 미세조정 시작점, WiSE-FT 보간 | - | - |

치팅 회피:
- 히든 테스트 잡음 원본으로 의심되는 Hu Nonspeech N001–N017·N083–N093과 NOISEX-92 babble은 받지도 쓰지도 않는다. 같은 범주의 다른 녹음(ESC-50 기침·웃음 등, Zeroth 합성 babble)만 쓴다.
- 히든 테스트 입력은 학습·튜닝·적응 어디에도 쓰지 않는다.

받지 않은 것(계획 문서 3단계 목록 중): WHAM!(약 17 GB), FSD50K(약 30 GB), DNS-Challenge 잡음, MUSAN.
남은 일정(12/13 마감)에 비해 다운로드·전처리 시간이 커서 보류했다. 5단계 결과에서 잡음 다양성이 부족하다고 판단되면 그때 추가한다.
clean 음성의 WADA-SNR·DNSMOS 필터링도 보류했다(Zeroth는 낭독 녹음이라 잡음이 적고, 무음 구간은 이미 걸러 냄).
