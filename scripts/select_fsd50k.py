"""FSD50K eval에서 학습 잡음으로 쓸 클립을 고른다 → splits/fsd50k_noise_clips.txt.

빼는 것:
- 사람 소리·음악 범주: 목소리·호흡·웃음·기침·재채기·박수 등은 val-OOD의 ESC-50 fold 5 사람 소리 8개 범주와 겹치고,
  음악은 히든 잡음 범주에 없다(URGENT도 사람 목소리는 걸러 씀).
- ESC-50에 들어 있는 Freesound 클립(모든 fold): ESC-50 fold 5는 val-OOD 예약이고, 나머지는 이미 학습에 씀.
- 제목·설명·태그에 noisex/spib가 있는 클립: 히든 테스트 원본 의심 NOISEX-92 재업로드 방지.
사용: python scripts/select_fsd50k.py
"""
import json
import re
import zipfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
FSD = REPO / "external" / "fsd50k"
EXCLUDE = {
    # 사람 목소리·사람 소리
    "Human_voice", "Speech", "Male_speech_and_man_speaking", "Female_speech_and_woman_speaking",
    "Child_speech_and_kid_speaking", "Conversation", "Speech_synthesizer", "Singing", "Male_singing",
    "Female_singing", "Shout", "Yell", "Screaming", "Whispering", "Laughter", "Giggle", "Chuckle_and_chortle",
    "Crying_and_sobbing", "Baby_cry_and_infant_cry", "Respiratory_sounds", "Breathing", "Cough", "Sneeze", "Sigh",
    "Gasp", "Burping_and_eructation", "Fart", "Chewing_and_mastication", "Human_group_actions", "Chatter", "Crowd",
    "Applause", "Cheering", "Clapping", "Hands", "Finger_snapping",
    # 음악
    "Music", "Musical_instrument",
}
NOISEX = re.compile(r"noisex|spib", re.I)

if __name__ == "__main__":
    gt = pd.read_csv(FSD / "FSD50K.ground_truth" / "eval.csv")
    info = json.load(open(FSD / "FSD50K.metadata" / "eval_clips_info_FSD50K.json", encoding="utf-8"))
    with zipfile.ZipFile(REPO / "external" / "esc50" / "ESC-50-master.zip") as z:
        esc = pd.read_csv(z.open("ESC-50-master/meta/esc50.csv"))
    esc_ids = set(esc.src_file.astype(str))
    labels = gt.labels.str.split(",")
    human_music = labels.map(lambda ls: bool(EXCLUDE & set(ls)))
    in_esc = gt.fname.astype(str).isin(esc_ids)
    noisex = gt.fname.astype(str).map(lambda f: bool(NOISEX.search(" ".join(
        [info[f]["title"], info[f]["description"], " ".join(info[f]["tags"])]))))
    keep = gt[~human_music & ~in_esc & ~noisex]
    print(f"전체 {len(gt)} | 사람·음악 제외 {int(human_music.sum())} | ESC-50 클립 {int(in_esc.sum())} "
          f"(그중 fold 5 {int(gt.fname.astype(str).isin(set(esc[esc.fold == 5].src_file.astype(str))).sum())}) | "
          f"NOISEX/SPIB 표기 {int(noisex.sum())} | 남김 {len(keep)}")
    lic = pd.Series([info[str(f)]["license"].rstrip("/").split("/")[-2] for f in keep.fname]).value_counts()
    print("남긴 클립 라이선스:", lic.to_dict())
    out = REPO / "splits" / "fsd50k_noise_clips.txt"
    out.write_text("\n".join(map(str, sorted(keep.fname))) + "\n", encoding="utf-8")
    print(f"→ {out}")
