"""두 설정의 파일별 PESQ(score_submission.py --csv)로 차이(B − A)의 쌍대 부트스트랩 95% 신뢰구간을 낸다.
채택 기준: 구간 하한 > 0 (HANDOFF_3회차_실험계획_수정본.md 3절).

예) python scripts/bootstrap_ci.py runs/score/gen.csv runs/score/new.csv [--subset splits/val_ood_half_b.txt]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def paired_ci(a, b, n=10000, seed=0):
    d = np.asarray(b) - np.asarray(a)
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    boots = d[idx].mean(axis=1)
    return d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def load(path, subset):
    df = pd.read_csv(path).set_index("segment_id")
    return df.loc[subset] if subset is not None else df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("a", type=Path, help="기준 CSV")
    p.add_argument("b", type=Path, help="비교 CSV")
    p.add_argument("--subset", type=Path, help="segment_id 목록(한 줄에 하나)")
    p.add_argument("--n", type=int, default=10000)
    args = p.parse_args()
    subset = args.subset.read_text(encoding="utf-8").split() if args.subset else None
    A, B = load(args.a, subset), load(args.b, subset)
    assert A.index.equals(B.index), "두 CSV의 segment_id 순서가 다릅니다"
    mean, lo, hi = paired_ci(A.pesq, B.pesq, args.n)
    print(f"{len(A)}쌍 | A {A.pesq.mean():.4f}  B {B.pesq.mean():.4f} | B-A {mean:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]"
          f" | {'채택 가능(하한>0)' if lo > 0 else '구분 안 됨'}")
    for src in sorted(A.noise_collection.unique()):
        k = A.noise_collection == src
        m, l, h = paired_ci(A.pesq[k], B.pesq[k], args.n)
        print(f"  {src:12s} {k.sum():3d}쌍  {m:+.4f} [{l:+.4f}, {h:+.4f}]")
