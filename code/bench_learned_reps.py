# -*- coding: utf-8 -*-
"""Learned-arm CPU latency with dispersion (revision, M3).

Why: the matrix reports a single median per learned arm with n=3 repetitions on
one image, and `more repetitions buy nothing` was asserted without a spread.
This re-times the three learned arms on CPU with n=5 repetitions on one
2048x1000 GC10 image after a warm-up, and writes min/median/max to
out/cost_bench_learned_reps.csv.

Usage: python bench_learned_reps.py --reps 5
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_common as LC
from learned_arms import LearnedArms

OUT = LC.OUT / "cost_bench_learned_reps.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    img_path = sorted((LC.CLEAN["gc10"] / "val" / "images").iterdir())[0]
    bgr = cv2.imdecode(np.fromfile(str(img_path), np.uint8), cv2.IMREAD_COLOR)
    print(f"image {img_path.name} {bgr.shape} | device={a.device} | reps={a.reps}", flush=True)

    R = LearnedArms(LC.WEIGHTS, device=a.device,
                    edsr_pkg_paths=[str(LC.ROOT / "src_paper1_edsr")])
    rows = []
    for arm in ("dncnn", "edsr", "realesrgan"):
        R.apply(bgr, arm)                     # warm-up
        ts = []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            out = R.apply(bgr, arm)
            ts.append((time.perf_counter() - t0) * 1000.0)
            assert out.shape == bgr.shape, f"{arm} changed shape"
        rows.append({"arm": arm, "device": a.device, "n_reps": a.reps,
                     "ms_min": round(min(ts), 1), "ms_median": round(statistics.median(ts), 1),
                     "ms_max": round(max(ts), 1),
                     "ms_mean": round(statistics.mean(ts), 1),
                     "rel_spread_pct": round(100.0 * (max(ts) - min(ts)) / statistics.median(ts), 2)})
        print(f"  {arm:12s} median {rows[-1]['ms_median']:9.1f} ms "
              f"[{rows[-1]['ms_min']:.1f}-{rows[-1]['ms_max']:.1f}] "
              f"spread {rows[-1]['rel_spread_pct']}%", flush=True)

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
