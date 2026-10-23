# -*- coding: utf-8 -*-
"""Classical-arm CPU latency on the revision machine (protocol-matched).

Why: Table 3 / Fig. 4 report latencies measured on the original server CPU. The
revision adds oracle arms whose latency can only be measured here, so we also
re-measure the five classical arms with the same protocol (three sessions of 20
images on one 2048x1000 GC10 image set) to obtain the machine ratio and quote
oracle latencies in server-equivalent milliseconds.

Usage: python bench_classical_local.py
"""
from __future__ import annotations

import csv
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_common as LC
import restore as RS

OUT = LC.OUT / "cost_bench_classical_local.csv"
ARMS = ["identity", "brighten", "bilateral", "unsharp", "clahe", "dehaze_dcp",
        "oracle_deblur_fix", "oracle_wiener_1e-2", "oracle_rl_10"]
SESSIONS = 3
N_IMAGES = 20
ORACLE = {"oracle_deblur_fix", "oracle_wiener_1e-2", "oracle_rl_10"}


def main() -> None:
    files = sorted((LC.CLEAN["gc10"] / "val" / "images").iterdir())[:N_IMAGES]
    imgs = [cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR) for p in files]
    print(f"{len(imgs)} images {imgs[0].shape}", flush=True)

    rows = []
    for arm in ARMS:
        fam, lv = ("defocus", 2) if arm in ORACLE else ("clean", 0)
        RS.restore(imgs[0], arm, fam, lv, "gc10")      # warm-up
        sess_medians = []
        for _ in range(SESSIONS):
            ts = []
            for im in imgs:
                t0 = time.perf_counter()
                RS.restore(im, arm, fam, lv, "gc10")
                ts.append((time.perf_counter() - t0) * 1000.0)
            sess_medians.append(statistics.median(ts))
        rows.append({"arm": arm, "device": "local-cpu", "n_images": N_IMAGES,
                     "n_sessions": SESSIONS, "cell": f"{fam}:{lv}",
                     "ms_median": round(statistics.median(sess_medians), 3),
                     "ms_min": round(min(sess_medians), 3),
                     "ms_max": round(max(sess_medians), 3),
                     "sessions": ";".join(f"{v:.3f}" for v in sess_medians)})
        print(f"  {arm:20s} {rows[-1]['ms_median']:9.3f} ms "
              f"[{rows[-1]['ms_min']:.3f}-{rows[-1]['ms_max']:.3f}]", flush=True)

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
