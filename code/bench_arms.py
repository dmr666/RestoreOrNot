# -*- coding: utf-8 -*-
"""论文五 · 服务器端学习式臂计时基准(1 张真实 GC10 大图 ×3 次,取中位)

用途:在跑正式矩阵前,用真实尺寸确认每个臂的每张耗时,据此决定矩阵规模与预算。
"""
from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server_common as C          # noqa: E402
from learned_arms import LearnedArms  # noqa: E402


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gc10")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    img_path = sorted((C.CLEAN[a.dataset] / "val" / "images").glob("*"))[0]
    bgr = cv2.imdecode(np.fromfile(str(img_path), np.uint8), cv2.IMREAD_COLOR)
    print(f"样本 {img_path.name} {bgr.shape} | device={a.device}")

    import torch
    R = LearnedArms(C.WEIGHTS, device=a.device,
                    edsr_pkg_paths=[str(C.ROOT / "src_paper1_edsr")])
    print(f"torch {torch.__version__} | cuda {torch.cuda.is_available()} | "
          f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'}")

    for arm in ("dncnn", "edsr", "realesrgan"):
        R.apply(bgr, arm)                       # 预热
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts = []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            out = R.apply(bgr, arm)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
        med = statistics.median(ts)
        n_cells = 12 * 2
        est = med / 1000 * 345 * 12 / 60      # GC10 12 格 × 345 张(分钟)
        print(f"  {arm:12s} 中位 {med:8.1f} ms/张 | 同尺寸={out.shape == bgr.shape} "
              f"| GC10 全部 12 格估 {est:5.1f} min")


if __name__ == "__main__":
    main()
