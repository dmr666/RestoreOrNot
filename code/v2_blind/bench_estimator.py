# -*- coding: utf-8 -*-
"""估计器 / 盲逆算子的延迟基准（部署代价轴上的一项）。

测：
  - 估计器单张（批 1）前向：CPU（torch 4 线程）与 GPU（cuda）各取中位；
  - 盲逆算子（Wiener NSR=1e-2 / 雾精确逆 / 增益逆）单张 2048×1000 的中位；
输出 out/est_bench.json
"""
from __future__ import annotations

import argparse
import json
import time

import cv2
import numpy as np
import torch

import v2_common as V
from est_model import count_params
from est_eval import load_model, center_crop
from est_data import imread_u8
import blind_restore as BLR


def timeit(fn, n=30, warmup=5):
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(ts)), 2), round(float(np.percentile(ts, 95)), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(V.EST / "est_v1.pt"))
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()
    out = {"ckpt": args.ckpt}

    # 样本：GC10 val 第一张 → 中心 256 块；NEU val 第一张 → 200×200
    for ds in ("gc10", "neu"):
        f = sorted(p for p in (V.CLEAN[ds] / V.SPLIT / "images").iterdir() if p.is_file())[0]
        bgr = center_crop(imread_u8(f), ds)
        x = torch.from_numpy(np.ascontiguousarray(
            (bgr[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)))[None]

        m_cpu = load_model(args.ckpt, "cpu")
        out[f"params"] = count_params(m_cpu)
        with torch.no_grad():
            out[f"cpu_{ds}_median_ms"], out[f"cpu_{ds}_p95_ms"] = timeit(
                lambda: m_cpu(x), n=args.n)
            if torch.cuda.is_available():
                m_gpu = load_model(args.ckpt, "cuda")
                out[f"gpu_{ds}_median_ms"], out[f"gpu_{ds}_p95_ms"] = timeit(
                    lambda: m_gpu(x.cuda()), n=args.n)

    # 盲逆算子延迟（GC10 2048×1000 原图）
    f = sorted(p for p in (V.CLEAN["gc10"] / V.SPLIT / "images").iterdir() if p.is_file())[0]
    big = imread_u8(f)
    for fam, prm in (("defocus", {"sigma": 6.0}), ("haze", {"t": 0.55}),
                     ("lowlight_noise", {"gain": 0.5})):
        pred = {"pred_family": fam, "pred_sigma": prm.get("sigma", 1.0),
                "pred_length": prm.get("length", 3.0), "pred_gain": prm.get("gain", 1.0),
                "pred_t": prm.get("t", 1.0)}
        out[f"inverse_{fam}_median_ms"], out[f"inverse_{fam}_p95_ms"] = timeit(
            lambda: BLR.apply_mode(big, pred, "auto"), n=10, warmup=2)

    with open(V.OUT / "est_bench.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
