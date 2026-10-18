# -*- coding: utf-8 -*-
"""论文五 · 服务器端:同一台机器上测量**所有臂**的每张耗时(代价轴唯一来源)

为什么必须同机测:
本地 CSV 里经典臂的耗时是"本机 4C/8T CPU"测的,学习式臂是"4090 GPU"测的 —— 直接并到
一条代价轴上会把两种硬件混在一起,是错的。本脚本在**服务器同一台机器**上,对
identity / 5 个经典臂 / 3 个学习式臂 统一测一遍(CPU 与 GPU 各一套,分开列),产出
out/cost_bench.csv,作为论文代价表与代价-收益图的唯一来源。

样本量:经典臂 20 张、学习式臂 CPU 5 张(CPU 上极慢,按 5 张中位 + 显式标注样本量)。
GPU 一列只对学习式臂有意义(经典臂在 GPU 上无实现,留空)。

用法:
  python make_cost_bench.py --dataset gc10 --device-for-learned cuda
  python make_cost_bench.py --dataset neu  --device-for-learned cpu
"""
from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

import server_common as C
import degrade as DG
import restore as RS

CLASSIC = ["identity", "unsharp", "clahe", "bilateral", "dehaze_dcp", "brighten"]
LEARNED = ["edsr", "realesrgan", "dncnn"]
CSV = C.OUT / "cost_bench.csv"
FIELDS = ["dataset", "arm", "kind", "device", "n_samples", "ms_median", "ms_mean", "ms_min"]


def load_images(dataset: str, n: int) -> list:
    files = sorted((C.CLEAN[dataset] / "val" / "images").glob("*"))[:n]
    out = []
    for p in files:
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            out.append(img)
    return out


def sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def measure(fn, imgs: list, reps_per_img: int = 1) -> dict:
    fn(imgs[0])                     # 预热
    sync()
    ts = []
    for rep in range(reps_per_img):
        for im in imgs:
            t0 = time.perf_counter()
            fn(im)
            sync()
            ts.append((time.perf_counter() - t0) * 1000)
    return {"n_samples": len(ts), "ms_median": round(statistics.median(ts), 3),
            "ms_mean": round(statistics.fmean(ts), 3), "ms_min": round(min(ts), 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gc10")
    ap.add_argument("--classic-n", type=int, default=20)
    ap.add_argument("--learned-n-cpu", type=int, default=5)
    ap.add_argument("--learned-n-gpu", type=int, default=20)
    ap.add_argument("--gpu", action="store_true", help="同时测 GPU 一列(学习式臂)")
    a = ap.parse_args()

    rows = []
    imgs_c = load_images(a.dataset, a.classic_n)
    print(f"[{a.dataset}] 经典臂样本 {len(imgs_c)} 张")
    # 经典臂(CPU)——对每种退化族都测一次,因为有的臂内部依赖 family(如 oracle 之外无依赖)
    for fam, lv in (("clean", 0), ("haze", 2), ("lowlight_noise", 2)):
        deg = [DG.degrade(im, fam, lv, name=f"s{i}", dataset=a.dataset)
               for i, im in enumerate(imgs_c)] if fam != "clean" else imgs_c
        for arm in CLASSIC:
            st = measure(lambda im, arm=arm, fam=fam, lv=lv:
                         RS.restore(im, arm, fam, lv, a.dataset), deg)
            rows.append({"dataset": a.dataset, "arm": arm, "kind": "classic",
                         "device": "cpu-server", **st, "family": fam, "level": lv})
            print(f"  {fam:14s} L{lv} {arm:12s} {st['ms_median']:9.1f} ms")

    # 学习式臂
    from learned_arms import LearnedArms
    # CPU 5 张(极慢,样本量小)
    R_cpu = LearnedArms(C.WEIGHTS, device="cpu",
                        edsr_pkg_paths=[str(C.ROOT / "src_paper1_edsr")])
    imgs_l = imgs_c[:a.learned_n_cpu]
    for arm in LEARNED:
        R_cpu.apply(imgs_l[0], arm)
        st = measure(lambda im, arm=arm: R_cpu.apply(im, arm), imgs_l)
        rows.append({"dataset": a.dataset, "arm": arm, "kind": "learned",
                     "device": "cpu-server", **st, "family": "all", "level": 0})
        print(f"  learned-cpu {arm:12s} {st['ms_median']:9.1f} ms (n={st['n_samples']})")

    if a.gpu:
        import torch
        if torch.cuda.is_available():
            R_gpu = LearnedArms(C.WEIGHTS, device="cuda",
                                edsr_pkg_paths=[str(C.ROOT / "src_paper1_edsr")])
            imgs_g = imgs_c[:a.learned_n_gpu]
            for arm in LEARNED:
                R_gpu.apply(imgs_g[0], arm)
                st = measure(lambda im, arm=arm: R_gpu.apply(im, arm), imgs_g)
                rows.append({"dataset": a.dataset, "arm": arm, "kind": "learned",
                             "device": "cuda-4090", **st, "family": "all", "level": 0})
                print(f"  learned-gpu {arm:12s} {st['ms_median']:9.1f} ms (n={st['n_samples']})")

    write = not CSV.exists()
    with open(CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS + ["family", "level"], extrasaction="ignore")
        if write:
            w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\n追加 {len(rows)} 行 -> {CSV}")


if __name__ == "__main__":
    main()
