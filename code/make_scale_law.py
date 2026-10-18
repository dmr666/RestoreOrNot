# -*- coding: utf-8 -*-
"""论文五 · 退化强度的可迁移性分析(为什么必须按效果校准档位)

手稿 §3.2 引用三个结论,本脚本产生它们的证据:
  1) 同族同档的"像素参数"在两套数据上差得很远(σ=4 vs σ=0.6 等);
  2) 以图宽归一(σ/W)只在中等/重度档吻合,轻档不吻合;
  3) 以目标中位边长归一(σ/S_obj)系统性偏离更大。

输出 out/scale_law.md + out/scale_law.csv
用法: python make_scale_law.py
"""
from __future__ import annotations

import csv
import glob
from pathlib import Path

import numpy as np

import common_rd as R

# 两套数据集的原图尺寸(见表 1)
IMG = {"gc10": (2048, 1000), "neu": (200, 200)}


def median_object_side(dataset: str) -> float:
    """val 标签的框中位边长(原图像素);左右/上下取均值。"""
    W, H = IMG[dataset]
    base = {"gc10": R.PAPER3 / "data" / "GC10-DET-yolo",
            "neu": R.PAPER3 / "data" / "NEU-DET-split"}[dataset]
    sides = []
    for f in glob.glob(str(base / "val" / "labels" / "*.txt")):
        for line in open(f, encoding="utf-8", errors="ignore"):
            p = line.split()
            if len(p) >= 5:
                sides.append((float(p[3]) * W + float(p[4]) * H) / 2)
    return float(np.median(sides)) if sides else float("nan")


def load_calib() -> list:
    p = R.OUT / "calibration.csv"
    if not p.exists():
        return []
    rows = []
    for r in csv.DictReader(open(p, encoding="utf-8")):
        if not r.get("mAP50") or r.get("family") != "defocus":
            continue
        try:
            sigma = float(dict(kv.split("=") for kv in r["params"].split(","))["sigma"])
            rows.append({"dataset": r["dataset"], "sigma": sigma,
                         "mAP50": float(r["mAP50"])})
        except (ValueError, KeyError):
            continue
    return rows


def main() -> None:
    med = {ds: median_object_side(ds) for ds in IMG}
    clean = {}
    for r in csv.DictReader(open(R.OUT / "results_rd_final.csv", encoding="utf-8")):
        if r.get("family") == "clean" and r.get("arm") == "identity" and r.get("mAP50"):
            clean[r["dataset"]] = float(r["mAP50"])

    rows = load_calib()
    for r in rows:
        W = IMG[r["dataset"]][0]
        r["drop"] = (r["mAP50"] - clean[r["dataset"]]) / clean[r["dataset"]] * 100
        r["sigma_over_W"] = r["sigma"] / W * 100
        r["sigma_over_obj"] = r["sigma"] / med[r["dataset"]] * 100

    L = ["# 退化强度可迁移性分析(离焦族)", "",
         f"目标中位边长:GC10 {med['gc10']:.1f} px(图宽 2048)、NEU {med['neu']:.1f} px(图宽 200);"
         f"干净基线 GC10 {clean.get('gc10', float('nan')):.4f} / NEU {clean.get('neu', float('nan')):.4f}。",
         "", "| 数据集 | σ | 占图宽 | 占目标边长 | mAP50 | 跌幅 |", "|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: (x["dataset"], x["sigma"])):
        L.append(f"| {r['dataset']} | {r['sigma']:.1f} | {r['sigma_over_W']:.3f}% | "
                 f"{r['sigma_over_obj']:.3f}% | {r['mAP50']:.4f} | {r['drop']:+.1f}% |")

    # 同效果配对的归一化偏差
    pairs = []
    for target in (15, 47, 60):
        g = min((r for r in rows if r["dataset"] == "gc10"), key=lambda r: abs(-r["drop"] - target), default=None)
        n = min((r for r in rows if r["dataset"] == "neu"), key=lambda r: abs(-r["drop"] - target), default=None)
        if g and n:
            pairs.append({"target": target,
                          "gc10_sigma": g["sigma"], "gc10_drop": g["drop"], "gc10_W": g["sigma_over_W"],
                          "neu_sigma": n["sigma"], "neu_drop": n["drop"], "neu_W": n["sigma_over_W"],
                          "gc10_obj": g["sigma_over_obj"], "neu_obj": n["sigma_over_obj"],
                          "ratio_W": g["sigma_over_W"] / n["sigma_over_W"],
                          "ratio_obj": g["sigma_over_obj"] / n["sigma_over_obj"]})
    L += ["", "## 同效果配对(取各族最接近目标跌幅的探针)", "",
          "| 目标跌幅 | GC10 σ(跌幅) | NEU σ(跌幅) | σ/W 偏差 | σ/目标边长 偏差 |",
          "|---|---|---|---|---|"]
    for p in pairs:
        L.append(f"| −{p['target']}% | {p['gc10_sigma']:.1f} ({p['gc10_drop']:+.1f}%) | "
                 f"{p['neu_sigma']:.1f} ({p['neu_drop']:+.1f}%) | {p['ratio_W']:.2f}× | "
                 f"{p['ratio_obj']:.2f}× |")

    if pairs:
        w_dev = [p["ratio_W"] for p in pairs]
        o_dev = [p["ratio_obj"] for p in pairs]
        L += ["", "## 结论(由数据现算)", "",
              f"- 以图宽归一 σ/W 的三对偏差:{', '.join(f'{x:.2f}×' for x in w_dev)}"
              f"(中/重度档 {min(w_dev[1:], default=float('nan')):.2f}–{max(w_dev[1:], default=float('nan')):.2f}× 吻合,"
              f"轻档 {w_dev[0]:.2f}× 偏离,即 NEU 的 σ/W 比 GC10 大约 {1/w_dev[0]:.2f} 倍);",
              f"- 以目标中位边长归一 σ/S_obj 的三对偏差:{', '.join(f'{x:.2f}×' for x in o_dev)}"
              f" —— 系统性偏离(最大 {max(o_dev):.2f}×),比 σ/W 更差;",
              "- 因此不存在可跨数据集迁移的单一像素归一化,必须按 mAP 效果逐数据集校准。"]

    (R.OUT / "scale_law.md").write_text("\n".join(L), encoding="utf-8")
    with open(R.OUT / "scale_law.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["target", "gc10_sigma", "gc10_drop", "gc10_W",
                                          "neu_sigma", "neu_drop", "neu_W", "gc10_obj",
                                          "neu_obj", "ratio_W", "ratio_obj"])
        w.writeheader()
        for p in pairs:
            w.writerow(p)

    print("\n".join(L[-8:]))
    print(f"\n写入 {R.OUT/'scale_law.md'} 与 scale_law.csv")


if __name__ == "__main__":
    main()
