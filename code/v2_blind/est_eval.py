# -*- coding: utf-8 -*-
"""盲退化估计器评测（可单独跑小样本冒烟，也产出完整预测 CSV）。

输出：
  out/est_predictions.csv     逐图预测（dataset,family,level,image,pred_family,pred_<5 维>,true_<5 维>）
  out/est_eval_summary.json   族别准确率（逐格 + 总）与参数误差（逐族 MAE/RMSE）

用法：
  python est_eval.py --ckpt /root/rd_paper5/est/est_v1.pt [--max-images 60]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

import v2_common as V
import degrade as DG
from est_model import DegEstimator
from est_data import imread_u8, crop_to_input

_CALIB_CACHE = None


def get_calib():
    """可选后校准表 out/est_calib.json（est_calibrate.py 产出）；不存在则不做校准。"""
    global _CALIB_CACHE
    if _CALIB_CACHE is None:
        p = V.OUT / "est_calib.json"
        if p.exists():
            _CALIB_CACHE = json.loads(p.read_text(encoding="utf-8"))
        else:
            _CALIB_CACHE = {}
    return _CALIB_CACHE


def center_crop(bgr: np.ndarray, ds: str) -> np.ndarray:
    C = V.CROP[ds]
    H, W = bgr.shape[:2]
    if H < C or W < C:
        scale = max(C / H, C / W)
        bgr = cv2.resize(bgr, (int(round(W * scale)), int(round(H * scale))),
                         interpolation=cv2.INTER_LINEAR)
        H, W = bgr.shape[:2]
    y0 = (H - C) // 2
    x0 = (W - C) // 2
    return bgr[y0:y0 + C, x0:x0 + C]


@torch.no_grad()
def predict_bgr(model, crops_bgr: list, ds: str, device: str, batch: int = 32) -> list:
    """对一组 BGR 裁剪块推理，返回绝对参数（未用到的维度也给出，便于诊断）。"""
    out = []
    for i in range(0, len(crops_bgr), batch):
        chunk = crops_bgr[i:i + batch]
        in_ch = int(getattr(model, "in_ch", 3))
        x = np.stack([crop_to_input(c, in_ch) for c in chunk])
        logits, reg = model(torch.from_numpy(x).to(device))
        pr = reg.float().cpu().numpy()
        cls = logits.argmax(1).cpu().numpy()
        calib = get_calib()
        for j in range(len(chunk)):
            fam_name = V.FAMILIES5[int(cls[j])]
            d = {"pred_family": fam_name}
            for k, key in enumerate(V.REG_KEYS):
                v = float(pr[j, k])
                ent = calib.get(f"{ds}|{fam_name}|{key}")
                if ent is not None and key in V.FAM_DIMS[fam_name]:
                    v = ent["a"] * v + ent["b"]
                v = float(np.clip(v, 0.0, 1.0))
                d["pred_" + key] = round(V.denorm_param(ds, key, v), 4)
            out.append(d)
    return out


def load_model(ckpt: str, device: str):
    c = torch.load(ckpt, map_location="cpu")
    in_ch = int(c.get("in_ch", 3))
    m = DegEstimator(n_cls=c.get("n_cls", 5), n_reg=c.get("n_reg", 5),
                     width=c.get("width", 24), cin=in_ch)
    m.load_state_dict(c["state_dict"])
    m.to(device).eval()
    m.in_ch = in_ch
    return m


def run_cells(model, device: str, max_images: int = 0, datasets=("gc10", "neu"),
              cells=None, csv_path: Path | None = None) -> list:
    cells = cells or V.DEGRADATIONS
    rows = []
    for ds in datasets:
        files = sorted(p for p in (V.CLEAN[ds] / V.SPLIT / "images").iterdir() if p.is_file())
        if max_images and max_images < len(files):
            idx = np.linspace(0, len(files) - 1, max_images).round().astype(int)
            files = [files[i] for i in idx]
        for family, level in cells:
            bgr_list, meta = [], []
            for p in files:
                bgr = imread_u8(p)
                if family != "clean":
                    bgr = DG.degrade(bgr, family, level, name=p.stem, dataset=ds)
                bgr_list.append(center_crop(bgr, ds))
                meta.append(p.stem)
            preds = predict_bgr(model, bgr_list, ds, device)
            tp = {} if family == "clean" else DG.level_params(family, level, ds)
            for stem, pr in zip(meta, preds):
                row = {"dataset": ds, "family": family, "level": level, "image": stem}
                row.update(pr)
                for key in V.REG_KEYS:
                    row["true_" + key] = tp.get(key, "")
                rows.append(row)
            acc = np.mean([r["pred_family"] == family for r in rows[-len(meta):]])
            print(f"[est_eval] {ds:4s} {family:14s} L{level} n={len(meta)} cls_acc={acc:.3f}",
                  flush=True)
    if csv_path is not None:
        fields = ["dataset", "family", "level", "image", "pred_family"] + \
                 ["pred_" + k for k in V.REG_KEYS] + ["true_" + k for k in V.REG_KEYS]
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in fields})
    return rows


def summarize(rows: list) -> dict:
    import collections
    by_cell = collections.defaultdict(lambda: [0, 0])
    confusion = collections.defaultdict(int)
    param_err = collections.defaultdict(list)
    for r in rows:
        key = (r["dataset"], r["family"], str(r["level"]))
        by_cell[key][0] += 1
        ok = r["pred_family"] == r["family"]
        by_cell[key][1] += int(ok)
        confusion[(r["family"], r["pred_family"])] += 1
        if r["family"] in V.FAMILIES4:
            for k in V.FAM_DIMS[r["family"]]:
                tv = r.get("true_" + k, "")
                if tv != "" and tv is not None:
                    param_err[(r["dataset"], r["family"], k)].append(float(r["pred_" + k]) - float(tv))
    cells = {}
    tot = [0, 0]
    for (ds, fam, lv), (n, c) in sorted(by_cell.items()):
        cells[f"{ds}|{fam}|L{lv}"] = {"n": n, "acc": round(c / n, 4)}
        tot[0] += n
        tot[1] += c
    perr = {}
    for (ds, fam, k), v in sorted(param_err.items()):
        a = np.asarray(v, dtype=float)
        perr[f"{ds}|{fam}|{k}"] = {"n": len(a),
                                   "mae": round(float(np.mean(np.abs(a))), 4),
                                   "rmse": round(float(np.sqrt(np.mean(a ** 2))), 4),
                                   "bias": round(float(np.mean(a)), 4)}
    return {"overall_acc": round(tot[1] / max(tot[0], 1), 4), "n": tot[0], "cells": cells,
            "param_error": perr,
            "confusion": {f"{k[0]}|{k[1]}": int(v) for k, v in sorted(confusion.items())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=str(V.EST / "est_v1.pt"))
    ap.add_argument("--max-images", type=int, default=0, help="0=全部 val 图；>0=每格等距抽 N 张冒烟")
    ap.add_argument("--out-csv", type=str, default=str(V.OUT / "est_predictions.csv"))
    ap.add_argument("--summary", type=str, default=str(V.OUT / "est_eval_summary.json"))
    ap.add_argument("--device", type=str, default="")
    args = ap.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, device)
    rows = run_cells(model, device, max_images=args.max_images, csv_path=Path(args.out_csv))
    summ = summarize(rows)
    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=2)
    print(f"[est_eval] overall_acc={summ['overall_acc']} n={summ['n']} -> {args.summary}",
          flush=True)


if __name__ == "__main__":
    main()
