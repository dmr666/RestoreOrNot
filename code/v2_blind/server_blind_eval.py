# -*- coding: utf-8 -*-
"""论文五 v2 · 服务器端检测评测：blind_auto / blind_gate 两个新臂。

流程（每格 dataset × family × level）：
  1. 读 val 干净图 → degrade.py 同一退化(确定性种子) → 中心裁剪(GC10 256², NEU 200²)
  2. 估计器 batch 推理（GPU）→ pred_family + 5 维参数 → 写出逐图预测 CSV
  3. 两个臂各写一套图：blind_auto（按预测族施加逆）/ blind_gate（clean、低照度不处理）
  4. 对每套图跑 YOLO ONNX FP32 val（device=cpu，与旧矩阵同口径）→ 写 out/results_blind.csv

用法（服务器）：
  cd /root/rd_paper5/scripts_v2
  export RD_ROOT=/root/rd_paper5 RD_SCRIPTS=/root/rd_paper5/rd
  python server_blind_eval.py --ckpt /root/rd_paper5/est/est_v1.pt
  # 冒烟：--cells "haze:2" --datasets gc10 --chunk 8
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch

import v2_common as V
import degrade as DG
import server_eval as SE          # 复用 imread_u8 / imwrite_u8 / coco_by_size
from est_eval import center_crop, predict_bgr, load_model
import blind_restore as BLR

CSV_OUT = V.OUT / "results_blind.csv"
KEYS = ("dataset", "family", "level", "arm")
ARMS = ("blind_auto", "blind_gate")
PRED_DIR = V.OUT / "preds_per_cell"


def read_rows():
    if not CSV_OUT.exists():
        return []
    with open(CSV_OUT, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def upsert(row: dict):
    key = tuple(str(row[k]) for k in KEYS)
    rows = [r for r in read_rows() if tuple(str(r.get(k)) for k in KEYS) != key]
    rows.append({k: str(v) for k, v in row.items()})
    fields = list(dict.fromkeys([k for r in rows for k in r]))
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def done(dataset, family, level, arm) -> bool:
    key = (dataset, family, str(level), arm)
    return any(tuple(str(r.get(k)) for k in KEYS) == key for r in read_rows())


def _write_yaml(dest: Path, ds: str):
    yaml = dest / "rd_det.yaml"
    yaml.write_text(f"path: {dest.as_posix()}\ntrain: images\nval: images\ntest: images\n"
                    f"nc: {V.NC[ds]}\nnames: {V.NAMES[ds]}\n", encoding="utf-8")
    return yaml


def run_cell(ds: str, family: str, level: int, model, est_device: str, det_device: str,
             chunk: int, force: bool, keep: bool) -> None:
    if all(done(ds, family, level, a) for a in ARMS) and not force:
        print(f"  [skip] {ds} {family} L{level} (两臂已完成)")
        return
    files = sorted(p for p in (V.CLEAN[ds] / V.SPLIT / "images").iterdir() if p.is_file())
    src_lbl = V.CLEAN[ds] / V.SPLIT / "labels"
    dests = {a: V.TMP / f"{ds}_{family}_L{level}_{a}" for a in ARMS}

    t0 = time.perf_counter()
    pred_rows = []
    for a, dest in dests.items():
        if dest.exists():
            shutil.rmtree(dest)
        (dest / "images").mkdir(parents=True, exist_ok=True)
        (dest / "labels").mkdir(parents=True, exist_ok=True)

    tp = {} if family == "clean" else DG.level_params(family, level, ds)
    try:
        for i0 in range(0, len(files), chunk):
            part = files[i0:i0 + chunk]
            deg_imgs, crops, stems = [], [], []
            for p in part:
                bgr = SE.imread_u8(p)
                if family != "clean":
                    bgr = DG.degrade(bgr, family, level, name=p.stem, dataset=ds)
                deg_imgs.append(bgr)
                crops.append(center_crop(bgr, ds))
                stems.append(p.stem)
            preds = predict_bgr(model, crops, ds, est_device)
            for p, bgr, pr, stem in zip(part, deg_imgs, preds, stems):
                img_auto = BLR.apply_mode(bgr, pr, "auto")
                img_gate = BLR.apply_mode(bgr, pr, "gate")
                SE.imwrite_u8(dests["blind_auto"] / "images" / p.name, img_auto)
                SE.imwrite_u8(dests["blind_gate"] / "images" / p.name, img_gate)
                lbl = src_lbl / f"{stem}.txt"
                for a in ARMS:
                    if lbl.exists():
                        shutil.copy2(lbl, dests[a] / "labels" / lbl.name)
                row = {"dataset": ds, "family": family, "level": level, "image": stem}
                row.update(pr)
                for k in V.REG_KEYS:
                    row["true_" + k] = tp.get(k, "")
                pred_rows.append(row)
            print(f"  [{ds} {family} L{level}] {min(i0 + chunk, len(files))}/{len(files)} "
                  f"preds={sum(1 for r in pred_rows if r['pred_family'] == family)}/{len(pred_rows)} "
                  f"t={time.perf_counter() - t0:.0f}s", flush=True)

        # 逐图预测落盘（每格一个 CSV，改参数重跑时覆盖）
        PRED_DIR.mkdir(parents=True, exist_ok=True)
        tag = f"{ds}_{family}_L{level}"
        fields = ["dataset", "family", "level", "image", "pred_family"] + \
                 ["pred_" + k for k in V.REG_KEYS] + ["true_" + k for k in V.REG_KEYS]
        with open(PRED_DIR / f"{tag}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in pred_rows:
                w.writerow({k: r.get(k, "") for k in fields})

        acc = float(np.mean([r["pred_family"] == family for r in pred_rows]))
        for a in ARMS:
            if done(ds, family, level, a) and not force:
                print(f"  [skip arm] {ds} {family} L{level} {a}")
                continue
            onnx = V.onnx_fp32(ds)
            gt_json = V.gt_json(ds)
            dest = dests[a]
            yaml = _write_yaml(dest, ds)
            from ultralytics import YOLO
            r = YOLO(str(onnx)).val(data=str(yaml), split="val", imgsz=V.IMGSZ,
                                    conf=V.CONF, iou=V.IOU, save_json=True,
                                    project=str(V.RUNS), name=f"{ds}_{family}_L{level}_{a}",
                                    exist_ok=True, plots=False, verbose=False,
                                    device=det_device)
            row = {"dataset": ds, "family": family, "level": level, "arm": a,
                   "imgsz": V.IMGSZ, "n_images": len(files),
                   "mAP50": round(float(r.box.map50), 5),
                   "mAP50_95": round(float(r.box.map), 5),
                   "pred_fam_acc_cell": round(acc, 4),
                   "det_ms_infer": round(float(r.speed.get("inference", float("nan"))), 3),
                   "host": "bitahub-4090"}
            row["level_params"] = ",".join(f"{k}={v}" for k, v in sorted(tp.items())) or "n/a"
            row["levels_version"] = ("calibrated_v1" if family in DG.CALIBRATED_LEVELS.get(ds, {})
                                     else ("clean" if family == "clean" else "default_v0"))
            pred_json = Path(r.save_dir) / "predictions.json"
            if pred_json.exists():
                preds = json.loads(pred_json.read_text(encoding="utf-8"))
                pred_ids = {str(x["image_id"]) for x in preds}
                gt_ids = {str(im["id"]) for im in
                          json.loads(gt_json.read_text(encoding="utf-8"))["images"]}
                unknown = pred_ids - gt_ids
                if unknown:
                    raise RuntimeError(f"预测含 GT 之外的 image_id {len(unknown)}")
                row["n_pred_imgs"] = len(pred_ids)
                row["n_img_no_pred"] = len(gt_ids) - len(pred_ids)
                row.update({k: round(v, 5) for k, v in SE.coco_by_size(gt_json, pred_json).items()})
                row["coco_valid"] = 1
            upsert(row)
            print(f"  [{ds} {family} L{level} {a}] mAP50={row['mAP50']:.4f} "
                  f"mAP50_95={row['mAP50_95']:.4f} pred_acc={acc:.3f}", flush=True)
    except Exception:
        with open(V.LOGS / "errors_blind.log", "a", encoding="utf-8") as f:
            f.write(f"{ds}_{family}_L{level}\n{traceback.format_exc()}\n")
        print(f"  [ERR] {ds} {family} L{level}: see errors_blind.log", flush=True)
    finally:
        if not keep:
            for dest in dests.values():
                shutil.rmtree(dest, ignore_errors=True)
        print(f"  [cell done] {ds} {family} L{level} wall={time.perf_counter() - t0:.0f}s",
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(V.EST / "est_v1.pt"))
    ap.add_argument("--datasets", default="gc10,neu")
    ap.add_argument("--cells", default="", help='空=13 格全跑；或 "haze:2,motion:3"')
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--est-device", default="")
    ap.add_argument("--det-device", default="cpu")
    args = ap.parse_args()

    est_device = args.est_device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, est_device)
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    if args.cells:
        cells = [(f, int(l or 0)) for f, _, l in (x.partition(":") for x in args.cells.split(","))]
    else:
        cells = V.DEGRADATIONS
    print(f"[blind_eval] est_device={est_device} det_device={args.det_device} "
          f"datasets={datasets} cells={len(cells)} arms={ARMS}", flush=True)
    t0 = time.perf_counter()
    for ds in datasets:
        for family, level in cells:
            print(f"\n=== {ds} {family} L{level} ===", flush=True)
            run_cell(ds, family, level, model, est_device, args.det_device,
                     args.chunk, args.force, args.keep)
    print(f"\n[blind_eval] ALL DONE in {(time.perf_counter() - t0) / 60:.1f} min -> {CSV_OUT}",
          flush=True)


if __name__ == "__main__":
    main()
