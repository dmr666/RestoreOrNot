# -*- coding: utf-8 -*-
"""论文五 · 多随机种子评测(服务器版)

为什么单独一个文件:`server_eval.py` 正在跑 tier1,改它的 schema(加 seed 键)会让
同一 CSV 里的旧行(无 seed)与新行(有 seed)混在一起。这里独立成文,结果写独立 CSV。

用途:配对统计(配对 t/Wilcoxon + Holm)需要每个 (cell, arm) 在多个训练种子上的重复。
本脚本按种子切换检测器(ONNX FP32),其余口径与 tier1 完全一致。

用法:
  python server_multiseed.py --dataset gc10 --seeds 7,13,99,2024 \
      --cells "clean:0,haze:2,lowlight_noise:2" --arms identity,bilateral,edsr
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server_common as C      # noqa: E402
import degrade as DG           # noqa: E402
import restore as RS           # noqa: E402
from server_eval import build_set, coco_by_size, imread_u8, imwrite_u8, LEARNED  # noqa: E402

CSV = C.OUT / "results_multiseed.csv"
KEYS = ("dataset", "seed", "family", "level", "arm")
GT_DIR = C.ROOT / "gt"


def onnx_for(dataset: str, seed: int, scale: str = "n") -> Path:
    return C.MODELS / f"{dataset}_{scale}_base_seed{seed}_fp32.onnx"


def read_rows() -> list:
    return list(csv.DictReader(open(CSV, encoding="utf-8"))) if CSV.exists() else []


def done(key: tuple) -> bool:
    return any(tuple(str(r.get(k)) for k in KEYS) == key for r in read_rows())


def upsert(row: dict) -> None:
    key = tuple(str(row[k]) for k in KEYS)
    rows = [r for r in read_rows() if tuple(str(r.get(k)) for k in KEYS) != key]
    rows.append({k: str(v) for k, v in row.items()})
    fields = list(dict.fromkeys([k for r in rows for k in r]))
    with open(CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def eval_cell(dataset: str, seed: int, family: str, level: int, arm: str,
              restorer, force: bool, det_device: str = "cpu") -> None:
    key = (dataset, str(seed), family, str(level), arm)
    if done(key) and not force:
        print(f"  [skip] {dataset} seed{seed} {family} L{level} {arm}")
        return
    onnx = onnx_for(dataset, seed)
    gt = GT_DIR / f"gt_{dataset}_val_base1_stem_eq640.json"
    if not onnx.exists() or not gt.exists():
        print(f"  [skip] 缺文件 {onnx.name if not onnx.exists() else gt.name}")
        return

    tag = f"s{seed}_{dataset}_{family}_L{level}_{arm}"
    dest = C.TMP / tag
    print(f"\n=== {tag} ===")
    try:
        st = build_set(dataset, family, level, arm, dest, restorer)
        from ultralytics import YOLO
        r = YOLO(str(onnx)).val(data=str(dest / "rd_det.yaml"), split="val",
                                imgsz=C.IMGSZ, conf=C.CONF, iou=C.IOU, save_json=True,
                                project=str(C.RUNS), name=tag, exist_ok=True,
                                plots=False, verbose=False, device=det_device)
        row = {"dataset": dataset, "seed": seed, "family": family, "level": level,
               "arm": arm, "imgsz": C.IMGSZ, "n_images": st["n_images"],
               "mAP50": round(float(r.box.map50), 5),
               "mAP50_95": round(float(r.box.map), 5),
               "restore_ms_median": st["restore_ms_median"],
               "host": "server-gpu"}
        p = DG.level_params(family, level, dataset) if family != "clean" else {}
        row["level_params"] = ",".join(f"{k}={v}" for k, v in sorted(p.items())) or "n/a"
        row["levels_version"] = ("calibrated_v1" if family in DG.CALIBRATED_LEVELS.get(dataset, {})
                                 else ("clean" if family == "clean" else "default_v0"))
        pj = Path(r.save_dir) / "predictions.json"
        if pj.exists():
            row.update({k: round(v, 5) for k, v in coco_by_size(gt, pj).items()})
            row["coco_valid"] = 1
        upsert(row)
        print(f"  mAP50={row['mAP50']:.4f} AP50={row.get('AP50', 0):.4f}")
    except Exception as e:
        print(f"  [ERR] {tag}: {type(e).__name__}: {e}")
        with open(C.LOGS / "errors_multiseed.log", "a", encoding="utf-8") as f:
            f.write(f"{tag}\n{traceback.format_exc()}\n")
    finally:
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", action="append", default=None)
    ap.add_argument("--seeds", default="7,13,99,2024")
    ap.add_argument("--cells", default="clean:0,haze:2,lowlight_noise:2")
    ap.add_argument("--arms", default="identity,bilateral,edsr")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--det-device", default="cpu")
    a = ap.parse_args()

    datasets = a.dataset or ["gc10", "neu"]
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    cells = [(f, int(l or 0)) for f, _, l in (x.partition(":") for x in a.cells.split(","))]
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]

    restorer = None
    if any(x in LEARNED for x in arms):
        from learned_arms import LearnedArms
        restorer = LearnedArms(C.WEIGHTS, device="cuda",
                               edsr_pkg_paths=[str(C.ROOT / "src_paper1_edsr")])
        restorer.apply(np.zeros((384, 384, 3), np.uint8),
                       next(x for x in arms if x in LEARNED))

    jobs = [(d, s, f, l, arm) for d in datasets for s in seeds
            for (f, l) in cells for arm in arms]
    print(f"多种子任务 {len(jobs)} 格 | 数据集 {datasets} | 种子 {seeds}")
    t0 = time.perf_counter()
    for d, s, f, l, arm in jobs:
        eval_cell(d, s, f, l, arm, restorer, a.force, a.det_device)
    print(f"\n完成 {len(jobs)} 格,用时 {(time.perf_counter()-t0)/60:.1f} min -> {CSV}")


if __name__ == "__main__":
    main()
