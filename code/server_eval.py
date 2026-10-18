# -*- coding: utf-8 -*-
"""论文五 · 服务器端评测器(AutoDL, GPU)

职责:对每个 (dataset, family, level, arm) 格
  1. 用**同一份** degrade.py(内含校准档位)生成退化图;
  2. 施加复原臂(经典:identity/clahe/bilateral;学习式:edsr/realesrgan/dncnn);
  3. 用 ONNX FP32 检测器 val(imgsz=640, conf=0.001, iou=0.7, save_json);
  4. 用**随包上传的 eq640 GT**跑 COCOeval,得到 mAP50 与逐尺寸 AP;
  5. 追加一行到 out/results_learned.csv(带 level_params / levels_version 出处)。

口径与本地 scripts/eval_arms.py 完全一致,唯一差别是执行设备(GPU)与臂集合。

用法:
  python server_eval.py --bridge                       # 跨机对表(4 格)
  python server_eval.py --dataset gc10 --arms edsr,realesrgan,dncnn
  python server_eval.py --preset tier1                 # 两数据集 × 12 退化格 × 3 学习臂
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

CSV = C.OUT / "results_learned.csv"
KEYS = ("dataset", "family", "level", "arm")
GT_DIR = C.ROOT / "gt"
LEARNED = {"edsr", "realesrgan", "dncnn"}


# ---------------------------------------------------------------- IO/CSV
def imread_u8(p: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"读图失败:{p}")
    return img


def imwrite_u8(p: Path, img: np.ndarray, q: int = 95) -> None:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        raise RuntimeError(f"编码失败:{p}")
    buf.tofile(str(p))


def read_rows() -> list:
    if not CSV.exists():
        return []
    with open(CSV, encoding="utf-8") as f:
        return list(csv.DictReader(f))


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


def done(dataset: str, family: str, level: int, arm: str) -> bool:
    key = (dataset, family, str(level), arm)
    return any(tuple(str(r.get(k)) for k in KEYS) == key for r in read_rows())


# ---------------------------------------------------------------- COCOeval
def coco_by_size(gt_json: Path, pred_json: Path) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(str(gt_json))
    pred = gt.loadRes(str(pred_json))
    ev = COCOeval(gt, pred, "bbox")
    ev.evaluate(); ev.accumulate(); ev.summarize()
    s = ev.stats
    out = {"AP": float(s[0]), "AP50": float(s[1]), "AP75": float(s[2]),
           "APs": float(s[3]), "APm": float(s[4]), "APl": float(s[5])}

    ev2 = COCOeval(gt, pred, "bbox")
    ev2.params.iouThrs = [0.5]
    ev2.evaluate(); ev2.accumulate()
    prec = ev2.eval["precision"]

    def ap_area(aidx: int) -> float:
        p = prec[0, :, :, aidx, 2]
        p = p[p != -1]
        return float(p.mean()) if p.size else 0.0

    out.update({"AP50_s": ap_area(1), "AP50_m": ap_area(2), "AP50_l": ap_area(3)})
    return out


# ---------------------------------------------------------------- 建集
def build_set(dataset: str, family: str, level: int, arm: str,
              dest: Path, restorer) -> dict:
    src_img = C.CLEAN[dataset] / C.SPLIT / "images"
    src_lbl = C.CLEAN[dataset] / C.SPLIT / "labels"
    files = sorted(p for p in src_img.iterdir() if p.is_file())

    imgdir, lbldir = dest / "images", dest / "labels"
    if dest.exists():
        shutil.rmtree(dest)
    imgdir.mkdir(parents=True, exist_ok=True)
    lbldir.mkdir(parents=True, exist_ok=True)

    times = []
    for p in files:
        bgr = imread_u8(p)
        img = bgr if family == "clean" else DG.degrade(
            bgr, family, level, name=p.stem, dataset=dataset)
        t0 = time.perf_counter()
        if arm in LEARNED:
            img = restorer.apply(img, arm)
        else:
            img = RS.restore(img, arm, family, level, dataset)
        if torch_cuda_sync():
            pass
        times.append((time.perf_counter() - t0) * 1000.0)
        imwrite_u8(imgdir / p.name, img)
        lbl = src_lbl / f"{p.stem}.txt"
        if lbl.exists():
            shutil.copy2(lbl, lbldir / lbl.name)

    yaml = dest / "rd_det.yaml"
    yaml.write_text(f"path: {dest.as_posix()}\ntrain: images\nval: images\ntest: images\n"
                    f"nc: {C.NC[dataset]}\nnames: {C.NAMES[dataset]}\n", encoding="utf-8")
    t = np.asarray(times, dtype=float)
    return {"n_images": len(files), "restore_ms_median": round(float(np.median(t)), 2),
            "restore_ms_mean": round(float(t.mean()), 2)}


def torch_cuda_sync() -> bool:
    """GPU 上计时必须同步,否则测到的是排队时间。"""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass
    return False


# ---------------------------------------------------------------- 单格
def eval_cell(dataset: str, family: str, level: int, arm: str,
              restorer, force: bool, keep: bool, det_device: str = "cpu") -> dict | None:
    if done(dataset, family, level, arm) and not force:
        print(f"  [skip] {dataset} {family} L{level} {arm}")
        return None
    onnx = C.onnx_fp32(dataset)
    if not onnx.exists():
        print(f"  [skip] 缺模型 {onnx}")
        return None
    gt_json = GT_DIR / f"gt_{dataset}_val_base1_stem_eq640.json"
    if not gt_json.exists():
        print(f"  [skip] 缺 GT {gt_json}")
        return None

    tag = f"{dataset}_{family}_L{level}_{arm}"
    dest = C.TMP / tag
    print(f"\n=== {tag} ===")
    try:
        st = build_set(dataset, family, level, arm, dest, restorer)
        print(f"  建集 {st['n_images']} 张 | 复原/臂耗时中位 {st['restore_ms_median']} ms/张")

        from ultralytics import YOLO
        r = YOLO(str(onnx)).val(data=str(dest / "rd_det.yaml"), split="val",
                                imgsz=C.IMGSZ, conf=C.CONF, iou=C.IOU,
                                save_json=True, project=str(C.RUNS), name=tag,
                                exist_ok=True, plots=False, verbose=False,
                                device=det_device)
        row = {"dataset": dataset, "family": family, "level": level, "arm": arm,
               "imgsz": C.IMGSZ, "n_images": st["n_images"],
               "mAP50": round(float(r.box.map50), 5),
               "mAP50_95": round(float(r.box.map), 5),
               "restore_ms_median": st["restore_ms_median"],
               "det_ms_infer": round(float(r.speed.get("inference", float("nan"))), 3),
               "host": "server-gpu"}
        p = DG.level_params(family, level, dataset) if family != "clean" else {}
        row["level_params"] = ",".join(f"{k}={v}" for k, v in sorted(p.items())) or "n/a"
        row["levels_version"] = ("calibrated_v1" if family in DG.CALIBRATED_LEVELS.get(dataset, {})
                                 else ("clean" if family == "clean" else "default_v0"))

        pred_json = Path(r.save_dir) / "predictions.json"
        if pred_json.exists():
            preds = json.loads(pred_json.read_text(encoding="utf-8"))
            pred_ids = {str(x["image_id"]) for x in preds}
            gt_ids = {str(im["id"]) for im in
                      json.loads(gt_json.read_text(encoding="utf-8"))["images"]}
            unknown = pred_ids - gt_ids
            if unknown:
                raise RuntimeError(f"预测含 GT 之外的 image_id {len(unknown)} 个,例:{sorted(unknown)[:3]}")
            row["n_pred_imgs"] = len(pred_ids)
            row["n_img_no_pred"] = len(gt_ids) - len(pred_ids)
            row.update({k: round(v, 5) for k, v in coco_by_size(gt_json, pred_json).items()})
            row["coco_valid"] = 1
            print(f"  mAP50={row['mAP50']:.4f} AP50={row['AP50']:.4f} "
                  f"AP50_s={row['AP50_s']:.3f} AP50_m={row['AP50_m']:.3f} "
                  f"AP50_l={row['AP50_l']:.3f} | 无检出图 {row['n_img_no_pred']}")
        else:
            print("  [WARN] 无 predictions.json")
        upsert(row)
        return row
    except Exception as e:
        print(f"  [ERR] {tag}: {type(e).__name__}: {e}")
        with open(C.LOGS / "errors.log", "a", encoding="utf-8") as f:
            f.write(f"{tag}\n{traceback.format_exc()}\n")
        return None
    finally:
        if not keep and dest.exists():
            shutil.rmtree(dest, ignore_errors=True)


# ---------------------------------------------------------------- 预设
PRESETS = {
    "bridge": {"datasets": ["gc10", "neu"], "cells": [("clean", 0), ("haze", 2)],
               "arms": ["identity"]},
    "tier1": {"datasets": ["gc10", "neu"], "cells": C.DEGRADATIONS,
              "arms": C.LEARNED_ARMS},
    "tier2": {"datasets": ["gc10", "neu"],
              "cells": [("defocus", 2), ("motion", 2), ("lowlight_noise", 2), ("haze", 2)],
              "arms": C.LEARNED_ARMS},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS))
    ap.add_argument("--dataset", action="append", default=None)
    ap.add_argument("--cells", help='"clean:0,haze:2"')
    ap.add_argument("--arms", help="逗号分隔:edsr,realesrgan,dncnn,identity,clahe,bilateral")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--device", default="cuda",
                    help="复原臂设备(学习式臂在 GPU 上跑)")
    ap.add_argument("--det-device", default="cpu",
                    help="检测器设备:固定 cpu,与本机本地跑批完全同口径(ONNX CPU EP)")
    a = ap.parse_args()

    if a.preset:
        cfg = PRESETS[a.preset]
        datasets = cfg["datasets"]; cells = cfg["cells"]; arms = cfg["arms"]
    else:
        datasets = a.dataset or ["gc10"]
        cells = [(f, int(l or 0)) for f, _, l in
                 (x.partition(":") for x in a.cells.split(","))]
        arms = [x.strip() for x in a.arms.split(",") if x.strip()]

    need_learned = [x for x in arms if x in LEARNED]
    restorer = None
    if need_learned:
        from learned_arms import LearnedArms
        restorer = LearnedArms(C.WEIGHTS, device=a.device,
                               edsr_pkg_paths=[str(C.ROOT / "src_paper1_edsr")])
        # 预热:第一次前向含 CUDA 初始化,不计入正式计时
        dummy = np.zeros((384, 384, 3), np.uint8)
        for arm in need_learned:
            restorer.apply(dummy, arm)
        print(f"学习式臂预热完成:{need_learned}(device={a.device})")

    jobs = [(d, f, l, arm) for d in datasets for (f, l) in cells for arm in arms]
    print(f"任务 {len(jobs)} 格 | 数据集 {datasets}")
    t0 = time.perf_counter()
    for d, f, l, arm in jobs:
        eval_cell(d, f, l, arm, restorer, a.force, a.keep, a.det_device)
    print(f"\n完成 {len(jobs)} 格,用时 {(time.perf_counter()-t0)/60:.1f} min -> {CSV}")


if __name__ == "__main__":
    main()
