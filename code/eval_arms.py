# -*- coding: utf-8 -*-
"""论文五 · 逐格评测:build(退化+复原) -> ultralytics val -> COCOeval 分档 -> CSV

口径与论文四主矩阵逐字段一致:
  imgsz=640, conf=0.001, iou=0.7, 模型 = ONNX FP32, COCOeval 面积分档 eq640, split=val。
GT 直接复用论文四的 ensure_gt(由论文三**干净** val 标签构建):
  本实验只改像素、不改文件名与几何 -> 同一份 GT 合法,且保证两篇论文的 mAP 可比。

纪律:
- 临时图像集"建->评->删",峰值占用一个格(GC10 一格 345 张 JPEG q95 约 400 MB);
- 中文路径一律 imdecode/encode + np.fromfile/tofile(cv2.imread 在中文路径静默失败);
- 每格一行写 out/results_rd.csv,键重复则跳过(--force 覆盖);
- 干净格必须与论文四干净 FP32 行对表,超 TOL 先查口径、不解读。

用法:
  python eval_arms.py --dataset neu --cells "clean:0,haze:2" --arms "identity,dehaze_dcp" --limit 40
  python eval_arms.py --preset gc10_pilot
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
import common_rd as R          # noqa: E402
import degrade as DG           # noqa: E402
import restore as RS           # noqa: E402

# 复用论文四的 COCOeval 与 GT 构建(同一口径,不重写)
PAPER4_SCRIPTS = R.PAPER4 / "scripts"
sys.path.insert(0, str(PAPER4_SCRIPTS))
import ptq_eval as PE          # noqa: E402
import ptq_common as PC        # noqa: E402

CSV = R.OUT / "results_rd.csv"
KEYS = ("dataset", "scale", "seed", "family", "level", "arm", "model_kind")


# ---------------------------------------------------------------- CSV
def read_rows() -> list:
    if not CSV.exists():
        return []
    with open(CSV, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(rows: list) -> None:
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def upsert(row: dict) -> None:
    key = tuple(str(row[k]) for k in KEYS)
    rows = [r for r in read_rows() if tuple(str(r.get(k)) for k in KEYS) != key]
    rows.append(row)
    write_rows(rows)


def done(row_key: tuple) -> bool:
    return any(tuple(str(r.get(k)) for k in KEYS) == row_key for r in read_rows())


# ---------------------------------------------------------------- 图像 IO
def imread_u8(p: Path) -> np.ndarray:
    buf = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"读图失败:{p}")
    return img


def imwrite_u8(p: Path, img: np.ndarray, quality: int = 95) -> None:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"编码失败:{p}")
    buf.tofile(str(p))


# ---------------------------------------------------------------- 建集
def build_set(dataset: str, family: str, level: int, arm: str,
              dest: Path, limit: int = 0) -> dict:
    """生成 <dest>/{images,labels} + yaml;返回统计(含复原耗时中位数)。"""
    src_img = R.CLEAN[dataset] / R.SPLIT / "images"
    src_lbl = R.CLEAN[dataset] / R.SPLIT / "labels"
    files = sorted([p for p in src_img.iterdir() if p.is_file()])
    if limit:
        files = files[:limit]

    imgdir, lbldir = dest / "images", dest / "labels"
    if dest.exists():
        shutil.rmtree(dest)
    imgdir.mkdir(parents=True, exist_ok=True)
    lbldir.mkdir(parents=True, exist_ok=True)

    times = []
    for p in files:
        bgr = imread_u8(p)
        img = bgr if family == "clean" else DG.degrade(bgr, family, level,
                                                       name=p.stem, dataset=dataset)
        t0 = time.perf_counter()
        img = RS.restore(img, arm, family, level, dataset)
        times.append((time.perf_counter() - t0) * 1000.0)
        imwrite_u8(imgdir / p.name, img)
        lbl = src_lbl / f"{p.stem}.txt"
        if lbl.exists():
            shutil.copy2(lbl, lbldir / lbl.name)

    yaml = dest / "rd_det.yaml"
    yaml.write_text(
        f"# 论文五 · {dataset} {family} L{level} arm={arm}(自动生成)\n"
        f"path: {dest.as_posix()}\n"
        f"train: images\nval: images\ntest: images\n"
        f"nc: {R.NC[dataset]}\nnames: {R.NAMES[dataset]}\n",
        encoding="utf-8")

    t = np.asarray(times, dtype=float)
    return {"n_images": len(files), "n_labels": len(list(lbldir.iterdir())),
            "restore_ms_median": round(float(np.median(t)), 3),
            "restore_ms_mean": round(float(t.mean()), 3)}


# ---------------------------------------------------------------- 单格评测
def eval_cell(dataset: str, scale: str, seed: int, family: str, level: int,
              arm: str, limit: int, force: bool, keep: bool) -> dict | None:
    key = (dataset, scale, str(seed), family, str(level), arm, R.MODEL_KIND)
    if done(key) and not force:
        print(f"  [skip] 已有 {key}")
        return None

    onnx = R.onnx_fp32(dataset, scale, seed)
    if not onnx.exists():
        print(f"  [skip] 缺模型 {onnx}")
        return None

    tag = R.cell_tag(dataset, family, level, arm, scale, seed)
    dest = R.TMP / tag
    print(f"\n=== {tag} ===")
    try:
        st = build_set(dataset, family, level, arm, dest, limit)
        print(f"  建集:{st['n_images']} 张(标签 {st['n_labels']}),"
              f"复原耗时中位 {st['restore_ms_median']} ms/张")

        from ultralytics import YOLO
        m = YOLO(str(onnx))
        t0 = time.perf_counter()
        r = m.val(data=str(dest / "rd_det.yaml"), split="val", imgsz=R.IMGSZ,
                  conf=R.CONF, iou=R.IOU, save_json=True,
                  project=str(R.RUNS), name=tag, exist_ok=True,
                  plots=False, verbose=False)
        wall = time.perf_counter() - t0

        row = {k: v for k, v in zip(KEYS,
                                    (dataset, scale, seed, family, level, arm,
                                     R.MODEL_KIND))}
        # 证据出处:同一格 (family, level) 在"先导默认档"与"校准档"下含义不同,
        # 因此每行必须自带参数与版本,否则 CSV 无法自证数据来源。
        if family == "clean":
            lv_txt, ver = "n/a", "clean"
        else:
            p = DG.level_params(family, level, dataset)
            lv_txt = ",".join(f"{k}={v}" for k, v in sorted(p.items()))
            ver = ("calibrated_v1" if family in DG.CALIBRATED_LEVELS.get(dataset, {})
                   else "default_v0")
        row.update({
            "imgsz": R.IMGSZ, "n_images": st["n_images"],
            "level_params": lv_txt, "levels_version": ver,
            "mAP50": round(float(r.box.map50), 5),
            "mAP50_95": round(float(r.box.map), 5),
            "restore_ms_median": st["restore_ms_median"],
            "restore_ms_mean": st["restore_ms_mean"],
            "det_ms_infer": round(float(r.speed.get("inference", float("nan"))), 3),
            "val_wall_s": round(wall, 1),
            "save_dir": str(r.save_dir),
        })

        # COCOeval 面积分档(GT 复用干净标签;文件名一致故合法)
        # 硬约束:**只有全量评测(limit=0)时 COCOeval 分档才有效** ——
        # 子集评测时 predictions 只覆盖部分图,而 GT 是全集,分档列会被大量"漏检"
        # 污染(数值失真);因此子集运行时显式跳过并标记,避免误用。
        pred_json = Path(r.save_dir) / "predictions.json"
        if limit:
            row["coco_valid"] = 0
            row["note"] = f"limit={limit} 子集评测,COCOeval 分档列无效(未计算)"
            print(f"  [note] limit={limit}:跳过 COCOeval 分档(子集 + 全集 GT 会失真)")
        elif pred_json.exists():
            preds = json.loads(pred_json.read_text(encoding="utf-8"))
            pred_ids = {str(p.get("image_id")) for p in preds}
            id_base = PE.detect_id_base(pred_json)
            mode = PE.detect_image_id_mode(pred_json)
            gt_json = PE.ensure_gt(dataset, R.SPLIT, id_base, mode)
            gt_ids = {str(im["id"]) for im in
                      json.loads(Path(gt_json).read_text(encoding="utf-8"))["images"]}

            # 硬门:预测里若出现 GT 之外的 image_id,COCOeval 会**静默丢弃**这些预测
            # (指标会虚高而不报错) -> 必须失败。
            unknown = pred_ids - gt_ids
            if unknown:
                raise RuntimeError(
                    f"预测含 GT 之外的 image_id {len(unknown)} 个,例:{sorted(unknown)[:3]}")

            # 软记录:ultralytics 不写零检出的图像,故 pred 图数可 <= GT 图数;
            # 这些图在 COCOeval 里按"无预测"计为漏检,合法。只记录、不失败。
            row["n_pred_imgs"] = len(pred_ids)
            row["n_img_no_pred"] = len(gt_ids) - len(pred_ids)
            if row["n_img_no_pred"]:
                print(f"  [note] {row['n_img_no_pred']} 张图无任何检出(COCOeval 计为漏检)")

            d = PE.coco_by_size(gt_json, pred_json)
            row.update({k: round(v, 5) for k, v in d.items()})
            row["gt_id_base"] = id_base
            row["coco_valid"] = 1
        else:
            print("  [WARN] 无 predictions.json")

        # 干净格与论文四对表
        if family == "clean" and arm == "identity" and level == 0 and not limit:
            ref = None
            csv4 = R.paper4_results_csv()
            if csv4.exists():
                for rr in csv.DictReader(open(csv4, encoding="utf-8")):
                    if (rr.get("dataset") == dataset and rr.get("scale") == scale
                            and str(rr.get("seed")) == str(seed)
                            and rr.get("precision") == "fp32"
                            and rr.get("split") == R.SPLIT):
                        ref = float(rr["mAP50"]); break
            if ref is not None:
                delta = abs(ref - row["mAP50"])
                row["ref_paper4_mAP50"] = ref
                row["ref_delta"] = round(delta, 5)
                flag = "OK" if delta <= R.TOL else "!! 超容差,先查口径"
                print(f"  对表论文四:干净 FP32 mAP50={ref:.5f} 本格={row['mAP50']:.5f} "
                      f"|Δ|={delta:.5f} -> {flag}")
            else:
                print("  [note] 论文四 results.csv 里未找到对应干净行")

        upsert(row)
        print(f"  mAP50={row['mAP50']:.4f} mAP50-95={row['mAP50_95']:.4f} "
              f"AP50_s={row.get('AP50_s')} | 推理 {row['det_ms_infer']} ms/张")
        return row
    except Exception as e:
        print(f"  [ERR] {tag}: {type(e).__name__}: {e}")
        with open(R.LOGS / "errors.log", "a", encoding="utf-8") as f:
            f.write(f"{tag}\n{traceback.format_exc()}\n")
        return None
    finally:
        if not keep and dest.exists():
            shutil.rmtree(dest, ignore_errors=True)


# ---------------------------------------------------------------- 预设
# 每族只跑"有定义"的 oracle 臂(oracle_deblur 仅对 blur 族、oracle_haze 仅对 haze、
# oracle_brighten 仅对 lowlight 有定义;对其它族它们是恒等变换,跑了只是重复 identity 行)
# 2026-11: blur 族的 oracle 改为**配准正确**的 Wiener 臂(oracle_wiener_1e-2),
# 这是论文 Table 6/7 报告的那一臂。旧臂 "oracle_deblur" 把核放在数组左上角做 FFT
# (未移到频谱原点),反演输出整体位移半个核长——它的数字(如 gc10 defocus L2 = 0.3108)
# 只是论文里"配准敏感性"的对照,不再是正式结果;需要复现该对照时显式传 --arms。
FAM_EXTRA_ARM = {
    "defocus": "oracle_wiener_1e-2",
    "motion": "oracle_wiener_1e-2",
    "haze": "oracle_haze",
    "lowlight_noise": "oracle_brighten",
}

PRESETS = {
    # GC10 先导(旧档位,已跑完;保留以便复现)
    "gc10_pilot": {"dataset": "gc10", "scale": "n", "seed": 42,
                   "cells": [f"{f}:{l}" for f, l in R.DEGRADATIONS],
                   "arms": R.ARMS},
    # NEU 冒烟
    "neu_smoke": {"dataset": "neu", "scale": "n", "seed": 42,
                  "cells": ["clean:0", "haze:2"], "arms": ["identity", "dehaze_dcp"]},
    # 正式网格:两数据集 × (干净 + 4族×3档) × 经典臂 + 每族 oracle 臂
    "final": {"datasets": ["gc10", "neu"], "scale": "n", "seed": 42,
              "cells": [f"{f}:{l}" for f, l in R.DEGRADATIONS],
              "arms": R.ARMS, "oracle_per_family": True},
}


def parse_cells(s: str) -> list:
    out = []
    for part in s.split(","):
        fam, _, lv = part.partition(":")
        out.append((fam.strip(), int(lv or 0)))
    return out


def main() -> None:
    global CSV
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS))
    ap.add_argument("--csv", default=str(R.OUT / "results_rd.csv"),
                    help="结果 CSV(自检/隔离用)")
    ap.add_argument("--dataset", choices=list(R.CLEAN))
    ap.add_argument("--scale", default="n")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cells", help='"clean:0,defocus:2,haze:3"')
    ap.add_argument("--arms")
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 张(冒烟用)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--keep", action="store_true", help="保留临时图像集")
    a = ap.parse_args()
    CSV = Path(a.csv)

    if a.preset:
        cfg = PRESETS[a.preset]
        datasets = cfg.get("datasets") or [cfg["dataset"]]
        scale, seed = cfg["scale"], cfg["seed"]
        cells = parse_cells(",".join(cfg["cells"]))
        base_arms = list(cfg["arms"])
        per_fam_oracle = bool(cfg.get("oracle_per_family"))
    else:
        if not (a.dataset and a.cells and a.arms):
            raise SystemExit("需要 --preset 或同时给出 --dataset/--cells/--arms")
        datasets, scale, seed = [a.dataset], a.scale, a.seed
        cells = parse_cells(a.cells)
        base_arms = [x.strip() for x in a.arms.split(",") if x.strip()]
        per_fam_oracle = False

    jobs = []
    for ds in datasets:
        for family, level in cells:
            arms = list(base_arms)
            extra = FAM_EXTRA_ARM.get(family)
            if per_fam_oracle and level > 0 and extra and extra not in arms:
                arms.append(extra)
            for arm in arms:
                jobs.append((ds, family, level, arm))

    print(f"矩阵:{datasets} scale={scale} seed={seed} | 共 {len(jobs)} 次 eval"
          + (f"(每格前 {a.limit} 张)" if a.limit else ""))
    t0 = time.perf_counter()
    for ds, family, level, arm in jobs:
        eval_cell(ds, scale, seed, family, level, arm, a.limit, a.force, a.keep)
    print(f"\n完成 {len(jobs)} 格,用时 {(time.perf_counter() - t0) / 60:.1f} min")
    print(f"结果:{CSV}")


if __name__ == "__main__":
    main()
