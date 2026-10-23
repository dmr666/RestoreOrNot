# -*- coding: utf-8 -*-
"""论文五 · 本机扩展评测(返修用 M1/M2 补测)

为什么单独一个脚本:
- 服务器版 server_eval.py / server_multiseed.py 依赖 server_common 的 AutoDL 路径;
  这里通过 sys.modules 注入 local_common,复用它们**未修改**的 build_set 与
  coco_by_size,保证与主矩阵逐字段同口径(ONNX FP32 CPU EP、conf=0.001、iou=0.7、
  JPEG q95 重编码、eq640 GT)。
- 结果写独立 CSV(out/results_rd_ext.csv),不污染 results_rd.csv /
  results_multiseed.csv 的历史行。

用法(本机 ultralytics venv):
  python run_ext.py --dataset gc10 --cells "defocus:2" --arms identity,oracle_deblur_rl \
      --seeds 42 --tag m2
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_common as LC          # noqa: E402
sys.modules["server_common"] = LC  # 让 server_eval 用本机路径
import server_eval as SE           # noqa: E402
import degrade as DG               # noqa: E402
import restore as RS               # noqa: E402

import numpy as np                 # noqa: E402

CSV = LC.OUT / "results_rd_ext.csv"
KEYS = ("tag", "dataset", "seed", "family", "level", "arm")


def read_rows() -> list:
    if not CSV.exists():
        return []
    with open(CSV, encoding="utf-8") as f:
        return list(csv.DictReader(f))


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


def eval_cell(tag: str, dataset: str, seed: int, family: str, level: int,
              arm: str, force: bool, restorer=None) -> None:
    key = (tag, dataset, str(seed), family, str(level), arm)
    if done(key) and not force:
        print(f"  [skip] {key}")
        return
    onnx = LC.onnx_fp32(dataset, "n", seed)
    gt_json = LC.ROOT / "gt" / f"gt_{dataset}_val_base1_stem_eq640.json"
    if not onnx.exists():
        print(f"  [skip] 缺模型 {onnx.name}")
        return

    cell_tag = f"x{tag}_s{seed}_{dataset}_{family}_L{level}_{arm}"
    dest = LC.TMP / cell_tag
    print(f"\n=== {cell_tag} ===", flush=True)
    t0 = time.perf_counter()
    try:
        st = SE.build_set(dataset, family, level, arm, dest, restorer=restorer)
        print(f"  建集 {st['n_images']} 张 | 臂耗时中位 {st['restore_ms_median']} ms/张"
              f" ({time.perf_counter()-t0:.0f}s)", flush=True)

        from ultralytics import YOLO
        r = YOLO(str(onnx)).val(data=str(dest / "rd_det.yaml"), split="val",
                                imgsz=LC.IMGSZ, conf=LC.CONF, iou=LC.IOU,
                                save_json=True, project=str(LC.RUNS), name=cell_tag,
                                exist_ok=True, plots=False, verbose=False,
                                device="cpu")
        row = {"tag": tag, "dataset": dataset, "seed": seed, "family": family,
               "level": level, "arm": arm, "imgsz": LC.IMGSZ,
               "n_images": st["n_images"],
               "mAP50": round(float(r.box.map50), 5),
               "mAP50_95": round(float(r.box.map), 5),
               "restore_ms_median": st["restore_ms_median"],
               "restore_ms_mean": st.get("restore_ms_mean", ""),
               "det_ms_infer": round(float(r.speed.get("inference", float("nan"))), 3),
               "host": "local-cpu"}
        p = DG.level_params(family, level, dataset) if family != "clean" else {}
        row["level_params"] = ",".join(f"{k}={v}" for k, v in sorted(p.items())) or "n/a"

        pred_json = Path(r.save_dir) / "predictions.json"
        if pred_json.exists():
            preds = json.loads(pred_json.read_text(encoding="utf-8"))
            pred_ids = {str(x["image_id"]) for x in preds}
            gt_ids = {str(im["id"]) for im in
                      json.loads(gt_json.read_text(encoding="utf-8"))["images"]}
            unknown = pred_ids - gt_ids
            if unknown:
                raise RuntimeError(f"预测含 GT 之外的 image_id {len(unknown)} 个")
            row["n_pred_imgs"] = len(pred_ids)
            row["n_img_no_pred"] = len(gt_ids) - len(pred_ids)
            row.update({k: round(v, 5) for k, v in
                        SE.coco_by_size(gt_json, pred_json).items()})
            row["coco_valid"] = 1
        upsert(row)
        print(f"  mAP50={row['mAP50']:.4f} AP50={row.get('AP50', float('nan')):.4f} "
              f"AP50_s={row.get('AP50_s', float('nan')):.3f} "
              f"无检出图 {row.get('n_img_no_pred')} | 用时 {time.perf_counter()-t0:.0f}s",
              flush=True)
    except Exception as e:
        print(f"  [ERR] {cell_tag}: {type(e).__name__}: {e}")
        with open(LC.LOGS / "errors_ext.log", "a", encoding="utf-8") as f:
            f.write(f"{cell_tag}\n{traceback.format_exc()}\n")
    finally:
        import shutil
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dataset", action="append", default=None)
    ap.add_argument("--cells", default="defocus:2")
    ap.add_argument("--arms", default="identity")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    datasets = a.dataset or ["gc10", "neu"]
    cells = [(f, int(l or 0)) for f, _, l in
             (x.partition(":") for x in a.cells.split(",") if x.strip())]
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    known = set(RS.RESTORE) | {"edsr", "realesrgan", "dncnn", "nafnet"}
    for arm in arms:
        if arm not in known:
            raise SystemExit(f"未知臂 {arm};可用: {sorted(known)}")
    restorer = None
    need_learned = [a for a in arms if a in {"edsr", "realesrgan", "dncnn", "nafnet"}]
    if need_learned:
        from learned_arms import LearnedArms
        SE.LEARNED |= set(need_learned)
        restorer = LearnedArms(LC.WEIGHTS, device="cpu")
        print(f"learned arms: {need_learned} (cpu)", flush=True)

    jobs = [(d, s, f, l, arm) for d in datasets for s in seeds
            for (f, l) in cells for arm in arms]
    print(f"任务 {len(jobs)} 格 | tag={a.tag} | CSV={CSV}", flush=True)
    t0 = time.perf_counter()
    for d, s, f, l, arm in jobs:
        eval_cell(a.tag, d, s, f, l, arm, a.force, restorer)
    print(f"\n完成 {len(jobs)} 格,用时 {(time.perf_counter()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
