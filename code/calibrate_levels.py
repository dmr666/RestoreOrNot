# -*- coding: utf-8 -*-
"""论文五 · 档位校准扫描:用**显式参数**扫退化强度,按 mAP 实际跌幅选正式档位

为什么要做:先导发现 GC10(2048x1000)上 sigma=1.0/2.0/3.5 px 的离焦"根本不咬精度"
(identity 反而 +0.013/+0.023),而低照度 L3 崩到 mAP50=0.016 过度。
档位必须按 **mAP 跌幅** 重标(而不是按像素),这样三档在精度空间里才真正区分开。

做法:同一族固定"噪声实现"(配对),只变强度;不施加任何复原(identity) ->
纯度曲线。同时记录 PSNR,便于说明强度与像质的关系。

输出:out/calibration.csv(可续跑)

用法:
  python calibrate_levels.py --dataset gc10
  python calibrate_levels.py --dataset gc10 --families defocus,haze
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

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_rd as R      # noqa: E402
import degrade as DG       # noqa: E402
import eval_arms as EA     # noqa: E402 (复用 imread/write 与 ptq 导入)

# 候选强度:按数据集给(分辨率差 10 倍,绝对像素不可通用)
CANDIDATES_BY_DATASET = {
    "gc10": {   # 2048x1000
        "defocus": [{"sigma": s} for s in (4.0, 5.0, 6.0, 8.0, 10.0, 12.0)],
        "motion": [{"length": L, "angle_deg": 0.0} for L in (20, 30, 40, 50)],
        "lowlight_noise": [{"gain": g, "noise_sigma": n} for g, n in
                           ((0.65, 3.0), (0.60, 4.0), (0.55, 5.0), (0.50, 6.0),
                            (0.45, 7.0), (0.35, 10.0))],
        "haze": [{"t": t, "A": 0.90} for t in (0.85, 0.75, 0.65, 0.55, 0.45, 0.30)],
    },
    "neu": {    # 200x200
        "defocus": [{"sigma": s} for s in (0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.3, 1.8, 2.5)],
        "motion": [{"length": L, "angle_deg": 0.0} for L in (2, 3, 4, 5, 7, 9, 13, 17)],
        "lowlight_noise": [{"gain": g, "noise_sigma": n} for g, n in
                           ((0.75, 2.0), (0.65, 3.0), (0.55, 5.0), (0.45, 7.0), (0.35, 10.0))],
        "haze": [{"t": t, "A": 0.90} for t in (0.90, 0.80, 0.70, 0.55, 0.40)],
    },
}
CANDIDATES = CANDIDATES_BY_DATASET["gc10"]   # 兼容旧引用
CSV = R.OUT / "calibration.csv"
KEYS = ("dataset", "family", "params")


def pstr(p: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in sorted(p.items()))


def done(row_key: tuple) -> bool:
    if not CSV.exists():
        return False
    with open(CSV, encoding="utf-8") as f:
        return any(tuple(r.get(k) for k in KEYS) == row_key for r in csv.DictReader(f))


def upsert(row: dict) -> None:
    rows = []
    if CSV.exists():
        with open(CSV, encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f)
                    if tuple(r.get(k) for k in KEYS) != tuple(str(row[k]) for k in KEYS)]
    rows.append({k: str(v) for k, v in row.items()})
    fields = list(dict.fromkeys([k for r in rows for k in r]))
    with open(CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)


def build_probe(dataset: str, family: str, params: dict, dest: Path) -> dict:
    src_img = R.CLEAN[dataset] / R.SPLIT / "images"
    src_lbl = R.CLEAN[dataset] / R.SPLIT / "labels"
    files = sorted(p for p in src_img.iterdir() if p.is_file())
    imgdir, lbldir = dest / "images", dest / "labels"
    if dest.exists():
        shutil.rmtree(dest)
    imgdir.mkdir(parents=True, exist_ok=True)
    lbldir.mkdir(parents=True, exist_ok=True)

    ps = []
    t0 = time.perf_counter()
    for p in files:
        clean = EA.imread_u8(p)
        img = DG.degrade_custom(clean, family, params, name=p.stem,
                                seed_key=f"calib|{family}|{dataset}")
        ps.append(psnr(clean, img))
        EA.imwrite_u8(imgdir / p.name, img)
        lbl = src_lbl / f"{p.stem}.txt"
        if lbl.exists():
            shutil.copy2(lbl, lbldir / lbl.name)

    yaml = dest / "rd_det.yaml"
    yaml.write_text(f"# 校准扫描 {dataset} {family} {pstr(params)}\n"
                    f"path: {dest.as_posix()}\ntrain: images\nval: images\ntest: images\n"
                    f"nc: {R.NC[dataset]}\nnames: {R.NAMES[dataset]}\n", encoding="utf-8")
    return {"n_images": len(files), "psnr_mean": round(float(np.mean(ps)), 2),
            "gen_s": round(time.perf_counter() - t0, 1)}


def probe(dataset: str, family: str, params: dict, scale: str, seed: int,
          force: bool, keep: bool) -> None:
    key = (dataset, family, pstr(params))
    if done(key) and not force:
        print(f"  [skip] {family} {pstr(params)}")
        return
    onnx = R.onnx_fp32(dataset, scale, seed)
    if not onnx.exists():
        print(f"  [skip] 缺模型 {onnx}")
        return

    tag = f"cal_{dataset}_{family}_{pstr(params).replace(',', '_').replace('=', '')}"
    dest = R.TMP / tag
    print(f"\n=== {tag} ===")
    try:
        st = build_probe(dataset, family, params, dest)
        print(f"  建集 {st['n_images']} 张,PSNR 均值 {st['psnr_mean']} dB,"
              f"生成 {st['gen_s']} s")

        from ultralytics import YOLO
        r = YOLO(str(onnx)).val(data=str(dest / "rd_det.yaml"), split="val",
                                imgsz=R.IMGSZ, conf=R.CONF, iou=R.IOU,
                                save_json=True, project=str(R.RUNS), name=tag,
                                exist_ok=True, plots=False, verbose=False)
        row = {"dataset": dataset, "family": family, "params": pstr(params),
               "scale": scale, "seed": seed, "imgsz": R.IMGSZ,
               "n_images": st["n_images"], "psnr_mean": st["psnr_mean"],
               "mAP50": round(float(r.box.map50), 5),
               "mAP50_95": round(float(r.box.map), 5)}
        pred_json = Path(r.save_dir) / "predictions.json"
        if pred_json.exists():
            id_base = EA.PE.detect_id_base(pred_json)
            mode = EA.PE.detect_image_id_mode(pred_json)
            gt = EA.PE.ensure_gt(dataset, R.SPLIT, id_base, mode)
            row.update({k: round(v, 5) for k, v in EA.PE.coco_by_size(gt, pred_json).items()})
        upsert(row)
        print(f"  mAP50={row['mAP50']:.4f} mAP50-95={row['mAP50_95']:.4f} "
              f"AP50_s={row.get('AP50_s')}")
    except Exception as e:
        print(f"  [ERR] {tag}: {type(e).__name__}: {e}")
        with open(R.LOGS / "errors_calib.log", "a", encoding="utf-8") as f:
            f.write(f"{tag}\n{traceback.format_exc()}\n")
    finally:
        if not keep and dest.exists():
            shutil.rmtree(dest, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gc10")
    ap.add_argument("--scale", default="n")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--families", default="", help="默认该数据集全部族")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()

    cand = CANDIDATES_BY_DATASET.get(a.dataset)
    if cand is None:
        raise SystemExit(f"没有 {a.dataset} 的候选集,可选 {list(CANDIDATES_BY_DATASET)}")
    fams = [x.strip() for x in a.families.split(",") if x.strip()] or list(cand)
    bad = [f for f in fams if f not in cand]
    if bad:
        raise SystemExit(f"{a.dataset} 没有这些族:{bad}")
    total = sum(len(cand[f]) for f in fams)
    print(f"档位扫描:{a.dataset} 族 {fams},共 {total} 个候选强度(identity 臂)")
    t0 = time.perf_counter()
    for fam in fams:
        for params in cand[fam]:
            probe(a.dataset, fam, params, a.scale, a.seed, a.force, a.keep)
    print(f"\n完成,用时 {(time.perf_counter() - t0) / 60:.1f} min;结果:{CSV}")


if __name__ == "__main__":
    main()
