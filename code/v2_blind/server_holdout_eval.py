# -*- coding: utf-8 -*-
"""Held-out intermediate severity evaluation (M1 supplement).

For each dataset and each invertible family, degrade the val split at one
intermediate parameter point that is NOT one of the calibrated rungs, then
evaluate the detector (seed 42, FP32 ONNX, CUDA) on:
  identity   - no restoration
  oracle     - inverse with the true parameters
  gate_s0..4 - blind_gate using each of the five estimator training seeds
Outputs out/holdout_results.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

import v2_common as V
import degrade as DG
import server_eval as SE
from est_eval import center_crop, load_model
import blind_restore as BLR

HOLD = {
    "gc10": {
        "defocus": {"sigma": 5.0},
        "motion": {"length": 25, "angle_deg": 0.0},
        "haze": {"t": 0.60, "A": 0.90},
    },
    "neu": {
        "defocus": {"sigma": 0.7},
        "motion": {"length": 4, "angle_deg": 0.0},
        "haze": {"t": 0.625, "A": 0.90},
    },
}
SEEDS = (0, 1, 2, 3, 4)
OUT_CSV = V.OUT / "holdout_results.csv"


def _write_yaml(dest: Path, ds: str):
    yaml = dest / "rd_det.yaml"
    yaml.write_text(f"path: {dest.as_posix()}\ntrain: images\nval: images\ntest: images\n"
                    f"nc: {V.NC[ds]}\nnames: {V.NAMES[ds]}\n", encoding="utf-8")
    return yaml


@torch.no_grad()
def predict_calibrated(model, crops_bgr, ds, device, calib, batch=32):
    out = []
    for i in range(0, len(crops_bgr), batch):
        chunk = crops_bgr[i:i + batch]
        in_ch = int(getattr(model, "in_ch", 3))
        x = np.stack([_crop_to_input(c, in_ch) for c in chunk])
        logits, reg = model(torch.from_numpy(x).to(device))
        pr = reg.float().cpu().numpy()
        cls = logits.argmax(1).cpu().numpy()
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


def _crop_to_input(bgr, in_ch=3):
    rgb = bgr[:, :, ::-1].astype(np.float32) / 255.0
    if in_ch >= 5:
        import cv2
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        return np.ascontiguousarray(np.stack([rgb[..., 0], rgb[..., 1], rgb[..., 2], gx, gy]).astype(np.float32))
    return np.ascontiguousarray(np.stack([rgb[..., 0], rgb[..., 1], rgb[..., 2]]).astype(np.float32))


def upsert(row):
    rows = []
    if OUT_CSV.exists():
        with open(OUT_CSV, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    key = (row["dataset"], row["family"], row["arm"], str(row["estimator_seed"]))
    rows = [r for r in rows if (r["dataset"], r["family"], r["arm"], str(r["estimator_seed"])) != key]
    rows.append({k: str(v) for k, v in row.items()})
    fields = list(dict.fromkeys([k for r in rows for k in r]))
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def main():
    global OUT_CSV
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="gc10,neu")
    ap.add_argument("--families", default="defocus,motion,haze")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(OUT_CSV))
    ap.add_argument("--chunk", type=int, default=16)
    args = ap.parse_args()

    OUT_CSV = Path(args.out)
    est_device = "cuda" if torch.cuda.is_available() else "cpu"
    models, calibs = {}, {}
    for s in SEEDS:
        ck = V.EST / f"est_v2_seed{s}.pt"
        cp = Path("/root/rd_paper5/out/seed_runs") / f"est_calib_seed{s}.json"
        models[s] = load_model(str(ck), est_device)
        calibs[s] = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else {}
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    families = [f.strip() for f in args.families.split(",") if f.strip()]

    for ds in datasets:
        files = sorted(p for p in (V.CLEAN[ds] / V.SPLIT / "images").iterdir() if p.is_file())
        if args.limit > 0:
            files = files[:args.limit]
        src_lbl = V.CLEAN[ds] / V.SPLIT / "labels"
        for fam in families:
            tp = HOLD[ds][fam]
            arms = ["identity", "oracle"] + [f"gate_s{s}" for s in SEEDS]
            dests = {a: V.TMP / f"hold_{ds}_{fam}_{a}" for a in arms}
            for a, dest in dests.items():
                if dest.exists():
                    shutil.rmtree(dest)
                (dest / "images").mkdir(parents=True, exist_ok=True)
                (dest / "labels").mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            acc = {s: [] for s in SEEDS}
            try:
                for i0 in range(0, len(files), args.chunk):
                    part = files[i0:i0 + args.chunk]
                    items = []
                    for p in part:
                        bgr = SE.imread_u8(p)
                        deg = DG.degrade_custom(bgr, fam, tp, name=p.stem, seed_key=f"hold-{ds}-{fam}")
                        crops = center_crop(deg, ds)
                        preds = {s: predict_calibrated(models[s], [crops], ds, est_device, calibs[s])[0]
                                 for s in SEEDS}
                        items.append((p, deg, preds))
                    for p, deg, preds in items:
                        SE.imwrite_u8(dests["identity"] / "images" / p.name, deg)
                        SE.imwrite_u8(dests["oracle"] / "images" / p.name,
                                      BLR.apply_inverse(deg, fam, tp))
                        for s in SEEDS:
                            img = BLR.apply_mode(deg, preds[s], "gate")
                            SE.imwrite_u8(dests[f"gate_s{s}"] / "images" / p.name, img)
                            acc[s].append(1.0 if preds[s]["pred_family"] == fam else 0.0)
                        lbl = src_lbl / f"{p.stem}.txt"
                        if lbl.exists():
                            for a in arms:
                                shutil.copy2(lbl, dests[a] / "labels" / lbl.name)
                    print(f"  [{ds} {fam} holdout] {min(i0 + args.chunk, len(files))}/{len(files)} t={time.perf_counter() - t0:.0f}s", flush=True)

                from ultralytics import YOLO
                onnx = V.onnx_fp32(ds, seed=42)
                for a in arms:
                    yaml = _write_yaml(dests[a], ds)
                    r = YOLO(str(onnx)).val(data=str(yaml), split="val", imgsz=V.IMGSZ,
                                            conf=V.CONF, iou=V.IOU, save_json=True,
                                            project=str(V.RUNS),
                                            name=f"hold_{ds}_{fam}_{a}",
                                            exist_ok=True, plots=False, verbose=False,
                                            device="cuda")
                    est_seed = a.split("_s")[1] if a.startswith("gate_s") else ""
                    row = {"dataset": ds, "family": fam,
                           "params": ",".join(f"{k}={v}" for k, v in sorted(tp.items())),
                           "arm": ("blind_gate" if a.startswith("gate_s") else a),
                           "estimator_seed": est_seed,
                           "n_images": len(files),
                           "mAP50": round(float(r.box.map50), 5),
                           "mAP50_95": round(float(r.box.map), 5),
                           "pred_fam_acc_cell": round(float(np.mean(acc[int(est_seed)])), 4) if est_seed != "" else "",
                           "host": "bitahub-4090"}
                    upsert(row)
                    print(f"  [{ds} {fam} {a}] mAP50={row['mAP50']:.4f} acc={row['pred_fam_acc_cell']}", flush=True)
            finally:
                for dest in dests.values():
                    shutil.rmtree(dest, ignore_errors=True)
                print(f"  [cell done] {ds} {fam} wall={time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
