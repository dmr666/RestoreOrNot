# -*- coding: utf-8 -*-
"""估计器回归头的后校准：从合成样本（train 图、参数同训练采样分布）拟合 raw → true_norm 的线性映射。

背景：est_v2 的 raw 回归输出与真值单调相关（σ corr≈0.74）但尺度/偏移失准
（σ 预测压缩在 9–14、length 压缩在 41–63）。这里学一个逐 (dataset, family, param) 的
线性校准（monotone），推理时先校准再 denorm。

输出: out/est_calib.json  {"gc10|defocus|sigma": {"a":..., "b":..., "corr":..., "n":...}, ...}
用法: python est_calibrate.py --ckpt /root/rd_paper5/est/est_v2.pt --n 2000
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch

import v2_common as V
import degrade as DG
from est_eval import load_model, center_crop
from est_data import imread_u8, crop_to_input
from est_model import DegEstimator

CALIB_PATH = V.OUT / "est_calib.json"


def raw_predict(model, crops_bgr, ds, dev, batch=64):
    """返回 raw 回归输出（未裁剪、未 denorm）与预测族 idx。"""
    outs, clss = [], []
    in_ch = int(getattr(model, "in_ch", 3))
    with torch.no_grad():
        for i in range(0, len(crops_bgr), batch):
            chunk = crops_bgr[i:i + batch]
            x = np.stack([crop_to_input(c, in_ch) for c in chunk])
            logits, reg = model(torch.from_numpy(x).to(dev))
            outs.append(reg.float().cpu().numpy())
            clss.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(outs), np.concatenate(clss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(V.EST / "est_v2.pt"))
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default=str(CALIB_PATH))
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.ckpt, dev)
    model.eval()

    calib = {}
    rng = np.random.default_rng(123)
    for ds in ("gc10", "neu"):
        files = sorted(p for p in (V.CLEAN[ds] / "train" / "images").iterdir() if p.is_file())
        C = V.CROP[ds]
        for fam in V.FAMILIES4:
            R = V.PARAM_RANGES[ds]
            keys = V.FAM_DIMS[fam]
            raws, trues = [], {k: [] for k in keys}
            crops, done = [], 0
            # 每族：循环采 n 个样本，分批预测
            batch_crops, batch_true = [], []
            while done < args.n:
                p = files[int(rng.integers(len(files)))]
                bgr = imread_u8(p)
                H, W = bgr.shape[:2]
                y0 = int(rng.integers(0, H - C + 1)); x0 = int(rng.integers(0, W - C + 1))
                patch = bgr[y0:y0 + C, x0:x0 + C]
                if fam == "defocus":
                    pp = {"sigma": float(rng.uniform(*R["sigma"]))}
                elif fam == "motion":
                    pp = {"length": int(round(rng.uniform(*R["length"]))), "angle_deg": 0.0}
                elif fam == "lowlight_noise":
                    pp = {"gain": float(rng.uniform(*R["gain"])),
                          "noise_sigma": float(rng.uniform(*R["noise_sigma"]))}
                else:
                    pp = {"t": float(rng.uniform(*R["t"])), "A": V.A_HAZE}
                deg = DG.degrade_custom(patch, fam, pp, name="", seed_key="calib-%d" % done)
                batch_crops.append(deg)
                batch_true.append([V.norm_param(ds, k, pp[k]) for k in keys])
                done += 1
                if len(batch_crops) >= 128 or done == args.n:
                    raw, cls = raw_predict(model, batch_crops, ds, dev)
                    raws.append(raw)
                    for j, k in enumerate(keys):
                        raws[-1] = raws[-1]
                    trues_m = np.asarray(batch_true)
                    for j, k in enumerate(keys):
                        trues[k].extend(trues_m[:, j].tolist())
                    batch_crops, batch_true = [], []
            raw = np.concatenate(raws)
            # fam 的预测准确率（用 raw 推理时的 cls，需要再跑一遍统计？用记录的 cls）
            print(f"[calib] {ds} {fam} n={args.n}", flush=True)
            for k in keys:
                dim = V.REG_KEYS.index(k)
                x = raw[:, dim].astype(float)
                y = np.asarray(trues[k], dtype=float)
                A = np.vstack([x, np.ones_like(x)]).T
                coef, *_ = np.linalg.lstsq(A, y, rcond=None)
                a, b = float(coef[0]), float(coef[1])
                yh = np.clip(a * x + b, 0, 1)
                mae_before = float(np.mean(np.abs(np.clip(x, 0, 1) - y)))
                mae_after = float(np.mean(np.abs(yh - y)))
                corr = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 else 0.0
                calib[f"{ds}|{fam}|{k}"] = {"a": round(a, 5), "b": round(b, 5),
                                            "corr": round(corr, 3),
                                            "mae_before": round(mae_before, 4),
                                            "mae_after": round(mae_after, 4), "n": args.n}
                print(f"   {k}: a={a:.3f} b={b:.3f} corr={corr:.3f} "
                      f"norm_mae {mae_before:.3f} -> {mae_after:.3f}", flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(calib, f, ensure_ascii=False, indent=2)
    print("[calib] wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
