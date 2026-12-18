# -*- coding: utf-8 -*-
"""论文五 v2（方法增量：盲退化参数估计 + 选择规则）—— 公共定义

环境变量：
  RD_ROOT     运行根目录（AutoDL 默认 /root/rd_paper5；本机冒烟用临时目录）
  RD_SCRIPTS  旧管线脚本目录（degrade.py / restore.py 所在；AutoDL 默认 <RD_ROOT>/rd）

目录约定（AutoDL /root/rd_paper5）：
  rd/           旧管线脚本（degrade.py, restore.py, server_common.py, server_eval.py）
  scripts_v2/   本目录新脚本
  data/         GC10-DET-yolo/{val,train}  NEU-DET-split/{val,train}
  models/       {ds}_n_base_seed42_fp32.onnx
  gt/           gt_{ds}_val_base1_stem_eq640.json
  est/          估计器权重（est_v1.pt）
  out/          结果表（est_predictions.csv, results_blind.csv, ...）
  logs/  runs/  _tmp_sets/
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("RD_ROOT", "/root/rd_paper5"))
SCRIPTS = Path(os.environ.get("RD_SCRIPTS", str(ROOT / "rd")))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

DATA = ROOT / "data"
MODELS = ROOT / "models"
GTDIR = ROOT / "gt"
OUT = ROOT / "out"
LOGS = ROOT / "logs"
TMP = ROOT / "_tmp_sets"
RUNS = ROOT / "runs"
EST = ROOT / "est"
for _d in (OUT, LOGS, TMP, RUNS, EST):
    _d.mkdir(parents=True, exist_ok=True)

CLEAN = {"gc10": DATA / "GC10-DET-yolo", "neu": DATA / "NEU-DET-split"}
NAMES = {
    "gc10": ["chongkong", "hanfeng", "yueyawan", "shuiban", "youban",
             "siban", "yiwu", "yahen", "zhehen", "yaozhe"],
    "neu": ["crazing", "inclusion", "patches", "pitted_surface",
            "rolled-in_scale", "scratches"],
}
NC = {"gc10": 10, "neu": 6}
SPLIT = "val"
IMGSZ = 640
CONF = 0.001
IOU = 0.7

# 与旧管线相同的退化格矩阵（level=0 表示 clean）
DEGRADATIONS = [("clean", 0)]
for _fam in ("defocus", "motion", "lowlight_noise", "haze"):
    for _lv in (1, 2, 3):
        DEGRADATIONS.append((_fam, _lv))


def onnx_fp32(dataset: str, scale: str = "n", seed: int = 42) -> Path:
    return MODELS / f"{dataset}_{scale}_base_seed{seed}_fp32.onnx"


def gt_json(dataset: str) -> Path:
    return GTDIR / f"gt_{dataset}_val_base1_stem_eq640.json"


# ---------------------------------------------------------------- 估计器任务定义
FAMILIES5 = ["clean", "defocus", "motion", "lowlight_noise", "haze"]
FAM_IDX = {f: i for i, f in enumerate(FAMILIES5)}
FAMILIES4 = ["defocus", "motion", "lowlight_noise", "haze"]
# 回归头固定 5 维：每族只监督自己用到的维度（其余 mask=0）
REG_KEYS = ["sigma", "length", "gain", "noise_sigma", "t"]
FAM_DIMS = {
    "clean": [],
    "defocus": ["sigma"],
    "motion": ["length"],
    "lowlight_noise": ["gain", "noise_sigma"],
    "haze": ["t"],
}

# 采样 / 归一化范围：覆盖 CALIBRATED_LEVELS 的校准档位并留余量（测试时会在日志里核对）
PARAM_RANGES = {
    "gc10": {"sigma": (2.0, 14.0), "length": (10.0, 65.0),
             "gain": (0.25, 0.70), "noise_sigma": (2.0, 13.0), "t": (0.25, 0.85)},
    "neu": {"sigma": (0.3, 1.5), "length": (1.0, 8.0),
            "gain": (0.25, 0.70), "noise_sigma": (2.0, 13.0), "t": (0.25, 0.85)},
}
A_HAZE = 0.90
# 训练/估计裁剪尺寸（与图像分辨率一致的"运行几何"：GC10 取中心 256 块，NEU 整幅 200×200）
CROP = {"gc10": 256, "neu": 200}


def norm_param(ds: str, key: str, v: float) -> float:
    lo, hi = PARAM_RANGES[ds][key]
    return float((v - lo) / (hi - lo))


def denorm_param(ds: str, key: str, x: float) -> float:
    lo, hi = PARAM_RANGES[ds][key]
    return float(lo + x * (hi - lo))
