# -*- coding: utf-8 -*-
"""论文五 · 复原前置评估:公共定义(路径 / 退化族 / 复原臂 / 口径)

纪律(沿用论文四):
- 一切路径绝对(Windows 正斜杠);数据 yaml 必须绝对路径。
- 评测口径与论文四主矩阵逐字段一致:imgsz=640, conf=0.001, iou=0.7,
  模型 = ONNX FP32(而非 .pt),COCOeval eq640 面积分档,val 划分。
- 屏幕/论文里的数字一律由脚本从 out/*.csv 现算,禁止手抄。

用法:被其他脚本 import。
"""
from __future__ import annotations

import os

from pathlib import Path

# ---------------------------------------------------------------- 路径
PROJ = Path(os.environ.get("RD_ROOT") or Path(__file__).resolve().parent.parent)
OUT = PROJ / "results" / "raw"   # 随包发布的结果表(脚本只读)
TABLES = PROJ / "results" / "tables"
TMP = PROJ / "_tmp_sets"          # 逐格临时图像集:评测后即删,峰值占用一个格
RUNS = PROJ / "runs"              # ultralytics val 的 save_dir
LOGS = PROJ / "logs"
for _d in (OUT, TMP, RUNS, LOGS):
    _d.mkdir(parents=True, exist_ok=True)

PAPER3 = Path(os.environ.get("PAPER3_ROOT") or PROJ.parent / "paper3_steel")
PAPER4 = Path(os.environ.get("PAPER4_ROOT") or PROJ.parent / "paper4_ptq")

# 干净(未退化)数据集:直接复用论文三的固定划分
CLEAN = {
    "gc10": PAPER3 / "data" / "GC10-DET-yolo",
    "neu": PAPER3 / "data" / "NEU-DET-split",
}
CLEAN_YAML = {
    "gc10": CLEAN["gc10"] / "gc10_det.yaml",
    "neu": CLEAN["neu"] / "neu_det.yaml",
}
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
AREA_SPACE = "eq640"
TOL = 0.010                      # 与论文四干净 FP32 行对表容差

# ---------------------------------------------------------------- 模型
# 与论文四主矩阵同口径:ONNX FP32;对表用论文四 results.csv 的干净行
MODEL_KIND = "onnx_fp32"


def onnx_fp32(dataset: str, scale: str, seed: int = 42) -> Path:
    return PAPER4 / "onnx" / f"{dataset}_{scale}_base_seed{seed}_fp32.onnx"


def weight_pt(dataset: str, scale: str, seed: int = 42) -> Path:
    return PAPER4 / "weights" / f"{dataset}_{scale}_base_seed{seed}.pt"


def paper4_results_csv() -> Path:
    return PAPER4 / "out" / "results.csv"


# ---------------------------------------------------------------- 实验矩阵
# 退化:四族 × 三级(同尺寸变换,不动几何 -> bbox 标签仍然有效)
DEGRADATIONS = [
    ("clean", 0),
    ("defocus", 1), ("defocus", 2), ("defocus", 3),
    ("motion", 1), ("motion", 2), ("motion", 3),
    ("lowlight_noise", 1), ("lowlight_noise", 2), ("lowlight_noise", 3),
    ("haze", 1), ("haze", 2), ("haze", 3),
]

# 复原臂:phase-1 经典(零依赖,z 秒级);oracle 臂用"已知退化参数"做匹配反演(受控研究里合法)
ARMS = ["identity", "unsharp", "clahe", "bilateral", "dehaze_dcp", "brighten"]
# oracle 臂:oracle_deblur 是**未配准**的原始实现(仅用于配准敏感性对照),
# oracle_deblur_fix / oracle_wiener_* / oracle_rl_* 才是配准正确的反卷积族。
ORACLE_ARMS = ["oracle_deblur", "oracle_deblur_fix", "oracle_wiener_1e-1",
               "oracle_wiener_1e-2", "oracle_wiener_1e-4",
               "oracle_rl_10", "oracle_rl_30",
               "oracle_haze", "oracle_brighten"]

# 每族最匹配的经典臂(用于"匹配 vs 错配"对照,不手抄到论文里,由脚本标注)
MATCHED_ARM = {
    "clean": "identity",
    "defocus": "unsharp",
    "motion": "unsharp",
    "lowlight_noise": "brighten",
    "haze": "dehaze_dcp",
}


def cell_tag(dataset: str, family: str, level: int, arm: str, scale: str = "n",
             seed: int = 42) -> str:
    return f"{dataset}_{scale}_seed{seed}_{family}_L{level}_{arm}"
