# -*- coding: utf-8 -*-
"""论文五 · 服务器端公共定义(AutoDL: ${RD_ROOT})

与本地 scripts/common_rd.py 的差别:
- 路径全部改为服务器路径;
- 数据集只放 **val** 划分(评测不需要 train);
- 复用同一份 degrade.py(内含校准档位 CALIBRATED_LEVELS),保证退化可复现。
"""
from __future__ import annotations

import os

from pathlib import Path

ROOT = Path(os.environ.get("RD_ROOT") or Path(__file__).resolve().parent.parent)
DATA = ROOT / "data"
MODELS = ROOT / "models"
WEIGHTS = ROOT / "weights"
TMP = ROOT / "_tmp_sets"
RUNS = ROOT / "runs"
OUT = ROOT / "out"
LOGS = ROOT / "logs"
for _d in (TMP, RUNS, OUT, LOGS):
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
AREA_SPACE = "eq640"

# 与本地同口径的退化格:(family, level);level=0 表示干净
DEGRADATIONS = [
    ("clean", 0),
    ("defocus", 1), ("defocus", 2), ("defocus", 3),
    ("motion", 1), ("motion", 2), ("motion", 3),
    ("lowlight_noise", 1), ("lowlight_noise", 2), ("lowlight_noise", 3),
    ("haze", 1), ("haze", 2), ("haze", 3),
]

# 学习式臂(本批)
LEARNED_ARMS = ["edsr", "realesrgan", "dncnn"]
# 经典臂(用于跨机对表 bridge,验证两台机器口径一致)
CLASSIC_ARMS = ["identity", "clahe", "bilateral"]


def onnx_fp32(dataset: str, scale: str = "n", seed: int = 42) -> Path:
    return MODELS / f"{dataset}_{scale}_base_seed{seed}_fp32.onnx"
