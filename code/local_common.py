# -*- coding: utf-8 -*-
"""论文五 · 本机(CPU)评测公共定义

目的:在不改 server_eval.py / server_multiseed.py 的前提下,把它们的
`import server_common as C` 换成本模块(run_ext.py 里注入 sys.modules),
从而在**本机**复跑服务器同口径的评测(ONNX FP32 检测器、eq640 GT)。

与 server_common.py 的差别只有路径:
- 数据集:论文三固定划分(val);
- 检测器 ONNX:论文四 onnx/{dataset}_n_base_seed{seed}_fp32.onnx;
- GT:论文五 gt/(从 _stage_rd5/gt 复制,与服务器随包上传的是同一份)。
"""
from __future__ import annotations

from pathlib import Path

import os

# 仓库自包含:默认以本仓库根目录为 PROJ;论文三(数据划分)/论文四(ONNX 检测器)用环境变量指定,
# 因为这两样都不在本仓库内(见 README §5 "Availability and limitations")。
PROJ = Path(os.environ.get("RD_ROOT") or Path(__file__).resolve().parent.parent)
ROOT = PROJ
PAPER3 = Path(os.environ.get("PAPER3_ROOT") or PROJ.parent / "paper3_steel")
PAPER4 = Path(os.environ.get("PAPER4_ROOT") or PROJ.parent / "paper4_ptq")

DATA = PAPER3 / "data"
MODELS = PAPER4 / "onnx"
WEIGHTS = PROJ / "weights_pretrained"
TMP = PROJ / "_tmp_sets"
RUNS = PROJ / "runs"
OUT = PROJ / "results" / "raw"       # 随包发布的结果表(脚本只读)
TABLES = PROJ / "results" / "tables"
LOGS = PROJ / "logs"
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

DEGRADATIONS = [
    ("clean", 0),
    ("defocus", 1), ("defocus", 2), ("defocus", 3),
    ("motion", 1), ("motion", 2), ("motion", 3),
    ("lowlight_noise", 1), ("lowlight_noise", 2), ("lowlight_noise", 3),
    ("haze", 1), ("haze", 2), ("haze", 3),
]
LEARNED_ARMS = ["edsr", "realesrgan", "dncnn"]
CLASSIC_ARMS = ["identity", "clahe", "bilateral"]


def onnx_fp32(dataset: str, scale: str = "n", seed: int = 42) -> Path:
    return MODELS / f"{dataset}_{scale}_base_seed{seed}_fp32.onnx"


def level_params(family: str, level: int, dataset: str | None = None) -> dict:
    import degrade as DG
    return DG.level_params(family, level, dataset)
