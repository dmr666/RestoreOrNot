#!/usr/bin/env bash
# 第二检测器（YOLOv8s）5 种子版：把 seed 42 的单种子对照扩成 5 种子
#
# 用法（在 论文五_复原前置评估 目录下）：
#   bash scripts/run_sdet_5seed.sh
#
# 前置：论文四/onnx 里已有 gc10_s / neu_s 的 base_seed{7,13,99,2024}_fp32.onnx（无需训练）
# 预计：每次评测 2-3 分钟，共 208 次，约 8 小时（本机 CPU）
# 产物：results/raw/results_rd_sdet_5seed.csv 、日志 results/raw/_sdet_5seed.log
# 可中断：每格写完即落盘，重跑会自动跳过已有键

set -u
cd "$(dirname "$0")/.."

PY="${PYTHON:-python}"          # 覆盖：PYTHON=/path/to/python bash code/run_sdet_5seed.sh
CELLS="clean:0,defocus:2,motion:2,haze:2,lowlight_noise:2"
ARMS="identity,unsharp,clahe,bilateral"
ORACLE_CELLS="defocus:2,motion:2"
ORACLE_ARMS="oracle_deblur_fix,oracle_wiener_1e-2,oracle_wiener_1e-4"
SEEDS="7 13 99 2024"
MAIN_CSV="results/raw/results_rd_sdet_5seed.csv"
ORACLE_CSV="results/raw/results_rd_sdet_oracle_5seed.csv"

{
  echo "=== 第二检测器 5 种子补充实验开始 $(date '+%Y-%m-%d %H:%M') ==="
  for SEED in $SEEDS; do
    for DS in gc10 neu; do
      echo "--- seed=$SEED dataset=$DS 主测（5 格 x 4 臂）---"
      "$PY" code/eval_arms.py --dataset "$DS" --scale s --seed "$SEED" \
        --cells "$CELLS" --arms "$ARMS" --csv "$MAIN_CSV" 2>&1 \
        | grep -E "^(  mAP50=|  建集|完成)"
      echo "--- seed=$SEED dataset=$DS 模糊 oracle（2 格 x 3 逆算子）---"
      "$PY" code/eval_arms.py --dataset "$DS" --scale s --seed "$SEED" \
        --cells "$ORACLE_CELLS" --arms "$ORACLE_ARMS" --csv "$ORACLE_CSV" 2>&1 \
        | grep -E "^(  mAP50=|  建集|完成)"
    done
  done
  echo "=== 全部完成 $(date '+%Y-%m-%d %H:%M') ==="
  echo "下一步：$PY code/analyze_sdet_5seed.py"
} > results/raw/_sdet_5seed.log 2>&1
