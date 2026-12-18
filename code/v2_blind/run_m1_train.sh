#!/bin/bash
set -euo pipefail
cd /root/rd_paper5/scripts_v2
export RD_ROOT=/root/rd_paper5 RD_SCRIPTS=/root/rd_paper5/rd
PY=/opt/conda/bin/python
OUT=/root/rd_paper5/out/seed_runs
LOG=/root/rd_paper5/logs/m1_train.log
mkdir -p "$OUT"
echo "[start] $(date)" >> "$LOG"
rm -f /root/rd_paper5/est/_warmup.pt
for s in 1 2 3 4; do
  echo "[seed $s train start] $(date)" >> "$LOG"
  rm -f "/root/rd_paper5/logs/est_train_seed${s}.log"
  "$PY" est_train.py --epochs 20 --steps-per-epoch 1200 --batch 32 --workers 8 --lr 1e-3 --width 24 --seed "$s" --in-ch 3 --val-n 400 --out "/root/rd_paper5/est/est_v2_seed${s}.pt" --log "/root/rd_paper5/logs/est_train_seed${s}.log" >> "$LOG" 2>&1
  cp /root/rd_paper5/out/est_train_meta.json "$OUT/est_train_meta_seed${s}.json"
  echo "[seed $s train done] $(date)" >> "$LOG"
  echo "[seed $s calib start] $(date)" >> "$LOG"
  "$PY" est_calibrate.py --ckpt "/root/rd_paper5/est/est_v2_seed${s}.pt" --n 1500 --out "$OUT/est_calib_seed${s}.json" > "/root/rd_paper5/logs/est_calib_seed${s}.log" 2>&1
  echo "[seed $s calib done] $(date)" >> "$LOG"
done
cp /root/rd_paper5/est/est_v2.pt /root/rd_paper5/est/est_v2_seed0.pt
cp /root/rd_paper5/out/est_calib.json "$OUT/est_calib_seed0.json"
cp /root/rd_paper5/out/v2_backup/est_train_meta.json "$OUT/est_train_meta_seed0.json" 2>/dev/null || true
echo "[all done] $(date)" >> "$LOG"
