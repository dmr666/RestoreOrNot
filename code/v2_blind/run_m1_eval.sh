#!/bin/bash
set -euo pipefail
cd /root/rd_paper5/scripts_v2
export RD_ROOT=/root/rd_paper5 RD_SCRIPTS=/root/rd_paper5/rd
PY=/opt/conda/bin/python
OUT=/root/rd_paper5/out/seed_runs
LOG=/root/rd_paper5/logs/m1_eval.log
echo "[eval start] $(date)" >> "$LOG"

for s in 0 1 2 3 4; do
  cp "$OUT/est_calib_seed${s}.json" /root/rd_paper5/out/est_calib.json
  echo "[est_eval seed $s start] $(date)" >> "$LOG"
  "$PY" est_eval.py --ckpt "/root/rd_paper5/est/est_v2_seed${s}.pt" \
      --out-csv "$OUT/est_predictions_seed${s}.csv" \
      --summary "$OUT/est_eval_summary_seed${s}.json" \
      > "/root/rd_paper5/logs/est_eval_seed${s}.log" 2>&1
  echo "[est_eval seed $s done] $(date)" >> "$LOG"
done

for s in 0 1 2 3 4; do
  cp "$OUT/est_calib_seed${s}.json" /root/rd_paper5/out/est_calib.json
  rm -f "$OUT/gate_reps_seed${s}.csv"
  echo "[gate_reps seed $s start] $(date)" >> "$LOG"
  "$PY" server_blind_eval_v3.py --ckpt "/root/rd_paper5/est/est_v2_seed${s}.pt" \
      --datasets gc10,neu \
      --cells "clean:0,haze:2,defocus:2,motion:2,lowlight_noise:2" \
      --arms blind_gate,identity --det-seeds 42 \
      --est-device cuda --det-device cuda --force --no-preds \
      --out-csv "$OUT/gate_reps_seed${s}.csv" \
      > "/root/rd_paper5/logs/gate_reps_seed${s}.log" 2>&1
  echo "[gate_reps seed $s done] $(date)" >> "$LOG"
done

cp "$OUT/est_calib_seed0.json" /root/rd_paper5/out/est_calib.json
echo "[all done] $(date)" >> "$LOG"
