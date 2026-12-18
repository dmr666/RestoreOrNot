# v2 results — blind degradation estimator and gating

- `results_blind.csv`: 26 cells x 2 arms (blind_auto/blind_gate), seed 42, ONNX FP32
- `blind_summary.csv`: per-cell comparison against identity/oracle (recovered fraction)
- `results_blind_multiseed.csv`: 5 detector seeds (42,7,13,99,2024) x 10 key cells x arms blind_gate/identity
- `est_eval_summary.json`, `est_calib.json`, `est_train_meta.json`, `est_bench.json`: estimator accuracy, calibration, training and latency
- `est_v2.pt`: estimator weights (2.0M params, width 24, 3-channel RGB input)
- estimator training data: NEU-DET training split (1,458 images) + a 300-image prefix of the sorted GC10-DET training list (the release ships those 300 images under data/GC10-DET-yolo/train)

Code: `code/v2_blind/` (training, calibration, gated evaluation). Reproduction uses the
calibrated degradation protocol in `code/` (tag v2.0).

## Note on host labels

- Both the 26-cell run (`results_blind.csv`) and the 5-seed run (`results_blind_multiseed.csv`) were executed on the same bitahub RTX 4090 cloud instance (13 vCPU); the `host` column of `results_blind.csv` was corrected from an earlier default label `autodl-4090` to `bitahub-4090` on 2026-12-18 (numbers unchanged).
