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

## Code version

- `code/v2_blind/*.py` reproduce the released results and all five estimator checkpoints. The estimator is **hard-wired to 3-channel RGB input** (`crop_to_input` returns an RGB tensor; there is no 5-channel / Sobel code path and no rotation augmentation in the released scripts). `DegEstimator(width=24)` has **1,976,002 parameters**; the released checkpoint `../est_v2.pt` has first convolution `(24,3,3,3)` and loads with `All keys matched successfully` into this model. (For reference, a 5-channel RGB+|Sobel_x|+|Sobel_y| version would have 1,976,434 parameters; that variant was trained later, discarded because its validation accuracy was worse (0.569), and is not part of this release or of the manuscript.)
- Training crops a random 256x256 window of each GC10 training image and uses the full 200x200 NEU image (clean prior 0.15); inference uses the centre crop (GC10) or full image (NEU). Training selects the best epoch on a fixed synthetic validation set (400 crops per dataset) and writes `est_train_meta.json`.

## Estimator training seeds and held-out severity check (M1 supplement, 2026-12-19)

- `estimator_seeds/est_v2_seed{1..4}.pt` + seed 0 = `../est_v2.pt`: five estimator training seeds (0-4), identical protocol, 20 epochs x 1200 steps, seed-0 wall 1046 s.
- `estimator_seeds/est_train_meta_seed{0..4}.json`, `est_calib_seed{0..4}.json`, `est_eval_summary_seed{0..4}.json`: training metadata, linear calibration tables and 26-cell estimator evaluation (family accuracy, parameter MAE) per seed.
- `estimator_seeds/gate_reps_seed{0..4}.csv`: gated-arm evaluation at 10 representative cells (detector seed 42, blind_gate + identity) per estimator seed.
- `estimator_seeds/holdout_results.csv`: held-out intermediate severity points (GC10 sigma=5.0, length 25, t=0.60; NEU sigma=0.7, length 4, t=0.625; none is a calibrated rung), arms identity / oracle / blind_gate for each estimator seed.
- Summary: overall family accuracy 0.751 +/- 0.050 across seeds; gated haze L2 +0.242 +/- 0.048 (GC10) and +0.232 +/- 0.064 (NEU), NEU defocus L2 +0.302 +/- 0.059, NEU motion L2 +0.317 +/- 0.048, GC10 motion L2 +0.088 +/- 0.014, clean GC10 -0.021 +/- 0.024, GC10 defocus L2 +0.009 +/- 0.017 (sign not consistent across estimator seeds). Holdout recovered fractions: GC10 defocus -13%, GC10 motion 62%, GC10 haze 90%, NEU defocus 84%, NEU motion 101%, NEU haze 73%.
- Scripts: `code/v2_blind/run_m1_train.sh`, `run_m1_eval.sh`, `server_holdout_eval.py`.
