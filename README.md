# RestoreOrNot — cost-aware restoration selection for line-side defect detection

Code and result tables for the study:

> **A Blind Degradation Estimator and Cost-Aware Selection Rule for
> Restoration-Before-Detection in Line-Side Defect Inspection**
> Lihua Dai (Zhongke Shurong Technology (Zhengzhou) Co., Ltd.)

The paper delivers two artifacts, and this repository ships both: a **measurement protocol**
(same-size degradations, severity levels calibrated by their measured mAP50 cost rather than by
pixel parameters, every arm at the detector's own input resolution, same-machine latency, five
seeds) and the **decision rule** that the protocol's matrix implies — measure the degradation's
accuracy cost first, cap the cheap classical operators at a few milliseconds, budget for the
parameter estimate rather than for the restorer on blur, and never apply a super-resolution model
to small crops. Every number below is produced by `code/` from `results/raw/`; nothing is
hand-typed.

### v2 addition — blind degradation estimator and gating

Version 2 adds a **blind degradation estimator** (`code/v2_blind/`): a 2.0M-parameter CNN that
predicts the degradation family (clean / defocus / motion / low-light+noise / haze) and its
continuous parameters from one image crop, with a linear calibration layer fitted on synthetic
training crops, and a **gate** that applies the registered inverse only where it can help and
abstains on noise-like input. Results (`results/v2/`):

- family accuracy over the 6,591 validation images of the 26-cell grid: **0.757** overall;
  0.97–0.99 (haze), 1.00 (low-light+noise), 0.997–1.00 (GC10 motion), 0.91–0.96 (NEU defocus L1–L2),
  and 0 on GC10 defocus (all classified as motion — rolling-strip texture confounds the two blur families);
- gated arm vs the oracle bound (single seed, 26 cells): recovers **96.4%** (83.3–109.4%) on haze,
  **72.3%** (35.1–105.0%) on motion, **72–95%** on NEU defocus; the gate abstains on low-light+noise;
  GC10 defocus is the failure case (−0.033±0.018 mAP50 at L2, five-seed paired check);
- estimator latency: 10.3 ms (GC10) / 7.9 ms (NEU) on the server CPU, 1.5 / 1.2 ms on GPU.

See `results/v2/README.md` for the files and `paper/main.pdf` (v2) for the manuscript.

---

## 1. What was measured

| Item | Value |
|---|---|
| Datasets | GC10-DET (10 classes, 2048×1000) and NEU-DET (6 classes, 200×200) |
| Detector | YOLOv8n, **ONNX FP32**, seed 42 (plus 4 extra training seeds for statistics) |
| Eval protocol | `imgsz=640`, `conf=0.001`, `iou=0.7`, COCOeval with eq640 area bins, fixed val split |
| Degradation families | defocus, motion blur, low-light + noise, haze — **same-size, geometry-preserving** (bbox labels stay valid) |
| Levels | L1/L2/L3 **calibrated by measured mAP drop**, separately per dataset (not by pixel radius) |
| Arms | identity, unsharp, CLAHE, bilateral, DCP dehaze, gamma brighten, 3 oracle (known-parameter) arms, and 3 learned restorers (EDSR, Real-ESRGAN, DnCNN) |
| Grid | 180 evaluation cells (final grid, 0 failures) + 78 learned-arm cells + 96 multi-seed cells |

Same-size degradation is a hard requirement: super-resolution-style pipelines change the
image geometry and therefore invalidate pixel-coordinate labels.

## 2. Headline results (all numbers from `results/`)

* **Reversibility splits by degradation family, not by "how good" the restorer is.**
  Haze is *exactly* invertible: GC10 haze L2 mAP50 `0.3563` → `0.6239` with an oracle
  inversion (clean baseline `0.6233`); NEU haze L2 `0.4716` → `0.7663` (baseline `0.7647`).
  Blur is recoverable **once the inverse is registered at the frequency origin and the
  regularisation is chosen per cell**: GC10 defocus L2 `0.4407` (no processing) → `0.5746`
  (registered Wiener, NSR = 1e-2; clean baseline `0.6233`), i.e. 73% of the lost mAP50 comes
  back, and 32–115% across the mild→severe ladder. A kernel left unshifted displaces the
  restored image by half the kernel size (18 px at σ = 6) and costs `0.212` mAP50 on that one
  cell — which is what the first version of this repository had reported.
* **A cheap generic enhancement often beats the "matching" specialist method.**
  On GC10 low-light+noise L2, bilateral (`+0.2059` mAP50) matches EDSR (`+0.2049`) and
  DnCNN (`+0.1838`) while costing 3.8 ms vs 75.4 s / 32.1 s per image on CPU.
* **A blind, physically-motivated dehazer is harmful.** DCP reduces mAP50 by `-0.1094`
  on GC10 haze L2 and by `-0.2279` on NEU haze L2, and destroys clean inputs
  (`-0.4284` / `-0.6413`). Its "dark channel ≈ 0" prior does not hold on steel surfaces.
* **Restoration applied to clean inputs is harmful in 9 of 10 cells tested.**
* **Cross-seed noise is larger than many effects reported in this literature.**
  Over 5 training seeds, per-cell identity spread is 0.029–0.086 mAP50; of 24 paired
  arm-vs-identity contrasts with Holm correction, 19 stay significant and none changes sign
  between the single-seed and the 5-seed means.
* **Cost is the decisive axis.** On one server CPU: detection median 100.6 ms/image
  (57.8–181.8 across cells), bilateral 3.8 ms, DCP 437 ms, DnCNN 32.1 s, EDSR 75.4 s.
  On a 4090: EDSR 527 ms, Real-ESRGAN 1.2 s.

## 3. Layout

```
code/            all analysis and evaluation scripts (see §4)
code/_ext/       EDSR-DCSA architecture sources used by the learned arms
results/raw/     per-cell CSV: every evaluation cell, no post-hoc selection
results/tables/  derived tables, statistics, cost-benefit and size analysis
figures/         paper figures (ladder, three-way map, size retention, cost)
paper/           manuscript source (Markdown + LaTeX) and compiled PDF
```

Key result files:

| File | Contents |
|---|---|
| `results/raw/results_rd_final.csv` | 180-cell grid (classic + the three original oracle arms). **Its blur-oracle rows use the unregistered kernel** (`oracle_deblur`, the variant the paper reports as a registration error, 0.3108 on GC10 defocus L2); for the oracle numbers in Tables 6 and 7 use `results_rd_ext.csv`. |
| `results/raw/results_rd_ext.csv` | Registered-inverse oracle sweep: `oracle_deblur_fix`, `oracle_wiener_{1e-1,1e-2,1e-4}`, `oracle_rl_10/30`, plus their paired identity/CLAHE rows. **This file carries the oracle values reported in the paper** (gc10 defocus L2 = 0.5746 with `oracle_wiener_1e-2`). |
| `results/raw/results_learned_server.csv` | 78-cell learned-arm grid (EDSR / Real-ESRGAN / DnCNN) |
| `results/raw/results_multiseed.csv` | 4 extra training seeds × 6 cells × 4 arms |
| `results/raw/calibration.csv` | degradation-level calibration sweep |
| `results/raw/cost_bench.csv` | same-machine latency of every arm (CPU and GPU) |
| `results/tables/numbers_sheet.md` | every number cited in the manuscript, with its source file |
| `results/tables/threeway_table.md` | three-way verdict counts (harmful / helpful / neutral) |
| `results/tables/stats_multiseed.md` | paired t-tests, 95% CI, Holm correction |
| `results/tables/stats_multiseed_ext.md` | 24-test Holm family (adds the two blur cells) |
| `results/tables/oracle_table.md` | oracle arm per cell: absolute mAP50 and % of lost accuracy recovered |
| `results/raw/oracle_choice.csv` | which inverse operator (Wiener NSR level / Richardson–Lucy) won per blur cell |
| `results/raw/cost_bench_classical_local.csv` | oracle and classical latency re-timed on the revision machine |
| `results/raw/cost_bench_learned_reps.csv` | 5 repetitions of the three learned arms (run-to-run spread) |
| `results/tables/scale_law.md` | why a degradation level calibrated on one dataset does not transfer |

## 4. Reproduction

Python 3.11. Install: `numpy`, `opencv-python`, `pycocotools`, `ultralytics`,
`onnxruntime`, `torch` (only for the learned arms), `scipy`, `matplotlib`.

The scripts read three roots from environment variables (no paths are hard-coded):

```bash
export RD_ROOT=/path/to/this/repo            # results are read from $RD_ROOT/results/raw, runs go to $RD_ROOT/runs
export PAPER3_ROOT=/path/to/steel-dataset    # GC10-DET-yolo/ and NEU-DET-split/ from the companion study
export PAPER4_ROOT=/path/to/ptq-study        # detector ONNX files + ptq_eval.py from the companion study
```

Typical order:

```bash
python code/calibrate_levels.py        # fit L1/L2/L3 per dataset by mAP drop
python code/select_levels.py           # freeze the calibrated level table
python code/eval_arms.py --preset final   # classic + registered-inverse oracle -> results_rd_final.csv
python code/learned_arms.py --weights <dir>   # learned arms (GPU strongly advised)
python code/make_stats.py              # paired tests + Holm -> stats_multiseed.md
python code/make_numbers_sheet.py      # authoritative number table
python code/verify_revision_numbers.py # checks the 43 numbers quoted in the manuscript (43 PASS / 0 FAIL)
```

Scripts read the published tables from `results/raw/` and `results/tables/` and write new
outputs there too, so a fresh clone reproduces the manuscript numbers without any data
download. `verify_revision_numbers.py` re-derives every number the paper claims from those
CSVs and exits non-zero on any mismatch.

`eval_arms.py` is resumable per cell and appends to the CSV, so interrupted runs can be
restarted without recomputation.

## 5. Availability and limitations

* **Detector checkpoints and datasets are not in this repository** (GB scale). They are
  available from the corresponding author on reasonable request.
* The learned arms use public pre-trained weights (EDSR, Real-ESRGAN, DnCNN); the loading
  conventions that were actually used are documented in `results/tables/numbers_sheet.md`
  and in `code/learned_arms.py`.
* Only two public steel-surface datasets are used. No production-line data could be
  released, so industrial deployment remains future work.

## 6. License

Code: MIT (see `LICENSE`). Result tables and figures: CC BY 4.0. Manuscript: © the author.

## 7. Citation

```bibtex
@article{dai2026restoreornot,
  title  = {Cost-Aware Restoration Selection for Line-Side Defect Detection: A
            Reproducible Degradation-Parameterized Measurement Protocol and Decision Rule},
  author = {Dai, Lihua},
  year   = {2026},
  note   = {Manuscript (2026); code, result tables and figures released here}
}
```
