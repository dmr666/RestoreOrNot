# RestoreOrNot — What does image restoration actually buy a line-side detector?

Evaluation code and result tables for the study:

> **What Does Image Restoration Actually Buy a Line-Side Defect Detector? A
> Degradation-Parameterized Cost–Benefit Study with an Oracle Upper Bound**
> Lihua Dai (Zhongke Shurong Technology (Zhengzhou) Co., Ltd.) — submitted to
> *Machine Vision and Applications*, 2026.

The question is deliberately practical, not architectural: on a production inspection line,
a restoration/enhancement stage is often inserted in front of the detector. We measure **how
much accuracy it buys back, how many milliseconds it costs, and when doing nothing is the
better engineering decision**.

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
| `results/raw/results_rd_final.csv` | 180-cell final grid (classic + oracle arms) |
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
python code/eval_arms.py               # classic + oracle grid  -> results_rd_final.csv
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
  title  = {What Does Image Restoration Actually Buy a Line-Side Defect Detector? A
            Degradation-Parameterized Cost--Benefit Study with an Oracle Upper Bound},
  author = {Dai, Lihua},
  year   = {2026},
  note   = {Manuscript under review}
}
```

## 8. Second-detector check (revision branch `revision/sdet`)

`code/analyze_sdet.py` compares a reduced matrix run with **YOLOv8s** (FP32 ONNX, seed 42,
identical protocol) against the main matrix (YOLOv8n) cell by cell, and prints the verdict
agreement, the blur recovery rates for both detectors, and writes `results/tables/sdet_table.md`
and `sdet_table.tex`. Inputs: `results/raw/results_rd_sdet.csv` and `results_rd_sdet_oracle.csv`.

Headline: 36 of 40 arm-to-cell verdicts agree between the two detectors; **all 17 contrasts
whose effect exceeds the cross-seed noise floor (0.086 mAP50) keep their verdict**, and every
disagreement is below that floor. The registered inverse recovers 73/64/100/92% of the lost
mAP50 (GC10 defocus, GC10 motion, NEU defocus, NEU motion) against 73/69/97/87% for YOLOv8n.

To extend the check to five training seeds (models for seeds 7/13/99/2024 ship in the companion
study): `bash code/run_sdet_5seed.sh` then `python code/analyze_sdet_5seed.py`.
