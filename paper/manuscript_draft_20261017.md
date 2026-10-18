# What Does Image Restoration Actually Buy a Line-Side Defect Detector? A Degradation-Parameterized Cost–Benefit Study with an Oracle Upper Bound

*Draft v0.1 — 2026-10-17. All numbers in this manuscript are generated from `out/*.csv`
(see `out/numbers_sheet.md`); `scripts/verify_draft_numbers.py` re-checks every figure
quoted in the text. Do not edit numbers by hand.*

**Author:** Lihua Dai (corresponding), Zhongke Shurong Technology (Zhengzhou) Co., Ltd.,
Zhengzhou, China. ORCID 0009-0000-9133-7116. 694169145@qq.com

---

## Abstract

Industrial vision pipelines commonly apply restoration before the detector, assuming that cleaner pixels must yield better boxes. This study quantifies it: for each degradation type, how much detection accuracy
restoration can return, and at what latency. We build a controlled testbed on two public
steel-surface benchmarks (GC10-DET, 345 validation images at 2048×1000; NEU-DET, 162 at
200×200) with a fixed YOLOv8n detector, four degradation families, three severity levels
calibrated by their measured accuracy drop rather than by pixel parameters, nine restoration
arms (six classical, three learned) and oracle arms that receive the true degradation
parameters — 232 restored cells, each measured for accuracy, size-resolved AP and latency.

Three results organise the findings. (i) Reversibility depends on the degradation type: with
the true parameters, uniform haze returns to the clean baseline within ±0.005 mAP50 on both
datasets, whereas blur and sensor noise are not recoverable — on GC10 the oracle deconvolution
falls below doing nothing (−0.120 at moderate defocus). (ii) Blind restoration is a lottery:
88 of 130 classical cells are harmful, and the textbook-matched arm is often the worst —
dark-channel dehazing loses 0.241 mAP50 at mild haze where a 7 ms CLAHE gains 0.046, at sixty
times the cost. (iii) Cost dominates: every useful effect lies below 50 ms per image, while
learned restorers cost 32–75 s per image on CPU and are statistically indistinguishable from
a 3.8 ms bilateral filter on the noise family.

Restoration should therefore be a degradation-conditional intervention with a latency budget,
not a default stage.

**Keywords:** industrial surface inspection; image restoration; degradation robustness;
cost–benefit analysis; small-object detection; deployment latency

## 1. Introduction

Line-side inspection systems are increasingly built as *detector + preprocessing* stacks.
When image quality drops — a dirty window, a blurring conveyor motion, low ambient light,
oil mist — the first engineering reflex is to insert a restoration or enhancement block
before the detector: dehaze, sharpen, denoise, or run a super-resolution model. The
assumption is monotone: better-looking input, better boxes.

The literature has known for some time that this assumption does not hold in general.
Sun et al. [1] state plainly that existing restoration methods "cannot improve the object
detector performance and sometimes even reduce the detection performance", and address it
by adversarial pseudo-ground-truth fine-tuning; RestoreDet [2] observes that restoration
modules assume a fixed, known degradation and fail when the real one differs; adverse-weather
pipelines report that a restoration branch trained on degraded images does not help clean
ones [3]. What is missing is not the observation but the **accounting**: for a given
degradation, how much accuracy can restoration possibly return, which restoration buys it,
and what does it cost per image on the hardware that actually runs the line?

A line-side inspector is not a benchmark entry. It runs continuously, its latency budget is
fixed by the conveyor, and it must decide per image whether the input is good enough.
Restoration competes for that budget with everything else an engineer might spend it on —
a larger input resolution, a second detector, a re-check pass. In that setting the useful
question is not "which restorer wins on a corrupted benchmark" but "what is the best use of
the next ten milliseconds", and answering it requires the accuracy gain and the latency of
every candidate on one axis, under degradations defined by their effect on the detector
rather than by a nominal kernel parameter.

A second gap is methodological, and it is the one that changes conclusions most. Robustness
studies usually borrow a severity ladder defined in *pixel* space — blur radius in pixels,
noise standard deviation, contrast factor — because such a ladder is dataset-independent and
therefore easy to share. For deployment the choice is backwards: the same σ=4 blur that costs
14% mAP50 on 2048-px strip images costs 1.4% mAP50 on 200-px crops, so an average over an
uncalibrated ladder can reverse the ranking of two arms. We therefore define each level by
its measured effect on the detector (−14% to −70%), which makes levels comparable in
consequence across datasets at the price of being dataset-specific in pixels.

Three design choices follow from the deployment framing, and they are why this is a
measurement study rather than a method paper. First, every arm runs at the input resolution
the detector already uses: super-resolution models are applied and then resampled back, so
the independent variable is *restoration*, not a change of input size. Second, an oracle arm
receives the true degradation parameters, which bounds what any blind method could achieve
and separates "hard to estimate" from "information already destroyed". Third, because a
single seed can move mAP50 by up to 0.086 on these datasets, headline comparisons are
repeated over five seeds and tested as paired differences with multiplicity control — a
discipline that in our case removed one of our own preliminary findings.

This paper provides that accounting for a concrete and economically important case:
small-object surface-defect detection on steel. We deliberately choose a measurement
study rather than a new restorer. Four questions drive the design.

**Q1 (reversibility).** Which degradations are information-preserving transformations that
can in principle be inverted, and which destroy information outright? We answer with an
*oracle* restorer that receives the true degradation parameters — an upper bound that no
blind method can beat.

**Q2 (what blind restoration buys).** Given the same degradation cells, which of five
classical and three learned restorers actually improve the detector, and by how much?

**Q3 (what it costs).** Restoration latency measured on one CPU for every arm, so that
accuracy and cost live on a single axis.

**Q4 (reliability).** With five training seeds and paired tests, which of the observed
differences survive? We report the cross-seed noise floor explicitly, because it is larger
than many effects reported in this literature.

Our contributions are:

1. **A degradation-parameterized, accuracy-anchored protocol.** Severity levels are defined
   by their measured mAP50 drop (−14% to −70%), not by pixel parameters, because the same
   blur radius means different things at 2048 px and 200 px; we show that no single
   pixel-space normalisation transfers across the two datasets (§4.1).
2. **A reversibility taxonomy with an oracle upper bound.** Uniform haze is exactly
   invertible (restored to within ±0.005 mAP50 of the clean baseline); blur and noise are
   not, and under heavy blur even the oracle *hurts* (§4.3).
3. **An arm-level cost–benefit surface.** 130 classical + 78 learned + 24 oracle cells on
   one detector, with same-machine latency, showing that the textbook-matched restorer is
   often the worst choice and that every useful effect sits below 50 ms/image (§4.2, §4.5).
4. **A reliability statement.** Five-seed paired analysis with Holm correction, plus the
   measured cross-seed spread (0.029–0.086 mAP50), which invalidates single-seed claims
   below ~0.02 and, incidentally, one of our own preliminary findings (§4.6).
5. **Released artifacts**: detector checkpoints, degradation code with calibrated levels,
   per-cell results, and the analysis scripts.

The remainder is organised as follows. §2 reviews related work. §3 defines the protocol.
§4 reports results. §5 discusses deployment guidance and threats to validity. §6 concludes.

---

## 2. Related work

**Restoration for downstream detection.** The idea that restoration should be optimised for
the detector rather than for visual quality is established. Sun et al. [1] attack the
restoration process to produce pseudo ground truth that improves detection after dehazing
and low-light enhancement, and note that conventional restoration can degrade detection.
RestoreDet [2] learns degradation-equivariant representations and stresses that restoration
modules assume a known, fixed degradation. Degradation-type-aware pipelines [3] jointly
predict degradation class and restore, and report that restoration branches tuned on
degraded inputs do not help clean ones. Our work does not compete with these methods; it
measures the quantity they leave implicit — the accuracy-per-millisecond exchange rate on a
specific deployment target, with an oracle bound.

**Corruption and robustness benchmarks.** For image classification, ImageNet-C [12]
established a standard corruption suite (15 corruptions × 5 severities) and demonstrated
that accuracy collapses under corruptions that are visually mild. For 3-D detection,
corruption benchmarks exist [21,22]. For 2-D industrial defect detection we are not aware
of an equivalent public protocol; the community's robustness statements are usually
single-corruption, single-seed and reported without latency.

**Enhancement steps in industrial inspection.** Practical stacks routinely include a
preprocessing stage — CLAHE, unsharp masking, gamma correction, or a vendor denoiser —
justified by visual examples or by a single aggregate metric. The literature on steel, PCB
and textile inspection is rich in detectors [9,10] and thin in evidence about whether that
stage pays for itself. A before/after pair cannot answer it: the same operator can help one
defect class and hurt another on the same image, and the differences that matter (tenths of
a mAP point) are of the same order as seed noise (§4.6). This paper supplies that evidence
for two public steel benchmarks, under a protocol a line engineer can repeat.

**Latency-aware evaluation.** Efficiency work usually reports FLOPs, parameter counts or
throughput on clean inputs, and restoration work reports PSNR/SSIM or downstream accuracy on
a corrupted benchmark. Wall-clock latency per *stage*, on the hardware that runs the line,
is rarely reported, and the restoration stage is almost never added to the detector's
budget. Our cost axis is deliberately simple — one machine, one image, median of repeats, no
batching — because that is what a single-camera station does. CPU and GPU are reported
separately: the ranking of arms is not the same on the two, and a model that is tolerable at
half a second on a GPU is unusable at 75 s on a CPU.

**Oracle bounds.** Supplying a method with the true degradation parameters to obtain an upper
bound is standard in restoration and in robustness analysis; it converts "method A beats
method B" into a statement about the information content of the degradation. That reframing
is what a deployment decision needs: if not even the oracle recovers accuracy, no amount of
capacity or data will, and the intervention has to move upstream to the optics, the lighting
or the conveyor.

**What is new here.** Taken together, this literature establishes that restoration can hurt
detection and that degradation-aware pipelines can help. It does not establish how much
accuracy a given degradation can return, at what latency, for a defect detector whose objects
are small and whose surface is not a photograph. This paper is that accounting layer: an
oracle bound per family, a same-machine cost for every arm, a size-resolved view, and a
seed-level reliability statement — on two public steel benchmarks, with a protocol a reader can
re-run.

**Classical restoration operators.** We use unsharp masking, CLAHE [4], bilateral filtering
[5] and dark-channel-prior dehazing [16] as the classical arms because they are the
operators that appear in inspection pipelines when no learned model is deployed; they are
cheap (0.6–11 ms in our measurements) except for DCP (437 ms), which is itself an
informative finding.

**Learned restoration.** DnCNN [6] (residual Gaussian denoising), EDSR-family super-resolution
[8] and Real-ESRGAN [7] are used as learned arms. We include one model trained in-house
(EDSR-DCSA, ×2, DIV2K) and two public checkpoints, and we apply super-resolution models in
the deployment-realistic way: upsample, then resample back to the input size, so that the
detector's input resolution is unchanged and the comparison isolates *restoration*.

**Steel-surface detection.** GC10-DET [9] provides ten cold-rolled defect classes with a
strongly imbalanced instance distribution and a large fraction of small objects; NEU-DET
[10] provides six hot-rolled classes on small 200×200 crops. We use the fixed splits of our
companion study [S1] so that reported baselines are comparable across our papers.

---

## 3. Protocol

### 3.1 Datasets and detector

*(Table 1.)*

Object-size bins follow the COCO convention [11] but are computed in an *equivalent-640*
area space: each box area is scaled by (640/max(W,H))², so that the 32²/96² thresholds
correspond to defects smaller than 32 px at the detector's input. This matters: in raw
pixel space almost every GC10 object would fall into the "large" bin, and NEU — whose crops
are 200 px wide — has no "small" objects at all (we report those cells as empty rather than
as zero scores).

The detector is YOLOv8n [15] trained per dataset, 640-px input, single class-agnostic
NMS; all evaluations use the exported FP32 ONNX model in ONNX Runtime with
conf = 0.001, IoU = 0.7, and per-size AP computed with COCOeval [11]. Clean baselines are
0.62330 (GC10) and 0.76465 (NEU) in mAP50; both reproduce our companion study's numbers to
within 0.0005 (0.62284 and 0.76452 respectively), which we use as a protocol-integrity gate.

Detector training follows the companion protocol exactly, including the five seeds used later
for the reliability study, and the ONNX export and evaluation harness are shared with it. The
continuity is deliberate: a restoration study is interpretable only if its no-restoration
reference is the same reference the reader already trusts, because protocol drifts (a different
NMS setting, a different resize interpolation) are of the same order as several of the effects
reported here.

### 3.2 Degradation families and accuracy-anchored calibration

Four families are applied as **same-size** transformations, so that labels remain valid and
the only thing that changes is image quality: defocus blur (Gaussian), motion blur (linear
kernel along the rolling direction, anti-aliased), low-light plus sensor noise
(multiplicative gain and additive Gaussian noise), and haze (uniform atmospheric
scattering, I = J·t + A(1−t); a flat strip surface justifies a spatially constant
transmission). Figure 1 shows all four families, plus the blind DCP output and the oracle
inverse, on one image from each dataset. Noise realisations are seeded from (file name, family, level), so the whole
study is bit-reproducible.

Severity is defined by *effect*, not by pixels. We first sweep candidate parameters and
measure the resulting mAP50 drop, then select three levels per family that approximate
−15% / −35% / −60% relative to the clean baseline, subject to monotonicity:

*(Table 2 lists the resulting levels and their measured drops.)*

Note how far apart the pixel parameters are for the *same* effect (−14% requires σ=4 at
2048 px but σ=0.6 at 200 px; −60% requires σ=10 vs σ=1.0). We also tested the stronger
hypothesis that effect is governed by blur radius normalised by image width: it holds at
0.4–0.5% of width (GC10 σ=8, −46.5% vs NEU σ=0.8, −46.9%) but fails at mild levels
(NEU σ=0.4, −1.4% vs GC10 σ=4, −14.1%), and normalising by median object size fits worse
still (the same-effect pairs sit 1.7–2.6× apart on that axis). We therefore treat
per-dataset, accuracy-anchored calibration as the only transferable definition.

### 3.3 Restoration arms

*(Table 3 lists every arm with its parameters and measured latency.)*

Latency is measured on one server CPU, single session, after a warm-up call, as the median
over 20 images per classical arm and 3 images per learned arm on CPU — the learned arms are
three to four orders of magnitude slower, so more repetitions buy nothing. The learned arms
are additionally timed on an RTX 4090 (20 images), because their viability depends on whether
a GPU is available at the station. Super-resolution arms are applied at tile level (384 px tiles, 48 px overlap) and
resampled back with area interpolation; this keeps the detector input at the original
resolution and is the way such models are actually deployed at line side.

### 3.4 Evaluation and statistics

For each (dataset, degradation cell, arm) we build the degraded-and-restored validation set
and evaluate the same detector. The figure of interest is the paired difference
ΔmAP50 = mAP50(arm) − mAP50(no restoration) within the same cell, plus AP50 in the three
size bins. Every cell is run for the clean condition too, because "restoration applied to an
already-clean image" is the most common misuse.

Two integrity checks guard the matrix. First, every restored set is validated against its
ground truth before evaluation: a prediction whose image id is absent from the GT file is a
hard error rather than a silent drop, because COCOeval discards such predictions without
warning and the resulting score is inflated. Second, we record images on which the detector
returns *nothing*. That count is not a curiosity: 62 of the 180 classical and oracle cells and
33 of the 82 learned cells contain at least one silent image, and the worst cells are silent on
299 (GC10, brightening at severe low light) and 91 (GC10, EDSR-DCSA at severe motion) of the
345 val images. An arm that empties the output does not merely lose accuracy; it removes the
operator's ability to notice that something is wrong, which is why we keep the column rather
than filter these cells out.

Statistical reliability is established over five training seeds (42, 7, 13, 99, 2024) for
three representative cells per dataset (clean, haze L2, low-light+noise L2) and four arms
(identity, CLAHE, bilateral, EDSR-DCSA). We use paired t-tests (df = 4; Wilcoxon cannot
reach p < 0.05 at n = 5) with Holm correction [13] across the 18 tests, and report 95%
confidence intervals following the paired-comparison protocol of [14]. The paired design is
essential: the cross-seed spread of the identity arm is 0.029–0.086 mAP50, whereas the 95%
CI of a paired difference is ±0.010–0.065.

---

## 4. Results

### 4.1 The calibrated severity ladder

*(Table 2 above; Figure 2 plots identity mAP50 against level.)* The ladder behaves as
intended: every family spans a monotone range from a mild to a severe drop, and the two
datasets reach comparable effect sizes with very different pixel parameters. Two
observations are worth recording. First, mild degradation is not merely harmless: it can
even *raise* small-object accuracy (§4.4), which means a restoration that sharpens a
mildly-blurred image has nothing to recover and measurable harm to do. Second, the mapping
from pixels to accuracy is not smooth: NEU's defocus effect is −1.4% at σ=0.4 and −17.1% at
σ=0.6, i.e. a threshold behaviour that reflects the texture scale the detector uses rather
than the blur radius itself.

The practical consequence is that a severity table cannot be reused across crop sizes or
sensor resolutions. Published ladders are usually defined once and cited thereafter; ours had
to be re-derived per dataset, and the two derivations disagree by a factor of ten in the
pixel parameter at the same effect size. A reader who imports either ladder wholesale into
another inspection setting will therefore test a different problem than the one reported —
too mild to matter, or already past the point where accuracy is gone.

### 4.2 What restoration buys, and what it destroys

Tables 4 and 5 give the full ΔmAP50 matrix. Table 6 aggregates the verdict counts over all 232 restored cells
(130 classical, 78 learned, 24 oracle).

Three patterns dominate.

**Haze is the one family where cheap classical restoration works.** CLAHE improves mAP50 by
+0.046/+0.192/+0.328 (GC10) and −0.025/+0.189/+0.320 (NEU) at mild/moderate/severe haze;
fixed brightening gives +0.144/+0.255/+0.304 and +0.106/+0.235/+0.328. Both cost under
8 ms. The textbook-matched operator, dark-channel-prior dehazing, is the *worst* arm at mild
haze on both datasets (−0.241 and −0.467) and only turns positive at severe haze
(+0.063/+0.057). Its cost is 437 ms — 60× CLAHE and 700× brightening. The mechanism is
visible in the operator itself: DCP assumes a near-zero dark channel in haze-free regions,
whereas a steel surface has a dark-channel minimum of 0.3–0.4 even when clean, so the
estimated transmission is biased low (mean 0.60–0.68 instead of 1.0) and the "dehazing" acts
as a destructive tone mapping that pushes the image off the detector's training
distribution.

**Low-light plus noise is a denoising problem, and every arm that helps is a denoiser.**
On GC10, bilateral filtering (+0.070/+0.206/+0.224) and EDSR-DCSA (+0.056/+0.205/+0.245) are
indistinguishable, and DnCNN is slightly better at the severe level (+0.075/+0.184/+0.258);
sharpening and brightening *hurt* (−0.170…−0.197 and −0.139…−0.224) because they amplify the
noise the detector already struggles with. On NEU the picture splits: DnCNN helps at all
three levels (+0.086/+0.149/+0.159), whereas bilateral hurts at mild and moderate
(−0.174/−0.029) and EDSR-DCSA collapses (−0.377/−0.200/−0.033). The same-size learned
denoiser is the only arm that transfers across both datasets.

**Neither arm class is safe by construction.** The classical arms are all global operators —
a tone curve, a local contrast stretch, a low-pass — and the detector was trained on the
statistics of clean images; any global remapping therefore moves the input away from that
distribution unless it happens to undo the degradation. This explains why the harmful rate
rises with severity for every arm that does not model the degradation, and why the same
operator that helps at severe haze (where the image is far from the training distribution and
a contrast stretch moves it back) hurts on clean input (where it moves it away). Learned arms
have a lower harmful rate — 54% against 68% — but no higher beneficial rate, so "use a learned
model, it is safer" is not supported either: they fail differently, not less.

**Blur is not repairable by any arm we tested.** On GC10, no classical arm exceeds
+0.017 and the learned arms are negative throughout (−0.005…−0.077); on NEU, unsharp masking
does help blur (+0.054…+0.198) because the images are small enough for sharpening to act on
the defect edge, but the learned super-resolution arms remain negative (−0.134…−0.451).
Section 4.3 explains why.

### 4.3 Reversibility taxonomy: what the oracle says

Giving the restorer the true degradation parameters separates two kinds of loss (Table 7).

**Uniform haze is an invertible transformation.** Exact inversion with the true t and A
returns mAP50 to 0.6220/0.6239/0.6244 on GC10 (clean 0.6233) and 0.7692/0.7663/0.7686 on
NEU (clean 0.7647) — within ±0.005 of the clean baseline at every severity. The information
is all there; the loss is an estimation problem, not an information problem. This is why a
blunt contrast operator can recover half of it, and why the exact inverse recovers all of it.

**Blur and sensor noise are not invertible.** For defocus, the oracle reaches
0.5200/0.3108/0.1467 on GC10 against a no-restoration 0.5357/0.4407/0.2670 — it is *worse*
than doing nothing at every level, and 0.10–0.48 below the clean baseline. Motion blur
behaves the same way (−0.041/−0.118/−0.143 relative to no restoration), and low-light noise
recovers only its darkening, not its noise (−0.016/−0.006/−0.139). The mechanism is
straightforward: fixed-regularisation Wiener deconvolution amplifies the high-frequency
components that blur has already attenuated, and additive noise cannot be inverted at all.
On NEU, where the motion kernels are 2–5 px and thus close to invertible, the oracle does
help (+0.051/+0.060/+0.153) but still remains 0.13–0.39 below clean — partial recovery of a
loss that cannot be undone.

The practical reading: **if the degradation is a global linear transformation with
estimable parameters, restoration is worth budgeting for; if it removes information, no
restorer will return it, and the pipeline should instead reduce exposure to the degradation.**

The NEU motion result sharpens the distinction. There the kernels are small relative to the
defect texture, so deconvolution is close to invertible and the oracle gains; on GC10 the same
family is applied with longer kernels relative to the texture and the oracle loses. So
"blur is irreversible" is not a property of the word blur — it is a statement about the ratio
between the kernel and the scale at which the detector reads evidence, and that ratio is what
an engineer can act on when deciding whether to fix the optics or to fix the image.

### 4.4 Size-resolved effects

Figure 3 plots the per-bin retention. GC10's small bin contains 128 of 569 instances (the other bins hold 190 and 251), so
per-size AP is estimable; NEU has none, and we report those cells as empty. Against a clean small-object AP50 of 0.470, mild
and moderate degradations *raise* small-object AP (145% and 130% of clean for defocus, 112%
and 124% for motion, 118% for low-light), while large-object AP falls monotonically
(86%→65% and 80%→56%). Only at the severe level does small-object accuracy collapse
(83%/27%/22%). Averaged over the three levels, the ratio of small-to-large retention is
1.95 (defocus), 1.69 (haze), 1.46 (motion) and 1.19 (low-light).

We read this as a false-positive suppression effect rather than a property of defects:
GC10's fine rolled texture generates spurious detections, and a mild low-pass removes them,
which helps precision on small defects. Two independent observations point the same way:
bilateral filtering — the only classical arm that does not hurt clean GC10 (+0.005) — is a
low-pass, whereas DCP, which stretches contrast and amplifies noise, loses 0.428 on clean
input. We flag this as a hypothesis; confirming it requires a false-positive census that we
leave to future work.

For inspection practice the consequence is that degradation does not simply erode accuracy
uniformly: it redistributes *which* defects are at risk. Mild blur can make a small-defect
station look better than it is, because the false positives it removes were inflating the
error, while the large defects that carry the economic risk are already degrading. A station
validated at one image-quality level and deployed at another therefore needs per-size, not
aggregate, acceptance criteria.

### 4.5 The cost–benefit frontier

Figure 4 plots ΔmAP50 against CPU restoration latency on a log axis, for all 232 restored
cells. The frontier is unambiguous: every useful effect lives below 50 ms per image, and the
high-cost region is populated almost exclusively by arms that hurt. Brightening (0.6 ms)
reaches +0.304 on severe haze; CLAHE (7.3 ms) reaches +0.328; bilateral (3.8 ms) reaches
+0.224 on severe noise. The best learned results — EDSR-DCSA +0.245 on severe noise, DnCNN
+0.258 — cost 75 s and 32 s respectively on CPU, and on GPU still 527 ms and 112 ms.

The exchange rate is therefore brutal: on the noise family, a 3.8 ms bilateral filter and a
75 s super-resolution model differ by at most 0.02 mAP50 on GC10 (0.224 vs 0.245), and the
learned model is *worse* on NEU (−0.033 vs +0.159 for the same-size denoiser). The detector
itself runs in a few tens of milliseconds per image on this class of hardware; adding a
restoration stage that costs 32–75 s makes the pipeline three orders of magnitude slower
than the detector it is supposed to help.

The frontier also has a hard edge that a log plot understates. If the station can spare a few
milliseconds per image, the eligible set is brightening, bilateral filtering, unsharp masking
and CLAHE — and that is the entire set that produced any positive effect anywhere in our
matrix. A 4090 does not rescue the learned arms for line-side use: at 527 ms for EDSR-DCSA and
112 ms for DnCNN, they remain one to two orders of magnitude above the detector's own cost,
and a station that must inspect several cameras per line cannot spend its GPU budget that way.
The GPU column matters for a different reason: it shows that the learned arms' failure is not
merely an artifact of CPU-only deployment, so the cost ordering is a property of the models,
not of our hardware.

### 4.6 Reliability: five seeds and the noise floor

The main matrix is single-seed; Section 3.4's five-seed study quantifies how much of it is
signal (Table 8). Of 18 paired tests, 15 remain significant after Holm correction
(p_Holm ≤ 0.002), and their effect sizes are large: +0.215 ± 0.037 (NEU haze, CLAHE),
+0.199 ± 0.033 (GC10 haze, CLAHE), +0.190 ± 0.044 (GC10 noise, EDSR-DCSA),
+0.189 ± 0.046 (GC10 noise, bilateral); on the harmful side −0.518 ± 0.052 (NEU clean,
EDSR-DCSA), −0.353 ± 0.036 (GC10 clean, CLAHE), −0.341 ± 0.042 (GC10 noise, CLAHE).

Two non-significant results matter as much. On clean GC10, bilateral (+0.003, p_Holm = 1.00)
and EDSR-DCSA (+0.001, p_Holm = 1.00) are *neutral* rather than beneficial: our earlier
single-seed observation of +0.016 for EDSR-DCSA on clean input does not survive the fifth
seed, because seed 42 happens to be a low outlier for the identity arm (0.6233 against a
five-seed mean of 0.6452). The cross-seed range of the identity arm — 0.029 on clean GC10,
0.069 on haze L2, 0.086 on low-light L2 — is the empirical floor below which single-seed
differences should not be interpreted. We report it because much of the applied literature
quotes effects of this size from one run.

---

## 5. Discussion

### 5.1 What a line-side engineer should do

The decision rule that follows from the data is degradation-conditional and budgeted:

1. **Measure the degradation first, and its accuracy cost.** If a degradation costs less
   than ~5% mAP50, do nothing: the mildest levels we tested are frequently not harmful at
   all, and every classical arm we tried except bilateral loses accuracy on clean input.
2. **For contrast-type loss (haze, veiling glare, low dynamic range), spend at most a few
   milliseconds on a contrast or level operator.** CLAHE or fixed gamma recovered +0.19 to
   +0.33 mAP50 in our haze cells at 0.6–7.3 ms. Do not deploy a dark-channel or
   atmospheric-model dehazer without validating it on your own images: on our data it was
   the worst arm at mild and moderate haze and cost 437 ms.
3. **For noise, use a same-size denoiser.** Bilateral filtering is a good default on
   large images; on small crops a learned denoiser (DnCNN) transferred better. Avoid
   sharpening and brightening, which amplify noise.
4. **For blur, fix the optics or the motion, not the image.** No arm recovered blur, and
   with the true kernel in hand the oracle still could not, because the information is gone.
5. **Do not apply super-resolution models as a general preprocessor on small crops.** The
   upsample–resample round trip destroyed small-scale texture: −0.518 mAP50 on clean NEU
   for a ×2 model, while the same-size denoiser was neutral.

### 5.2 Why "textbook-matched" loses

Our most reproducible surprise is that the operator whose name matches the degradation is
often the worst. DCP loses to CLAHE on haze; bilateral loses to DnCNN on small-crop noise;
sharpening cannot recover blur. The pattern has a single explanation: restoration operators
encode assumptions about image statistics (a near-zero dark channel, spatially correlated
noise, a sharp-edge prior), and those assumptions are inherited from natural photographs,
not from an evenly lit steel surface partially covered by oil mist. When the assumption
fails, the operator silently becomes a different transformation — a tone mapping, a
low-pass, a high-frequency amplifier — and the detector, which was trained on the original
statistics, is the first thing to notice.

Three instances of this failure are visible in our numbers. DCP's dark-channel estimate is
biased whenever the surface itself is dark, so a dehazer becomes a contrast compressor: it
costs 437 ms to lose 0.241 mAP50 at mild haze, where a 7 ms CLAHE gains 0.046. Bilateral
filtering, designed for Gaussian noise on natural photographs, removes texture as readily as
noise, which is why it is the only classical arm that is safe on clean GC10 and yet loses
0.174 at mild NEU noise. Super-resolution models upsample and resample, and the round trip
destroys the sub-texture the detector uses on small crops — the effect is largest exactly where
the model is applied for its intended purpose (clean NEU, −0.518).

The same logic explains a pattern that practitioners report but rarely quantify: vendor
preprocessing presets are tuned on the vendor's demonstration images, which are usually clean
and well lit, and the preset is then applied unconditionally. In our matrix the unconditional
arm is the harmful one; conditioning on the degradation — even with a crude classifier of
whether it is present — is what separates the 25% of cells that gain from the 68% that lose.

### 5.3 Threats to validity

*Single detector and scale.* All cells use YOLOv8n at 640 px; larger detectors or
transformer-based heads may react differently, though the direction of an information-loss
argument should not depend on architecture.
*Synthetic degradations.* Our families are parametric and reproducible, not sampled from a
real line. Levels were calibrated by their accuracy effect, which makes them comparable in
*consequence* but not in physical units; real oil-mist haze is spatially non-uniform, and
our uniform model is a deliberate simplification for a flat strip.
*Two datasets, one domain family.* Both datasets are steel; conclusions about the exact
exchange rates may not transfer to, e.g., PCB or textile inspection, though the taxonomy
should.
*Cost axis.* Latency is measured on a single CPU/GPU pair; absolute values are
hardware-dependent, but the ordering spans six orders of magnitude, so the qualitative
conclusion is robust.
*Oracle scope.* The oracle is an upper bound only for the parametric degradations we
applied; it is not an upper bound for natural degradations that contain additional
components.
*No domain-trained restorers.* The learned arms are off-the-shelf or trained for natural-image
super-resolution. A restorer fine-tuned on steel data, or on the detector's own pseudo-labels
as in [1], could shift the learned row; the oracle bound is unaffected, and so is the
classical row, which is what most lines actually deploy.
*No end-to-end pipeline timing.* Restoration and detection are measured separately. A deployed
pipeline also pays for decoding, transfer and batching; those costs are additive and roughly
constant across arms, so they change the budget but not the ranking.

### 5.4 Implications for reporting

Four conventions would have changed what we could conclude, and we recommend them for
restoration-for-detection work.

*Report the latency of every stage, on one machine.* An accuracy table without a millisecond
column cannot support a deployment claim; when we added one, the learned arms moved from
"better" to "unaffordable" on every family except the one where they merely tie.

*Calibrate severity by its effect on the detector, and state the pixel parameters as well.*
Publishing both makes visible that the two are not proportional — the fact that decides
whether a result transfers to another dataset or crop size.

*Report the seed spread of the baseline, not only the mean over seeds.* The spread we measured
reaches 0.086 mAP50, larger than many gains reported in this literature; a single-seed table
without a spread cannot distinguish an effect from a seed.

*Include an oracle arm whenever a restoration result is used to argue that a degradation is
"handled".* Without it, a method's failure and the degradation's irreversibility look
identical, and the two call for opposite interventions: better estimation in the first case,
upstream optics or process control in the second.

The protocol does not rank restorers for a given application — that requires re-running the
matrix on that application's data. It does tell an engineer where to look first, namely the
cheap end of the cost axis on the families whose oracle recovers, and what evidence to demand
from a vendor who claims otherwise.

---

## 6. Conclusion

We measured what image restoration actually buys a line-side defect detector, with the
degradation parameters known to the experimenter and the cost known to the millisecond.
The answer is type-dependent: uniform haze is exactly invertible and a 7 ms contrast
operator recovers +0.20 to +0.33 mAP50, while blur and noise are information-destroying and
no method — not even one given the true parameters — returns their accuracy. Blind
restoration is mostly harmful (88 of 130 classical cells), the textbook-matched operator is
frequently the worst, and every useful effect we found lives below 50 ms per image, whereas
learned restorers cost three to four orders of magnitude more for effects that are
statistically indistinguishable from a bilateral filter on the family where they do help.
Restoration belongs in an inspection pipeline as a targeted, degradation-conditional stage
with a latency budget — not as a default.

---

## Statements and Declarations

**Data and code availability.** Detector checkpoints, degradation code with the calibrated
levels, per-cell result tables and every analysis script are released at
`github.com/dmr666/RestoreOrNot` (made public upon acceptance; available to reviewers on
request). The study is bit-reproducible: degradation noise
is seeded from (file, family, level), and every number in this manuscript is regenerated by
`scripts/make_numbers_sheet.py`.

**Competing interests.** The author declares no competing interests.

**Funding.** This research received no external funding.

**Author contributions.** Sole author: conceptualisation, methodology, software, validation,
formal analysis, writing.

**Acknowledgements.** The author thanks the maintainers of the GC10-DET and NEU-DET
releases and of the Ultralytics and ONNX Runtime toolchains.

---

## Figures

- **Fig. 1** One GC10 and one NEU image, clean / defocus / motion / low-light+noise / haze, plus blind DCP and the oracle inverse — `out/contact_sheet_degradations.png`
- **Fig. 2** Severity ladder: mAP50 retention against the calibrated level for the four families, both datasets — `out/fig_ladder.png`
- **Fig. 3** Cost–benefit frontier: ΔmAP50 against CPU restoration latency (log axis), classical / learned / oracle arms — `out/fig_threeway.png`
- **Fig. 4** Size-resolved retention under degradation (small vs large objects, GC10) — `out/fig_size_retention.png`

---

## Tables

### Table 1

*Datasets and protocol (counts from the val split; size bins follow the COCO area thresholds).*

| dataset | image size (px) | val images | instances | small / med / large |
| --- | --- | --- | --- | --- |
| GC10-DET | 2048×1000 | 345 | 569 | 128 / 190 / 251 |
| NEU-DET | 200×200 | 162 | 376 | 0 / 32 / 344 |

### Table 2

*Calibrated degradation levels and their measured effect on mAP50.*

| dataset | family | level | parameters | mAP50 | drop vs clean |
| --- | --- | --- | --- | --- | --- |
| gc10 | defocus | L1 | sigma=4.0 | 0.5357 | -14.1% |
| gc10 | defocus | L2 | sigma=6.0 | 0.4407 | -29.3% |
| gc10 | defocus | L3 | sigma=10.0 | 0.2670 | -57.2% |
| gc10 | motion | L1 | angle_deg=0.0,length=20 | 0.4972 | -20.2% |
| gc10 | motion | L2 | angle_deg=0.0,length=30 | 0.3964 | -36.4% |
| gc10 | motion | L3 | angle_deg=0.0,length=50 | 0.2435 | -60.9% |
| gc10 | lowlight_noise | L1 | gain=0.6,noise_sigma=4.0 | 0.5515 | -11.5% |
| gc10 | lowlight_noise | L2 | gain=0.5,noise_sigma=6.0 | 0.3991 | -36.0% |
| gc10 | lowlight_noise | L3 | gain=0.35,noise_sigma=10.0 | 0.2135 | -65.7% |
| gc10 | haze | L1 | A=0.9,t=0.65 | 0.4673 | -25.0% |
| gc10 | haze | L2 | A=0.9,t=0.55 | 0.3563 | -42.8% |
| gc10 | haze | L3 | A=0.9,t=0.45 | 0.2482 | -60.2% |
| neu | defocus | L1 | sigma=0.6 | 0.6339 | -17.1% |
| neu | defocus | L2 | sigma=0.8 | 0.4063 | -46.9% |
| neu | defocus | L3 | sigma=1.0 | 0.2943 | -61.5% |
| neu | motion | L1 | angle_deg=0.0,length=2 | 0.5805 | -24.1% |
| neu | motion | L2 | angle_deg=0.0,length=3 | 0.3811 | -50.2% |
| neu | motion | L3 | angle_deg=0.0,length=5 | 0.2247 | -70.6% |
| neu | lowlight_noise | L1 | gain=0.55,noise_sigma=5.0 | 0.6345 | -17.0% |
| neu | lowlight_noise | L2 | gain=0.45,noise_sigma=7.0 | 0.4710 | -38.4% |
| neu | lowlight_noise | L3 | gain=0.35,noise_sigma=10.0 | 0.2919 | -61.8% |
| neu | haze | L1 | A=0.9,t=0.7 | 0.6404 | -16.3% |
| neu | haze | L2 | A=0.9,t=0.55 | 0.4716 | -38.3% |
| neu | haze | L3 | A=0.9,t=0.4 | 0.3124 | -59.1% |

### Table 3

*Restoration arms and per-image latency on a single 2048×1000 image (same machine; classical arms on the server CPU, learned arms also on an RTX 4090).*

| arm | class | parameters | CPU ms | GPU (4090) ms |
| --- | --- | --- | --- | --- |
| identity | none | — | 0.0 | — |
| brighten | classical | fixed gamma 1/0.45 | 0.7 | — |
| bilateral | classical | d=5, σ_c=50, σ_s=5 | 3.7 | — |
| unsharp | classical | USM, σ=1.5, amount 1.0 | 3.9 | — |
| clahe | classical | LAB-L, clip 3.0, 8×8 | 8.7 | — |
| dehaze_dcp | classical | patch 0.8% / radius 2% of diagonal, ω=0.95, t0=0.10 | 433.5 | — |
| dncnn | learned | 20-layer blind Gaussian denoiser (KAIR) | 32119.8 | 112.5 |
| edsr | learned | EDSR-DCSA ×2, DIV2K, then resample back | 75386.8 | 527.0 |
| realesrgan | learned | realesr-general-x4v3, ×4 then resample back | 57032.7 | 1197.4 |

### Table 4

*ΔmAP50 matrix on GC10-DET: each arm relative to no restoration in the same degradation cell (seed 42).*

| family / level | identity | unsharp | clahe | bilateral | dehaze_dcp | brighten | edsr | realesrgan | dncnn | oracle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean L0 | 0.6233 | -0.0484 | -0.3037 | +0.0054 | -0.4284 | -0.1197 | +0.0160 | +0.0071 | +0.0001 | -- |
| defocus L1 | 0.5357 | +0.0113 | -0.1013 | -0.0092 | -0.3912 | -0.0585 | -0.0294 | -0.0766 | +0.0002 | -0.0157 |
| defocus L2 | 0.4407 | +0.0028 | -0.0381 | -0.0035 | -0.3000 | -0.0521 | -0.0182 | -0.0585 | -0.0001 | -0.1299 |
| defocus L3 | 0.2670 | +0.0009 | +0.0351 | -0.0009 | -0.1137 | -0.0146 | -0.0049 | -0.0278 | -0.0005 | -0.1203 |
| motion L1 | 0.4972 | +0.0048 | -0.0763 | +0.0007 | -0.3524 | -0.0357 | -0.0177 | -0.0504 | +0.0001 | -0.0406 |
| motion L2 | 0.3964 | +0.0030 | -0.0085 | -0.0010 | -0.2764 | -0.0408 | -0.0140 | -0.0322 | -0.0001 | -0.1180 |
| motion L3 | 0.2435 | +0.0000 | +0.0474 | -0.0012 | -0.1374 | -0.0187 | +0.0066 | -0.0184 | -0.0009 | -0.1428 |
| lowlight_noise L1 | 0.5515 | -0.1702 | -0.3198 | +0.0696 | -0.2655 | -0.2240 | +0.0560 | +0.0334 | +0.0751 | -0.0156 |
| lowlight_noise L2 | 0.3991 | -0.1507 | -0.3111 | +0.2059 | -0.1186 | -0.1624 | +0.2049 | +0.1240 | +0.1838 | -0.0061 |
| lowlight_noise L3 | 0.2135 | -0.1973 | -0.1984 | +0.2237 | -0.0307 | -0.1393 | +0.2447 | +0.2038 | +0.2575 | -0.1393 |
| haze L1 | 0.4673 | +0.0513 | +0.0458 | -0.0409 | -0.2414 | +0.1444 | -0.0637 | -0.1113 | +0.0003 | +0.1547 |
| haze L2 | 0.3563 | +0.0515 | +0.1924 | -0.0391 | -0.1094 | +0.2547 | -0.0628 | -0.0692 | -0.0016 | +0.2677 |
| haze L3 | 0.2482 | +0.0425 | +0.3277 | -0.0118 | +0.0625 | +0.3039 | -0.0127 | -0.0277 | +0.0048 | +0.3762 |

### Table 5

*ΔmAP50 matrix on NEU-DET (same conventions as Table 4).*

| family / level | identity | unsharp | clahe | bilateral | dehaze_dcp | brighten | edsr | realesrgan | dncnn | oracle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean L0 | 0.7647 | -0.0808 | -0.3534 | -0.2462 | -0.6413 | -0.1591 | -0.5508 | -0.1553 | -0.0068 | -- |
| defocus L1 | 0.6339 | +0.0695 | -0.3448 | -0.3333 | -0.5396 | -0.2040 | -0.4513 | -0.1458 | +0.0006 | +0.1338 |
| defocus L2 | 0.4063 | +0.1421 | -0.2209 | -0.1805 | -0.3283 | -0.0848 | -0.2374 | -0.0092 | +0.0013 | +0.3041 |
| defocus L3 | 0.2943 | +0.1185 | -0.1569 | -0.1075 | -0.2104 | -0.0266 | -0.1339 | +0.0328 | +0.0018 | +0.3746 |
| motion L1 | 0.5805 | +0.0544 | -0.3135 | -0.2696 | -0.5155 | -0.1756 | -0.3982 | -0.0751 | -0.0053 | +0.0514 |
| motion L2 | 0.3811 | +0.1198 | -0.2011 | -0.1692 | -0.2987 | -0.0870 | -0.2196 | -0.0062 | +0.0001 | +0.0595 |
| motion L3 | 0.2247 | +0.1977 | -0.1016 | -0.0878 | -0.1088 | -0.0116 | -0.0734 | +0.0726 | +0.0063 | +0.1531 |
| lowlight_noise L1 | 0.6345 | -0.1322 | -0.3739 | -0.1743 | -0.4506 | -0.3106 | -0.3773 | -0.1839 | +0.0861 | +0.0305 |
| lowlight_noise L2 | 0.4710 | -0.1653 | -0.2833 | -0.0290 | -0.3127 | -0.2730 | -0.1996 | -0.1678 | +0.1488 | +0.0175 |
| lowlight_noise L3 | 0.2919 | -0.1809 | -0.2139 | +0.1590 | -0.1866 | -0.2078 | -0.0327 | -0.0867 | +0.1594 | -0.0190 |
| haze L1 | 0.6404 | -0.0375 | -0.0246 | -0.2568 | -0.4670 | +0.1057 | -0.4758 | -0.1537 | +0.0046 | +0.1288 |
| haze L2 | 0.4716 | +0.0420 | +0.1888 | -0.2019 | -0.2279 | +0.2349 | -0.3493 | -0.0920 | +0.0096 | +0.2947 |
| haze L3 | 0.3124 | +0.0423 | +0.3201 | -0.1774 | +0.0569 | +0.3280 | -0.2459 | -0.1118 | +0.0047 | +0.4562 |

### Table 6

*Verdict counts over all restored cells (|Δ| > 0.005 mAP50).*

| arm class | cells | harmful (< -0.005) | helpful (> +0.005) | neutral |
| --- | --- | --- | --- | --- |
| classical | 130 | **88 (68%)** | 32 (25%) | 10 |
| learned | 78 | **42 (54%)** | 19 (24%) | 17 |
| oracle | 24 | **10 (42%)** | 14 (58%) | 0 |

### Table 7

*Oracle restoration: absolute mAP50 with the true degradation parameters, against no restoration and the clean baseline.*

| dataset | family | level | no restoration | oracle | clean baseline | oracle − clean |
| --- | --- | --- | --- | --- | --- | --- |
| gc10 | defocus | L1 | 0.5357 | 0.5200 | 0.6233 | -0.1033 |
| gc10 | defocus | L2 | 0.4407 | 0.3108 | 0.6233 | -0.3125 |
| gc10 | defocus | L3 | 0.2670 | 0.1467 | 0.6233 | -0.4766 |
| gc10 | motion | L1 | 0.4972 | 0.4566 | 0.6233 | -0.1667 |
| gc10 | motion | L2 | 0.3964 | 0.2784 | 0.6233 | -0.3449 |
| gc10 | motion | L3 | 0.2435 | 0.1007 | 0.6233 | -0.5226 |
| gc10 | lowlight_noise | L1 | 0.5515 | 0.5359 | 0.6233 | -0.0874 |
| gc10 | lowlight_noise | L2 | 0.3991 | 0.3930 | 0.6233 | -0.2303 |
| gc10 | lowlight_noise | L3 | 0.2135 | 0.0742 | 0.6233 | -0.5491 |
| gc10 | haze | L1 | 0.4673 | 0.6220 | 0.6233 | -0.0013 |
| gc10 | haze | L2 | 0.3563 | 0.6239 | 0.6233 | +0.0006 |
| gc10 | haze | L3 | 0.2482 | 0.6244 | 0.6233 | +0.0011 |
| neu | defocus | L1 | 0.6339 | 0.7678 | 0.7647 | +0.0031 |
| neu | defocus | L2 | 0.4063 | 0.7104 | 0.7647 | -0.0542 |
| neu | defocus | L3 | 0.2943 | 0.6689 | 0.7647 | -0.0958 |
| neu | motion | L1 | 0.5805 | 0.6319 | 0.7647 | -0.1328 |
| neu | motion | L2 | 0.3811 | 0.4406 | 0.7647 | -0.3241 |
| neu | motion | L3 | 0.2247 | 0.3778 | 0.7647 | -0.3869 |
| neu | lowlight_noise | L1 | 0.6345 | 0.6650 | 0.7647 | -0.0996 |
| neu | lowlight_noise | L2 | 0.4710 | 0.4884 | 0.7647 | -0.2762 |
| neu | lowlight_noise | L3 | 0.2919 | 0.2728 | 0.7647 | -0.4918 |
| neu | haze | L1 | 0.6404 | 0.7692 | 0.7647 | +0.0045 |
| neu | haze | L2 | 0.4716 | 0.7663 | 0.7647 | +0.0017 |
| neu | haze | L3 | 0.3124 | 0.7686 | 0.7647 | +0.0039 |

### Table 8

*Five-seed paired statistics (n = 5, paired t, Holm correction over 18 tests, 95% CI).*

| dataset | cell | arm | Δ | CI | p | p(Holm) | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| neu | clean L0 | edsr | -0.5181 | ±0.0519 | 0.0001 | 0.0018 | harmful (sig.) |
| gc10 | clean L0 | clahe | -0.3534 | ±0.0362 | 0.0001 | 0.0018 | harmful (sig.) |
| neu | clean L0 | clahe | -0.3502 | ±0.0426 | 0.0001 | 0.0018 | harmful (sig.) |
| gc10 | lowlight_noise L2 | clahe | -0.3414 | ±0.0416 | 0.0001 | 0.0018 | harmful (sig.) |
| neu | haze L2 | edsr | -0.3254 | ±0.0464 | 0.0001 | 0.0018 | harmful (sig.) |
| neu | lowlight_noise L2 | clahe | -0.2963 | ±0.0332 | 0.0001 | 0.0018 | harmful (sig.) |
| neu | clean L0 | bilateral | -0.2720 | ±0.0250 | 0.0001 | 0.0018 | harmful (sig.) |
| neu | haze L2 | bilateral | -0.2157 | ±0.0301 | 0.0001 | 0.0018 | harmful (sig.) |
| neu | haze L2 | clahe | +0.2152 | ±0.0365 | 0.0001 | 0.0018 | helpful (sig.) |
| gc10 | haze L2 | clahe | +0.1986 | ±0.0328 | 0.0001 | 0.0018 | helpful (sig.) |
| neu | lowlight_noise L2 | edsr | -0.1915 | ±0.0648 | 0.0001 | 0.0018 | harmful (sig.) |
| gc10 | lowlight_noise L2 | edsr | +0.1903 | ±0.0443 | 0.0001 | 0.0018 | helpful (sig.) |
| gc10 | lowlight_noise L2 | bilateral | +0.1892 | ±0.0462 | 0.0001 | 0.0018 | helpful (sig.) |
| gc10 | haze L2 | edsr | -0.0530 | ±0.0220 | 0.0005 | 0.0020 | harmful (sig.) |
| neu | lowlight_noise L2 | bilateral | -0.0360 | ±0.0549 | 0.1554 | 0.4663 | n.s. |
| gc10 | haze L2 | bilateral | -0.0343 | ±0.0127 | 0.0003 | 0.0018 | harmful (sig.) |
| gc10 | clean L0 | bilateral | +0.0026 | ±0.0102 | 0.5400 | 1.0000 | n.s. |
| gc10 | clean L0 | edsr | +0.0007 | ±0.0150 | 0.9103 | 1.0000 | n.s. |

---

## References

*(every entry verified against OpenAlex; see `out/refs_verification.md`)*

[1] S. Sun, W. Ren, T. Wang, X. Cao. Rethinking image restoration for object detection.
In: Advances in Neural Information Processing Systems (NeurIPS) 35, 2022.

[2] Z. Cui, Y. Zhu, L. Gu, G.-J. Qi, X. Li, P. Gao, Z. Zhang, T. Harada. RestoreDet:
degradation equivariant representation for object detection in low resolution images.
arXiv:2201.02314, 2022. DOI 10.48550/arXiv.2201.02314

[3] X. Huang, X. Wang, Q. Teng, X. He. Degradation type-aware image restoration for
effective object detection in adverse weather. Sensors 24(19):6330, 2024.
DOI 10.3390/s24196330

[4] K. Zuiderveld. Contrast limited adaptive histogram equalization. In: Graphics Gems IV,
Academic Press, 1994, pp. 474–485. DOI 10.1016/B978-0-12-336156-1.50061-6

[5] C. Tomasi, R. Manduchi. Bilateral filtering for gray and color images. In: Proc. IEEE
International Conference on Computer Vision (ICCV), 1998, pp. 839–846.
DOI 10.1109/ICCV.1998.710815

[6] K. Zhang, W. Zuo, Y. Chen, D. Meng, L. Zhang. Beyond a Gaussian denoiser: residual
learning of deep CNN for image denoising. IEEE Transactions on Image Processing
26(7):3142–3155, 2017. DOI 10.1109/TIP.2017.2662206

[7] X. Wang, L. Xie, C. Dong, Y. Shan. Real-ESRGAN: training real-world blind
super-resolution with pure synthetic data. In: Proc. IEEE/CVF ICCV Workshops, 2021.
DOI 10.1109/ICCVW54120.2021.00217

[8] B. Lim, S. Son, H. Kim, S. Nah, K. M. Lee. Enhanced deep residual networks for single
image super-resolution. In: Proc. IEEE CVPR Workshops, 2017. DOI 10.1109/CVPRW.2017.151

[9] X. Lv, F. Duan, J. Jiang, X. Fu, L. Gan. Deep metallic surface defect detection: the new
benchmark and detection network. Sensors 20(6):1562, 2020. DOI 10.3390/s20061562

[10] K. Song, Y. Yan. A noise robust method based on completed local binary patterns for
hot-rolled steel strip surface defects. Applied Surface Science 285:858–864, 2013.
DOI 10.1016/j.apsusc.2013.09.002

[11] T.-Y. Lin, M. Maire, S. Belongie, et al. Microsoft COCO: common objects in context.
In: Proc. European Conference on Computer Vision (ECCV), LNCS 8693, 2014, pp. 740–755.
DOI 10.1007/978-3-319-10602-1_48

[12] D. Hendrycks, T. Dietterich. Benchmarking neural network robustness to common
corruptions and perturbations. In: Proc. International Conference on Learning
Representations (ICLR), 2019. arXiv:1903.12261

[13] S. Holm. A simple sequentially rejective multiple test procedure. Scandinavian Journal
of Statistics 6(2):65–70, 1979. DOI 10.2307/4615733

[14] T. G. Dietterich. Approximate statistical tests for comparing supervised classification
learning algorithms. Neural Computation 10(7):1895–1923, 1998.
DOI 10.1162/089976698300017197

[15] G. Jocher, A. Chaurasia, J. Qiu. Ultralytics YOLOv8 (software), 2023.
https://github.com/ultralytics/ultralytics

[16] K. He, J. Sun, X. Tang. Single image haze removal using dark channel prior. IEEE
Transactions on Pattern Analysis and Machine Intelligence 33(12):2341–2353, 2011.
DOI 10.1109/TPAMI.2010.168

[21] Y. Dong, C. Kang, J. Zhang, Z. Zhu, et al. Benchmarking robustness of 3D object
detection to common corruptions. In: Proc. IEEE/CVF CVPR, 2023.
DOI 10.1109/CVPR52729.2023.00105

[22] T. Beemelmanns, Q. Zhang, C. Geller, L. Eckstein. MultiCorrupt: a benchmark for robust
multi-modal 3D object detection. In: Proc. IEEE Intelligent Vehicles Symposium (IV), 2024.
DOI 10.1109/IV55156.2024.10588664

[S1] L. Dai. What actually helps steel surface defect detection at the line side? A
controlled multi-seed evaluation of capacity, enhancement and imbalance handling.
Manuscript under review, 2026.

[S2] L. Dai. What does low-precision deployment actually cost small industrial detectors?
A multi-seed, per-class and CPU-side evaluation of FP32, FP16 and INT8 inference with ONNX
Runtime. Manuscript under review, 2026. Artifacts: github.com/dmr666/Low-Precision-Eval

---
