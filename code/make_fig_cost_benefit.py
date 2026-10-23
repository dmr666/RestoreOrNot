# -*- coding: utf-8 -*-
"""Revision · cost-benefit frontier (Fig. 4), rebuilt.

Two panels:
  (a) Delta mAP50 vs CPU restoration latency (log x), all 232 restored cells,
      classical (o) / learned (s) / oracle (^) markers, colour = arm;
  (b) the same three learned arms on an RTX 4090, with the detector's own
      per-image time as a reference line -- so the GPU numbers quoted in the
      abstract have a figure to point at.

Oracle latencies are measured on the revision machine and rescaled to the
server CPU by the median ratio of the five classical arms measured on both
(factor written into the caption by the caller).

Inputs : out/results_rd_final.csv, out/results_learned_server.csv,
         out/cost_bench.csv, out/cost_bench_classical_local.csv
Output : out/fig_cost_benefit_v2.png
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_common as LC        # noqa: E402

ORACLE = {"oracle_deblur", "oracle_haze", "oracle_brighten", "oracle_deblur_fix",
          "oracle_wiener_1e-1", "oracle_wiener_1e-2", "oracle_wiener_1e-4",
          "oracle_rl_10", "oracle_rl_30"}
LEARNED = {"edsr", "realesrgan", "dncnn"}
COLORS = {"unsharp": "#1f77b4", "clahe": "#2ca02c", "bilateral": "#17becf",
          "dehaze_dcp": "#d62728", "brighten": "#ff7f0e",
          "edsr": "#6a3d9a", "realesrgan": "#b15928", "dncnn": "#e377c2"}
ORACLE_COLOR = "#7f7f7f"
DET_MS = 100.6


def load_results() -> dict:
    res = {}
    for name in ("results_rd_final.csv", "results_learned_server.csv",
                 "results_rd_ext.csv"):
        p = LC.OUT / name
        if not p.exists():
            continue
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if not r.get("mAP50") or not r.get("family"):
                continue
            try:
                if int(r.get("seed") or 42) != 42:   # seed-42 matrix only
                    continue
                res[(r["dataset"], r["family"], int(r["level"]), r["arm"])] = float(r["mAP50"])
            except (ValueError, KeyError):
                continue
    return res


def load_cost_classic() -> dict:
    """(dataset, arm) -> CPU ms on the server (oracle rows come from the local bench)."""
    by = defaultdict(list)
    p = LC.OUT / "cost_bench.csv"
    for r in csv.DictReader(open(p, encoding="utf-8")):
        if r.get("device") != "cpu-server":
            continue
        by[(r["dataset"], r["arm"])].append(float(r["ms_median"]))
    return {k: float(np.median(v)) for k, v in by.items()}


def load_cost_gpu() -> dict:
    by = {}
    for r in csv.DictReader(open(LC.OUT / "cost_bench.csv", encoding="utf-8")):
        if r.get("device") == "cuda-4090":
            by[(r["dataset"], r["arm"])] = float(r["ms_median"])
    return by


def load_cost_local() -> dict:
    p = LC.OUT / "cost_bench_classical_local.csv"
    out = {}
    if not p.exists():
        return out
    for r in csv.DictReader(open(p, encoding="utf-8")):
        out[r["arm"]] = float(r["ms_median"])
    return out


def machine_ratio(local: dict, server: dict) -> float:
    ref = ["clahe", "bilateral", "unsharp", "brighten"]
    ratios = [local[a] / server[("gc10", a)] for a in ref
              if a in local and ("gc10", a) in server]
    return float(np.median(ratios)) if ratios else 1.0


def main() -> None:
    res = load_results()
    cost = load_cost_classic()
    gpu = load_cost_gpu()
    local = load_cost_local()
    ratio = machine_ratio(local, cost)
    print(f"machine ratio (local/server, classical arms) = {ratio:.3f}")

    # oracle CPU cost: local measurement (cost_bench_classical_local.csv) rescaled
    ORACLE_LOCAL_MS = {k: v for k, v in local.items() if k.startswith("oracle_")}
    ORACLE_LOCAL_MS.setdefault("oracle_deblur", ORACLE_LOCAL_MS.get("oracle_deblur_fix", 96.3))
    for arm, ms in ORACLE_LOCAL_MS.items():
        cost[("gc10", arm)] = ms / ratio
        cost[("neu", arm)] = ms / ratio

    # oracle points: one per cell, the best-performing inverse for that cell
    choice = {}
    chp = LC.OUT / "oracle_choice.csv"
    if chp.exists():
        for r in csv.DictReader(open(chp, encoding="utf-8")):
            choice[(r["dataset"], r["family"], int(r["level"]))] = (r["arm"], float(r["oracle"]))

    fig = plt.figure(figsize=(7.0, 2.7), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[3.1, 1.0], wspace=0.30)
    ax = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    marker = {"classic": "o", "learned": "s", "oracle": "^"}
    for (ds, fam, lv, arm) in sorted(res):
        if arm == "identity" or arm in ORACLE:
            continue
        base = res.get((ds, fam, lv, "identity"))
        if base is None:
            continue
        k = "learned" if arm in LEARNED else "classic"
        ms = cost.get((ds, arm))
        if ms is None:
            continue
        dv = res[(ds, fam, lv, arm)] - base
        col = COLORS.get(arm, "k")
        ax.scatter(max(ms, 0.05), dv, s=22, marker=marker[k],
                   facecolor=col if k == "learned" else "none",
                   edgecolor=col, linewidths=0.8, alpha=0.85, zorder=3)

    # oracle cells (one point per cell, best inverse for that cell)
    for (ds, fam, lv), (arm, val) in sorted(choice.items()):
        base = res.get((ds, fam, lv, "identity"))
        ms = cost.get((ds, arm))
        if base is None or ms is None:
            continue
        ax.scatter(max(ms, 0.05), val - base, s=26, marker="^",
                   facecolor="none", edgecolor=ORACLE_COLOR, linewidths=0.9, zorder=3)

    ax.axhline(0, color="k", lw=0.8, ls="--", zorder=1)
    ax.axvline(DET_MS, color="0.4", lw=0.7, ls=":", zorder=1)
    ax.text(DET_MS * 1.12, ax.get_ylim()[0] * 0.92, "detector\n100 ms",
            fontsize=5.6, color="0.35", va="bottom")
    ax.set_xscale("log")
    ax.set_xlabel("restoration cost on CPU (ms per image, log)", fontsize=7.5)
    ax.set_ylabel(r"$\Delta$mAP50 vs. no restoration", fontsize=7.5)
    ax.tick_params(labelsize=6.5)
    ax.grid(alpha=0.25, lw=0.4)

    handles = [plt.Line2D([], [], marker=marker[k], ls="", mec="0.25",
                          mfc=("0.25" if k == "learned" else "none"), ms=4,
                          label={"classic": "classical", "learned": "learned",
                                 "oracle": "oracle (true params)"}[k])
               for k in ("classic", "learned", "oracle")]
    arm_handles = [plt.Line2D([], [], marker="o", ls="", mec=COLORS[a], mfc="none",
                              ms=4, label=a) for a in COLORS]
    leg1 = ax.legend(handles=handles, fontsize=5.8, frameon=False, loc="lower left")
    ax.add_artist(leg1)
    ax.legend(handles=arm_handles, fontsize=5.0, frameon=False, loc="upper right",
              handletextpad=0.3, labelspacing=0.25, ncol=2)

    # panel (b): GPU latency of the learned arms vs the detector
    ys = np.arange(len(gpu_arms := ["dncnn", "edsr", "realesrgan"]))
    vals = [gpu.get(("gc10", a), np.nan) for a in gpu_arms]
    ax2.scatter(vals, ys, s=26, marker="s", facecolor="0.35", edgecolor="0.35", zorder=3)
    ax2.axvline(DET_MS, color="0.4", lw=0.7, ls=":")
    ax2.set_xscale("log")
    ax2.set_yticks(ys)
    ax2.set_yticklabels(gpu_arms, fontsize=6.5)
    ax2.set_ylim(-0.6, len(gpu_arms) - 0.4)
    ax2.set_xlabel("GPU 4090 latency (ms, log)", fontsize=7.0)
    ax2.tick_params(labelsize=6.0)
    ax2.grid(alpha=0.25, lw=0.4)
    ax2.set_title("learned arms on GPU\n(dotted: detector 100 ms)", fontsize=6.2, pad=3)

    out = LC.OUT / "fig_cost_benefit_v2.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out}\n   oracle CPU ms (server-equivalent, /{ratio:.2f}): "
          + ", ".join(f"{a}={v / ratio:.0f}" for a, v in ORACLE_LOCAL_MS.items()))


if __name__ == "__main__":
    main()
