# -*- coding: utf-8 -*-
"""Revision · paired multi-seed statistics over the extended cell set (26 tests).

Data
  out/results_multiseed.csv   seeds 7/13/99/2024 for clean, haze L2, low-light L2 x 4 arms
  out/results_rd_final.csv    seed 42 for the same cells (identity, arms)
  out/results_rd_ext.csv      seeds 7/13/99/2024 (+42 from the matrix) for the blur cell

Method
  - paired difference arm - identity within the same (dataset, cell, seed);
  - paired t test, n = 5, exact t distribution (scipy);
  - Holm correction over every test in the family (18 original + 8 blur = 26);
  - 95% CI from the t quantile, df = 4.

Outputs  out/stats_multiseed_ext.md  + LaTeX rows on stdout
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_common as LC

SEEDS = [42, 7, 13, 99, 2024]
FAM_ORDER = ["clean", "haze", "lowlight_noise", "defocus"]


def load(path: Path, tag: str | None = None) -> dict:
    """(dataset, family, level, arm, seed) -> mAP50"""
    d = {}
    if not path.exists():
        return d
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if not r.get("mAP50") or not r.get("family"):
            continue
        if tag and r.get("tag") != tag:
            continue
        try:
            seed = int(r.get("seed") or 42)        # learned CSV has no seed column (all 42)
            d[(r["dataset"], r["family"], int(r["level"]), r["arm"], seed)] = float(r["mAP50"])
        except (ValueError, KeyError):
            continue
    return d


def holm(pvals: list) -> list:
    idx = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m, run, adj = len(pvals), 0.0, [0.0] * len(pvals)
    for rank, i in enumerate(idx):
        val = min(1.0, (m - rank) * pvals[i])
        run = max(run, val)
        adj[i] = run
    return adj


def main() -> None:
    mult = load(LC.OUT / "results_multiseed.csv")
    fin = load(LC.OUT / "results_rd_final.csv")
    learned = load(LC.OUT / "results_learned_server.csv")   # edsr at seed 42
    ext = load(LC.OUT / "results_rd_ext.csv")      # all tags: m2full supplies seed 42
    allres = {}
    for src in (fin, learned, mult, ext):
        allres.update(src)

    cells = [("clean", 0), ("haze", 2), ("lowlight_noise", 2), ("defocus", 2)]
    tests = []
    for ds, blur_lv in (("gc10", 2), ("neu", 1)):
        for fam, lv in cells:
            if fam == "defocus":
                lv = blur_lv
            base = {s: allres.get((ds, fam, lv, "identity", s)) for s in SEEDS}
            if any(v is None for v in base.values()):
                print(f"[warn] identity missing for {ds} {fam} L{lv}: {base}")
                continue
            arms = sorted({a for (d, f, l, a, s) in allres
                           if d == ds and f == fam and l == lv and a != "identity"})
            for arm in arms:
                diffs, ok = [], True
                for s in SEEDS:
                    v = allres.get((ds, fam, lv, arm, s))
                    if v is None:
                        ok = False
                        break
                    diffs.append(v - base[s])
                if not ok:
                    continue
                diffs = np.asarray(diffs, float)
                t, p = stats.ttest_rel([allres[(ds, fam, lv, arm, s)] for s in SEEDS],
                                       [base[s] for s in SEEDS])
                half = stats.t.ppf(0.975, len(diffs) - 1) * diffs.std(ddof=1) / np.sqrt(len(diffs))
                tests.append({"dataset": ds, "family": fam, "level": lv, "arm": arm,
                              "delta": float(diffs.mean()), "ci": float(half),
                              "t": float(t), "p": float(p)})

    ps = holm([t["p"] for t in tests])
    for t, padj in zip(tests, ps):
        t["p_holm"] = padj
        t["verdict"] = ("harmful" if t["delta"] < 0 else "helpful")
        t["sig"] = padj < 0.05

    tests.sort(key=lambda t: t["delta"])
    lines = ["# 扩展多种子配对统计(26 个检验,n=5,Holm) ", "",
             "| dataset | cell | arm | Δ | ± 95% CI | p | p(Holm) | verdict |",
             "|---|---|---|---|---|---|---|---|"]
    lat = []
    for t in tests:
        fam = t["family"].replace("_", r"\_")
        v = f"{t['verdict']} " + ("" if t["sig"] else "(n.s.)")
        lat.append(f"{t['dataset']} & {fam} L{t['level']} & {t['arm'].replace('_', chr(92)+'_')} & "
                   f"{t['delta']:+.4f} & $\\pm${t['ci']:.4f} & {t['p']:.4f} & {t['p_holm']:.4f} & {v} \\\\")
        lines.append(f"| {t['dataset']} | {fam} L{t['level']} | {t['arm']} | {t['delta']:+.4f} | "
                     f"±{t['ci']:.4f} | {t['p']:.4f} | {t['p_holm']:.4f} | {v} |")

    n_sig = sum(1 for t in tests if t["sig"])
    hdr = [f"tests: {len(tests)}   significant after Holm: {n_sig}", ""]
    (LC.OUT / "stats_multiseed_ext.md").write_text(
        "\n".join(hdr + lines) + "\n", encoding="utf-8")
    print("\n".join(hdr))
    for t in tests:
        print(f"  {t['dataset']:4s} {t['family']:14s} L{t['level']} {t['arm']:20s} "
              f"{t['delta']:+.4f} ±{t['ci']:.4f} p={t['p']:.4f} holm={t['p_holm']:.4f} "
              f"{'sig' if t['sig'] else 'n.s.'}")
    print("\nLaTeX rows:\n" + "\n".join(lat))
    print(f"\n-> {LC.OUT / 'stats_multiseed_ext.md'}")


if __name__ == "__main__":
    main()
