# -*- coding: utf-8 -*-
"""Revision · rebuild the oracle table (Table 7) and the oracle summary numbers.

Inputs
  out/results_rd_final.csv     seed-42 matrix (classical + original oracle arms)
  out/results_rd_ext.csv       revision runs: corrected / swept / RL inverse arms
Outputs
  out/oracle_table.md          LaTeX rows for Table 7 plus console summary

Rules
  - The oracle arm per cell is the best-performing inverse in the swept family:
    for blur cells, max over {Wiener NSR=1e-1, 1e-2, 1e-3(registered), 1e-4, RL};
    haze / low-light cells use their analytic inverse (unchanged).
  - recovered fraction = (oracle - none) / (clean - none).
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_common as LC

BLUR = {"defocus", "motion"}
FAM = ["clean", "defocus", "motion", "lowlight_noise", "haze"]


def load(path: Path) -> dict:
    d = {}
    if not path.exists():
        return d
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if not r.get("mAP50") or not r.get("family"):
            continue
        try:
            if int(r.get("seed") or 42) != 42:      # seed-42 matrix only
                continue
            d[(r["dataset"], r["family"], int(r["level"]), r["arm"])] = float(r["mAP50"])
        except (ValueError, KeyError):
            continue
    return d


def main() -> None:
    res = load(LC.OUT / "results_rd_final.csv")
    ext = load(LC.OUT / "results_rd_ext.csv")
    # revision arms take precedence over the same keys (none overlap by name)
    for k, v in ext.items():
        res[k] = v

    sweeps = ["oracle_wiener_1e-1", "oracle_wiener_1e-2", "oracle_deblur_fix",
              "oracle_wiener_1e-4", "oracle_rl_10", "oracle_rl_30"]
    rows = []
    print(f"{'cell':28s} {'none':>7s} {'oracle':>7s} {'clean':>7s} {'recov':>7s}  best-arm")
    for ds in ("gc10", "neu"):
        for fam in FAM:
            for lv in ([0] if fam == "clean" else [1, 2, 3]):
                base = res.get((ds, fam, lv, "identity"))
                clean = res.get((ds, "clean", 0, "identity"))
                if base is None or (fam == "clean" and lv == 0):
                    continue
                if fam in BLUR:
                    cand = [(res[(ds, fam, lv, a)], a) for a in sweeps
                            if (ds, fam, lv, a) in res]
                    if not cand:
                        continue
                    best, arm = max(cand)
                elif fam == "haze":
                    best, arm = res.get((ds, fam, lv, "oracle_haze"), None), "oracle_haze"
                else:
                    best, arm = res.get((ds, fam, lv, "oracle_brighten"), None), "oracle_brighten"
                if best is None:
                    continue
                loss = clean - base
                rec = (best - base) / loss * 100.0 if loss else float("nan")
                rows.append({"dataset": ds, "family": fam, "level": lv,
                             "none": base, "oracle": best, "clean": clean,
                             "recovered_pct": rec, "oracle_minus_clean": best - clean,
                             "arm": arm})
                print(f"{ds} {fam:14s} L{lv} {base:7.4f} {best:7.4f} {clean:7.4f} "
                      f"{rec:6.1f}%  {arm}")

    # LaTeX rows
    lines = []
    for r in rows:
        fam = r["family"].replace("_", r"\_")
        lines.append(f"{r['dataset']} & {fam} & L{r['level']} & {r['none']:.4f} & "
                     f"{r['oracle']:.4f} & {r['clean']:.4f} & "
                     f"{r['recovered_pct']:.0f}\\% & {r['oracle_minus_clean']:+.4f} \\\\")
    out = LC.OUT / "oracle_table.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n-> {out}")

    # machine-readable choice table (used by the cost-benefit figure)
    ch = LC.OUT / "oracle_choice.csv"
    with open(ch, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "family", "level", "arm",
                                          "none", "oracle", "clean", "recovered_pct",
                                          "oracle_minus_clean"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"-> {ch}")

    # summary by family (mean recovered fraction)
    by = defaultdict(list)
    for r in rows:
        by[r["family"]].append(r["recovered_pct"])
    print("\nmean recovered fraction by family:")
    for fam, v in by.items():
        print(f"  {fam:14s} n={len(v)} mean={sum(v)/len(v):+.1f}%  min={min(v):+.1f}% max={max(v):+.1f}%")


if __name__ == "__main__":
    main()
