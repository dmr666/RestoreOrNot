# -*- coding: utf-8 -*-
"""汇总盲估计臂 vs 论文五 identity / oracle 基准：逐格 Δ 与 oracle 收益恢复率。

输入：out/results_blind.csv（server_blind_eval.py 产出）、ref_identity_oracle.csv（随包）
输出：out/blind_summary.md + out/blind_summary.csv
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import v2_common as V

THR = 0.005      # 与论文五 verdict 阈值一致


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(V.OUT / "results_blind.csv"))
    ap.add_argument("--ref", default=str(Path(__file__).resolve().parent / "ref_identity_oracle.csv"))
    args = ap.parse_args()

    ref = {}
    for r in csv.DictReader(open(args.ref, encoding="utf-8")):
        ref[(r["dataset"], r["family"], str(r["level"]))] = {
            "identity": float(r["identity"]), "oracle": float(r["oracle"]),
            "clean": float(r["clean"])}

    rows = list(csv.DictReader(open(args.results, encoding="utf-8")))
    out_rows = []
    for r in rows:
        key = (r["dataset"], r["family"], str(r["level"]))
        if key not in ref:
            continue
        b = float(r["mAP50"])
        ident = ref[key]["identity"]
        orac = ref[key]["oracle"]
        d_b = b - ident
        d_o = orac - ident
        rec = (d_b / d_o) if abs(d_o) >= THR else None
        out_rows.append({
            "dataset": r["dataset"], "family": r["family"], "level": r["level"],
            "arm": r["arm"], "identity": round(ident, 4), "oracle": round(orac, 4),
            "clean": ref[key]["clean"], "blind": round(b, 4),
            "d_blind": round(d_b, 4), "d_oracle": round(d_o, 4),
            "recovered": (round(rec, 3) if rec is not None else ""),
            "pred_acc": r.get("pred_fam_acc_cell", ""),
            "blind_verdict": ("helpful" if d_b > THR else ("harmful" if d_b < -THR else "neutral")),
        })

    out_rows.sort(key=lambda x: (x["arm"], x["dataset"], x["family"], int(x["level"])))
    csv_path = V.OUT / "blind_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    lines = ["# 盲退化估计 + 选择规则：对照论文五 identity / oracle", ""]
    for arm in ("blind_auto", "blind_gate"):
        sub = [x for x in out_rows if x["arm"] == arm]
        if not sub:
            continue
        lines.append(f"## {arm}")
        lines.append("| dataset | family | L | identity | oracle | blind | d_blind | d_oracle | recovered | pred_acc |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for x in sub:
            lines.append(f"| {x['dataset']} | {x['family']} | {x['level']} | {x['identity']:.4f} | "
                         f"{x['oracle']:.4f} | {x['blind']:.4f} | {x['d_blind']:+.4f} | "
                         f"{x['d_oracle']:+.4f} | {x['recovered']} | {x['pred_acc']} |")
        agg = defaultdict(list)
        for x in sub:
            if x["d_oracle"] >= THR:
                agg[x["family"]].append(x["d_blind"] / x["d_oracle"])
        lines.append("")
        for fam, v in sorted(agg.items()):
            lines.append(f"- {fam}: mean recovered = {sum(v) / len(v):.2%} over {len(v)} cells "
                         f"(min {min(v):.1%}, max {max(v):.1%})")
        lines.append("")
    (V.OUT / "blind_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
