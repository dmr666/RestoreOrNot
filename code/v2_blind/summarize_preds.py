# -*- coding: utf-8 -*-
"""把 server_blind_eval.py 的逐格预测（out/preds_per_cell/*.csv）合并成
out/est_predictions.csv 并汇总估计器指标（逐格准确率、参数误差、混淆）。"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import v2_common as V
from est_eval import summarize


def main():
    files = sorted((V.OUT / "preds_per_cell").glob("*.csv"))
    rows = []
    for f in files:
        rows.extend(csv.DictReader(open(f, encoding="utf-8")))
    print(f"cells={len(files)} rows={len(rows)}")
    out = V.OUT / "est_predictions.csv"
    fields = ["dataset", "family", "level", "image", "pred_family"] + \
             ["pred_" + k for k in V.REG_KEYS] + ["true_" + k for k in V.REG_KEYS]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    summ = summarize(rows)
    with open(V.OUT / "est_eval_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summ, fh, ensure_ascii=False, indent=2)
    print("overall_acc", summ["overall_acc"], "n", summ["n"])
    for k, v in sorted(summ["cells"].items()):
        print(f"  {k:34s} acc={v['acc']}")
    for k, v in sorted(summ["param_error"].items()):
        print(f"  {k:40s} mae={v['mae']} bias={v['bias']}")


if __name__ == "__main__":
    main()
