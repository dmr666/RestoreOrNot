# -*- coding: utf-8 -*-
"""论文五 · 代价-收益分析:把 out/results_rd.csv 变成表格与图

纪律:所有数字现算(不手抄)。同一 (dataset, family, level) 内以 identity 臂为基线,
    ΔmAP50(arm) = mAP50(arm) - mAP50(identity)
    代价(arm)   = restore_ms_median(arm) + det_ms_infer(arm)   [ms/张]
这样"复原有害/有益"与"多花多少毫秒"在同一行内可比。

用法:
  python make_tables.py
  python make_tables.py --csv out/results_rd.csv
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

import common_rd as R             # noqa: E402

# 图注/配色:经典臂 vs oracle 臂区分显示
ORACLE = {"oracle_deblur", "oracle_haze", "oracle_brighten"}
ARM_ORDER = ["identity", "unsharp", "clahe", "bilateral", "dehaze_dcp", "brighten",
             "oracle_deblur", "oracle_haze", "oracle_brighten"]
FAM_CN = {"clean": "无退化", "defocus": "离焦模糊", "motion": "运动模糊",
          "lowlight_noise": "低照度+噪声", "haze": "雾"}


def load(csv_path: Path) -> list:
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    out = []
    for r in rows:
        if not r.get("mAP50"):
            continue
        try:
            out.append({
                "dataset": r["dataset"], "family": r["family"],
                "level": int(r["level"]), "arm": r["arm"],
                "mAP50": float(r["mAP50"]),
                "mAP5095": float(r.get("mAP50_95") or 0),
                "AP50_s": float(r.get("AP50_s") or 0),
                "AP50_m": float(r.get("AP50_m") or 0),
                "AP50_l": float(r.get("AP50_l") or 0),
                "restore_ms": float(r.get("restore_ms_median") or 0),
                "det_ms": float(r.get("det_ms_infer") or 0),
                "n_img_no_pred": int(r.get("n_img_no_pred") or 0),
            })
        except (KeyError, ValueError):
            continue
    return out


def build(rows: list) -> dict:
    """(dataset, family, level) -> {arm: row};并算 ΔmAP50 与代价。"""
    cells = defaultdict(dict)
    for r in rows:
        cells[(r["dataset"], r["family"], r["level"])][r["arm"]] = r

    table = {}
    for key, arms in cells.items():
        if "identity" not in arms:
            continue
        base = arms["identity"]
        rec = {}
        for arm, r in arms.items():
            rec[arm] = {
                "mAP50": r["mAP50"],
                "d_mAP50": r["mAP50"] - base["mAP50"],
                "ms": r["restore_ms"] + r["det_ms"],
                "d_ms": (r["restore_ms"] + r["det_ms"]) - (base["restore_ms"] + base["det_ms"]),
                "AP50_s": r["AP50_s"], "AP50_m": r["AP50_m"], "AP50_l": r["AP50_l"],
                "rel": (r["mAP50"] / base["mAP50"] - 1.0) * 100 if base["mAP50"] else 0.0,
            }
        table[key] = rec
    return table


def write_markdown(table: dict, arm_order: list, out_md: Path) -> None:
    lines = ["# 代价-收益矩阵(自动生成,请勿手改)", "",
             "同一退化格内以 identity(不处理)为基线;Δ = 相对不处理的 mAP50 变化。",
             "代价 = 复原 + 检测的每张耗时(ms)。**粗体** = 该退化族的「对症」臂。", ""]
    for (ds, fam, lv), rec in sorted(table.items()):
        matched = R.MATCHED_ARM.get(fam, "identity")
        arms = [a for a in arm_order if a in rec]
        lines.append(f"## {ds} · {FAM_CN.get(fam, fam)} · L{lv}"
                     f"(基线 identity mAP50 = {rec['identity']['mAP50']:.4f})")
        lines.append("")
        lines.append("| 臂 | mAP50 | ΔmAP50 | 相对变化 | 代价 ms/张 | Δms | AP50_s | AP50_m | AP50_l |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for a in arms:
            v = rec[a]
            name = f"**{a}**" if a == matched else a
            star = ""
            if a != "identity":
                if v["d_mAP50"] < -0.005:
                    star = " ⚠有害"
                elif v["d_mAP50"] > 0.005:
                    star = " ✓有益"
            lines.append(f"| {name} | {v['mAP50']:.4f} | {v['d_mAP50']:+.4f} | "
                         f"{v['rel']:+.1f}% | {v['ms']:.1f} | {v['d_ms']:+.1f} | "
                         f"{v['AP50_s']:.3f} | {v['AP50_m']:.3f} | {v['AP50_l']:.3f} |{star}")
        lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def write_figure(table: dict, out_png: Path) -> None:
    """ΔmAP50(纵) vs 额外代价(横):第一象限=有益但更贵;左下半区=有害且更贵。"""
    fig, ax = plt.subplots(figsize=(3.5, 3.0), dpi=300)
    colors = {"identity": "0.4", "unsharp": "#1f77b4", "clahe": "#2ca02c",
              "bilateral": "#17becf", "dehaze_dcp": "#d62728", "brighten": "#ff7f0e"}
    marks = {"clean": "o", "defocus": "s", "motion": "^",
             "lowlight_noise": "D", "haze": "v"}
    for (ds, fam, lv), rec in sorted(table.items()):
        for arm, v in rec.items():
            if arm == "identity":
                continue
            c = "#9467bd" if arm in ORACLE else colors.get(arm, "k")
            ax.scatter(v["d_ms"], v["d_mAP50"], s=26, marker=marks.get(fam, "o"),
                       facecolor=c if arm in ORACLE else "none", edgecolor=c,
                       linewidths=0.9, alpha=0.9)
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("Added cost (ms per image)", fontsize=8)
    ax.set_ylabel(r"$\Delta$mAP50 (vs. no restoration)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25, lw=0.4)
    handles = [plt.Line2D([], [], marker="o", ls="", mfc="none",
                          mec=colors[a], label=a) for a in
               ("unsharp", "clahe", "bilateral", "dehaze_dcp", "brighten")]
    handles.append(plt.Line2D([], [], marker="o", ls="", mfc="none",
                              mec="#9467bd", label="oracle (known degrad.)"))
    ax.legend(handles=handles, fontsize=6, frameon=False, ncol=2,
              loc="lower right")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def summary(table: dict) -> None:
    print("\n===== 汇总 =====")
    harm = help_ = 0
    matched_delta = []
    for (ds, fam, lv), rec in sorted(table.items()):
        for arm, v in rec.items():
            if arm == "identity" or arm in ORACLE:
                continue
            if v["d_mAP50"] < -0.005:
                harm += 1
            elif v["d_mAP50"] > 0.005:
                help_ += 1
        m = R.MATCHED_ARM.get(fam, "identity")
        if m in rec and m != "identity":
            matched_delta.append((f"{ds} {fam} L{lv}", rec[m]["d_mAP50"], rec[m]["d_ms"]))
    print(f"经典臂格数:有害(Δ<-0.005) {harm} 个 | 有益(Δ>+0.005) {help_} 个")
    print("\n各退化格的\"对症\"臂表现(ΔmAP50 / Δms):")
    for tag, d, ms in matched_delta:
        print(f"  {tag:32s} ΔmAP50={d:+.4f}  Δms={ms:+.1f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(R.OUT / "results_rd.csv"))
    a = ap.parse_args()
    rows = load(Path(a.csv))
    if not rows:
        raise SystemExit(f"{a.csv} 里没有可用行")
    table = build(rows)
    md = R.OUT / "table_cost_benefit.md"
    png = R.OUT / "fig_cost_benefit.png"
    write_markdown(table, ARM_ORDER, md)
    write_figure(table, png)
    summary(table)
    print(f"\n写入:{md}\n      {png}")


if __name__ == "__main__":
    main()
