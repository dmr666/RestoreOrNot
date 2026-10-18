# -*- coding: utf-8 -*-
"""论文五 · 三方合并报告:经典臂 / 学习式臂 / oracle 上界(数字全部现算)

输入:
  out/results_rd_final.csv        经典臂 + oracle(本机)
  out/results_learned_server.csv  学习式臂(服务器;bridge 已验与本地逐位一致)
  out/cost_bench.csv              同一台机器上的逐臂耗时(代价轴唯一来源)

输出:
  out/threeway_table.md           逐格三方对比表
  out/fig_threeway.png            代价-收益图(三种臂用不同标记;x 轴同机 CPU 代价,log)
  stdout                          关键汇总(各族最优臂、有害格计数)

用法: python make_threeway_report.py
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

ORACLE = {"oracle_deblur", "oracle_haze", "oracle_brighten"}
LEARNED = {"edsr", "realesrgan", "dncnn"}
FAM_CN = {"clean": "无退化", "defocus": "离焦", "motion": "运动",
          "lowlight_noise": "低照度+噪声", "haze": "雾"}
EPS = 0.005


def load_results(path: Path) -> dict:
    """(dataset, family, level, arm) -> mAP50"""
    d = {}
    if not path.exists():
        return d
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if not r.get("mAP50") or not r.get("family"):
            continue
        try:
            d[(r["dataset"], r["family"], int(r["level"]), r["arm"])] = float(r["mAP50"])
        except (ValueError, KeyError):
            continue
    return d


def load_cost(path: Path) -> dict:
    """(dataset, arm) -> 同机耗时中位(优先 cpu-server;缺失时退到任意设备)"""
    by = defaultdict(list)
    if not path.exists():
        return {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        try:
            ms = float(r["ms_median"])
        except (TypeError, ValueError):
            continue
        key = (r["dataset"], r["arm"])
        by[key].append((r.get("device", ""), ms))
    out = {}
    for key, vals in by.items():
        cpu = [ms for dev, ms in vals if dev == "cpu-server"]
        out[key] = float(np.median(cpu if cpu else [ms for _, ms in vals]))
    return out


def kind_of(arm: str) -> str:
    if arm in ORACLE:
        return "oracle"
    if arm in LEARNED:
        return "learned"
    return "classic"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--classic", default=str(R.OUT / "results_rd_final.csv"))
    ap.add_argument("--learned", default=str(R.OUT / "results_learned_server.csv"))
    ap.add_argument("--cost", default=str(R.OUT / "cost_bench.csv"))
    a = ap.parse_args()

    res = load_results(Path(a.classic))
    res.update(load_results(Path(a.learned)))
    cost = load_cost(Path(a.cost))
    if not res:
        raise SystemExit("没有可用结果")

    cells = sorted({(d, f, l) for (d, f, l, _) in res},
                   key=lambda x: (x[0], ["clean", "defocus", "motion", "lowlight_noise", "haze"].index(x[1]), x[2]))
    arms = sorted({arm for (_, _, _, arm) in res})

    L = ["# 三方对比:经典臂 / 学习式臂 / oracle 上界", "",
         "Δ 为相对**同格 identity(不处理)**的 mAP50 变化;代价为**同一台服务器 CPU** 上的每张耗时"
         "(学习式臂另有 GPU 列,见 cost_bench.csv)。判据 |Δ| > 0.005。", ""]
    stats = defaultdict(lambda: {"harm": 0, "help": 0, "neut": 0, "n": 0})
    for ds in ("gc10", "neu"):
        for fam in ("clean", "defocus", "motion", "lowlight_noise", "haze"):
            for lv in ([0] if fam == "clean" else [1, 2, 3]):
                base = res.get((ds, fam, lv, "identity"))
                if base is None:
                    continue
                L.append(f"## {ds} · {FAM_CN[fam]} L{lv}(基线 {base:.4f})")
                L.append("")
                L.append("| 臂 | 类型 | mAP50 | Δ | 相对 | 代价 ms | 判定 |")
                L.append("|---|---|---|---|---|---|---|")
                for arm in arms:
                    v = res.get((ds, fam, lv, arm))
                    if v is None:
                        continue
                    k = kind_of(arm)
                    dv = v - base
                    if arm != "identity":
                        stats[k]["n"] += 1
                        stats[k]["harm" if dv < -EPS else ("help" if dv > EPS else "neut")] += 1
                    ms = cost.get((ds, arm))
                    verdict = ("—" if arm == "identity"
                               else ("⚠有害" if dv < -EPS else ("✓有益" if dv > EPS else "中性")))
                    L.append(f"| {arm} | {k} | {v:.4f} | {dv:+.4f} | "
                             f"{(dv/base*100 if base else 0):+.1f}% | "
                             f"{('%.1f' % ms) if ms is not None else '--'} | {verdict} |")
                L.append("")

    # 汇总
    L.append("## 汇总:各类臂的有害/有益格数")
    L.append("")
    L.append("| 类型 | 格数 | 有害 | 有益 | 中性 |")
    L.append("|---|---|---|---|---|")
    for k in ("classic", "learned", "oracle"):
        s = stats[k]
        L.append(f"| {k} | {s['n']} | {s['harm']} | {s['help']} | {s['neut']} |")
    L.append("")

    # 每格最优臂(不含 identity)
    L.append("## 每格最优臂(Δ 最大,不含 identity)")
    L.append("")
    L.append("| 格 | 最优臂 | 类型 | Δ | 次优 |")
    L.append("|---|---|---|---|---|")
    for (ds, fam, lv) in cells:
        base = res.get((ds, fam, lv, "identity"))
        if base is None:
            continue
        cand = sorted(((res[(ds, fam, lv, a)] - base, a) for a in arms
                       if a != "identity" and (ds, fam, lv, a) in res), reverse=True)
        if not cand:
            continue
        (d1, a1) = cand[0]
        (d2, a2) = cand[1] if len(cand) > 1 else (float("nan"), "--")
        L.append(f"| {ds} {FAM_CN[fam]} L{lv} | {a1} | {kind_of(a1)} | {d1:+.4f} | {a2} {d2:+.4f} |")
    L.append("")

    md = R.OUT / "threeway_table.md"
    md.write_text("\n".join(L), encoding="utf-8")

    # 图
    fig, ax = plt.subplots(figsize=(3.6, 3.0), dpi=300)
    style = {"classic": dict(marker="o", facecolor="none", edgecolor="none", lw=0.9),
             "learned": dict(marker="s", lw=0.0),
             "oracle": dict(marker="^", facecolor="none", edgecolor="none", lw=0.9)}
    colors = {"unsharp": "#1f77b4", "clahe": "#2ca02c", "bilateral": "#17becf",
              "dehaze_dcp": "#d62728", "brighten": "#ff7f0e",
              "edsr": "#6a3d9a", "realesrgan": "#b15928", "dncnn": "#e377c2"}
    for (ds, fam, lv, arm) in sorted(res):
        if arm == "identity":
            continue
        base = res.get((ds, fam, lv, "identity"))
        ms = cost.get((ds, arm))
        if base is None or ms is None:
            continue
        k = kind_of(arm)
        c = colors.get(arm, "k")
        st = dict(style[k])
        if k == "learned":
            st["facecolor"] = c
            st["edgecolor"] = c
        else:
            st["edgecolor"] = c
        ax.scatter(max(ms, 0.01), res[(ds, fam, lv, arm)] - base, s=24, alpha=0.85, **st)
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("Restoration cost on CPU (ms per image, log)", fontsize=8)
    ax.set_ylabel(r"$\Delta$mAP50 (vs. no restoration)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25, lw=0.4)
    h = [plt.Line2D([], [], marker=style[k]["marker"], ls="", mec="0.3",
                    mfc=("0.3" if k == "learned" else "none"), label=k) for k in
         ("classic", "learned", "oracle")]
    ax.legend(handles=h, fontsize=6, frameon=False, loc="lower left")
    fig.tight_layout()
    png = R.OUT / "fig_threeway.png"
    fig.savefig(png)
    plt.close(fig)

    print("=== 汇总 ===")
    for k in ("classic", "learned", "oracle"):
        s = stats[k]
        print(f"  {k:8s} 格 {s['n']:3d} | 有害 {s['harm']:3d} 有益 {s['help']:3d} 中性 {s['neut']:3d}")
    print(f"\n写入 {md}\n     {png}")


if __name__ == "__main__":
    main()
