# -*- coding: utf-8 -*-
"""论文五 · 多种子配对统计(配对 t + Holm);并做"单种子 vs 5 种子"结论对照

数据来源(三份 CSV 合并,同格同臂按种子配对):
  out/results_rd_final.csv        经典臂 + oracle,seed=42(本机)
  out/results_learned_server.csv  学习式臂,seed=42(服务器;bridge 已验逐位一致)
  out/results_multiseed.csv       4 个新种子(7/13/99/2024)× 3 格 × 4 臂 × 2 数据集

统计口径:
- 每个 (dataset, cell, arm) 与同格同种子的 identity 做**配对差**;
- 配对 t 检验(n=5),Holm 校正(族内全部检验一起校正);
- 报 mean Δ ± 95% CI(t 分布,df=4)。
- 注意:Wilcoxon 在 n=5 时双侧最小 p=0.0625,永远达不到 0.05,故用配对 t。

用法: python make_stats.py
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import common_rd as R

# ---- 小样本 t 分布:df=4 的 95% 分位与双尾 p(避免强依赖 scipy)
T975_DF4 = 2.776
T_TABLE_DF4 = [(0.0, 1.000), (0.5, 0.642), (1.0, 0.391), (1.5, 0.224),
               (2.0, 0.116), (2.5, 0.054), (3.0, 0.024), (4.0, 0.005),
               (5.0, 0.001), (8.0, 0.0001)]


def p_two_sided(t: float) -> float:
    a = abs(t)
    for i in range(len(T_TABLE_DF4) - 1):
        x0, p0 = T_TABLE_DF4[i]
        x1, p1 = T_TABLE_DF4[i + 1]
        if x0 <= a <= x1:
            w = (a - x0) / (x1 - x0)
            return p0 + w * (p1 - p0)
    return 0.0001


def holm(pvals: list) -> list:
    """Holm-Bonferroni;返回与输入同序的校正后 p。"""
    idx = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(idx):
        val = min(1.0, (m - rank) * pvals[i])
        run = max(run, val)
        adj[i] = run
    return adj


def load(paths: list) -> dict:
    """(dataset, family, level, arm, seed) -> mAP50"""
    d = {}
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if not r.get("mAP50") or not r.get("family"):
                continue
            try:
                seed = int(r.get("seed") or 42)
                d[(r["dataset"], r["family"], int(r["level"]), r["arm"], seed)] = float(r["mAP50"])
            except (ValueError, KeyError):
                continue
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="*", default=[
        str(R.OUT / "results_rd_final.csv"),
        str(R.OUT / "results_learned_server.csv"),
        str(R.OUT / "results_multiseed.csv")])
    a = ap.parse_args()
    D = load(a.csv)

    # 有多个种子的格
    cells = defaultdict(set)
    for (ds, fam, lv, arm, seed) in D:
        cells[(ds, fam, lv)].add(seed)
    multi = {k: v for k, v in cells.items() if len(v) >= 4}
    if not multi:
        raise SystemExit("没有多种子数据")

    results, single_vs_multi = [], []
    for (ds, fam, lv) in sorted(multi):
        seeds = sorted(cells[(ds, fam, lv)])
        arms = sorted({a_ for (d_, f_, l_, a_, s_) in D
                       if (d_, f_, l_) == (ds, fam, lv)})
        if "identity" not in arms:
            continue
        for arm in arms:
            if arm == "identity":
                continue
            pairs = [(D[(ds, fam, lv, arm, s)], D[(ds, fam, lv, "identity", s)])
                     for s in seeds
                     if (ds, fam, lv, arm, s) in D and (ds, fam, lv, "identity", s) in D]
            n = len(pairs)
            if n < 4:
                continue
            diffs = [a_ - b_ for a_, b_ in pairs]
            m = sum(diffs) / n
            sd = math.sqrt(sum((x - m) ** 2 for x in diffs) / (n - 1)) if n > 1 else 0.0
            se = sd / math.sqrt(n) if n else 0.0
            t = m / se if se else 0.0
            ci = T975_DF4 * se
            p = p_two_sided(t)
            results.append({"dataset": ds, "family": fam, "level": lv, "arm": arm,
                            "n": n, "mean_d": m, "sd": sd, "ci": ci, "t": t, "p": p,
                            "seeds": seeds})
            # 单种子(42)与多种子均值的对照
            if (ds, fam, lv, "identity", 42) in D and (ds, fam, lv, arm, 42) in D:
                d42 = D[(ds, fam, lv, arm, 42)] - D[(ds, fam, lv, "identity", 42)]
                single_vs_multi.append({"dataset": ds, "family": fam, "level": lv,
                                        "arm": arm, "d_single": d42, "d_multi": m,
                                        "flip": (d42 > 0.005 and m < -0.005) or
                                                (d42 < -0.005 and m > 0.005)})
    adj = holm([r["p"] for r in results])
    for r, pa in zip(results, adj):
        r["p_adj"] = pa

    L = ["# 多种子配对统计(配对 t,n=5,Holm 校正)", "",
         "Δ = arm − identity(同格同种子配对);CI 为 95%(t 分布,df=4)。"
         "显著 = Holm 校正后 p<0.05。", "",
         "| 数据集 | 格 | 臂 | Δ 均值 | 95% CI | 配对 t | p | p(Holm) | 判定 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(results, key=lambda x: -abs(x["mean_d"])):
        sig = r["p_adj"] < 0.05
        verdict = ("显著有益" if r["mean_d"] > 0 else "显著有害") if sig else "不显著"
        L.append(f"| {r['dataset']} | {r['family']} L{r['level']} | {r['arm']} | "
                 f"{r['mean_d']:+.4f} | ±{r['ci']:.4f} | {r['t']:+.2f} | "
                 f"{r['p']:.4f} | {r['p_adj']:.4f} | {verdict} |")
    L.append("")

    # 单种子 vs 5 种子
    flips = [x for x in single_vs_multi if x["flip"]]
    L += ["## 单种子(42)与 5 种子均值的结论对照", "",
          f"共 {len(single_vs_multi)} 个对照,其中 **{len(flips)} 个结论翻转**(符号变化且越过 ±0.005):", ""]
    if flips:
        L += ["| 数据集 | 格 | 臂 | 单种子 Δ | 5 种子 Δ |", "|---|---|---|---|---|"]
        for x in flips:
            L.append(f"| {x['dataset']} | {x['family']} L{x['level']} | {x['arm']} | "
                     f"{x['d_single']:+.4f} | {x['d_multi']:+.4f} |")
    L.append("")

    # 跨种子波动(所有格 identity 的极差)作为噪声标尺
    noise = []
    for (ds, fam, lv) in sorted(multi):
        vals = [D[(ds, fam, lv, "identity", s)] for s in cells[(ds, fam, lv)]
                if (ds, fam, lv, "identity", s) in D]
        if len(vals) >= 4:
            noise.append((f"{ds} {fam} L{lv}", max(vals) - min(vals), min(vals), max(vals)))
    L += ["## 跨种子波动(identity 臂极差)——「不看效应量就下结论」的红线", "",
          "| 格 | 极差 | min | max |", "|---|---|---|---|"]
    for tag, rng, lo, hi in noise:
        L.append(f"| {tag} | {rng:.4f} | {lo:.4f} | {hi:.4f} |")
    L.append("")

    md = R.OUT / "stats_multiseed.md"
    md.write_text("\n".join(L), encoding="utf-8")

    sig = [r for r in results if r["p_adj"] < 0.05]
    print(f"检验 {len(results)} 个 | 显著 {len(sig)} 个 | 翻转 {len(flips)} 个")
    print("\n显著且 |Δ| 最大的 8 个:")
    for r in sorted(sig, key=lambda x: -abs(x["mean_d"]))[:8]:
        print(f"  {r['dataset']:5s} {r['family']:15s} L{r['level']} {r['arm']:10s} "
              f"Δ={r['mean_d']:+.4f} ±{r['ci']:.4f} p_holm={r['p_adj']:.4f}")
    if flips:
        print("\n结论翻转:")
        for x in flips:
            print(f"  {x['dataset']} {x['family']} L{x['level']} {x['arm']}: "
                  f"{x['d_single']:+.4f} -> {x['d_multi']:+.4f}")
    print(f"\n写入 {md}")


if __name__ == "__main__":
    main()
