# -*- coding: utf-8 -*-
"""论文五 · 先导分析报告(全部数字从 out/results_rd.csv 现算,禁止手抄)

输出 out/分析报告_先导.md:
  A. 退化强度曲线(identity 臂 = 不处理)
  B. ΔmAP50 矩阵(相对同一退化格的 identity)
  C. 逐族"最优臂"与"对症臂"对比(检验"教科书对口方法是否最优")
  D. 逐尺寸(AP50_s/m/l)随退化与复原的变化
  E. 汇总计数:有害/有益格数、代价排序

用法: python make_pilot_report.py [--csv out/results_rd.csv]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import common_rd as R

ARMS = ["identity", "unsharp", "clahe", "bilateral", "dehaze_dcp", "brighten"]
FAM_ORDER = ["clean", "defocus", "motion", "lowlight_noise", "haze"]
FAM_CN = {"clean": "无退化", "defocus": "离焦模糊", "motion": "运动模糊",
          "lowlight_noise": "低照度+噪声", "haze": "雾"}
EPS = 0.005


def load(csv_path: Path, dataset: str) -> dict:
    d = {}
    for r in csv.DictReader(open(csv_path, encoding="utf-8")):
        if r.get("dataset") != dataset or not r.get("mAP50"):
            continue
        d[(r["family"], int(r["level"]), r["arm"])] = r
    return d


def levels(d: dict) -> list:
    out = []
    for fam in FAM_ORDER:
        for lv in ([0] if fam == "clean" else [1, 2, 3]):
            if (fam, lv, "identity") in d:
                out.append((fam, lv))
    return out


def f(r, k, nd=4):
    v = r.get(k)
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "--"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(R.OUT / "results_rd.csv"))
    ap.add_argument("--dataset", default="gc10")
    a = ap.parse_args()
    d = load(Path(a.csv), a.dataset)
    if not d:
        raise SystemExit("没有数据")
    lv_list = levels(d)
    base = float(d[("clean", 0, "identity")]["mAP50"])

    L = [f"# 论文五 · 先导分析报告({a.dataset},数据源 {Path(a.csv).name})", "",
         f"干净基线(identity, 无退化)mAP50 = **{base:.4f}**;所有 Δ 均为相对**同一退化格内**的"
         f" identity 臂。有害/有益判据 |Δ| > {EPS}。", ""]

    # A. 退化强度曲线
    L += ["## A. 退化强度曲线(不处理)", "",
          "| 族 | 档 | mAP50 | Δ vs 干净 | AP50_s | AP50_m | AP50_l | 无检出图数 |",
          "|---|---|---|---|---|---|---|---|"]
    for fam, lv in lv_list:
        r = d[(fam, lv, "identity")]
        m = float(r["mAP50"])
        L.append(f"| {FAM_CN[fam]} | L{lv} | {m:.4f} | {m - base:+.4f} | "
                 f"{f(r, 'AP50_s', 3)} | {f(r, 'AP50_m', 3)} | {f(r, 'AP50_l', 3)} | "
                 f"{r.get('n_img_no_pred', '') or 0} |")
    L.append("")

    # B. Δ 矩阵
    L += ["## B. ΔmAP50 矩阵(相对本格 identity)", "",
          "| 族/档 | " + " | ".join(ARMS[1:]) + " |",
          "|---|" + "---|" * len(ARMS[1:])]
    for fam, lv in lv_list:
        b = float(d[(fam, lv, "identity")]["mAP50"])
        cells = []
        for arm in ARMS[1:]:
            r = d.get((fam, lv, arm))
            if not r:
                cells.append("--")
                continue
            dv = float(r["mAP50"]) - b
            mark = "**" if abs(dv) > EPS else ""
            cells.append(f"{mark}{dv:+.4f}{mark}")
        L.append(f"| {FAM_CN[fam]} L{lv} | " + " | ".join(cells) + " |")
    L.append("")

    # C. 最优臂 vs 对症臂
    L += ["## C. 每格最优臂 vs「教科书对口」臂", "",
          "| 族/档 | 最优臂(Δ) | 教科书对口臂 | 对口臂 Δ | 对口臂是否最优 |",
          "|---|---|---|---|---|"]
    n_better = 0
    for fam, lv in lv_list:
        b = float(d[(fam, lv, "identity")]["mAP50"])
        best, best_dv = None, -9e9
        for arm in ARMS[1:]:
            r = d.get((fam, lv, arm))
            if not r:
                continue
            dv = float(r["mAP50"]) - b
            if dv > best_dv:
                best, best_dv = arm, dv
        match = R.MATCHED_ARM.get(fam, "identity")
        rm = d.get((fam, lv, match))
        dv_m = float(rm["mAP50"]) - b if rm else None
        ok = "是" if best == match else "**否**"
        if best != match:
            n_better += 1
        L.append(f"| {FAM_CN[fam]} L{lv} | {best} ({best_dv:+.4f}) | {match} | "
                 f"{dv_m:+.4f} | {ok} |")
    L += ["", f"=> 共 {n_better}/{len(lv_list)} 格的「教科书对口」臂**不是**最优臂。", ""]

    # D. 逐尺寸
    L += ["## D. 逐尺寸 AP50(不处理 vs 各臂最优)", "",
          "| 族/档 | identity AP50_s/m/l | 最优臂 | 最优臂 AP50_s/m/l |",
          "|---|---|---|---|"]
    for fam, lv in lv_list:
        b = float(d[(fam, lv, "identity")]["mAP50"])
        best, best_dv = None, -9e9
        for arm in ARMS[1:]:
            r = d.get((fam, lv, arm))
            if r and float(r["mAP50"]) - b > best_dv:
                best, best_dv = arm, float(r["mAP50"]) - b
        ri = d[(fam, lv, "identity")]
        rb = d.get((fam, lv, best)) if best else None
        L.append(f"| {FAM_CN[fam]} L{lv} | {f(ri,'AP50_s',3)} / {f(ri,'AP50_m',3)} / "
                 f"{f(ri,'AP50_l',3)} | {best or '--'} | "
                 + (f"{f(rb,'AP50_s',3)} / {f(rb,'AP50_m',3)} / {f(rb,'AP50_l',3)}"
                    if rb else "--") + " |")
    L.append("")

    # E. 汇总
    harm = sum(1 for k, r in d.items() if k[2] != "identity"
               and float(r["mAP50"]) - float(d[(k[0], k[1], "identity")]["mAP50"]) < -EPS)
    help_ = sum(1 for k, r in d.items() if k[2] != "identity"
                and float(r["mAP50"]) - float(d[(k[0], k[1], "identity")]["mAP50"]) > EPS)
    L += ["## E. 汇总", "",
          f"- 经典臂格数:{harm} 有害 / {help_} 有益 / {len(d) - harm - help_ - len(lv_list)} 中性",
          f"- 干净输入上的臂(必须单列,产线常见误用):"
          + ", ".join(f"{a} {float(d[('clean',0,a)]['mAP50']) - base:+.4f}"
                      for a in ARMS[1:] if ("clean", 0, a) in d), ""]

    out = R.OUT / f"分析报告_先导_{a.dataset}.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:6]))
    print(f"\n写入:{out}")


if __name__ == "__main__":
    main()
