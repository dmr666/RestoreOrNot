# -*- coding: utf-8 -*-
"""论文五 · 从校准曲线选正式档位(mild / moderate / severe)

输入 out/calibration.csv(纯 identity 臂,按显式参数的扫描结果)。
目标定义:**相对 mAP50 跌幅**(相对干净基线),默认 -15% / -35% / -60%;
对每个目标取"最接近且单调"的候选(轻档跌幅 < 中档 < 重档)。

输出:
  out/level_table.md   —— 证据表(含 PSNR / mAP50 / 跌幅 / 逐尺寸 AP50)
  out/level_table.json —— 机读档位表
  stdout               —— 可直接粘进 degrade.py 的 Python 片段

用法:
  python select_levels.py --dataset gc10
  python select_levels.py --dataset gc10 --targets -15,-35,-60
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import common_rd as R

# 干净基线:由 eval_arms 的 clean/identity 格现算(见 out/results_rd.csv)
CLEAN_FALLBACK = {"gc10": 0.6233, "neu": 0.76465}
FAM_ORDER = ["defocus", "motion", "lowlight_noise", "haze"]
FAM_CN = {"defocus": "离焦模糊", "motion": "运动模糊",
          "lowlight_noise": "低照度+噪声", "haze": "雾"}
LEVEL_NAME = ["mild", "moderate", "severe"]

# 每族默认目标跌幅(%)。为什么按族给:各族的"物理可达到区间"不同
# (例:200x200 的 NEU 上运动模糊核 5px 就已 -70%,而 2048px 的 GC10 要 25px 才到 -70%),
# 用同一组目标会选出间距极不均匀的三档。目标是让 mild/moderate/severe 在 **mAP 空间**里
# 尽量等距,这样"档位"之间才可比。
FAM_TARGETS = {
    "defocus": [-15, -30, -55],
    "motion": [-20, -35, -60],
    "lowlight_noise": [-12, -35, -65],
    "haze": [-25, -45, -60],
}

# 数据集×族的覆盖:某族在该数据集上的"可达区间"与其它族差异大时使用。
# 目前仅一条:NEU(200x200)的运动模糊曲线在 L=4 处仅 -55.9%、L=5 才断崖到 -70.6%,
# 用族默认目标会选出 -24/-50/-56(中重两档挤在一起)。
FAM_TARGETS_OVERRIDE = {
    ("neu", "motion"): [-25, -50, -70],
}


def clean_baseline(dataset: str) -> float:
    """优先从 results_rd.csv 现算干净基线,找不到再用回退值(并打印来源)。"""
    p = R.OUT / "results_rd.csv"
    if p.exists():
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if (r.get("dataset") == dataset and r.get("family") == "clean"
                    and r.get("arm") == "identity" and r.get("mAP50")):
                return float(r["mAP50"])
    print(f"  [note] 未在 results_rd.csv 找到 {dataset} 干净格,用回退值 {CLEAN_FALLBACK[dataset]}")
    return CLEAN_FALLBACK[dataset]


def load(dataset: str, base: float) -> dict:
    p = R.OUT / "calibration.csv"
    if not p.exists():
        raise SystemExit(f"没有 {p}")
    by = defaultdict(list)
    for r in csv.DictReader(open(p, encoding="utf-8")):
        if r.get("dataset") != dataset or not r.get("mAP50"):
            continue
        m = float(r["mAP50"])
        by[r["family"]].append({
            "params": r["params"], "psnr": float(r["psnr_mean"]),
            "mAP50": m, "drop": (m - base) / base * 100.0,
            "AP50_s": float(r.get("AP50_s") or 0),
            "AP50_m": float(r.get("AP50_m") or 0),
            "AP50_l": float(r.get("AP50_l") or 0),
        })
    for fam in by:
        by[fam].sort(key=lambda x: x["drop"])   # 跌幅从大到小? -> 升序=从最重伤到最轻
    return by


def pick(cands: list, targets: list) -> list:
    """对每个目标取最接近的候选,并强制跌幅单调(mild > moderate > severe 的 mAP50)。"""
    chosen = []
    for t in targets:
        pool = [c for c in cands if all(c["params"] != x["params"] for x in chosen)]
        if not pool:
            continue
        best = min(pool, key=lambda c: abs(c["drop"] - t))
        chosen.append(best)
    chosen.sort(key=lambda c: -abs(c["drop"]))     # 跌幅最大 = severe 在前
    return list(reversed(chosen))                  # mild -> severe(mAP50 由高到低)


def py_snippet(dataset: str, table: dict) -> str:
    lines = [f'CALIBRATED_LEVELS[{dataset!r}] = {{']
    for fam, lv in table.items():
        items = []
        for name, c in zip(LEVEL_NAME, lv):
            pairs = ", ".join(f'"{k}": {v}' for k, v in
                              (x.split("=") for x in c["params"].split(",")))
            items.append(f'{{ {pairs} }}'.replace("'", '"'))
        lines.append(f'    # {FAM_CN[fam]}: ' +
                     " / ".join(f'{LEVEL_NAME[i]} {c["drop"]:.1f}%' for i, c in enumerate(lv)))
        lines.append(f'    {fam!r}: [{", ".join(items)}],')
    lines.append("}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gc10")
    ap.add_argument("--targets", default="",
                    help="覆盖每族目标跌幅,如 -15,-35,-60;留空则用 FAM_TARGETS 按族取")
    a = ap.parse_args()
    targets = [float(x) for x in a.targets.split(",")] if a.targets else None

    base = clean_baseline(a.dataset)
    by = load(a.dataset, base)
    table, md = {}, [f"# 正式档位表({a.dataset},干净基线 mAP50 = {base:.4f})", "",
                     "选点规则:每族按 FAM_TARGETS 的目标跌幅取「最接近且单调」的候选,"
                     "使 mild/moderate/severe 在 mAP 空间尽量等距。"
                     + (f"(本表用覆盖目标 {'/'.join(f'{t:.0f}%' for t in targets)})"
                        if targets else ""), "",
                     "| 族 | 档 | 参数 | PSNR(dB) | mAP50 | 跌幅 | AP50_s | AP50_m | AP50_l |",
                     "|---|---|---|---|---|---|---|---|---|"]
    for fam in FAM_ORDER:
        if fam not in by:
            print(f"  [skip] {fam}: 校准表里没有该族")
            continue
        tg = (targets or FAM_TARGETS_OVERRIDE.get((a.dataset, fam))
              or FAM_TARGETS.get(fam, [-15, -30, -55]))
        lv = pick(by[fam], tg)
        if len(lv) < 3:
            print(f"  [warn] {fam} 只选出 {len(lv)} 档(候选不足)")
        table[fam] = lv
        for name, c in zip(LEVEL_NAME, lv):
            md.append(f"| {FAM_CN[fam]} | {name} | {c['params']} | {c['psnr']:.2f} | "
                      f"{c['mAP50']:.4f} | {c['drop']:+.1f}% | {c['AP50_s']:.3f} | "
                      f"{c['AP50_m']:.3f} | {c['AP50_l']:.3f} |")

    (R.OUT / "level_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (R.OUT / f"level_table_{a.dataset}.json").write_text(
        json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(md[:4] + md[6:]))
    print("\n# ---- 可粘进 scripts/degrade.py 的档位定义 ----")
    print(py_snippet(a.dataset, table))
    print(f"\n写入:{R.OUT / 'level_table.md'} 与 level_table_{a.dataset}.json")


if __name__ == "__main__":
    main()
