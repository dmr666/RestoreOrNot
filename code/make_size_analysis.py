# -*- coding: utf-8 -*-
"""论文五 · 逐尺寸分析:退化与复原对小目标/大目标的不对称影响

问题:
  1) 同一退化档位下,小目标(AP50_s)与大目标(AP50_l)谁掉得多?
  2) 复原臂的收益是否只体现在某些尺寸档?
  3) 图像级 mAP 掩盖了什么(用分档比值给出"尺寸比")

口径:AP50_s/m/l 来自 COCOeval(eq640 面积空间,与论文三/四一致)。
注意:NEU(200x200)在 eq640 空间没有 small 目标(AP50_s 恒为 0),故尺寸分析以 GC10 为主,
NEU 只报 m/l —— 这一点在输出里显式标注,不许用 0 当"小目标全错"。

用法: python make_size_analysis.py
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

FAM_CN = {"defocus": "离焦", "motion": "运动", "lowlight_noise": "低照度+噪声", "haze": "雾"}
# 图内标题必须英文(英文刊);FAM_CN 仅用于内部中文报告
FAM_EN = {"defocus": "Defocus", "motion": "Motion",
          "lowlight_noise": "Low-light + noise", "haze": "Haze"}
FAM_ORDER = ["defocus", "motion", "lowlight_noise", "haze"]
LEVEL_NAME = {1: "mild", 2: "moderate", 3: "severe"}
ORACLE = {"oracle_deblur", "oracle_haze", "oracle_brighten"}
LEARNED = {"edsr", "realesrgan", "dncnn"}


def load(paths: list) -> dict:
    d = {}
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if not r.get("mAP50") or not r.get("family"):
                continue
            try:
                d[(r["dataset"], r["family"], int(r["level"]), r["arm"])] = {
                    "mAP50": float(r["mAP50"]),
                    "AP50_s": float(r.get("AP50_s") or 0),
                    "AP50_m": float(r.get("AP50_m") or 0),
                    "AP50_l": float(r.get("AP50_l") or 0),
                }
            except (ValueError, KeyError):
                continue
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="*", default=[
        str(R.OUT / "results_rd_final.csv"), str(R.OUT / "results_learned_server.csv")])
    a = ap.parse_args()
    D = load(a.csv)
    if not D:
        raise SystemExit("没有数据")

    L = ["# 逐尺寸分析(AP50_s / m / l,eq640 口径)", "",
         "保留率 = 该档 AP50 / **干净基线** AP50(>100% 表示该尺寸档反而变好);"
         "`--` 表示该尺寸桶为空(不是 0 分)。", ""]

    # A0. GT 分档样本量(评审必问:小尺寸桶是否稳)
    L += ["## A0. GT 分档样本量(eq640 面积空间,判定 AP50_s/m/l 是否稳)", "",
          "| 数据集 | small (<32²) | medium (32²–96²) | large (>96²) | 合计 | small 占比 |",
          "|---|---|---|---|---|---|"]
    for ds in ("gc10", "neu"):
        g = R.PAPER4 / "out" / f"gt_{ds}_val_base1_stem_eq640.json"
        if not g.exists():
            continue
        import json as _json
        ann = _json.loads(g.read_text(encoding="utf-8"))["annotations"]
        s = sum(1 for x in ann if x["area"] < 32 ** 2)
        m_ = sum(1 for x in ann if 32 ** 2 <= x["area"] < 96 ** 2)
        l_ = sum(1 for x in ann if x["area"] >= 96 ** 2)
        tot = len(ann)
        L.append(f"| {ds} | {s} | {m_} | {l_} | {tot} | {s / tot * 100:.1f}% |")
    L.append("")

    # A. 退化强度 × 尺寸(identity)
    L += ["## A. 退化对三种尺寸的影响(不处理)", "",
          "| 数据集 | 族 | 档 | AP50_s | AP50_m | AP50_l | 小目标保留 | 大目标保留 | 小/大 保留比 |",
          "|---|---|---|---|---|---|---|---|---|"]
    ratios = defaultdict(list)
    for ds in ("gc10", "neu"):
        base = D.get((ds, "clean", 0, "identity"))
        if not base:
            continue
        for fam in FAM_ORDER:
            for lv in (1, 2, 3):
                r = D.get((ds, fam, lv, "identity"))
                if not r:
                    continue
                rs = (r["AP50_s"] / base["AP50_s"]) if base["AP50_s"] > 0.01 else float("nan")
                rl = (r["AP50_l"] / base["AP50_l"]) if base["AP50_l"] > 0.01 else float("nan")
                # 保留比 = 小目标保留率 / 大目标保留率;>1 表示小目标更抗退化
                ratio = (rs / rl) if (rs == rs and rl == rl and rl > 1e-6) else float("nan")
                if ds == "gc10" and ratio == ratio:
                    ratios[fam].append(ratio)
                s_txt = f"{r['AP50_s']:.3f}" if base["AP50_s"] > 0.01 else "--"
                L.append(f"| {ds} | {FAM_CN[fam]} | {LEVEL_NAME[lv]} | "
                         f"{s_txt} | "
                         f"{r['AP50_m']:.3f} | {r['AP50_l']:.3f} | "
                         f"{(f'{rs*100:.0f}%' if rs == rs else '--')} | "
                         f"{(f'{rl*100:.0f}%' if rl == rl else '--')} | "
                         f"{(f'{ratio:.2f}' if ratio == ratio else '--')} |")
    L.append("")
    if ratios:
        L.append("**小/大 保留比 > 1 表示小目标相对更抗退化;>2 或 <0.5 视为显著不对称**。GC10 三档均值:")
        L.append("")
        for fam, v in ratios.items():
            L.append(f"- {FAM_CN[fam]}: {np.mean(v):.2f}")
        L.append("")

    # B. 复原臂的收益是否只在某些尺寸档
    L += ["## B. 复原臂的 ΔAP50 分尺寸(相对同格不处理)", "",
          "| 数据集 | 格 | 臂 | 类型 | Δ评分(图像级) | ΔAP50_s | ΔAP50_m | ΔAP50_l |",
          "|---|---|---|---|---|---|---|---|"]
    for ds in ("gc10", "neu"):
        for fam in FAM_ORDER:
            for lv in (1, 2, 3):
                idn = D.get((ds, fam, lv, "identity"))
                if not idn:
                    continue
                arms = [a for a in {k[3] for k in D if k[0] == ds and k[1] == fam and k[2] == lv}
                        if a != "identity"]
                # 只列每格 Δ(图像级)最正的两个臂,避免表过长
                scored = sorted(((D[(ds, fam, lv, a)]["mAP50"] - idn["mAP50"], a) for a in arms),
                                reverse=True)[:2]
                for dv, arm in scored:
                    r = D[(ds, fam, lv, arm)]
                    kind = "oracle" if arm in ORACLE else ("learned" if arm in LEARNED else "classic")
                    d_s = r["AP50_s"] - idn["AP50_s"]
                    d_m = r["AP50_m"] - idn["AP50_m"]
                    d_l = r["AP50_l"] - idn["AP50_l"]
                    has_s = idn["AP50_s"] > 0.01
                    s_txt = f"{d_s:+.3f}" if has_s else "--"
                    L.append(f"| {ds} | {FAM_CN[fam]} {LEVEL_NAME[lv]} | {arm} | {kind} | "
                             f"{dv:+.4f} | {s_txt} | {d_m:+.3f} | {d_l:+.3f} |")
    L.append("")

    md = R.OUT / "size_analysis.md"
    md.write_text("\n".join(L), encoding="utf-8")

    # 图:GC10 各族保留率(小 vs 大)
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.2), dpi=300, sharey=True)
    for ax, fam in zip(axes, FAM_ORDER):
        base = D.get(("gc10", "clean", 0, "identity"))
        for key, lab, mk in (("AP50_s", "small", "o"), ("AP50_l", "large", "s")):
            ys = []
            for lv in (1, 2, 3):
                r = D.get(("gc10", fam, lv, "identity"))
                ys.append(100 * (r[key] / base[key]) if (r and base[key] > 0.01) else np.nan)
            ax.plot([1, 2, 3], ys, marker=mk, ms=3, lw=1.0, label=lab)
        ax.set_title(FAM_EN[fam], fontsize=8)
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["mild", "mod.", "sev."], fontsize=7)
        ax.tick_params(labelsize=7); ax.grid(alpha=0.25, lw=0.4)
        ax.axhline(100, ls="--", lw=0.6, color="0.45")   # 干净基线
        ax.set_ylim(0, 155)                              # 上限留到 155:小目标 mild 档可达 145%
    axes[0].set_ylabel("AP50 retained vs clean (%)", fontsize=8)
    axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    png = R.OUT / "fig_size_retention.png"
    fig.savefig(png)
    plt.close(fig)

    print("\n".join(L[:6]))
    print(f"\n写入 {md}\n     {png}")


if __name__ == "__main__":
    main()
