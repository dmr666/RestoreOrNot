# -*- coding: utf-8 -*-
"""论文五 · Fig. 2:档位阶梯曲线(identity mAP50 vs 档位,四族 × 两数据集)

为什么需要它:手稿 §4.1 用一张图说明"档位是按效果标定的、两数据集用不同像素参数
达到相近跌幅"。本脚本从 out/results_rd_final.csv 现算,输出 out/fig_ladder.png。

用法: python make_fig_ladder.py
"""
from __future__ import annotations

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

import common_rd as R

FAM = [("defocus", "Defocus"), ("motion", "Motion"),
       ("lowlight_noise", "Low-light + noise"), ("haze", "Haze")]
LEVELS = [0, 1, 2, 3]
XT = ["clean", "mild", "mod.", "sev."]


def main() -> None:
    M = {}
    for r in csv.DictReader(open(R.OUT / "results_rd_final.csv", encoding="utf-8")):
        if r.get("arm") == "identity" and r.get("mAP50"):
            M[(r["dataset"], r["family"], int(r["level"]))] = float(r["mAP50"])

    clean = {ds: M.get((ds, "clean", 0)) for ds in ("gc10", "neu")}
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.0), dpi=300, sharey=True)
    for ax, (fam, title) in zip(axes, FAM):
        for ds, mk, lab in (("gc10", "o", "GC10-DET (2048×1000)"),
                            ("neu", "s", "NEU-DET (200×200)")):
            ys = []
            for lv in LEVELS:
                v = M.get((ds, fam, lv)) if lv else clean[ds]
                ys.append(v / clean[ds] * 100 if v and clean[ds] else None)
            ax.plot(LEVELS, ys, marker=mk, ms=3.2, lw=1.1, label=lab)
        ax.axhline(100, color="0.6", lw=0.6, ls=":")
        ax.set_title(title, fontsize=8)
        ax.set_xticks(LEVELS)
        ax.set_xticklabels(XT, fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.4)
        ax.set_xlabel("calibrated level", fontsize=7.5)
        ax.set_ylim(20, 108)
    axes[0].set_ylabel("mAP50 retention (% of clean)", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=6.5, frameon=False,
               bbox_to_anchor=(0.5, 1.10))
    fig.tight_layout()
    out = R.OUT / "fig_ladder.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"写入 {out}")


if __name__ == "__main__":
    main()
