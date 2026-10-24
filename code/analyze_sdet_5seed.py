# -*- coding: utf-8 -*-
"""第二检测器（YOLOv8s）5 种子统计分析

输入：out/results_rd_sdet_5seed.csv（scripts/run_sdet_5seed.sh 产出，5 个训练种子）
      out/results_rd_sdet_oracle_5seed.csv（同上，模糊逆算子）
输出：out/sdet_5seed_table.md（逐格 mean ± sd、判定是否跨种子稳定、与论文噪声底对照）

判定口径与主论文一致：Δ = 该臂 − 同格 identity；|Δ| > 0.005 判 helpful / harmful。
噪声底参照：论文 §4.6 实测跨种子 identity 离散度 0.029–0.086 mAP50。
"""
from __future__ import annotations

import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
TABLES = ROOT / "results" / "tables"
THRESH = 0.005
FLOOR = (0.029, 0.086)

FAMILY_LABEL = {"clean": "clean", "defocus": "defocus", "motion": "motion",
                "haze": "haze", "lowlight_noise": "low-light+noise"}
CELLS = [("clean", 0), ("defocus", 2), ("motion", 2), ("haze", 2), ("lowlight_noise", 2)]
ARMS = ["unsharp", "clahe", "bilateral"]


def load(path: Path) -> dict:
    rows = {}
    if not path.exists():
        return rows
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r.get("coco_valid") == "0":
            continue
        try:
            key = (r["dataset"], r["family"], int(r["level"]), r["arm"])
            rows.setdefault(key, {})[int(r["seed"])] = float(r["mAP50"])
        except (KeyError, ValueError):
            continue
    return rows


def verdict(x: float) -> str:
    if x > THRESH:
        return "helpful"
    if x < -THRESH:
        return "harmful"
    return "neutral"


def main() -> None:
    data = load(RAW / "results_rd_sdet_5seed.csv")
    seeds = sorted({s for v in data.values() for s in v})
    lines = ["# YOLOv8s 5 种子：逐格 Δ 的稳定性", ""]
    lines.append("种子：%s；Δ = 该臂 − 同格 identity；|Δ| > %.3f 判 helpful/harmful。" % (seeds, THRESH))
    lines.append("")

    if len(seeds) < 2:
        lines.append("**当前只有 %d 个种子的数据，先跑 `bash code/run_sdet_5seed.sh`。**" % len(seeds))
        (TABLES / "sdet_5seed_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        return

    lines.append("| 数据集 | 退化 | L | 臂 | Δ mean ± sd（%d 种子） | 各种子判定 | 稳定? |" % len(seeds))
    lines.append("|---|---|---|---|---|---|---|")
    unstable = []
    too_noisy = []
    for ds in ("gc10", "neu"):
        for fam, lv in CELLS:
            base = data.get((ds, fam, lv, "identity"), {})
            for arm in ARMS:
                cur = data.get((ds, fam, lv, arm), {})
                common = sorted(set(base) & set(cur))
                if len(common) < len(seeds):
                    continue
                deltas = [cur[s] - base[s] for s in common]
                mean = statistics.fmean(deltas)
                sd = statistics.pstdev(deltas)
                verdicts = [verdict(d) for d in deltas]
                stable = len(set(verdicts)) == 1
                if not stable:
                    unstable.append((ds, fam, lv, arm, mean, sd, verdicts))
                if abs(mean) - sd < FLOOR[1] and abs(mean) > 0:
                    too_noisy.append((ds, fam, lv, arm, mean, sd))
                lines.append("| %s | %s | %d | %s | %+.4f ± %.4f | %s | %s |"
                             % (ds, FAMILY_LABEL[fam], lv, arm, mean, sd,
                                "/".join(verdicts), "是" if stable else "**否**"))
    lines.append("")
    total = sum(1 for _ in ARMS) * len(CELLS) * 2
    lines.append("跨种子判定稳定：**%d/%d**；不稳定 %d 格。" % (total - len(unstable), total, len(unstable)))
    if unstable:
        lines.append("")
        lines.append("不稳定格（Δ 幅度与 sd 交错，多半落在噪声底内）：")
        for ds, fam, lv, arm, mean, sd, verdicts in unstable:
            lines.append("- %s %s L%d %s：%+.4f ± %.4f（%s）"
                         % (ds, FAMILY_LABEL[fam], lv, arm, mean, sd, "/".join(verdicts)))
    if too_noisy:
        lines.append("")
        lines.append("提示：以下格的效应量不超过 一个 sd + 噪声底上限，写论文时不要单独解读：")
        for ds, fam, lv, arm, mean, sd in too_noisy:
            lines.append("- %s %s L%d %s：%+.4f ± %.4f" % (ds, FAMILY_LABEL[fam], lv, arm, mean, sd))

    (TABLES / "sdet_5seed_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


main()
