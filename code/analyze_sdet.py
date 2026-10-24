# -*- coding: utf-8 -*-
"""第二检测器（YOLOv8s）对照分析：与主矩阵（YOLOv8n）在同格同臂上比对

输入（全部由 eval_arms.py 产生）:
  out/results_rd_final.csv      主矩阵 YOLOv8n, seed 42（论文 Table 4/5 的来源）
  out/results_rd_sdet.csv       YOLOv8s, seed 42（本次补测：clean + 4 族 L2 × 4 臂）
  out/results_rd_sdet_oracle.csv YOLOv8s, seed 42（defocus/motion L2 × 3 个 registered 逆算子）

输出:
  out/sdet_table.md   人读表（含 n vs s 逐格对比、verdict 一致性、模糊可恢复率）
  out/sdet_table.tex  LaTeX 片段（可直接替换/新增为 revision 的 Table）
并在 stdout 打印结论摘要。
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
TABLES = ROOT / "results" / "tables"

FAMILY_LABEL = {
    "clean": "clean", "defocus": "defocus", "motion": "motion",
    "haze": "haze", "lowlight_noise": "low-light+noise",
}
THRESH = 0.005


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r.get("coco_valid") == "0":
            continue
        try:
            rows.append({
                "dataset": r["dataset"], "scale": r["scale"], "seed": r["seed"],
                "family": r["family"], "level": int(r["level"]), "arm": r["arm"],
                "mAP50": float(r["mAP50"]),
            })
        except (KeyError, ValueError, TypeError):
            continue
    return rows


def index(rows):
    d = {}
    for r in rows:
        d[(r["dataset"], r["family"], r["level"], r["arm"])] = r["mAP50"]
    return d


def verdict(delta: float) -> str:
    if delta > THRESH:
        return "helpful"
    if delta < -THRESH:
        return "harmful"
    return "neutral"


def main() -> None:
    n_rows = load(RAW / "results_rd_final.csv")
    s_rows = load(RAW / "results_rd_sdet.csv")
    so_rows = load(RAW / "results_rd_sdet_oracle.csv")
    n = index([r for r in n_rows if r["scale"] == "n"])
    s = index([r for r in s_rows if r["scale"] == "s"])
    so = index([r for r in so_rows if r["scale"] == "s"])

    arms = ["identity", "unsharp", "clahe", "bilateral"]
    cells = [("clean", 0), ("defocus", 2), ("motion", 2), ("haze", 2), ("lowlight_noise", 2)]

    lines = ["# 第二检测器（YOLOv8s）对照：同格同臂 vs 主矩阵（YOLOv8n）", ""]
    lines.append("口径：imgsz 640、conf 0.001、iou 0.7、ONNX FP32、seed 42、COCOeval eq640；"
                 "Δ = 该臂 mAP50 − 同格 identity（不处理）；|Δ| > 0.005 才判 helpful/harmful。")
    lines.append("")

    agree = total = 0
    max_gap = 0.0
    rows_md = []
    rows_tex = []

    for ds in ("gc10", "neu"):
        for fam, lv in cells:
            base_n = n.get((ds, fam, lv, "identity"))
            base_s = s.get((ds, fam, lv, "identity"))
            if base_n is None or base_s is None:
                continue
            for arm in arms:
                mn = n.get((ds, fam, lv, arm))
                ms = s.get((ds, fam, lv, arm))
                if mn is None or ms is None:
                    continue
                dn, dsv = mn - base_n, ms - base_s
                vn, vs = verdict(dn), verdict(dsv)
                total += 1
                agree += 1 if vn == vs else 0
                max_gap = max(max_gap, abs(dn - dsv))
                rows_md.append((ds, FAMILY_LABEL[fam], lv, arm, base_n, base_s, dn, dsv, vn, vs))
                rows_tex.append((ds, fam, lv, arm, base_n, base_s, dn, dsv))

    lines.append("## 1. 逐格 ΔmAP50 对比（n vs s）")
    lines.append("")
    lines.append("| 数据集 | 退化 | L | 臂 | mAP50(n) | mAP50(s) | Δ(n) | Δ(s) | 判定(n) | 判定(s) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for ds, fam, lv, arm, bn, bs, dn, dsv, vn, vs in rows_md:
        flag = "" if vn == vs else " **≠**"
        lines.append("| %s | %s | %d | %s | %.4f | %.4f | %+.4f | %+.4f | %s | %s%s |"
                     % (ds, fam, lv, arm, bn, bs, dn, dsv, vn, vs, flag))
    lines.append("")
    lines.append("判定一致 **%d/%d**，Δ 最大偏差 %.4f mAP50。" % (agree, total, max_gap))
    lines.append("")

    # 模糊可恢复率（registered 逆算子取每格最优）
    lines.append("## 2. 模糊可恢复率（oracle 取每格最优）")
    lines.append("")
    lines.append("| 数据集 | 退化 | L2 | clean 基线 | 不处理 | oracle 最优 | Δ(oracle) | recovered |")
    lines.append("|---|---|---|---|---|---|---|---|")
    recov_rows = []
    for ds in ("gc10", "neu"):
        clean_s = so.get((ds, "clean", 0, "identity")) or s.get((ds, "clean", 0, "identity"))
        for fam in ("defocus", "motion"):
            base = s.get((ds, fam, 2, "identity"))
            cands = {a: so.get((ds, fam, 2, a)) for a in
                     ("oracle_deblur_fix", "oracle_wiener_1e-2", "oracle_wiener_1e-4")}
            cands = {k: v for k, v in cands.items() if v is not None}
            if base is None or clean_s is None or not cands:
                continue
            best_arm, best = max(cands.items(), key=lambda kv: kv[1])
            gap = clean_s - base
            rec = (best - base) / gap * 100 if abs(gap) > 1e-9 else float("nan")
            lines.append("| %s | %s | 2 | %.4f | %.4f | %.4f (%s) | %+.4f | %.0f%% |"
                         % (ds, FAMILY_LABEL[fam], clean_s, base, best, best_arm, best - base, rec))
            recov_rows.append((ds, fam, rec))

    lines.append("")
    if recov_rows:
        vals = ", ".join("%s %s %.0f%%" % (d, f, r) for d, f, r in recov_rows)
        lines.append("对照论文（YOLOv8n）的同格恢复率：GC10 defocus 73%%、GC10 motion 69%%、"
                     "NEU defocus 97%%、NEU motion 87%%。本次 YOLOv8s：%s。" % vals)
    lines.append("")

    # LaTeX 片段
    tex = [r"\begin{table*}[t]", r"\centering", r"\small",
           r"\caption{Second-detector check (YOLOv8s, seed 42): $\Delta$mAP50 relative to no "
           r"restoration in the same cell, against the main-matrix values for YOLOv8n.}",
           r"\label{tab:sdet}",
           r"\begin{tabular}{llllrrrr}", r"\toprule",
           r"Dataset & Degradation & L & Arm & $\Delta$(n) & $\Delta$(s) & mAP50(s) & Verdict(s) \\",
           r"\midrule"]
    for ds, fam, lv, arm, bn, bs, dn, dsv in rows_tex:
        tex.append("%s & %s & %d & %s & %+.4f & %+.4f & %.4f & %s \\\\"
                   % (ds.upper(), fam, lv, arm, dn, dsv, bs, verdict(dsv)))
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]

    (TABLES / "sdet_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (TABLES / "sdet_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print("\n--- 判定一致率 %d/%d, 最大偏差 %.4f ---" % (agree, total, max_gap))


main()
