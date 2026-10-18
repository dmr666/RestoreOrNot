# -*- coding: utf-8 -*-
"""论文五 · 把 numbers_sheet 的表格**原样注入**手稿的 Tables 段(不手抄)

设计要点(可重复运行/幂等):
- 按小节标题(## Figures / ## Tables / ## References)抽取并**移除**三节,再用新内容追加,
  这样无论原文件里三节顺序如何,输出恒为 ... 正文 → Figures → Tables → References;
- 表 1/表 3 由 GT 与 cost_bench.csv 现算;表 2/4/5/6/7 直接取 out/numbers_sheet.md 的对应小节。

用法: python inject_tables.py
"""
from __future__ import annotations

import re
from pathlib import Path

import common_rd as R

DRAFT = R.PROJ / "_paper" / "manuscript_draft_20261017.md"
SHEET = R.OUT / "numbers_sheet.md"
SECTIONS = ("Figures", "Tables", "References")


def blocks(text: str) -> dict:
    out, cur, buf = {}, None, []
    for line in text.splitlines():
        if line.startswith("## "):
            if cur:
                out[cur] = "\n".join(buf).strip()
            cur, buf = line[3:].strip(), []
        elif cur:
            buf.append(line)
    if cur:
        out[cur] = "\n".join(buf).strip()
    return out


def cut(draft: str, name: str) -> tuple[str, str]:
    """移除 '## name' 小节,返回(剩余文本, 该小节正文)"""
    pat = re.compile(r"\n## " + name + r"\n(.*?)(?=\n## (?!' + name + r')|\Z)", re.S)
    m = pat.search(draft)
    if not m:
        return draft, ""
    return draft[:m.start()] + draft[m.end():], m.group(1).strip()


def gen_table1() -> str:
    import json
    rows = []
    for ds, name, size in (("gc10", "GC10-DET", "2048×1000"),
                           ("neu", "NEU-DET", "200×200")):
        g = R.PAPER4 / "out" / f"gt_{ds}_val_base1_stem_eq640.json"
        n_img = len(list((R.CLEAN[ds] / "val" / "images").glob("*")))
        if g.exists():
            ann = json.loads(g.read_text(encoding="utf-8"))["annotations"]
            sm = sum(1 for x in ann if x["area"] < 32 ** 2)
            md = sum(1 for x in ann if 32 ** 2 <= x["area"] < 96 ** 2)
            lg = sum(1 for x in ann if x["area"] >= 96 ** 2)
            inst = len(ann)
        else:
            sm = md = lg = inst = 0
        rows.append(f"| {name} | {size} | {n_img} | {inst} | {sm} / {md} / {lg} |")
    return "\n".join(["| dataset | image size (px) | val images | instances | small / med / large |",
                      "|---|---|---|---|---|"] + rows)


def gen_table3() -> str:
    import csv
    agg = {}
    for r in csv.DictReader(open(R.OUT / "cost_bench.csv", encoding="utf-8")):
        try:
            v = float(r["ms_median"])
        except (TypeError, ValueError):
            continue
        agg.setdefault((r["arm"], r["device"]), []).append(v)
    PARAM = {
        "identity": ("none", "—"),
        "unsharp": ("classical", "USM, σ=1.5, amount 1.0"),
        "clahe": ("classical", "LAB-L, clip 3.0, 8×8"),
        "bilateral": ("classical", "d=5, σ_c=50, σ_s=5"),
        "dehaze_dcp": ("classical", "patch 0.8% / radius 2% of diagonal, ω=0.95, t0=0.10"),
        "brighten": ("classical", "fixed gamma 1/0.45"),
        "dncnn": ("learned", "20-layer blind Gaussian denoiser (KAIR)"),
        "edsr": ("learned", "EDSR-DCSA ×2, DIV2K, then resample back"),
        "realesrgan": ("learned", "realesr-general-x4v3, ×4 then resample back"),
    }
    out = ["| arm | class | parameters | CPU ms | GPU (4090) ms |", "|---|---|---|---|---|"]
    for arm in ["identity", "brighten", "bilateral", "unsharp", "clahe", "dehaze_dcp",
                "dncnn", "edsr", "realesrgan"]:
        cls, par = PARAM[arm]
        cpu, gpu = agg.get((arm, "cpu-server"), []), agg.get((arm, "cuda-4090"), [])
        c = f"{sum(cpu)/len(cpu):.1f}" if cpu else "—"
        g = f"{sum(gpu)/len(gpu):.1f}" if gpu else "—"
        out.append(f"| {arm} | {cls} | {par} | {c} | {g} |")
    return "\n".join(out)


EN = {
    "族/档": "family / level", "数据集": "dataset", "族": "family", "档": "level",
    "不处理": "no restoration", "干净基线": "clean baseline", "oracle−干净": "oracle − clean",
    "格": "cell", "臂": "arm", "判定": "verdict", "参数": "parameters",
    "相对干净跌幅": "drop vs clean", "mAP50": "mAP50",
    "显著有害": "harmful (sig.)", "显著有益": "helpful (sig.)", "不显著": "n.s.",
    "中性": "neutral", "有害": "harmful", "有益": "helpful",
    "本文 clean/identity mAP50": "this study (clean)", "论文四 clean FP32": "companion study",
    "|Δ|": "|delta|",
}


def to_en(text: str) -> str:
    """表格里的中文列名/判定词 -> 英文(只替换整格与已知词,不动数值)"""
    out = []
    for line in text.splitlines():
        if line.startswith("|"):
            cells = line.strip().strip("|").split("|")
            cells = [EN.get(c.strip(), c.strip()) for c in cells]
            out.append("| " + " | ".join(cells) + " |")
        else:
            out.append(line)
    return "\n".join(out)


def gen_table_verdict() -> str:
    """表 6:三臂类的判决计数(由 CSV 现算,阈值 |Δ|>0.005)"""
    import csv
    M = {}
    for fn in ("results_rd_final.csv", "results_learned_server.csv"):
        p = R.OUT / fn
        if not p.exists():
            continue
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if r.get("mAP50"):
                M[(r["dataset"], r["family"], int(r["level"]), r["arm"])] = float(r["mAP50"])
    LEARNED = ("edsr", "realesrgan", "dncnn")
    ORACLE = ("oracle_deblur", "oracle_haze", "oracle_brighten")
    CLASSIC = ("unsharp", "clahe", "bilateral", "dehaze_dcp", "brighten")
    out = ["| arm class | cells | harmful (< -0.005) | helpful (> +0.005) | neutral |",
           "|---|---|---|---|---|"]
    for name, members in (("classical", CLASSIC), ("learned", LEARNED), ("oracle", ORACLE)):
        cells = [(k, v) for k, v in M.items()
                 if k[3] in members and (k[0], k[1], k[2], "identity") in M]
        d = [v - M[(k[0], k[1], k[2], "identity")] for k, v in cells]
        h = sum(1 for x in d if x < -0.005)
        g = sum(1 for x in d if x > 0.005)
        out.append(f"| {name} | {len(d)} | **{h} ({h/len(d)*100:.0f}%)** | "
                   f"{g} ({g/len(d)*100:.0f}%) | {len(d)-h-g} |")
    return "\n".join(out)


def main() -> None:
    sheet = blocks(SHEET.read_text(encoding="utf-8"))
    draft = DRAFT.read_text(encoding="utf-8")

    def get(prefix: str) -> str:
        for k, v in sheet.items():
            if k.startswith(prefix):
                return v
        return ""

    tables = [
        ("Table 1", "Datasets and protocol (counts from the val split; size bins follow the "
                    "COCO area thresholds).", gen_table1()),
        ("Table 2", "Calibrated degradation levels and their measured effect on mAP50.",
         to_en(get("2."))),
        ("Table 3", "Restoration arms and per-image latency on a single 2048×1000 image "
                    "(same machine; classical arms on the server CPU, learned arms also on an "
                    "RTX 4090).", gen_table3()),
        ("Table 4", "ΔmAP50 matrix on GC10-DET: each arm relative to no restoration in the same "
                    "degradation cell (seed 42).", to_en(get("3.gc10"))),
        ("Table 5", "ΔmAP50 matrix on NEU-DET (same conventions as Table 4).",
         to_en(get("3.neu"))),
        ("Table 6", "Verdict counts over all restored cells (|Δ| > 0.005 mAP50).",
         gen_table_verdict()),
        ("Table 7", "Oracle restoration: absolute mAP50 with the true degradation parameters, "
                    "against no restoration and the clean baseline.", to_en(get("4."))),
        ("Table 8", "Five-seed paired statistics (n = 5, paired t, Holm correction over 18 "
                    "tests, 95% CI).", get("7.")),
    ]
    body = []
    for num, caption, content in tables:
        if not content.strip():
            raise SystemExit(f"{num} 内容为空 —— 先跑 make_numbers_sheet.py")
        content = to_en(content)
        body += [f"### {num}", "", f"*{caption}*", "", content.strip(), ""]

    figs = ["## Figures", "",
            "- **Fig. 1** One GC10 and one NEU image, clean / defocus / motion / "
            "low-light+noise / haze, plus blind DCP and the oracle inverse — "
            "`out/contact_sheet_degradations.png`",
            "- **Fig. 2** Severity ladder: mAP50 retention against the calibrated level for the "
            "four families, both datasets — `out/fig_ladder.png`",
            "- **Fig. 3** Cost–benefit frontier: ΔmAP50 against CPU restoration latency (log "
            "axis), classical / learned / oracle arms — `out/fig_threeway.png`",
            "- **Fig. 4** Size-resolved retention under degradation (small vs large objects, "
            "GC10) — `out/fig_size_retention.png`", ""]

    base, _ = cut(draft, "Figures")
    base, _ = cut(base, "Tables")
    base, refs = cut(base, "References")
    if not refs.strip():
        raise SystemExit("没找到 References 小节,先检查手稿")

    new = (base.rstrip() + "\n\n" + "\n".join(figs) + "\n---\n\n## Tables\n\n"
           + "\n".join(body) + "\n---\n\n## References\n\n" + refs.strip() + "\n")
    DRAFT.write_text(new, encoding="utf-8")
    print(f"注入 {len(tables)} 张表、4 条图注;文献表移至文末;手稿 {len(new.splitlines())} 行")


if __name__ == "__main__":
    main()
