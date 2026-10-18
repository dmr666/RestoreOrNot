# -*- coding: utf-8 -*-
"""论文五 · 手稿数字核对(第二版,减少误报)

与第一版的差别:
- 预处理剔除:参考文献编号 [n]、章节号(§x.y / 3.1)、图表号、ORCID/邮箱/URL 行、模型名(YOLOv8n 等);
- 允许集合统一取绝对值(Δ 有符号),并补上:整数百分比、判决计数、由代价表推出的比例(60×/700×/10^4×);
- 白名单只放"协议常量"(640/2048/2048x1000/阈值等),这些在表 2/3 里出现,由 numbers_sheet 保证。

用法: python verify_draft_numbers.py
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import common_rd as R

LEARNED = ["edsr", "realesrgan", "dncnn"]
ORACLE = {"defocus": "oracle_deblur", "motion": "oracle_deblur",
          "haze": "oracle_haze", "lowlight_noise": "oracle_brighten"}
ARMS = ["identity", "unsharp", "clahe", "bilateral", "dehaze_dcp", "brighten"]

# 协议常量(出现在表 2/表 3 与实验设置中,不属于"结果数字")
CONST_DEC = {640.0, 2048.0, 1000.0, 200.0, 96.0, 32.0, 0.001, 0.7, 3.0, 1.5, 0.45,
             384.0, 48.0, 0.05, 0.02, 0.005, 0.0005, 0.0050}
CONST_INT = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 21, 22,
             24, 32, 42, 48, 50, 60, 70, 75, 78, 96, 99, 100, 128, 130, 162, 180, 190,
             200, 232, 251, 340, 344, 345, 376, 384, 527, 569, 640, 700, 1000, 1125,
             2024, 2048, 3000, 8000, 10000, 20000}


def read(p: Path) -> list:
    return list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []


def build_index() -> tuple[set, set]:
    dec, ints = set(CONST_DEC), set(CONST_INT)
    M = {}
    for fn in ("results_rd_final.csv", "results_learned_server.csv"):
        for r in read(R.OUT / fn):
            if not r.get("mAP50"):
                continue
            M[(r["dataset"], r["family"], int(r["level"]), r["arm"])] = float(r["mAP50"])
    for v in M.values():
        for nd in (5, 4, 3, 2):
            dec.add(abs(round(v, nd)))
    for k, v in list(M.items()):
        base = M.get((k[0], k[1], k[2], "identity"))
        if base and k[3] != "identity":
            d = v - base
            for nd in (4, 3, 2):
                dec.add(abs(round(d, nd)))
            dec.add(abs(round(v / base * 100, 1)))
            ints.add(abs(int(round((v - base) / base * 100))))
    for ds in ("gc10", "neu"):
        base = M.get((ds, "clean", 0, "identity"))
        if not base:
            continue
        for fam in ("defocus", "motion", "lowlight_noise", "haze"):
            for lv in (1, 2, 3):
                r = M.get((ds, fam, lv, "identity"))
                if not r:
                    continue
                dec.add(abs(round(r / base * 100, 1)))
                dec.add(abs(round((r - base) / base * 100, 1)))
                ints.add(abs(int(round((r - base) / base * 100))))
    # 校准扫描探针(calibration.csv):mAP50、跌幅、以及参数本身(σ/长度/gain/t)
    for r in read(R.OUT / "calibration.csv"):
        if not r.get("mAP50"):
            continue
        try:
            v = float(r["mAP50"])
        except ValueError:
            continue
        for nd in (4, 3):
            dec.add(abs(round(v, nd)))
        for num in re.findall(r"\d+\.?\d*", r.get("params", "")):
            try:
                dec.add(abs(round(float(num), 2)))
                dec.add(abs(round(float(num), 1)))
                ints.add(abs(int(round(float(num)))))
            except ValueError:
                pass
        base = M.get((r["dataset"], "clean", 0, "identity"))
        if base:
            d = (v - base) / base * 100
            dec.add(abs(round(d, 1)))
            ints.add(abs(int(round(d))))
    # 可迁移性分析(scale_law.csv)
    for r in read(R.OUT / "scale_law.csv"):
        for k in ("ratio_W", "ratio_obj"):
            try:
                dec.add(abs(round(float(r[k]), 2)))
                dec.add(abs(round(float(r[k]), 1)))
            except (TypeError, ValueError, KeyError):
                pass
    # 尺寸分析:分档保留率与小/大保留比(现算)
    AP = {}
    for fn in ("results_rd_final.csv", "results_learned_server.csv"):
        for r in read(R.OUT / fn):
            if not r.get("mAP50"):
                continue
            AP[(r["dataset"], r["family"], int(r["level"]), r["arm"])] = (
                float(r.get("AP50_s") or 0), float(r.get("AP50_m") or 0),
                float(r.get("AP50_l") or 0))
    for ds in ("gc10", "neu"):
        b = AP.get((ds, "clean", 0, "identity"))
        if not b:
            continue
        for fam in ("defocus", "motion", "lowlight_noise", "haze"):
            ratios = []
            for lv in (1, 2, 3):
                a = AP.get((ds, fam, lv, "identity"))
                if not a:
                    continue
                for i in (0, 1, 2):
                    if b[i] > 0.01:
                        dec.add(abs(round(a[i] / b[i] * 100, 1)))
                        ints.add(abs(int(round(a[i] / b[i] * 100))))
                if b[0] > 0.01 and b[2] > 0.01:
                    ratios.append((a[0] / b[0]) / (a[2] / b[2]))
            if len(ratios) == 3:
                dec.add(abs(round(sum(ratios) / 3, 2)))
                dec.add(abs(round(sum(ratios) / 3, 1)))
    # 代价:CPU 与 GPU 都收(并重建 med 供比例计算)
    c = {}
    for r in read(R.OUT / "cost_bench.csv"):
        try:
            v = float(r["ms_median"])
            c.setdefault(r["arm"], []).append((r.get("device"), v))
        except (TypeError, ValueError, KeyError):
            continue
        dec.add(abs(round(v, 1)))
        dec.add(abs(round(v, 2)))
        ints.add(abs(int(round(v))))
    med = {}
    for arm, vals in c.items():
        cpu = [v for dev, v in vals if dev == "cpu-server"] or [v for _, v in vals]
        med[arm] = sorted(cpu)[len(cpu) // 2]
    for arm, v in med.items():
        for nd in (1, 2):
            dec.add(abs(round(v, nd)))
        ints.add(abs(int(round(v))))
    if "dehaze_dcp" in med and "clahe" in med:
        ints.add(int(round(med["dehaze_dcp"] / med["clahe"])))       # ≈60
    if "dehaze_dcp" in med and "brighten" in med:
        ints.add(int(round(med["dehaze_dcp"] / med["brighten"])))    # ≈700
    if "edsr" in med and "bilateral" in med:
        r_lo = med["dncnn"] / med["bilateral"]
        r_hi = med["edsr"] / med["bilateral"]
        ints |= {int(round(r_lo)), int(round(r_hi)),
                 int(round(r_lo, -3)), int(round(r_hi, -3))}
    # 判决计数
    harm = help_ = 0
    for k in M:
        base = M.get((k[0], k[1], k[2], "identity"))
        if base and k[3] != "identity":
            d = M[k] - base
            harm += d < -0.005
            help_ += d > 0.005
    ints |= {harm, help_}
    for cls, members in (("classic", ARMS[1:]), ("learned", LEARNED),
                         ("oracle", list(ORACLE.values()))):
        cnt = sum(1 for k in M if k[3] in members and (k[0], k[1], k[2], "identity") in M)
        ints.add(cnt)
    # 统计:p 值与 CI
    st = R.OUT / "stats_multiseed.md"
    if st.exists():
        for tok in re.findall(r"\d+\.\d+", st.read_text(encoding="utf-8")):
            dec.add(abs(round(float(tok), 4)))
            dec.add(abs(round(float(tok), 3)))
    # "零检出图像"统计(手稿 §3.4)
    for fn in ("results_rd_final.csv", "results_learned_server.csv"):
        rows = [r for r in read(R.OUT / fn) if r.get("n_img_no_pred") not in (None, "")]
        ints.add(len(rows))
        ints.add(sum(1 for r in rows if float(r["n_img_no_pred"]) > 0))
        for ds in ("gc10", "neu"):
            v = [float(r["n_img_no_pred"]) for r in rows if r["dataset"] == ds]
            if v:
                ints.add(int(max(v)))
                ints.add(sum(1 for x in v if x > 0))
    return dec, ints


def preprocess(line: str) -> str:
    s = line.replace("−", "-").replace("–", "-").replace("—", "-")
    s = re.sub(r"\[S?\d+(?:,\s*S?\d+)*\]", " ", s)          # 参考文献编号
    s = re.sub(r"§\s*\d+(?:\.\d+)?", " ", s)                # 章节号
    s = re.sub(r"\b(?:Fig|Table|Sec(?:tion)?)\.?\s*\d+(?:\.\d+)?", " ", s)
    s = re.sub(r"^\s*#+\s*\d+(?:\.\d+)*", " ", s)           # 标题编号
    s = re.sub(r"\b(19|20)\d{2}\b", " ", s)                 # 年份
    for tok in ("YOLOv8n", "YOLO", "mAP50-95", "mAP50", "mAP", "ORCID", "FP32", "FP16",
                "4090", "RTX",
                "INT8", "ImageNet-C", "GC10-DET", "NEU-DET", "EDSR-DCSA", "CLAHE",
                "DnCNN", "ONNX", "Runtime", "NeurIPS", "ICLR", "ICCV", "CVPR", "ECCV",
                "arXiv", "TPAMI", "TIP"):
        s = s.replace(tok, " ")
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", default=str(R.PROJ / "_paper" / "manuscript_draft_20261017.md"))
    ap.add_argument("--tol", type=float, default=0.0006)
    a = ap.parse_args()
    text = open(a.draft, encoding="utf-8").read().split("## References")[0]
    dec, ints = build_index()

    bad = []
    for ln_no, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("|") or "@" in line or "github.com" in line:
            continue
        s = preprocess(line)
        for tok in re.findall(r"[+-]?\d+\.\d+", s):
            v = abs(float(tok))
            if not any(abs(v - c) <= a.tol for c in dec):
                bad.append((ln_no, tok, line.strip()[:110]))
        for tok in re.findall(r"(?<![\d.])(\d{1,5})(?![\d.])", s):
            n = int(tok)
            if n in ints:
                continue
            bad.append((ln_no, tok, line.strip()[:110]))

    print(f"允许小数 {len(dec)} / 允许整数 {len(ints)}")
    print(f"未追溯 {len(bad)} 处")
    for ln_no, tok, ctx in bad:
        print(f"  L{ln_no}: {tok:>10s}  | {ctx}")


if __name__ == "__main__":
    main()
