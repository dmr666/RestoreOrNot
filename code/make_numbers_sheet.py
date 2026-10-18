# -*- coding: utf-8 -*-
"""论文五 · 权威数字表(numbers sheet):手稿里每一个数字的唯一来源

把五份数据文件汇总成一份紧凑、可核对的数字表,供写作时逐字引用、供
verify_draft_numbers.py 逐条核对。**手稿里的数字必须能在这里找到。**

输入:
  out/results_rd_final.csv        经典臂+oracle,seed42(180 格)
  out/results_learned_server.csv  学习式臂,seed42(78 格)
  out/results_multiseed.csv       5 种子(96 格)
  out/cost_bench.csv              同机代价
  out/calibration.csv             档位纯度扫描
  out/stats_multiseed.md          配对统计结果(已算,这里只摘数)

输出: out/numbers_sheet.md
用法: python make_numbers_sheet.py
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import common_rd as R

FAM = ["clean", "defocus", "motion", "lowlight_noise", "haze"]
ARMS = ["identity", "unsharp", "clahe", "bilateral", "dehaze_dcp", "brighten"]
LEARNED = ["edsr", "realesrgan", "dncnn"]
ORACLE = {"defocus": "oracle_deblur", "motion": "oracle_deblur",
          "haze": "oracle_haze", "lowlight_noise": "oracle_brighten"}


def read(path: Path) -> list:
    return list(csv.DictReader(open(path, encoding="utf-8"))) if path.exists() else []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(R.OUT / "numbers_sheet.md"))
    a = ap.parse_args()

    classic = [r for r in read(R.OUT / "results_rd_final.csv") if r.get("mAP50")]
    learned = [r for r in read(R.OUT / "results_learned_server.csv") if r.get("mAP50")]
    multi = [r for r in read(R.OUT / "results_multiseed.csv") if r.get("mAP50")]
    cost = read(R.OUT / "cost_bench.csv")
    calib = [r for r in read(R.OUT / "calibration.csv") if r.get("mAP50")]

    def key(r):
        return (r["dataset"], r["family"], int(r["level"]), r["arm"])

    M = {key(r): float(r["mAP50"]) for r in classic + learned}
    AP = {key(r): (float(r.get("AP50_s") or 0), float(r.get("AP50_m") or 0),
                   float(r.get("AP50_l") or 0)) for r in classic + learned}

    L = ["# 论文五 · 权威数字表(手稿唯一数字来源)", "",
         "生成的表格数字一律来自 out/*.csv;手稿引用时逐字一致。", ""]

    # 1. 干净基线 + 与论文四对表
    L += ["## 1. 干净基线与跨论文对表", "",
          "| 数据集 | 本文 clean/identity mAP50 | 论文四 clean FP32 | |Δ| |", "|---|---|---|---|"]
    p4 = {(r.get("dataset"), r.get("scale")): r for r in read(R.PAPER4 / "out" / "results.csv")
          if r.get("precision") == "fp32" and r.get("split") == "val" and str(r.get("seed")) == "42"}
    for ds in ("gc10", "neu"):
        ours = M.get((ds, "clean", 0, "identity"))
        ref = p4.get((ds, "n"))
        if ours is None:
            continue
        refv = float(ref["mAP50"]) if ref else float("nan")
        L.append(f"| {ds} | {ours:.5f} | {refv:.5f} | {abs(ours-refv):.5f} |")
    L.append("")

    # 2. 校准档位与实测跌幅
    L += ["## 2. 校准档位(参数 + 实测 mAP50 跌幅)", "",
          "| 数据集 | 族 | 档 | 参数 | mAP50 | 相对干净跌幅 |", "|---|---|---|---|---|---|"]
    for ds in ("gc10", "neu"):
        base = M.get((ds, "clean", 0, "identity"))
        for fam in FAM[1:]:
            for lv in (1, 2, 3):
                v = M.get((ds, fam, lv, "identity"))
                if v is None or base is None:
                    continue
                L.append(f"| {ds} | {fam} | L{lv} | {DG_params(ds, fam, lv)} | {v:.4f} | "
                         f"{(v-base)/base*100:+.1f}% |")
    L.append("")

    # 3. 主矩阵:Δ vs identity
    for ds in ("gc10", "neu"):
        base = M.get((ds, "clean", 0, "identity"))
        L += [f"## 3.{ds} ΔmAP50 矩阵(相对同格 identity)", "",
              "| 族/档 | identity | " + " | ".join(ARMS[1:]) + " | " +
              " | ".join(LEARNED) + " | oracle |",
              "|---" * (2 + len(ARMS) - 1 + len(LEARNED) + 1) + "|"]
        for fam in FAM:
            for lv in ([0] if fam == "clean" else [1, 2, 3]):
                idn = M.get((ds, fam, lv, "identity"))
                if idn is None:
                    continue
                row = [f"{fam} L{lv}", f"{idn:.4f}"]
                for arm in ARMS[1:] + LEARNED:
                    v = M.get((ds, fam, lv, arm))
                    row.append(f"{v-idn:+.4f}" if v is not None else "--")
                orc = ORACLE.get(fam)
                v = M.get((ds, fam, lv, orc)) if (orc and lv > 0) else None
                row.append(f"{v-idn:+.4f}" if v is not None else "--")
                L.append("| " + " | ".join(row) + " |")
        L.append("")

    # 4. oracle 绝对恢复量
    L += ["## 4. oracle(已知真实参数)的绝对恢复", "",
          "| 数据集 | 族 | 档 | 不处理 | oracle | 干净基线 | oracle−干净 |",
          "|---|---|---|---|---|---|---|"]
    for ds in ("gc10", "neu"):
        base = M.get((ds, "clean", 0, "identity"))
        for fam in FAM[1:]:
            orc = ORACLE[fam]
            for lv in (1, 2, 3):
                idn, ov = M.get((ds, fam, lv, "identity")), M.get((ds, fam, lv, orc))
                if idn is None or ov is None or base is None:
                    continue
                L.append(f"| {ds} | {fam} | L{lv} | {idn:.4f} | {ov:.4f} | {base:.4f} | "
                         f"{ov-base:+.4f} |")
    L.append("")

    # 5. 代价
    L += ["## 5. 同机代价(服务器 CPU;经典臂 n=20,学习式 n=3;GPU 列 n=20)", "",
          "| 设备 | 臂 | ms/张 |", "|---|---|---|"]
    agg = defaultdict(list)
    for r in cost:
        try:
            agg[(r.get("device", ""), r["arm"])].append(float(r["ms_median"]))
        except (ValueError, KeyError):
            continue
    for dev in ("cpu-server", "cuda-4090"):
        for arm in ARMS + LEARNED:
            vals = agg.get((dev, arm))
            if not vals:
                continue
            vals = sorted(vals)
            L.append(f"| {dev} | {arm} | {vals[len(vals)//2]:.1f} |")
    L.append("")

    # 6. 计数
    def count(pairs, label):
        harm = sum(1 for d in pairs if d < -0.005)
        help_ = sum(1 for d in pairs if d > 0.005)
        neut = len(pairs) - harm - help_
        L.append(f"| {label} | {len(pairs)} | {harm} | {help_} | {neut} |")

    L += ["## 6. 三方判决计数(|Δ|>0.005)", "", "| 类型 | 格数 | 有害 | 有益 | 中性 |",
          "|---|---|---|---|---|"]
    cl = [M[k] - M[(k[0], k[1], k[2], "identity")] for k in M
          if k[3] in ARMS[1:] and (k[0], k[1], k[2], "identity") in M]
    ln = [M[k] - M[(k[0], k[1], k[2], "identity")] for k in M
          if k[3] in LEARNED and (k[0], k[1], k[2], "identity") in M]
    orc = [M[k] - M[(k[0], k[1], k[2], "identity")] for k in M
           if k[3] in ORACLE.values() and (k[0], k[1], k[2], "identity") in M]
    count(cl, "classic")
    count(ln, "learned")
    count(orc, "oracle")
    L.append("")

    # 7. 5 种子
    L += ["## 7. 5 种子配对统计(mean Δ ± 95%CI,配对 t df=4)", "",
          "| 数据集 | 格 | 臂 | Δ | CI | p | p(Holm) | 判定 |", "|---|---|---|---|---|---|---|---|"]
    st = R.OUT / "stats_multiseed.md"
    if st.exists():
        for line in st.read_text(encoding="utf-8").splitlines():
            if line.startswith("| ") and "---" not in line and "数据集" not in line:
                c = [x.strip() for x in line.strip("|").split("|")]
                if len(c) >= 9 and c[0] in ("gc10", "neu"):
                    L.append(f"| {c[0]} | {c[1]} | {c[2]} | {c[3]} | {c[4]} | "
                             f"{c[6]} | {c[7]} | {c[8]} |")
    L.append("")

    # 8. 尺寸分析关键数
    L += ["## 8. 分档样本量与尺寸保留(GC10,eq640)", "",
          "见 out/size_analysis.md;关键:GC10 small=128(22.5%)/medium=190/large=251;NEU small=0。", ""]

    Path(a.out).write_text("\n".join(L), encoding="utf-8")
    print(f"写入 {a.out}({len(L)} 行)")
    print("\n".join(L[:12]))


def DG_params(ds: str, fam: str, lv: int) -> str:
    import degrade as DG
    p = DG.level_params(fam, lv, ds)
    return ",".join(f"{k}={v}" for k, v in sorted(p.items()))


if __name__ == "__main__":
    main()
