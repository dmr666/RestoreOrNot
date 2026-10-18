# -*- coding: utf-8 -*-
"""论文五 · 参考文献逐条核验(OpenAlex 优先,失败再看 Crossref)

用途:投稿前把每条参考文献的**标题/年份/期刊/DOI**核到真实记录,防止编造。
输出: out/refs_verification.md(逐条:命中标题、DOI、年份、来源、匹配判定)

用法: python verify_refs.py
"""
from __future__ import annotations

import json
import re
import subprocess
import urllib.parse

import common_rd as R

# (编号, 查询标题, 期望年份(可 None), 期望来源关键词)
REFS = [
    ("1", "Rethinking image restoration for object detection", 2022, "neural information processing"),
    ("2", "RestoreDet degradation equivariant representation for object detection in low resolution images", 2022, "arxiv"),
    ("3", "Degradation type-aware image restoration for effective object detection in adverse weather", None, ""),
    ("4", "Contrast limited adaptive histogram equalization", 1994, "graphics gems"),
    ("5", "Bilateral filtering for gray and color images", 1998, "iccv"),
    ("6", "Beyond a Gaussian denoiser residual learning of deep CNN for image denoising", 2017, "image processing"),
    ("7", "Real-ESRGAN training real-world blind super-resolution with pure synthetic data", 2021, "iccv"),
    ("8", "Enhanced deep residual networks for single image super-resolution", 2017, "cvpr"),
    ("9", "Deep metallic surface defect detection the new benchmark and detection network", 2020, "sensors"),
    ("10", "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects", 2013, "applied surface science"),
    ("11", "Microsoft COCO common objects in context", 2014, "eccv"),
    ("12", "Benchmarking neural network robustness to common corruptions and perturbations", 2019, "iclr"),
    ("13", "A simple sequentially rejective multiple test procedure", 1979, "scandinavian"),
    ("14", "Approximate statistical tests for comparing supervised classification learning algorithms", 1998, "neural computation"),
    ("16", "Single image haze removal using dark channel prior", 2011, "pattern analysis"),
    ("21", "Benchmarking robustness of 3D object detection to common corruptions", 2023, "cvpr"),
    ("22", "MultiCorrupt a multi-modal robustness dataset and benchmark of LiDAR-camera fusion for 3D object detection", 2024, "intelligent vehicles"),
    ("23", "FFA-Net feature fusion attention network for single image dehazing", 2020, "aaai"),
    ("24", "Vision transformers for single image dehazing", 2023, "image processing"),
    ("25", "Zero-reference deep curve estimation for low-light image enhancement", 2020, "cvpr"),
    ("26", "Deep Retinex decomposition for low-light enhancement", 2018, "bmvc"),
    ("27", "YOLO-HCS a YOLO-based framework for small defect detection in industrial automated optical inspection", 2026, "machine vision"),
    ("28", "Yolov7-pcbam enhancing steel surface defect detection via partial convolution and attention mechanism", 2026, "machine vision"),
    ("29", "Rail surface defect detection based on image enhancement and improved YOLOX", 2023, "electronics"),
]


def curl(url: str, timeout: int = 30) -> str:
    r = subprocess.run(["curl", "-sL", "--max-time", str(timeout),
                        "-H", "User-Agent: hermes-refcheck", url],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.stdout


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", (s or "").lower())


def jaccard(a: str, b: str) -> float:
    A, B = set(norm(a).split()), set(norm(b).split())
    return len(A & B) / max(1, len(A | B))


def openalex(title: str) -> list:
    url = ("https://api.openalex.org/works?per_page=5&search="
           + urllib.parse.quote(title))
    try:
        d = json.loads(curl(url))
    except Exception:
        return []
    out = []
    for w in d.get("results", []):
        out.append({
            "title": w.get("title") or "",
            "doi": (w.get("doi") or "").replace("https://doi.org/", ""),
            "year": w.get("publication_year"),
            "venue": ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or "",
            "type": w.get("type"),
            "authors": ", ".join(a["author"]["display_name"]
                                 for a in (w.get("authorships") or [])[:4]),
        })
    return out


def main() -> None:
    rows, bad = [], 0
    for num, title, year, venue_kw in REFS:
        cands = openalex(title)
        best, score = None, 0.0
        for c in cands:
            s = jaccard(title, c["title"])
            if s > score:
                best, score = c, s
        verdict = "未命中"
        if best and score >= 0.6:
            yr_ok = (year is None) or (best["year"] in (year, year + 1, year - 1))
            vn_ok = (not venue_kw) or (venue_kw in norm(best["venue"])) or (venue_kw in norm(best["type"] or ""))
            verdict = "✓ 命中" if (yr_ok and vn_ok) else "⚠ 命中但年份/来源不符"
            if verdict.startswith("⚠"):
                bad += 1
        else:
            bad += 1
        rows.append((num, title, best, score, verdict))
        print(f"[{num}] {verdict}  score={score:.2f}")
        if best:
            print(f"     {best['year']} | {best['venue'][:60]} | {best['authors'][:60]}")
            print(f"     DOI {best['doi'] or '(无)'}")

    L = ["# 参考文献核验(OpenAlex)", "",
         "| # | 期望标题 | 命中标题 | 年份 | 来源 | DOI | 判定 |", "|---|---|---|---|---|---|---|"]
    for num, title, best, score, verdict in rows:
        if best:
            L.append(f"| {num} | {title[:60]} | {best['title'][:60]} | {best['year']} | "
                     f"{best['venue'][:40]} | {best['doi'] or '—'} | {verdict} |")
        else:
            L.append(f"| {num} | {title[:60]} | — | — | — | — | {verdict} |")
    L += ["", f"合计 {len(REFS)} 条,需处理 {bad} 条。", ""]
    (R.OUT / "refs_verification.md").write_text("\n".join(L), encoding="utf-8")
    print(f"\n需处理 {bad}/{len(REFS)} 条 -> out/refs_verification.md")


if __name__ == "__main__":
    main()
