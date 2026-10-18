# -*- coding: utf-8 -*-
"""论文五 · markdown 手稿 -> LaTeX -> PDF

设计原则:
- 唯一真源是 _paper/manuscript_draft_*.md;本脚本**不写任何数字**,只做格式转换;
- 表格从 markdown 管道表转 booktabs;宽表(>7 列)自动 resizebox 到页宽;
- 图从 out/ 拷到 _paper/tex/figs/,用相对路径,保证 tex 目录自包含;
- 引用 [1] / [1,2] / [S1] 转 \cite{r1}/\cite{r1,r2}/\cite{rS1}。

用法:
  python build_paper_tex.py            # 只生成 main.tex
  python build_paper_tex.py --compile  # 生成并编译(两遍,解交叉引用)
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import common_rd as R

PAPER = R.PROJ / "_paper"
TEXDIR = PAPER / "tex"
FIGDIR = TEXDIR / "figs"

UNI = {
    "σ": r"$\sigma$", "ω": r"$\omega$", "Δ": r"$\Delta$", "σ_c": r"$\sigma_c$",
    "×": r"$\times$", "±": r"$\pm$", "→": r"$\rightarrow$", "≤": r"$\le$",
    "≥": r"$\ge$", "≈": r"$\approx$", "·": r"$\cdot$", "μ": r"$\mu$",
    "…": r"\ldots{}", "′": r"$'$", "°": r"$^\circ$", "−": r"$-$",
    "⁰": r"$^{0}$", "¹": r"$^{1}$", "²": r"$^{2}$", "³": r"$^{3}$", "⁴": r"$^{4}$",
    "⁵": r"$^{5}$", "⁶": r"$^{6}$", "⁷": r"$^{7}$", "⁸": r"$^{8}$", "⁹": r"$^{9}$",
    "½": r"$\frac{1}{2}$", "‰": r"\textperthousand{}", "≥": r"$\ge$", "≠": r"$\neq$",
    "–": "--", "—": "---",
}
FIGFILES = {
    "Fig. 1": "contact_sheet_degradations.png",
    "Fig. 2": "fig_ladder.png",
    "Fig. 3": "fig_threeway.png",
    "Fig. 4": "fig_size_retention.png",
}

PRE = r"""\documentclass[11pt]{article}
\usepackage[a4paper,margin=2.3cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{amsmath,amssymb}
\usepackage{microtype}
\usepackage[font=small,labelfont=bf]{caption}
\usepackage[hidelinks]{hyperref}
\setlength{\parskip}{0.35em}
\setlength{\emergencystretch}{3em}
\setlength{\parindent}{0pt}
\newcommand{\umean}{\ensuremath{\mu}}
\begin{document}
"""


def esc(s: str) -> str:
    """先转义 LaTeX 特殊字符,再把 Unicode 换成数学符号(顺序不能反)"""
    s = s.replace("\\", r"\textbackslash{}")
    for a, b in (("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"),
                 ("^", r"\textasciicircum{}")):
        s = s.replace(a, b)
    for a, b in sorted(UNI.items(), key=lambda kv: -len(kv[0])):
        s = s.replace(a, b)
    return s


def inline(s: str) -> str:
    """粗体/斜体 -> LaTeX;引用 -> \\cite"""
    s = esc(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\textit{\1}", s)
    s = re.sub(r"§\s*(\d+(?:\.\d+)*)", r"Section~\1", s)
    s = re.sub(r'"([^"\n]{1,220})"', r"``\1''", s)      # 直引号 -> TeX 弯引号
    s = s.replace(r"\S{}", "Section~")

    def cite(m):
        keys = []
        for b in m.group(1).split(","):
            b = b.strip()
            keys.append("r" + b.upper() if b.upper().startswith("S") else "r" + b)
        return r"\cite{" + ",".join(keys) + "}"

    s = re.sub(r"\[((?:S?\d+)(?:,\s*S?\d+)*)\]", cite, s)
    return s


def md_table_to_tex(rows: list[str], caption: str = "", label: str = "",
                    resize_over: int = 6) -> str:
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows
             if not re.match(r"^\|[\s:|-]+\|$", r.strip())]
    if not cells:
        return ""
    ncol = max(len(r) for r in cells)
    cells = [r + [""] * (ncol - len(r)) for r in cells]
    head, body = cells[0], cells[1:]
    colspec = "l" * ncol
    out = [r"\begin{table}[t]", r"\centering", r"\small"]
    if caption:
        out.append(r"\caption{%s}" % inline(caption))
    if label:
        out.append(r"\label{%s}" % label)
    if ncol > resize_over:
        out.append(r"\resizebox{\textwidth}{!}{%")
    out.append(r"\begin{tabular}{%s}" % colspec)
    out.append(r"\toprule")
    out.append(" & ".join(inline(c) for c in head) + r" \\")
    out.append(r"\midrule")
    for r in body:
        out.append(" & ".join(inline(c) for c in r) + r" \\")
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}")
    if ncol > resize_over:
        out.append("}")
    out.append(r"\end{table}")
    return "\n".join(out)


def convert(md: str) -> str:
    md = md.replace("\r\n", "\n")
    title = md.split("\n", 1)[0].lstrip("# ").strip()

    # 切掉 References / Figures / Tables 三节
    def cut(name: str, text: str) -> tuple[str, str]:
        m = re.search(r"\n## " + name + r"\n(.*?)(?=\n## |\Z)", text, re.S)
        if not m:
            return text, ""
        return text[:m.start()] + text[m.end():], m.group(1).strip()

    rest = md
    rest, refs = cut("References", rest)
    rest, figs = cut("Figures", rest)
    rest, tabs = cut("Tables", rest)
    front, body = rest.split("## 1. Introduction", 1)
    body = "## 1. Introduction" + body

    # ── front matter:按标记定位,不用行号猜测 ──
    fl = [l.rstrip() for l in front.split("\n")]
    i_aut = next((i for i, l in enumerate(fl) if l.startswith("**Author")), 1)
    i_kw = next((i for i, l in enumerate(fl) if l.startswith("**Keywords")), len(fl))
    author = fl[i_aut].replace("**Author:**", "").replace("**Author**", "").strip()
    # 单位:作者行之后、首个空行之前
    affil_lines, j = [], i_aut + 1
    while j < i_kw and fl[j].strip() and not fl[j].startswith("**Abstract"):
        affil_lines.append(fl[j].strip())
        j += 1
    affil = " ".join(affil_lines).replace("**Affiliation:**", "").replace("**Affiliation**", "").strip()
    affil = affil.rstrip(",; ")
    # 摘要:单位块之后到关键词之前,剔除草稿说明行
    abs_lines = [l.strip() for l in fl[j:i_kw]
                 if l.strip() and "Draft v0.1" not in l and "Do not edit numbers" not in l
                 and not l.strip().startswith("*Draft")]
    abs_lines = [l for l in abs_lines if l not in ("## Abstract", "# Abstract", "---", "—")]
    abstract = re.sub(r"\s+", " ", " ".join(abs_lines)).strip()
    abstract = re.sub(r"^\*\*Abstract\.?\*\*\s*", "", abstract)
    abstract = re.sub(r"^(?:—|--|##\s*Abstract)\s*", "", abstract).strip()
    # 关键词:关键词行起,直到空行
    kw_lines, k = [], i_kw
    while k < len(fl) and fl[k].strip():
        kw_lines.append(fl[k].strip())
        k += 1
    kw = " ".join(kw_lines).replace("**Keywords:**", "").replace("**Keywords**", "").strip()

    t = [r"\begin{center}{\Large\bfseries %s}\end{center}" % inline(title), ""]
    t.append(r"\begin{center}%s\\[2pt]{\small %s}\end{center}" % (inline(author), inline(affil)))
    t.append("")
    if abstract:
        t.append(r"\begin{quote}\noindent\textbf{Abstract.} %s\end{quote}" % inline(abstract))
    if kw:
        t.append(r"\noindent\textbf{Keywords:} %s" % inline(kw))
    t.append(r"\bigskip")

    # ── body ──
    buf, i = [], 0
    blines = body.split("\n")
    while i < len(blines):
        ln = blines[i].rstrip()
        if not ln.strip():
            i += 1
            continue
        if ln.startswith("## "):
            t.append(r"\section{%s}" % inline(re.sub(r"^\d+\.\s*", "", ln[3:])))
            i += 1
            continue
        if ln.startswith("### "):
            t.append(r"\subsection{%s}" % inline(re.sub(r"^\d+\.\d+\s*", "", ln[4:])))
            i += 1
            continue
        if ln.startswith("|"):
            block = []
            while i < len(blines) and blines[i].startswith("|"):
                block.append(blines[i])
                i += 1
            t.append(md_table_to_tex(block))
            continue
        if ln.startswith("---"):
            i += 1
            continue
        if re.match(r"^\s*(?:\d+\.|-)\s", ln):
            items = []
            while i < len(blines):
                cur = blines[i]
                if re.match(r"^\s*(?:\d+\.|-)\s", cur):
                    items.append([cur])
                    i += 1
                elif cur.strip() and not cur.startswith(("|", "#")) and items:
                    items[-1].append(cur)
                    i += 1
                else:
                    break
            env = "enumerate" if re.match(r"^\s*\d+\.", items[0][0]) else "itemize"
            t.append(r"\begin{%s}" % env)
            for it in items:
                text = re.sub(r"^\s*(?:\d+\.|-)\s*", "", it[0])
                if len(it) > 1:
                    text += " " + " ".join(x.strip() for x in it[1:])
                t.append(r"\item %s" % inline(text))
            t.append(r"\end{%s}" % env)
            continue
        # 普通段落:吃到空行
        para = [ln]
        i += 1
        while i < len(blines) and blines[i].strip():
            nxt = blines[i]
            if nxt.startswith(("|", "#")) or re.match(r"^\s*(?:\d+\.|-)\s", nxt):
                break
            if nxt.startswith("*") and not nxt.startswith("**") and para:
                break            # 斜体引导的条目(如 §5.3 的 Threats)各自成段
            if nxt.rstrip().endswith(":") and para and nxt[:1].isupper() is False:
                break
            para.append(nxt.rstrip())
            i += 1
        t.append(inline(" ".join(p.strip() for p in para)))
        t.append("")

    # ── 图/表:先生成 LaTeX 片段,再按首次引用的小节插入 ──
    floats: list[tuple[str, str]] = []          # (标签, latex)
    for m in re.finditer(r"^- \*\*(Fig\. \d)\*\* (.+?) — `([^`]+)`", figs, re.M):
        num, cap, path = m.group(1), m.group(2), m.group(3)
        src = Path(path)
        if not src.is_absolute():
            src = R.PROJ / path
        if not src.exists():
            print(f"!! 图不存在:{src}")
        else:
            shutil.copy(src, FIGDIR / src.name)
        floats.append((num, "\n".join([
            r"\begin{figure}[t]\centering",
            r"\includegraphics[width=\linewidth]{figs/%s}" % src.name,
            r"\caption{%s}" % inline(cap.strip()),
            r"\label{fig:%s}" % num.split()[-1],
            r"\end{figure}"])))

    # ── 表 ──
    blocks = re.split(r"^### (Table \d+)\s*$", tabs, flags=re.M)
    for j in range(1, len(blocks) - 1, 2):
        num, content = blocks[j], blocks[j + 1].strip()
        rows = [l for l in content.split("\n") if l.startswith("|")]
        capm = re.search(r"^\*(.+?)\*$", content.split("\n")[0].strip())
        cap = capm.group(1) if capm else ""
        floats.append((num, md_table_to_tex(rows, caption=cap,
                                            label="tab:%s" % num.split()[-1])))

    # ── 浮动体:按"正文首次引用位置"排序后插入,保证编号与引用一致 ──
    if floats:
        def _positions(kind: str) -> dict:
            """解析 'Table 4' / 'Tables 4 and 5' / 'Figures 1-4' -> {序号: 首次位置}"""
            pat = (r"(?:Figures?|Fig\.)\s*([\d][\d,\s;]*(?:and\s*\d+)?)"
                   if kind == "Fig" else r"Tables?\s*([\d][\d,\s;]*(?:and\s*\d+)?)")
            pos = {}
            for m in re.finditer(pat, body):
                for n in re.findall(r"\d+", m.group(1))[:4]:
                    pos.setdefault(int(n), m.start())
            return pos

        def _nums_in(chunk: str, kind: str) -> set:
            pat = (r"(?:Figures?|Fig\.)\s*([\d][\d,\s;]*(?:and\s*\d+)?)"
                   if kind == "Fig" else r"Tables?\s*([\d][\d,\s;]*(?:and\s*\d+)?)")
            got = set()
            for m in re.finditer(pat, chunk):
                got |= {int(x) for x in re.findall(r"\d+", m.group(1))[:4]}
            return got

        pos_tab, pos_fig = _positions("Table"), _positions("Fig")

        def cite_pos(label: str) -> int:
            n = int(label.split()[-1])
            return (pos_fig if label.startswith("Fig") else pos_tab).get(n, 10 ** 9)

        floats.sort(key=lambda kv: cite_pos(kv[0]))
        nums = {}
        for label, _ in floats:
            kind = "Fig" if label.startswith("Fig") else "Table"
            nums.setdefault(kind, []).append(int(label.split()[-1]))
        for kind, seq in nums.items():
            if seq != sorted(seq) or seq != list(range(seq[0], seq[0] + len(seq))):
                print(f"!! {kind} 引用顺序不递增:{seq}(编号会与正文不符)")

        placed = set()
        out_lines: list[str] = []
        for chunk in t:
            out_lines.append(chunk)
            for label, latex in floats:
                if label in placed:
                    continue
                n = int(label.split()[-1])
                if n in _nums_in(chunk, "Fig" if label.startswith("Fig") else "Table"):
                    out_lines.append("\n" + latex + "\n")
                    placed.add(label)
        leftovers = ["\n" + latex + "\n" for label, latex in floats if label not in placed]
        t = out_lines + leftovers

    # ── 文献 ──
    t.append(r"\begin{thebibliography}{99}")
    for m in re.finditer(r"^\[(S?\d+)\]\s*(.+?)(?=\n\[|\Z)", refs, re.S | re.M):
        key, text = m.group(1), " ".join(m.group(2).split())
        t.append(r"\bibitem{r%s} %s" % (key, inline(text)))
    t.append(r"\end{thebibliography}")
    t.append(r"\end{document}")
    return PRE + "\n".join(t) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", default=str(PAPER / "manuscript_draft_20261017.md"))
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()
    TEXDIR.mkdir(parents=True, exist_ok=True)
    FIGDIR.mkdir(parents=True, exist_ok=True)

    tex = convert(Path(a.draft).read_text(encoding="utf-8"))
    bad = sorted({c for c in tex if ord(c) > 127})
    if bad:
        lines = [f"  L{i}: {l.strip()[:90]}" for i, l in enumerate(tex.splitlines(), 1)
                 if any(ord(c) > 127 for c in l)][:6]
        raise SystemExit("tex 里还有非 ASCII 字符(会编译失败):" + " ".join(bad[:20]) + "\n"
                         + "\n".join(lines))

    out = TEXDIR / "main.tex"
    out.write_text(tex, encoding="utf-8")
    print(f"写入 {out}({len(tex)} 字符)")

    if a.compile:
        for k in range(2):
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                                "main.tex"], cwd=TEXDIR, capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
            print(f"pdflatex 第 {k+1} 遍:exit={r.returncode}")
            if r.returncode != 0:
                tail = [l for l in r.stdout.splitlines() if l.startswith("!")][:5]
                print("\n".join(tail) or r.stdout[-1500:])
                sys.exit(1)


if __name__ == "__main__":
    main()
