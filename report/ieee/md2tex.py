"""Convert a report/*.md draft to a LaTeX fragment for the IEEE report (CPU only).

The text is carried over word for word: the "# ... (report draft)" title line and the "Sources:" paragraph are
dropped, "##" headings become \\subsection (or \\subsubsection with --sub), **bold**, *italic* and `code` are
converted, "- " lists become itemize, pipe tables become a table* float, and LaTeX special characters and the
non-ASCII math symbols used in the drafts are escaped. Paragraphs given with --drop-heading (repeatable) are
skipped together with their body; with --only-heading (repeatable) only those sections are kept.

  python report/ieee/md2tex.py report/claim_a.md > claim_a.tex
"""
from __future__ import annotations

import argparse
import re
import sys

SYM = {"−": "$-$", "×": "$\\times$", "≥": "$\\geq$", "≤": "$\\leq$", "λ": "$\\lambda$", "β": "$\\beta$",
       "α": "$\\alpha$", "≈": "$\\approx$", "→": "$\\rightarrow$", "±": "$\\pm$", "Δ": "$\\Delta$", "†": "$^\\dagger$",
       "≠": "$\\neq$", "∈": "$\\in$"}


def esc(s):
    s = s.replace("\\", "\\textbackslash{}")
    for a, b in (("&", "\\&"), ("%", "\\%"), ("#", "\\#"), ("_", "\\_"), ("$", "\\$"), ("{", "\\{"), ("}", "\\}"),
                 ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}")):
        s = s.replace(a, b)
    return s


def inline(s):
    out, i = [], 0
    for m in re.finditer(r"`([^`]+)`", s):
        out.append(fmt(s[i:m.start()]))
        out.append("\\texttt{" + esc(m.group(1)) + "}")
        i = m.end()
    out.append(fmt(s[i:]))
    r = "".join(out)
    for a, b in SYM.items():
        r = r.replace(a, b)
    return r


def fmt(s):
    s = esc(s)
    s = re.sub(r"\[@([a-zA-Z0-9_,-]+)\]", r"\\cite{\1}", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", s)
    s = re.sub(r'"([^"]+)"', r"``\1''", s)
    return s


def table(lines, caption):
    rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines]
    head, body = rows[0], rows[2:]
    n = len(head)
    w = round(0.72 / (n - 1), 3)
    spec = "p{0.17\\textwidth}" + f">{{\\centering\\arraybackslash}}p{{{w}\\textwidth}}" * (n - 1) if n > 4 else "l" + "c" * (n - 1)
    t = ["\\begin{table*}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", f"\\caption{{{caption}}}" if caption else "",
         f"\\begin{{tabular}}{{{spec}}}", "\\toprule", " & ".join(inline(h) for h in head) + " \\\\", "\\midrule"]
    t += [" & ".join(inline(c) for c in r) + " \\\\" for r in body]
    t += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(x for x in t if x)


def convert(text, sub=False, drop=(), captions=(), only=()):
    lines = text.splitlines()
    out, i, caps = [], 0, list(captions)
    skipping = False
    while i < len(lines):
        l = lines[i]
        if l.startswith("# "):
            i += 1
            continue
        if l.startswith("Sources:") or l.startswith("Source of every number:"):
            i += 1
            continue
        if l.startswith("## "):
            h = l[3:].strip()
            skipping = h in drop or (bool(only) and h not in only)
            if not skipping:
                out.append(("\\subsubsection{" if sub else "\\subsection{") + inline(h) + "}")
            i += 1
            continue
        if skipping or (only and not out and not l.startswith("## ")):
            i += 1
            continue
        if l.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            out.append(table(block, caps.pop(0) if caps else ""))
            continue
        if l.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append("\\item " + inline(lines[i][2:]))
                i += 1
            out.append("\\begin{itemize}\n" + "\n".join(items) + "\n\\end{itemize}")
            continue
        if l.strip():
            out.append(inline(l))
        else:
            out.append("")
        i += 1
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("md")
    ap.add_argument("--sub", action="store_true")
    ap.add_argument("--drop-heading", action="append", default=[])
    ap.add_argument("--caption", action="append", default=[])
    ap.add_argument("--only-heading", action="append", default=[])
    a = ap.parse_args()
    sys.stdout.write(convert(open(a.md).read(), a.sub, a.drop_heading, a.caption, a.only_heading))


if __name__ == "__main__":
    main()
