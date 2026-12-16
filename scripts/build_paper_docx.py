#!/usr/bin/env python
"""Build the Word (.docx) version of paper/robolog_paper.tex with python-docx.

The converter understands exactly the LaTeX subset used in the paper (sections, paragraphs, \\textbf,
\\emph, \\code, \\cite, \\ref, inline math, figures, generated tables, \\IfFileExists inputs, the
bibliography). References are numbered in order of first citation, matching spmpsci_unsrt.bst.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "paper"
FIG = ROOT / "results" / "figures"

SUP = str.maketrans("0123456789-+*", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺*")
MATH = [(r"\^\\dagger", "†"), (r"\\dagger", "†"), (r"\^\\ast", "*"), (r"\^\{([-+0-9]+)\}", lambda m: m.group(1).translate(SUP)),
        (r"\\ddot q", "q̈"), (r"\\dot q", "q̇"), (r"\\cos q", "cos q"), (r"\\cdot", "·"), (r"\\le", "≤"),
        (r"\\in", "∈"), (r"\\ast", "*"), (r"\\hat\{a\}", "â"), (r"\\hat\{y\}", "ŷ"), (r"\\mathcal\{T\}", "T"),
        (r"\\mathcal\{K\}", "K"), (r"\\mathrm\{([^}]*)\}", r"\1"), (r"\\text\{([^}]*)\}", r"\1"),
        (r"\\max", "max"), (r"\\dots", "…"), (r"\\tau", "τ"), (r"\\,", " "), (r"\\%", "%"), (r"\\\{", "{"),
        (r"\\\}", "}"), (r"_\{([^}]*)\}", r"\1"), (r"\^\{([^}]*)\}", r"^\1"), (r"_1", "₁"), (r"_m", "ₘ"),
        (r"_t", "ₜ"), (r"_j", "ⱼ")]


def parse_bib(path: Path) -> dict:
    entries = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", path.read_text(encoding="utf-8"), flags=re.S):
        fields = dict(re.findall(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", m.group(3)))
        entries[m.group(2).strip()] = {"type": m.group(1).lower(), **{k: v for k, v in fields.items()}}
    return entries


def clean_tex(s: str) -> str:
    s = re.sub(r"\{\\\"(\w)\}", lambda m: {"u": "ü", "a": "ä", "o": "ö"}.get(m.group(1), m.group(1)), s)
    s = s.replace("{\\`i}", "ì").replace("\\&", "&").replace("--", "–").replace("~", " ")
    return re.sub(r"[{}]", "", s)


def fmt_authors(a: str) -> str:
    names = [n.strip() for n in a.split(" and ")]
    out = []
    for n in names:
        if n == "others":
            out.append("et al.")
            continue
        n = clean_tex(n)
        if "," in n:
            last, first = [x.strip() for x in n.split(",", 1)]
            initials = " ".join(f"{p[0]}." for p in re.split(r"[\s-]+", first) if p)
            out.append(f"{last}, {initials}")
        else:
            out.append(n)
    if out and out[-1] == "et al.":
        return ", ".join(out[:-1]) + " et al."
    return ", ".join(out)


def fmt_ref(e: dict) -> str:
    s = f"{fmt_authors(e.get('author', ''))}: {clean_tex(e.get('title', ''))}. "
    if e["type"] == "article":
        s += clean_tex(e.get("journal", ""))
        if e.get("volume"):
            s += f" {e['volume']}"
            if e.get("number"):
                s += f"({e['number']})"
        if e.get("pages"):
            s += f", {clean_tex(e['pages'])}"
    else:
        s += "In: " + clean_tex(e.get("booktitle", ""))
        if e.get("pages"):
            s += f", pp. {clean_tex(e['pages'])}"
    s += f" ({e.get('year', '')})"
    if e.get("doi"):
        s += f". https://doi.org/{e['doi']}"
    elif e.get("note"):
        s += f". {clean_tex(e['note'])}"
    return s


class Builder:
    def __init__(self):
        self.doc = Document()
        self.bib = parse_bib(P / "references.bib")
        self.cite_order: list[str] = []
        self.labels: dict[str, str] = {}
        self.fig_n = self.tab_n = 0
        self.sec = [0, 0]
        st = self.doc.styles["Normal"]
        st.font.name, st.font.size = "Times New Roman", Pt(10)
        sec = self.doc.sections[0]
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        sec.left_margin = sec.right_margin = Cm(3.0)
        sec.top_margin = sec.bottom_margin = Cm(3.0)

    # ---- inline formatting -------------------------------------------------------
    def inline(self, para, text: str):
        text = (text.replace("\\textdegree", "°").replace("\\ldots{}", "…").replace("\\ldots", "…")
                .replace("\\ ", " "))
        text = re.sub(r"\\cite\{([^}]*)\}", lambda m: self._cite(m.group(1)), text)
        text = re.sub(r"(Fig\.|Table|Section)~?\\ref\{([^}]*)\}", lambda m: f"{m.group(1)} {self.labels.get(m.group(2), '?')}", text)
        text = re.sub(r"\\ref\{([^}]*)\}", lambda m: self.labels.get(m.group(1), "?"), text)
        text = re.sub(r"\$([^$]*)\$", lambda m: self._math(m.group(1)), text)
        text = text.replace("~", " ").replace("\\,", " ").replace("\\%", "%").replace("``", "“").replace("''", "”")
        text = text.replace("---", "—").replace("--", "–").replace("\\&", "&").replace("\\_", "_")
        text = re.sub(r"\\url\{([^}]*)\}", r"\1", text)
        for tok in re.split(r"(\\textbf\{[^}]*\}|\\emph\{[^}]*\}|\\code\{(?:[^{}]|\{[^}]*\})*\})", text):
            if not tok:
                continue
            m = re.match(r"\\(textbf|emph|code)\{(.*)\}$", tok, flags=re.S)
            if m:
                run = para.add_run(m.group(2).replace("\\_", "_"))
                run.bold = m.group(1) == "textbf"
                run.italic = m.group(1) == "emph"
                if m.group(1) == "code":
                    run.font.name = "Courier New"
                    run.font.size = Pt(9)
            else:
                para.add_run(re.sub(r"\\[a-zA-Z]+\s?", "", tok) if "\\" in tok else tok)

    def _math(self, s: str) -> str:
        for a, b in MATH:
            s = re.sub(a, b, s)
        return s.replace("\\", "")

    def _cite(self, keys: str) -> str:
        nums = []
        for k in [x.strip() for x in keys.split(",")]:
            if k not in self.cite_order:
                self.cite_order.append(k)
            nums.append(self.cite_order.index(k) + 1)
        return "[" + ",".join(map(str, nums)) + "]"

    # ---- blocks ------------------------------------------------------------------------
    def heading(self, text, level):
        if level == 1:
            self.sec = [self.sec[0] + 1, 0]
            num = f"{self.sec[0]} "
        elif level == 2:
            self.sec[1] += 1
            num = f"{self.sec[0]}.{self.sec[1]} "
        else:
            num = ""
        p = self.doc.add_paragraph()
        r = p.add_run(num + text)
        r.bold = True
        r.font.size = Pt({1: 12, 2: 10, 3: 10}[level])
        p.paragraph_format.space_before = Pt(10 if level < 3 else 6)
        p.paragraph_format.keep_with_next = True

    def paragraph(self, text):
        text = " ".join(text.split())
        if not text:
            return
        p = self.doc.add_paragraph()
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Cm(0.5)
        self.inline(p, text)

    def figure(self, block):
        name = re.search(r"\\includegraphics\[[^\]]*\]\{([^}]*)\}", block).group(1)
        self.fig_n += 1
        lab = re.search(r"\\label\{([^}]*)\}", block)
        if lab:
            self.labels[lab.group(1)] = str(self.fig_n)
        self.doc.add_picture(str(FIG / f"{name}.png"), width=Cm(14.5))
        self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap = re.search(r"\\caption\{(.*?)\}\s*\\label", block, flags=re.S).group(1)
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(f"Fig. {self.fig_n}. ")
        r.bold = True
        r.font.size = Pt(9)
        self.inline(p, " ".join(cap.split()))
        for run in p.runs:
            run.font.size = Pt(9)

    def table(self, block):
        self.tab_n += 1
        lab = re.search(r"\\label\{([^}]*)\}", block)
        if lab:
            self.labels[lab.group(1)] = str(self.tab_n)
        cap = re.search(r"\\caption\{(.*?)\}\s*\\label", block, flags=re.S).group(1)
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(f"Table {self.tab_n}. ")
        r.bold = True
        r.font.size = Pt(9)
        self.inline(p, " ".join(cap.split()))
        for run in p.runs:
            run.font.size = Pt(9)
        src = (P / (re.search(r"\\input\{([^}]*)\}", block).group(1) + ".tex")).read_text(encoding="utf-8")
        rows = [r for r in re.findall(r"^(.*?)\\\\\s*$", src, flags=re.M) if "&" in r]
        def cell_text(c: str) -> str:
            c = re.sub(r"\\textbf\{([^}]*)\}", r"\1", c.strip())
            c = re.sub(r"\$([^$]*)\$", lambda m: self._math(m.group(1)), c)
            return c.replace("\\%", "%")
        cells = [[cell_text(c) for c in r.split("&")] for r in rows]
        t = self.doc.add_table(rows=len(cells), cols=len(cells[0]))
        t.style = "Table Grid"
        for i, row in enumerate(cells):
            for j, c in enumerate(row):
                cell = t.cell(i, j)
                cell.text = c
                for par in cell.paragraphs:
                    par.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.RIGHT
                    for run in par.runs:
                        run.font.size = Pt(8)
                        run.bold = i == 0
        self.doc.add_paragraph()

    # ---- driver ------------------------------------------------------------------------
    def expand_inputs(self, body: str) -> str:
        def iff(m):
            f = P / m.group(1)
            return m.group(2) if f.exists() or (P / (m.group(1) + ".tex")).exists() else m.group(3)
        body = re.sub(r"\\IfFileExists\{([^}]*)\}\{%?\s*(.*?)%?\s*\}\{(.*?)\}", iff, body, flags=re.S)
        body = re.sub(r"\\input\{(sections/[^}]*)\}",
                      lambda m: (P / (m.group(1) + ".tex")).read_text(encoding="utf-8"), body)
        return body

    def build(self, out: Path):
        tex = (P / "robolog_paper.tex").read_text(encoding="utf-8")
        tex = re.sub(r"(?<!\\)%.*", "", tex)
        body = tex.split("\\maketitle", 1)[1].split("\\bibliographystyle", 1)[0]
        body = self.expand_inputs(body)
        # pre-assign figure/table numbers so forward references resolve
        fn = tn = 0
        for kind, blk in re.findall(r"\\begin\{(figure|table)\}(.*?)\\end\{\1\}", body, flags=re.S):
            lab = re.search(r"\\label\{([^}]*)\}", blk)
            if kind == "figure":
                fn += 1
                n = fn
            else:
                tn += 1
                n = tn
            if lab:
                self.labels[lab.group(1)] = str(n)
        title = re.search(r"\\title\{(.*?)\}", tex, flags=re.S).group(1)
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(" ".join(title.split()))
        r.bold, r.font.size = True, Pt(14)
        for line, size, it in [("Odela Jyothika", 11, False),
                               ("Chaitanya Bharathi Institute of Technology, Hyderabad, India", 9, False),
                               ("odelajyothika57@gmail.com", 9, True)]:
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(line)
            r.font.size, r.italic = Pt(size), it
        abstract = re.search(r"\\begin\{abstract\}(.*?)\\keywords\{(.*?)\}\s*\\end\{abstract\}", body, flags=re.S)
        p = self.doc.add_paragraph()
        p.paragraph_format.left_indent = p.paragraph_format.right_indent = Cm(1)
        r = p.add_run("Abstract. ")
        r.bold = True
        self.inline(p, " ".join(abstract.group(1).split()))
        for run in p.runs:
            run.font.size = Pt(9)
        p = self.doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(1)
        r = p.add_run("Keywords: ")
        r.bold, r.font.size = True, Pt(9)
        r = p.add_run(abstract.group(2).strip())
        r.font.size = Pt(9)
        body = body[abstract.end():]
        self.fig_n = self.tab_n = 0
        pat = re.compile(r"\\(section|subsection|subsubsection)\*?\{(.*?)\}|\\begin\{(figure|table)\}(.*?)\\end\{\3\}",
                         flags=re.S)
        pos = 0
        for m in pat.finditer(body):
            for para in re.split(r"\n\s*\n", body[pos:m.start()]):
                self.paragraph(para)
            if m.group(1):
                self.heading(m.group(2).rstrip("."), {"section": 1, "subsection": 2, "subsubsection": 3}[m.group(1)])
            elif m.group(3) == "figure":
                self.figure(m.group(4))
            else:
                self.table(m.group(4))
            pos = m.end()
        for para in re.split(r"\n\s*\n", body[pos:].replace("\\end{document}", "")):
            self.paragraph(para)
        self.heading("References", 3)
        for i, k in enumerate(self.cite_order, 1):
            p = self.doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.6)
            p.paragraph_format.first_line_indent = Cm(-0.6)
            r = p.add_run(f"{i}. {fmt_ref(self.bib[k])}")
            r.font.size = Pt(8.5)
        missing = [k for k in self.cite_order if k not in self.bib]
        if missing:
            sys.exit(f"missing bib entries: {missing}")
        self.doc.save(out)
        print(f"wrote {out} ({len(self.cite_order)} references, {self.fig_n} figures, {self.tab_n} tables)")


if __name__ == "__main__":
    Builder().build(P / "robolog_paper.docx")
