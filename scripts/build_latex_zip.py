#!/usr/bin/env python
"""Bundle the Springer svproc LaTeX sources into paper/robolog_paper_latex.zip (Overleaf-ready).

Contents: robolog_paper.tex, references.bib, generated tables, figure PDFs referenced by the paper,
and the class/bst files from the official Springer package in the repository root.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "paper"
OUT = P / "robolog_paper_latex.zip"
SPRINGER = ROOT / "Springer LaTex+Package.zip"
README = """RoboLog-Agent paper - Springer proceedings (svproc) sources

Compile (TeX Live / MiKTeX / Overleaf with pdfLaTeX):
  pdflatex robolog_paper
  bibtex   robolog_paper
  pdflatex robolog_paper
  pdflatex robolog_paper

tables/*.tex are generated from recorded results by scripts/build_tables.py in
https://github.com/Jyothika458/robolog-agent - do not edit them by hand.
"""


def main():
    tex = (P / "robolog_paper.tex").read_text(encoding="utf-8")
    figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", tex)))
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.txt", README)
        z.write(P / "robolog_paper.tex", "robolog_paper.tex")
        z.write(P / "references.bib", "references.bib")
        for t in sorted((P / "tables").glob("*.tex")):
            z.write(t, f"tables/{t.name}")
        for s in sorted((P / "sections").glob("*.tex")) if (P / "sections").exists() else []:
            z.write(s, f"sections/{s.name}")
        for f in figs:
            z.write(ROOT / "results" / "figures" / f"{f}.pdf", f"figures/{f}.pdf")
        with zipfile.ZipFile(SPRINGER) as sp:
            for name in sp.namelist():
                base = name.rsplit("/", 1)[-1]
                if base in {"svproc.cls", "spmpsci_unsrt.bst", "aliascnt.sty", "remreset.sty"}:
                    z.writestr(base, sp.read(name))
        print("\n".join(sorted(z.namelist())))
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
