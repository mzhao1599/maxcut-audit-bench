#!/usr/bin/env python3
"""Assemble workshop.tex: main.tex's preamble, workshop_body.tex, then the moved tables and main.tex's appendix.

    python paper/build_workshop.py && cd paper && pdflatex workshop && bibtex workshop && pdflatex workshop && pdflatex workshop
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
MOVED = ["tab:hints", "tab:chain3", "tab:tests", "tab:baselines", "tab:taxonomy", "tab:calibrated", "tab:reference"]


def float_env(text, label):
    at = text.index(f"\\label{{{label}}}")
    start = max(text.rfind("\\begin{table}", 0, at), text.rfind("\\begin{figure}", 0, at))
    kind = "table" if text.startswith("\\begin{table}", start) else "figure"
    end = text.index(f"\\end{{{kind}}}", at) + len(f"\\end{{{kind}}}")
    return text[start:end]


def main():
    main_tex = (HERE / "main.tex").read_text()
    preamble = main_tex[:main_tex.index("\\maketitle") + len("\\maketitle")]
    body = (HERE / "workshop_body.tex").read_text()
    appendix = main_tex[main_tex.index("\\section{Deviations from the pre-registered plan}"):]
    tables = "\n\n".join(float_env(main_tex, label) for label in MOVED)
    out = (preamble + "\n\n" + body.rstrip() + "\n\n\\bibliographystyle{plainnat}\n\\bibliography{refs}\n\n\\appendix\n"
           "\\section{Additional tables}\\label{app:tables}\n" + tables + "\n\n" + appendix)
    # references to main-only sections point to the closest workshop section
    out = re.sub(r"\\S\\ref\{sec:setup\}", r"\\S\\ref{sec:env}", out)
    (HERE / "workshop.tex").write_text(out)
    print("wrote workshop.tex")


if __name__ == "__main__":
    main()
