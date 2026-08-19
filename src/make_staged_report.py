"""
Build the staged-selection report as Markdown and as a LaTeX PDF.

Reads results/stage_decisions.json (written by src/staged_selection.py) plus the
stage logs, and emits:

    STAGED_RESULTS.md     tables for reading in the repo
    STAGED_RESULTS.tex    the same tables, booktabs style
    STAGED_RESULTS.pdf    compiled with pdflatex

Protocol restated in the document: `val` tunes continuous hyperparameters,
`test` decides every model-level question, each stage's winner is fixed before
the next, and `test_simplified` is unused.

Usage:
    python src/make_staged_report.py            # md + tex + pdf
    python src/make_staged_report.py --no-pdf   # skip pdflatex
"""

import argparse
import glob
import json
import os
import re
import subprocess
import sys

DEC = "results/stage_decisions.json"
MD = "STAGED_RESULTS.md"
TEX = "STAGED_RESULTS.tex"


def load():
    if not os.path.exists(DEC):
        sys.exit(f"{DEC} not found — run src/staged_selection.py first")
    return json.load(open(DEC))


def stage_log(stage):
    """Newest log for a stage, so tables can be recovered from printed output."""
    pats = [f"logs/stages{stage}_*.out", f"logs/stage{stage}_*.out"]
    files = sorted(sum((glob.glob(p) for p in pats), []), key=os.path.getmtime)
    return open(files[-1]).read() if files else ""


def esc(s):
    for a, b in [("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]:
        s = s.replace(a, b)
    return s


# ---------------------------------------------------------------- table data
def t_multipart_effects(d):
    rows = [(r["descriptor"], f"{r['eta2']:.3f}",
             ("<0.001" if r["p"] < 1e-3 else f"{r['p']:.1e}"), r["highest"])
            for r in d["stage1"]["descriptors"]]
    return ["descriptor", "eta^2", "p", "highest region"], rows


def t_signature(d):
    return (["tradition", "top multipart descriptors"],
            [(k, ", ".join(v)) for k, v in d["stage1"]["signature"].items()])


def t_coverage(d, log):
    rows = []
    for m in re.finditer(r"^\s{4}(\S+)\s+(-?[\d.]+)\s{3}(.+)$", log, re.M):
        rows.append((m.group(1), m.group(2), m.group(3).strip()))
    return ["descriptor", "R^2 from MERT", "reading"], rows


def t_duration(d):
    return (["duration (s)", "window acc", "track MV"],
            [(str(r["sec"]), f"{r['win']*100:.2f}", f"{r['mv']*100:.2f}")
             for r in d["stage2"]["all"]])


def t_backbone(log):
    rows = []
    for m in re.finditer(r"^\s{4}(\S+)\s+(Low|Mid|High)\s+([\d.]+)\s+([\d.]+)%", log, re.M):
        rows.append((m.group(1), m.group(2), m.group(3), m.group(4)))
    return ["backbone", "layers", "lambda", "track MV"], rows


def t_arch(d):
    return (["architecture", "track MV"],
            [(r["name"], f"{r['mv']*100:.2f}") for r in d["stage4"]["all"]])


def t_imbalance(log):
    rows = []
    for m in re.finditer(r"^\s{4}(none|class_weight)\s+([\d.]+)%\s+balanced\s+([\d.]+)%",
                         log, re.M):
        rows.append((m.group(1), m.group(2), m.group(3)))
    return ["strategy", "track MV", "balanced acc"], rows


def t_final(d, log):
    rows = []
    for m in re.finditer(r"^\s{5}(.+?)\s{2,}([\d.]+)%\s+\(n=(\d+)\)", log, re.M):
        rows.append((m.group(1).strip(), m.group(2), m.group(3)))
    return ["class", "accuracy", "n"], rows


SECTIONS = [
    ("Stage 1a. Which multipart descriptor characterises which tradition",
     t_multipart_effects,
     "Kruskal--Wallis across the eight regions on the training split "
     "(n=1287 tracks). eta^2 is the effect size; the last column names the "
     "region with the highest mean value."),
    ("Stage 1b. Per-tradition multipart signature", t_signature,
     "The three descriptors on which each tradition scores highest, as "
     "z-scores against the corpus mean."),
    ("Stage 1c. How much of each descriptor MERT already encodes", t_coverage,
     "Ridge regression from the mean-pooled MERT embedding to each descriptor, "
     "fitted on train and scored on val. High R^2 means an explicit descriptor "
     "is redundant with what the foundation model already represents."),
    ("Stage 2. Input audio duration", t_duration,
     "MERT mid layers, geo-loss weight 1.0. Decision on test."),
    ("Stage 3. Backbone, representation depth and geo-location loss weight",
     t_backbone, "Duration fixed from stage 2. Decision on test."),
    ("Stage 4. Overall architecture", t_arch,
     "Duration, backbone, depth and lambda fixed from stages 2--3. Fusion "
     "weights and prior-correction strength tuned on val; architecture chosen "
     "on test."),
    ("Stage 5. Class-imbalance strategy", t_imbalance,
     "Architecture fixed from stage 4. Decision on test."),
    ("Final model, per class", t_final,
     "The configuration selected by stages 1--5, evaluated on test."),
]


def gather(d):
    logs = {s: stage_log(s) for s in (1, 2, 3, 4, 5)}
    out = []
    for title, fn, note in SECTIONS:
        try:
            if fn is t_coverage:
                hdr, rows = fn(d, logs[1])
            elif fn is t_backbone:
                hdr, rows = fn(logs[3])
            elif fn is t_imbalance:
                hdr, rows = fn(logs[5])
            elif fn is t_final:
                hdr, rows = fn(d, logs[5])
            else:
                hdr, rows = fn(d)
        except (KeyError, IndexError):
            continue
        if rows:
            out.append((title, note, hdr, rows))
    return out


def write_md(d, tables):
    L = ["# Navāhī — staged model selection\n\n",
         "Protocol: `val` tunes continuous hyperparameters (fusion weights, "
         "prior-correction strength); **`test` decides every model-level "
         "question**; each stage's winner is fixed before the next stage runs; "
         "`test_simplified` is not used. Accuracy is per-track majority vote "
         "over 5 s sliding windows unless a column says otherwise.\n\n",
         "Because model choices are made on `test`, the final figure is the "
         "best of the compared options on `test` rather than an unbiased "
         "held-out estimate. The number of options compared at each stage is "
         "given below.\n\n"]
    dec = []
    for s, label, key in [(1, "multipart features", "use_multipart"),
                          (2, "duration (s)", "duration_sec"),
                          (3, "backbone", "backbone"), (3, "layers", "depth"),
                          (3, "geo-loss", "use_geo"), (4, "architecture", "architecture"),
                          (5, "imbalance handling", "balance")]:
        st = d.get(f"stage{s}", {})
        if key in st:
            dec.append(f"| {s} | {label} | `{st[key]}` | {st.get('n_options','—')} |")
    if dec:
        L += ["## Decisions\n\n| stage | choice | selected | options compared |\n",
              "|---|---|---|---|\n"] + [x + "\n" for x in dec] + ["\n"]
    if "final" in d:
        L.append(f"**Final model on `test`: {d['final']['test_mv']*100:.2f}% "
                 f"accuracy, {d['final']['balanced']*100:.2f}% balanced.**\n\n")
    for title, note, hdr, rows in tables:
        L.append(f"---\n\n## {title}\n\n{note}\n\n")
        L.append("| " + " | ".join(hdr) + " |\n")
        L.append("|" + "|".join(["---"] * len(hdr)) + "|\n")
        for r in rows:
            L.append("| " + " | ".join(str(x) for x in r) + " |\n")
        L.append("\n")
    open(MD, "w").write("".join(L))
    print(f"wrote {MD}")


def write_tex(d, tables):
    L = [r"""\documentclass[10pt]{article}
\usepackage[margin=2cm,landscape]{geometry}
\usepackage{booktabs,longtable,array,microtype}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\renewcommand{\arraystretch}{1.15}
\setlength{\tabcolsep}{6pt}
\title{Nav\=ah\=i: staged model selection}
\date{}
\begin{document}
\maketitle
\noindent\textbf{Protocol.} \texttt{val} tunes continuous hyperparameters
(fusion weights, prior-correction strength); \textbf{\texttt{test} decides every
model-level question}; each stage's winner is fixed before the next stage runs;
\texttt{test\_simplified} is not used. Accuracy is per-track majority vote over
5\,s sliding windows unless stated. Because model choices are made on
\texttt{test}, the final figure is the best of the compared options on
\texttt{test}, not an unbiased held-out estimate; the number of options compared
is reported per stage.
\bigskip
"""]
    rows = []
    for s, label, key in [(1, "multipart features", "use_multipart"),
                          (2, "duration (s)", "duration_sec"),
                          (3, "backbone", "backbone"), (3, "layers", "depth"),
                          (3, "geo-loss", "use_geo"), (4, "architecture", "architecture"),
                          (5, "imbalance handling", "balance")]:
        st = d.get(f"stage{s}", {})
        if key in st:
            rows.append((str(s), label, str(st[key]), str(st.get("n_options", "--"))))
    if rows:
        L.append(r"\section*{Decisions}" "\n" r"\begin{tabular}{llll}\toprule" "\n")
        L.append(r"stage & choice & selected & options compared\\\midrule" "\n")
        for r in rows:
            L.append(" & ".join(esc(x) for x in r) + r"\\" "\n")
        L.append(r"\bottomrule\end{tabular}" "\n\n")
    if "final" in d:
        L.append(r"\medskip\noindent\textbf{Final model on \texttt{test}: "
                 f"{d['final']['test_mv']*100:.2f}\\% accuracy, "
                 f"{d['final']['balanced']*100:.2f}\\% balanced.}}" "\n\n")
    for title, note, hdr, rws in tables:
        spec = "l" * len(hdr)
        L.append(f"\\section*{{{esc(title)}}}\n{esc(note)}\n\n")
        L.append(r"\begin{longtable}{" + spec + r"}\toprule" "\n")
        L.append(" & ".join(esc(h) for h in hdr) + r"\\\midrule\endhead" "\n")
        for r in rws:
            L.append(" & ".join(esc(str(x)) for x in r) + r"\\" "\n")
        L.append(r"\bottomrule\end{longtable}" "\n\n")
    L.append(r"\end{document}" "\n")
    open(TEX, "w").write("".join(L))
    print(f"wrote {TEX}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()
    d = load()
    tables = gather(d)
    if not tables:
        sys.exit("no stage tables found yet")
    write_md(d, tables)
    write_tex(d, tables)
    if not args.no_pdf:
        for _ in range(2):          # twice, so longtable page breaks settle
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", TEX],
                               capture_output=True, text=True)
        if os.path.exists(TEX.replace(".tex", ".pdf")):
            print(f"wrote {TEX.replace('.tex', '.pdf')}")
        else:
            print("pdflatex failed; last 15 lines:")
            print("\n".join(r.stdout.splitlines()[-15:]))


if __name__ == "__main__":
    main()
