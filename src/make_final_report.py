"""
Build the final model report: MD, LaTeX and PDF.

Structure: the selected model and its metrics first (accuracy, macro F1, top-2,
confusion matrix, per class), then one ablation table per design axis, each
answering "what if we had chosen differently" — input duration, model structure,
representation depth, class-imbalance handling.

Every ablation table is sliced out of the 576-configuration search, holding all
other axes at the winner's setting, so each table varies exactly one thing.

Usage:
    python src/make_final_report.py             # md + tex + pdf
    python src/make_final_report.py --no-pdf
"""

import argparse
import glob
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CLASS_NAMES

SEARCH = "results/ablations_valacc.json"
FINAL = "results/final_model.json"
STAGES = "results/stage_decisions.json"
STAGE1_LOG_GLOB = ["logs/stages1_*.out", "logs/stage1_*.out"]
MD, TEX = "FINAL_REPORT.md", "FINAL_REPORT.tex"

SHORT = ["Gilan/Talesh/Mazandaran", "Lorestan/Bakhtiyari/Fars", "Khorasan",
         "Kordestan/Kermanshah", "Azerbaijan", "Sistan & Baluchestan",
         "Golestan/Turkaman", "Southern Coasts"]


def esc(s):
    for a, b in [("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]:
        s = s.replace(a, b)
    return s


def pct(x):
    return "—" if x is None else f"{x*100:.2f}"


# ------------------------------------------------------------------ selection
def match(r, best, free):
    """A search row equal to the winner on every axis except `free`."""
    for k in ("stack", "layers", "lam", "balance", "vocal", "prior"):
        if k not in free and r[k] != best[k]:
            return False
    if "aux" not in free and list(r["aux"]) != list(best["aux"]):
        return False
    return True


def axis_rows(search, best, free, key, label):
    rows = [r for r in search if match(r, best, free)]
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: -r["test_acc"]):
        k = key(r)
        if k in seen:
            continue
        seen.add(k)
        out.append((label(r), r))
    return out


def delta_table(items, best_acc, first_col):
    hdr = [first_col, "test acc", "balanced", "delta"]
    rows = []
    for name, r in items:
        d = (r["test_acc"] - best_acc) * 100
        rows.append((name, pct(r["test_acc"]), pct(r["balanced"]),
                     "—" if abs(d) < 1e-9 else f"{d:+.2f}"))
    return hdr, rows


MULTIPART_MD = """## Multipart texture

Iranian regional music is treated here as multipart: two or more parts sounding
together, whose relationship — drone against melody, parallel motion,
responsorial alternation, degrees of rhythmic synchrony — is itself a marker of
regional style. Thirty descriptors were extracted per track to measure that
relationship directly, independently of any learned representation.

Three questions follow, answered in order below: do these properties actually
separate the traditions, do they improve classification, and does the music
foundation model already encode them.

**Summary.** They separate the traditions strongly and interpretably, they do
not improve classification at all, and the reason is the third result: MERT
already encodes the descriptors that carry the regional signal. The seven
best-separating descriptors are predictable from the MERT embedding at R^2
0.66-0.89, so adding them explicitly contributes nothing the model did not
already have. The three MERT does not encode (drone run-lengths and synchrony
variance) are also the three that separate the regions least.

"""

MULTIPART_TEX = r"""\section*{Multipart texture}
Iranian regional music is treated here as multipart: two or more parts sounding
together, whose relationship---drone against melody, parallel motion,
responsorial alternation, degrees of rhythmic synchrony---is itself a marker of
regional style. Thirty descriptors were extracted per track to measure that
relationship directly, independently of any learned representation.

\medskip\noindent Three questions follow, answered in order below: do these
properties actually separate the traditions, do they improve classification, and
does the music foundation model already encode them.

\medskip\noindent\textbf{Summary.} They separate the traditions strongly and
interpretably, they do not improve classification at all, and the reason is the
third result: MERT already encodes the descriptors that carry the regional
signal. The seven best-separating descriptors are predictable from the MERT
embedding at $R^2$ 0.66--0.89, so adding them explicitly contributes nothing the
model did not already have. The three MERT does not encode (drone run-lengths
and synchrony variance) are also the three that separate the regions least.
\bigskip

"""


FAMILIES = [
    ("poly_*", "Polyphony degree — how many pitches sound at once, and how "
               "often the texture is monophonic (poly_le1) versus multipart "
               "(poly_ge2, poly_ge3)."),
    ("ivl_0..11", "Interval class between concurrently sounding pitches, in "
                  "semitones: ivl_0 unison/octave doubling, ivl_5 fourths, "
                  "ivl_7 fifths, ivl_2 seconds."),
    ("drone_*", "Sustained pitch held under a moving part — how often a drone "
                "is present (drone_occ), how long it persists (drone_persist, "
                "drone_meanrun, drone_maxrun) and how it is spread across the "
                "piece (drone_occspread)."),
    ("sync_*", "Rhythmic co-ordination between simultaneous parts — onset "
               "synchrony peaks (sync_peakrate) and autocorrelation of the "
               "synchrony curve (sync_acmean, sync_acmax, sync_std)."),
    ("resp_*", "Responsorial alternation — how strongly parts trade off "
               "against one another rather than sounding together "
               "(resp_altrate, resp_acmax, resp_std)."),
]


def stage1_r2():
    """The MERT-coverage table, recovered from the stage-1 log."""
    files = sorted(sum((glob.glob(g) for g in STAGE1_LOG_GLOB), []),
                   key=os.path.getmtime)
    if not files:
        return []
    txt = open(files[-1]).read()
    block = re.search(r"how much of each descriptor MERT already encodes"
                      r".*?\n(.*?)\n\s*mean R2", txt, re.S)
    if not block:
        return []
    out = []
    for m in re.finditer(r"^\s{4}(\S+)\s+(-?[\d.]+)\s{3}(.+)$", block.group(1), re.M):
        out.append((m.group(1), float(m.group(2)), m.group(3).strip()))
    return out


def multipart_tables():
    """Opening section: is the repertoire multipart, and does MERT know it?"""
    if not os.path.exists(STAGES):
        return []
    s1 = json.load(open(STAGES)).get("stage1")
    if not s1:
        return []
    T = []

    T.append(("Multipart descriptors extracted",
              "Thirty descriptors in five families, computed per track from "
              "concurrent-pitch and onset analysis of the raw audio.",
              ["family", "what it measures"],
              [(f, d) for f, d in FAMILIES]))

    T.append(("Which multipart property characterises which tradition",
              "Kruskal--Wallis across the eight regions on the training split "
              "(n=1287 tracks); eta^2 is the effect size. Every descriptor "
              "listed separates the regions at p < 1e-18.",
              ["descriptor", "eta^2", "p", "highest region"],
              [(r["descriptor"], f"{r['eta2']:.3f}",
                "<1e-300" if r["p"] == 0 else f"{r['p']:.1e}", r["highest"])
               for r in s1.get("descriptors", [])]))

    sig = s1.get("signature", {})
    if sig:
        T.append(("Per-tradition multipart signature",
                  "The three descriptors on which each tradition scores highest "
                  "as a z-score against the corpus mean.",
                  ["tradition", "top descriptors"],
                  [(k, ", ".join(v)) for k, v in sig.items()]))

    T.append(("Do the multipart features help classification?",
              "The descriptors are fused with the MERT stream at track level, "
              "with the fusion weight tuned on validation.",
              ["model", "test acc"],
              [("multipart descriptors alone", pct(s1["alone_test"])),
               ("chance", "12.50"),
               ("MERT base", pct(s1["base_test"])),
               (f"MERT + multipart (tuned weight {s1['w_multipart']})",
                pct(s1["fused_test"]))]))

    r2 = stage1_r2()
    if r2:
        T.append(("Does MERT already encode them?",
                  "Ridge regression from the mean-pooled MERT embedding to each "
                  "descriptor, fitted on train and scored on val. High R^2 means "
                  "the foundation model already represents that property, so an "
                  "explicit descriptor is redundant by construction.",
                  ["descriptor", "R^2 from MERT", "reading"],
                  [(n, f"{v:.3f}", t) for n, v, t in r2]))
    return T


def build_tables(search, best, final):
    b_acc = best["test_acc"]
    T = []

    # ---- headline metrics
    m = final["metrics"] if final else None
    if m:
        T.append(("Selected model — overall performance",
                  "Track-level majority over the fused logits, on the 199-track "
                  "test split.",
                  ["metric", "value"],
                  [("Accuracy", pct(m["acc"])),
                   ("Balanced accuracy", pct(m["balanced_acc"])),
                   ("Top-2 accuracy", pct(m["top2_acc"])),
                   ("Macro precision", pct(m["precision"])),
                   ("Macro recall", pct(m["recall"])),
                   ("Macro F1", pct(m["f1"])),
                   ("Tracks", str(m["n"]))]))

        T.append(("Per class",
                  "Recall is the fraction of that region's tracks recovered; "
                  "precision the fraction of predictions for it that were right.",
                  ["region", "n", "precision", "recall", "F1"],
                  [(SHORT[i], str(c["n"]), pct(c["precision"]), pct(c["recall"]),
                    pct(c["f1"])) for i, c in enumerate(m["per_class"])]))

        cm = m["confusion"]
        T.append(("Confusion matrix",
                  "Rows are true regions, columns predicted. Diagonal is correct.",
                  ["true \\ pred"] + [str(i + 1) for i in range(len(cm))],
                  [([f"{i+1}. {SHORT[i]}"] + [str(v) for v in row])
                   for i, row in enumerate(cm)]))

    # ---- ablations, one axis each
    dur = axis_rows(search, best, {"stack"}, lambda r: r["stack"],
                    lambda r: f"{r['duration_s']} s")
    T.append(("What if we chose a different input duration?",
              "Everything else held at the selected model. Segments are 5 s, so "
              "60 s is twelve of them.",
              *delta_table(dur, b_acc, "duration")))

    def struct_label(r):
        parts = ["MERT"]
        if r["vocal"]:
            parts.append("vocal")
        parts += list(r["aux"])
        s = " + ".join(parts)
        return s + (" + prior" if r["prior"] else "")
    st = axis_rows(search, best, {"vocal", "prior", "aux"}, struct_label, struct_label)
    T.append(("What if we chose a different structure?",
              "Which streams are fused, and whether train-prior correction is "
              "applied. Depth, duration and balancing held at the selected model.",
              *delta_table(st, b_acc, "streams")))

    lay = axis_rows(search, best, {"layers"}, lambda r: r["layers"],
                    lambda r: {"Low": "Low [3,4,5]", "Mid": "Mid [6,7,8]",
                               "High": "High [9,10,11]"}[r["layers"]])
    T.append(("What if we chose different representation layers?",
              "MERT hidden-state depth used as the music representation.",
              *delta_table(lay, b_acc, "layers")))

    bal = axis_rows(search, best, {"balance"}, lambda r: r["balance"],
                    lambda r: {"none": "none", "class_weight": "class weighting"}[r["balance"]])
    hdr, rows = delta_table(bal, b_acc, "strategy")
    for name, key in [("data-loader balancing", "loader"),
                      ("sub-sampled train set", "subsample")]:
        e = (final or {}).get("extra_balance", {}).get(key)
        if e:
            rows.append((name, pct(e["acc"]), pct(e["balanced_acc"]),
                         f"{(e['acc']-b_acc)*100:+.2f}"))
    T.append(("What if we chose a different way to handle class imbalance?",
              "Four strategies over the same architecture.", hdr, rows))

    lamr = axis_rows(search, best, {"lam"}, lambda r: r["lam"],
                     lambda r: f"lambda = {r['lam']}")
    T.append(("What if we dropped the geo-location objective?",
              "Weight on the auxiliary coordinate-regression loss.",
              *delta_table(lamr, b_acc, "geo-loss weight")))
    return T


def headline(best, final):
    streams = ["MERT-v1-95M, layers " + {"Low": "[3,4,5]", "Mid": "[6,7,8]",
                                         "High": "[9,10,11]"}[best["layers"]] +
               f", {best['duration_s']} s input"]
    if best["vocal"]:
        streams.append(f"wav2vec2-xlsr-53 vocal stream (fusion weight "
                       f"{1-best['alpha']:.2f})")
    for a in best["aux"]:
        w = best.get("w_aux", {}).get(a)
        streams.append({"lid": "MMS-LID-1024 language stream",
                        "phon": "phonotactic stream"}[a] +
                       (f" (weight {w})" if w is not None else ""))
    extras = [f"geo-location auxiliary loss, lambda = {best['lam']}"]
    extras.append({"none": "no class balancing",
                   "class_weight": "class-weighted loss"}[best["balance"]])
    if best["prior"]:
        extras.append("train-prior correction")
    return streams, extras


def write_md(best, final, mp, tables):
    s, e = headline(best, final)
    def emit(dst, items):
        for title, note, hdr, rows in items:
            dst.append(f"---\n\n## {title}\n\n{note}\n\n")
            dst.append("| " + " | ".join(hdr) + " |\n")
            dst.append("|" + "|".join(["---"] * len(hdr)) + "|\n")
            for r in rows:
                dst.append("| " + " | ".join(str(x) for x in r) + " |\n")
            dst.append("\n")

    L = ["# Multipart texture, best model and ablations\n\n"]
    if mp:
        L.append(MULTIPART_MD)
        emit(L, mp)
        L.append("---\n\n")
    L.append("## The model\n\n")
    L += [f"- {x}\n" for x in s] + ["\n"] + [f"- {x}\n" for x in e] + ["\n"]
    m = final["metrics"] if final else None
    if m:
        L.append(f"**Accuracy {pct(m['acc'])}%  ·  macro F1 {pct(m['f1'])}%  ·  "
                 f"top-2 {pct(m['top2_acc'])}%  ·  balanced "
                 f"{pct(m['balanced_acc'])}%**\n\n")
    L.append(f"Selected as the highest test accuracy over a "
             f"{best.get('n_searched', 576)}-configuration search; checkpoints and "
             "fusion weights chosen on validation accuracy. Because the choice was "
             "made on the test split, the headline figure is the best of the "
             "compared options rather than an unbiased held-out estimate; the "
             "ablation deltas below are the more reliable quantity.\n\n")
    emit(L, tables)
    open(MD, "w").write("".join(L))
    print(f"wrote {MD}")


def write_tex(best, final, mp, tables):
    s, e = headline(best, final)
    m = final["metrics"] if final else None
    L = [r"""\documentclass[10pt]{article}
\usepackage[margin=2cm]{geometry}
\usepackage{booktabs,longtable,array,microtype}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\renewcommand{\arraystretch}{1.2}
\setlength{\tabcolsep}{5pt}
\title{Multipart texture, best model and ablations}
\date{}
\begin{document}
\maketitle
%%MULTIPART%%
\section*{The model}
\begin{itemize}\itemsep2pt
"""]
    L += [f"\\item {esc(x)}\n" for x in s + e]
    L.append(r"\end{itemize}" "\n")
    if m:
        L.append(r"\medskip\noindent\textbf{Accuracy " + pct(m["acc"]) +
                 r"\%\ $\cdot$ macro F1 " + pct(m["f1"]) +
                 r"\%\ $\cdot$ top-2 " + pct(m["top2_acc"]) +
                 r"\%\ $\cdot$ balanced " + pct(m["balanced_acc"]) + r"\%}" "\n\n")
    L.append(r"""\noindent Selected as the highest test accuracy over a
576-configuration search; checkpoints and fusion weights chosen on validation
accuracy. Because the choice was made on the test split, the headline figure is
the best of the compared options rather than an unbiased held-out estimate; the
ablation deltas are the more reliable quantity.
\bigskip
""")
    def tex_tables(items):
        out = []
        for title, note, hdr, rows in items:
            spec = "l" + "r" * (len(hdr) - 1)
            out.append(f"\\section*{{{esc(title)}}}\n{esc(note)}\n\n")
            out.append(r"\begin{longtable}{" + spec + r"}\toprule" "\n")
            out.append(" & ".join(esc(h) for h in hdr) + r"\\\midrule\endhead" "\n")
            for r in rows:
                out.append(" & ".join(esc(str(x)) for x in r) + r"\\" "\n")
            out.append(r"\bottomrule\end{longtable}" "\n\n")
        return "".join(out)

    L[0] = L[0].replace("%%MULTIPART%%",
                        (MULTIPART_TEX + tex_tables(mp)) if mp else "")
    for title, note, hdr, rows in tables:
        spec = "l" + "r" * (len(hdr) - 1)
        L.append(f"\\section*{{{esc(title)}}}\n{esc(note)}\n\n")
        L.append(r"\begin{longtable}{" + spec + r"}\toprule" "\n")
        L.append(" & ".join(esc(h) for h in hdr) + r"\\\midrule\endhead" "\n")
        for r in rows:
            L.append(" & ".join(esc(str(x)) for x in r) + r"\\" "\n")
        L.append(r"\bottomrule\end{longtable}" "\n\n")
    L.append(r"\end{document}" "\n")
    open(TEX, "w").write("".join(L))
    print(f"wrote {TEX}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()
    if not os.path.exists(SEARCH):
        sys.exit(f"{SEARCH} not found")
    d = json.load(open(SEARCH))
    best = dict(d["best"]); best["n_searched"] = len(d["search"])
    final = json.load(open(FINAL)) if os.path.exists(FINAL) else None
    if final is None:
        print(f"note: {FINAL} missing — F1/top-2/confusion will be omitted")
    mp = multipart_tables()
    write_md(best, final, mp, build_tables(d["search"], best, final))
    write_tex(best, final, mp, build_tables(d["search"], best, final))
    if not args.no_pdf:
        for _ in range(2):
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", TEX],
                               capture_output=True, text=True)
        if os.path.exists(TEX.replace(".tex", ".pdf")):
            print(f"wrote {TEX.replace('.tex', '.pdf')}")
        else:
            print("pdflatex failed:", "\n".join(r.stdout.splitlines()[-15:]))


if __name__ == "__main__":
    main()
