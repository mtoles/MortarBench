#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Standard way to update the paper after changing the pipeline.
#
# Regenerates every procedurally-produced figure/table that the LaTeX source
# consumes, then rebuilds acl_latex.pdf. Hand-made assets (main.png,
# dataset.png, pipeline_diagram.png, Reflection_Agent.png) are untouched.
#
# What gets regenerated:
#   plot_results.py   -> overleaf/figs/table2_eval_combined.tex   (\input, main table)
#                        overleaf/figs/fp_vs_fn.png               (\includegraphics)
#                        overleaf/figs/eval_mt_*.png, score_vs_gt_txn_count.png
#   bias_analysis.py  -> overleaf/figs/bias_foreign_plot.png      (\includegraphics)
#                        overleaf/figs/bias_money_transfer_*.png  (\includegraphics)
#                        overleaf/figs/bias_savings_*.png
#                        overleaf/bias_tables.tex                 (\input, appendix)
#                        overleaf/bias_tables_savings.tex         (not \input'd —
#                        the savings study is not in the paper)
#   stochasticity_analysis.py
#                     -> overleaf/stochasticity_table.tex         (\input, appendix)
#
# Usage:
#   bash overleaf/compile.sh                      # regenerate everything, then compile
#   bash overleaf/compile.sh --no-regen           # compile only (fast, ~20s)
#   bash overleaf/compile.sh --no-bias            # skip bias_analysis.py (the slow one)
#   bash overleaf/compile.sh --no-latex           # regenerate assets, don't compile
#   bash overleaf/compile.sh --clean              # latexmk -C first (full rebuild)
#   bash overleaf/compile.sh --results-dir paper11
#
# The default results snapshot is the one used for MortarBench v3.
# --results-dir overrides the Table 2 input. Runtime is dominated by the clustered
# permutation tests in write_combined_table2 (20k perms x 7 models, ~4 min).
# ---------------------------------------------------------------------------
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LATEX_DIR="$REPO_ROOT/overleaf"
MAIN=acl_latex

DO_REGEN=1
DO_BIAS=1
DO_LATEX=1
DO_CLEAN=0
RESULTS_DIR=paper13_combine-10-12

while [ $# -gt 0 ]; do
    case "$1" in
        --no-regen)     DO_REGEN=0 ;;
        --no-bias)      DO_BIAS=0 ;;
        --no-latex)     DO_LATEX=0 ;;
        --clean)        DO_CLEAN=1 ;;
        --results-dir)  RESULTS_DIR="$2"; shift ;;
        -h|--help)      sed -n '2,30p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *)              echo "unknown flag: $1" >&2; exit 2 ;;
    esac
    shift
done

# Both scripts resolve results/ and overleaf/ relative to the CWD.
cd "$REPO_ROOT" || exit 1

fail() { echo "!!! $1 failed — paper NOT updated" >&2; exit 1; }

if [ "$DO_REGEN" = 1 ]; then
    echo "=== regenerating eval figures + Table 2 (plot_results.py) ==="
    python3 plot_results.py --results-dir "$RESULTS_DIR" || fail plot_results.py

    echo "=== regenerating stochasticity table (stochasticity_analysis.py) ==="
    python3 stochasticity_analysis.py || fail stochasticity_analysis.py

    if [ "$DO_BIAS" = 1 ]; then
        echo "=== regenerating bias figures + tables (bias_analysis.py) ==="
        python3 bias_analysis.py || fail bias_analysis.py
    else
        echo "=== --no-bias — skipping bias_analysis.py ==="
    fi
else
    echo "=== --no-regen — using existing figures/tables ==="
fi

if [ "$DO_LATEX" = 0 ]; then
    echo "=== --no-latex — assets regenerated, skipping compile ==="
    exit 0
fi

cd "$LATEX_DIR" || exit 1

if [ "$DO_CLEAN" = 1 ]; then
    echo "=== latexmk -C (clean) ==="
    latexmk -C "$MAIN" >/dev/null 2>&1
fi

# -pdf: pdflatex route. -bibtex: acl_natbib.bst + custom.bib. -f: keep going
# through non-fatal errors so the log is worth reading. Full output goes to
# acl_latex.log; only the tail is echoed on failure.
echo "=== latexmk -pdf $MAIN ==="
if latexmk -pdf -bibtex -interaction=nonstopmode -halt-on-error "$MAIN" > /tmp/compile_latexmk.out 2>&1; then
    echo "=== OK: $LATEX_DIR/$MAIN.pdf ==="
    grep -E "^(Output written|LaTeX Warning: There were undefined references|LaTeX Warning: Label\(s\) may have changed)" \
        /tmp/compile_latexmk.out | sort -u
else
    echo "!!! latexmk failed — last 40 lines:" >&2
    tail -40 /tmp/compile_latexmk.out >&2
    echo "!!! full log: $LATEX_DIR/$MAIN.log" >&2
    exit 1
fi
