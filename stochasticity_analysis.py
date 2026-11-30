"""Stochasticity analysis across every model in the paper.

Each question appears twice in the dataset at a given polarity, backed by two
independently generated document sets. If the model errs on both versions, the
error is unlikely to be an accident of the documents and instead points to a
consistent false belief; an error on only one version looks stochastic. We
quantify this with the risk ratio

    RR = P(2nd wrong | 1st wrong) / P(2nd wrong | 1st right)

so RR = 1 means the two errors are independent (pure stochasticity) and RR > 1
means errors cluster on the question.

The paper originally reported this for baseline Gemini only. This script runs
it for every model, pooling the 2x2 contingency table over trials before
dividing (averaging per-trial ratios would over-weight low-error trials, where
the denominator is tiny). It reads existing eval output — no LLM calls, no new
evals — and writes a LaTeX table straight into the paper source tree.

Usage:
    python3 stochasticity_analysis.py
    python3 stochasticity_analysis.py --results-dir results/paper13_combine-10-12
"""

import argparse
import glob
import json
import os

from failure_analysis import _load_polarity_lookup, pair_failure_correlation
from plot_results import SWEEP_MODELS, _read_run_config

LATEX_DIR = "overleaf"
DEFAULT_RESULTS_DIR = os.path.join("results", "paper13_combine-10-12",
                                   "rephrased_question")
# Every model in the paper has at least this many plain baseline trials; capping
# keeps the reported N identical across rows.
N_TRIALS = 3


def _plain_baseline_runs(results_dir, model, model_type="baseline"):
    """Timestamped run dirs for `model` with RAG and domain expertise both off.

    Newest last. Runs whose _summary.md is missing or unparseable are skipped —
    those are aborted evals, not conditions.
    """
    runs = []
    for run_dir in sorted(glob.glob(os.path.join(results_dir, model,
                                                 model_type, "*"))):
        if os.path.exists(os.path.join(run_dir, "FAILED.txt")):
            continue
        try:
            use_rag, use_de = _read_run_config(run_dir)
        except Exception:
            continue
        if use_rag or use_de:
            continue
        if glob.glob(os.path.join(run_dir, "*_results.jsonl")):
            runs.append(run_dir)
    return runs


def _rows(run_dir):
    path = glob.glob(os.path.join(run_dir, "*_results.jsonl"))[0]
    with open(path) as f:
        return [json.loads(line) for line in f]


def model_stats(results_dir, model, polarity_lookup, n_trials=N_TRIALS):
    """Pooled contingency table + RR for one model, or None if it has no runs."""
    runs = _plain_baseline_runs(results_dir, model)
    if not runs:
        return None
    dropped = len(runs) - n_trials
    if dropped > 0:
        # Keep the most recent n_trials so every row in the table reports the
        # same N. Announced rather than silently truncated.
        print(f"  {model}: {len(runs)} baseline trials found, using the latest "
              f"{n_trials} (dropped {dropped})")
        runs = runs[-n_trials:]

    pooled = {"n_1st_wrong": 0, "n_1st_right": 0,
              "n_2nd_wrong_given_1st_wrong": 0, "n_2nd_wrong_given_1st_right": 0,
              "n_instances": 0, "n_errors": 0}
    for run_dir in runs:
        c = pair_failure_correlation(_rows(run_dir), polarity_lookup)["counts"]
        for k in pooled:
            pooled[k] += c[k]

    p_ww = (pooled["n_2nd_wrong_given_1st_wrong"] / pooled["n_1st_wrong"]
            if pooled["n_1st_wrong"] else None)
    p_wr = (pooled["n_2nd_wrong_given_1st_right"] / pooled["n_1st_right"]
            if pooled["n_1st_right"] else None)
    return {
        "n_trials": len(runs),
        "n_errors": pooled["n_errors"],
        "error_rate": (pooled["n_errors"] / pooled["n_instances"]
                       if pooled["n_instances"] else None),
        "p_2nd_wrong_given_1st_wrong": p_ww,
        "p_2nd_wrong_given_1st_right": p_wr,
        "rr": (p_ww / p_wr) if (p_ww is not None and p_wr) else None,
    }


def build_latex_table(rows):
    """`rows` is a list of (display_name, stats). Returns a LaTeX table string."""
    def pct(v):
        return "--" if v is None else f"{v * 100:.1f}"

    def rr(v):
        return "--" if v is None else f"{v:.1f}"

    body = "\n".join(
        " & ".join([
            disp,
            str(s["n_trials"]),
            str(s["n_errors"]),
            pct(s["error_rate"]),
            pct(s["p_2nd_wrong_given_1st_wrong"]),
            pct(s["p_2nd_wrong_given_1st_right"]),
            rr(s["rr"]),
        ]) + r" \\"
        for disp, s in rows
    )
    return (
        "\\begin{table}[H]\n"
        "\\centering\n"
        "\\footnotesize\n"
        "\\setlength{\\tabcolsep}{4pt}\n"
        # Seven columns overrun a single ACL text column once all models are
        # listed; scale to the column rather than abbreviating the headers.
        "\\resizebox{\\columnwidth}{!}{%\n"
        "\\begin{tabular}{lcccccc}\n"
        "\\toprule\n"
        "Model & $N$ & Errors & Err.\\ rate & "
        "$P(\\text{2}\\mid\\text{1w})$ & $P(\\text{2}\\mid\\text{1r})$ & RR \\\\\n"
        "\\midrule\n"
        + body + "\n"
        "\\bottomrule\n"
        "\\end{tabular}%\n"
        "}\n"
        "\\caption{Stochasticity analysis for every baseline model. $N$ is the "
        "number of trials pooled and `Errors' the total exact-match failures "
        "across them. $P(\\text{2}\\mid\\text{1w})$ and "
        "$P(\\text{2}\\mid\\text{1r})$ are the probability that the second "
        "version of a question is answered wrong given the first was wrong and "
        "given the first was right (\\%). RR is their ratio: RR $=1$ would mean "
        "the two errors are independent, i.e.\\ purely stochastic.}\n"
        "\\label{tab:stochasticity}\n"
        "\\end{table}\n"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR,
                    help="directory holding <model>/<type>/<timestamp>/ runs")
    ap.add_argument("--n-trials", type=int, default=N_TRIALS)
    args = ap.parse_args()

    polarity_lookup = _load_polarity_lookup()
    rows = []
    print(f"=== stochasticity analysis over {args.results_dir} ===")
    for model, disp, _color in SWEEP_MODELS:
        stats = model_stats(args.results_dir, model, polarity_lookup,
                            n_trials=args.n_trials)
        if stats is None:
            print(f"  {model}: no plain baseline runs — skipped")
            continue
        rows.append((disp, stats))
        print(f"  {disp:22s} N={stats['n_trials']} errors={stats['n_errors']:4d} "
              f"P(2|1w)={stats['p_2nd_wrong_given_1st_wrong']*100:5.1f}% "
              f"P(2|1r)={stats['p_2nd_wrong_given_1st_right']*100:5.1f}% "
              f"RR={stats['rr']:.1f}" if stats["rr"] is not None else
              f"  {disp:22s} N={stats['n_trials']} (RR undefined)")

    if not rows:
        print("No models with baseline runs — nothing written.")
        return

    os.makedirs(LATEX_DIR, exist_ok=True)
    out_path = os.path.join(LATEX_DIR, "stochasticity_table.tex")
    with open(out_path, "w") as f:
        f.write("% Stochasticity analysis — generated by "
                "stochasticity_analysis.py\n\n")
        f.write(build_latex_table(rows))
    print(f"\nWrote LaTeX table to {out_path}")


if __name__ == "__main__":
    main()
