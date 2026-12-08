# MortarBench: Evaluating Mortgage Loan Origination Agents

A benchmark for LLM agents on mortgage underwriting. Given a synthetic bank
statement and a ULAD loan application, the agent answers underwriting questions
(e.g. *"What is the total value of the applicant's unsecured loans?"*). The best
closed-source model reaches 77.1% exact match; our CRIT confidence-calibration
method raises this to 80.5%.

## Setup

Requires Python 3.10+.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Add the API keys you plan to use to a `.env` in the repo root:

```bash
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
GEMINI_API_KEY=...
```

LLM calls are cached with `joblib`; set `DISABLE_LLM_CACHE=1` to force fresh samples.

## Rebuilding MortarBench v3

Install the Python dependencies above and a TeX distribution with `latexmk`,
`pdflatex`, BibTeX, and the ACL template's LaTeX dependencies. From the repo
root, with the virtual environment activated, run:

```bash
MPLBACKEND=Agg bash overleaf/compile.sh
python3 paper/get_dataset_stats.py
```

This rebuilds the PDF, main results table, bias and stochasticity appendices,
and generated figures from the saved predictions. It requires no provider
credentials. The dataset statistics script prints the numbers used in Table 1.
The failure-mode table records the authors' manual classifications.

The frozen inputs live in the local, private
`.archive/mortarbench-v3-inputs.tar.gz` bundle. To restore them into a fresh
checkout after copying the bundle and its checksum to `.archive/`, run:

```bash
(cd .archive && sha256sum -c mortarbench-v3-inputs.tar.gz.sha256)
tar -xzf .archive/mortarbench-v3-inputs.tar.gz
```

The bundle contains the official test cases, the names and money-transfer bias
sets, the paper 10/12/13 and bias prediction snapshots, the RAG and failure
analysis results, and the Selling Guide and semantic FAISS index. It is local
to this workspace and excluded from Git. Historical launchers with model and
provider settings are under `.archive/launchers/`. Run them from the repo root
after reviewing their arguments and output paths. Superseded experiments and
demo files are under `.archive/superseded/`, and raw Fairway exports are
under `.archive/restricted/`.

To exercise the generator with the curated questions while preserving the frozen
cases, run `python3 generate_test_cases.py --dataset_path regenerated`. The
saved dataset remains the input for rebuilding the published results.

## Running fresh model evaluations

Run a baseline and a CRIT (`threshold`) evaluation per model:

```bash
python3 eval.py --seed 2 --model_id gpt-5 --model_type baseline  --results_dir main
python3 eval.py --seed 2 --model_id gpt-5 --model_type threshold --confidence_threshold 5 --results_dir main
```

Repeat for `claude-sonnet-4-6` and `gemini-3.1-pro-preview`. Results are written under
`results/main/rephrased_question/<model>/<type>/<timestamp>/`. The commands
above are example live runs. The paper uses multiple seeds, additional models,
and separate threshold, RAG, and bias experiments.

## Running with Inspect AI (Hugging Face: `ManavMunjal/MortarBench`)

Evaluate models directly against `ManavMunjal/MortarBench` using the Inspect AI task in [`inspect_evals/mortarbench/mortarbench.py`](inspect_evals/mortarbench/mortarbench.py):

```bash
# Default two-stage evaluation (Stage 1 reasoning + Stage 2 extraction, excluding PII rows)
inspect eval inspect_evals/mortarbench --model google/gemini-2.5-flash

# Run CRIT confidence-threshold evaluation
inspect eval inspect_evals/mortarbench --model openai/gpt-5 -T method=crit -T confidence_threshold=5

# Single-stage evaluation, domain expertise hint, or answer_type filter
inspect eval inspect_evals/mortarbench --model anthropic/claude-sonnet-4-5 -T two_stage=false -T use_domain_expertise=true -T answer_types=boolean --limit 10

# Inspect interactive evaluation logs
inspect view
```

## Citation

```bibtex
@article{toles2026mortarbench,
  title   = {MortarBench: Evaluating Mortgage Loan Origination Agents},
  author  = {Toles, Matthew and others},
  year    = {2026},
  journal = {arXiv preprint arXiv:2606.19416},
  url     = {https://arxiv.org/abs/2606.19416}
}
```
