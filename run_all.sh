#!/usr/bin/env bash
# Reproduce every number, table and figure of the paper.
# Usage: bash run_all.sh            (pilot, main experiment, simulation, figures, paper)
#        bash run_all.sh --with-v1  (also re-run the archived protocol version 1)
set -euo pipefail
cd "$(dirname "$0")"

PY=.venv/bin/python
if [ ! -x "$PY" ]; then
  python3 -m venv .venv
  .venv/bin/pip install -q -r requirements.txt
fi

# 1. data: UCI Bike Sharing (CC BY 4.0), verified by checksum
mkdir -p data/raw
if [ ! -f data/raw/hour.csv ]; then
  curl -sL -o data/raw/bike.zip https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip
  (cd data/raw && python3 -I -c "import zipfile; zipfile.ZipFile('bike.zip').extractall('.')")
fi
echo "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f  data/raw/hour.csv" | sha256sum -c -

# 2. experiment (about 20 min on 16 logical cores; set N_JOBS to change parallelism)
$PY code/01_pilot_and_preregistration.py      # Stage 0: pilot on 2011, baseline rule, MDE, frozen plan
$PY code/02_main_experiment.py                # Stages 1-2: 2012 confirmatory run, controls, leakage probes
$PY code/03_simulation.py                     # Monte Carlo size/power study
$PY code/04_figures.py                        # figures -> paper/figures
if [ "${1:-}" = "--with-v1" ]; then
  $PY code/archive/02_main_experiment_v1.py   # archived protocol v1 (Sec. VI-D)
fi

# 3. paper
if command -v tectonic >/dev/null 2>&1; then
  (cd paper && tectonic -X compile main.tex)
elif command -v latexmk >/dev/null 2>&1; then
  (cd paper && latexmk -pdf -quiet main.tex)
else
  echo "No LaTeX engine found: compile paper/main.tex with pdflatex + bibtex."
fi
echo "Done. Results in results/, figures in paper/figures/, PDF in paper/main.pdf"
