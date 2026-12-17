#!/usr/bin/env bash
# Whole workflow from the raw files to every result, figure and the summary figure.
#   pip install -r requirements.txt
#   ./run_all.sh            (about 700 MB download on the first run)
# Set PYTHON to choose the interpreter and MOS2_DATA to reuse an existing copy of the raw files.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
mkdir -p data figs results
step() { echo; echo "== $*"; }

step "1/6 download raw data";        "$PY" get_data.py
step "2/6 pack .ibw -> data/*.npz";   "$PY" load_data.py
for g in A B; do
  step "3/6 drift, area $g";          "$PY" drift.py "$g"
  step "4/6 detection + I-V, area $g"; "$PY" track.py "$g"
  step "5/6 spectroscopy, area $g";   "$PY" spectro.py "$g"
  step "5/6 second search, threshold per bias window, area $g"; "$PY" window_search.py "$g"
done
step "5/6 spectroscopy, area A, far-field background"; "$PY" spectro.py A far
step "6/6 dashboard tables, checks and summary figure"
"$PY" export_dashboard.py
"$PY" drift.py A cut; "$PY" drift.py B cut   # test variant for checks.py: prior cut at the pause between sweeps
"$PY" checks.py
"$PY" diode.py A; "$PY" diode.py B
"$PY" synth.py 5                             # simulated series with known ground truth (about 4 min)
"$PY" paper/summary_fig.py
echo; echo "done: results/ figs/ paper/summary_fig.pdf"
