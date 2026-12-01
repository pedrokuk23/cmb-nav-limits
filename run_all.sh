#!/usr/bin/env bash
# Reproduces every result and figure of the article (about 12 h on 2 cores, about 1 h on 18 cores).
# Delete results/*.csv first to recompute from scratch; otherwise the studies resume from the existing CSVs.
set -euo pipefail
cd "$(dirname "$0")"
NPROC="${NPROC:-$(python -c 'import os; print(os.cpu_count() or 2)')}"
# full simulator
python studies/ratio_study.py --nproc "$NPROC"
python studies/consistency_study.py --nproc "$NPROC"
python studies/floor_budget_study.py --nproc "$NPROC"
python studies/robustness_study.py --nproc "$NPROC"
python studies/chromatic_study.py --nproc "$NPROC"
python studies/gap_timeseries.py
python studies/systematics_study.py --nproc "$NPROC"
python studies/competitor_study.py --part gap --nproc "$NPROC"
python studies/competitor_study.py --part slow --nproc "$NPROC"
python studies/reduced_model_validation_study.py --part full --nproc "$NPROC"
python studies/gap_study.py --nproc "$NPROC"
python studies/one_over_f_study.py --nproc "$NPROC"
# reduced model, calibrated against results/consistency_study.csv
python studies/deep_space_calibration_fit.py --nproc "$NPROC"
python studies/deep_space_study.py
python studies/deep_space_calibrated_study.py
python studies/competitor_study.py --part deep --nproc "$NPROC"
python studies/reduced_model_validation_study.py --part reduced --nproc "$NPROC"
python studies/seed_intervals.py
# numbers quoted in the article and figures
python studies/make_numbers.py
python figures/make_figures.py
