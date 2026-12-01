#!/usr/bin/env bash
# Phase 2 of the revision runs: 100 AU studies with the recalibrated reduced model (results/cmb_levels_calibrated.json).
# Usage: NPROC=$(sysctl -n hw.ncpu) nohup caffeinate -i bash run_local_phase2.sh > run_local_phase2.out 2>&1 &
set -u
cd "$(dirname "$0")"
NPROC=${NPROC:-$(getconf _NPROCESSORS_ONLN)}
PY=.venv/bin/python
mkdir -p logs
[ -f results/cmb_levels_calibrated.json ] || { echo "missing results/cmb_levels_calibrated.json"; exit 1; }
run() { name=$1; shift; echo "=== $name $(date)"; $PY "$@" > "logs/$name.log" 2>&1; echo "    exit $? $(date)"; }
run deep_space_study studies/deep_space_study.py
run deep_space_calibrated_study studies/deep_space_calibrated_study.py
run competitor_study_deep studies/competitor_study.py --part deep --nproc "$NPROC"
run reduced_model_validation_study_reduced studies/reduced_model_validation_study.py --part reduced --nproc "$NPROC"
run seed_intervals studies/seed_intervals.py
echo "DONE $(date)"
