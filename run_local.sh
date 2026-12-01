#!/usr/bin/env bash
# Revision runs (Access-2026-54536) on a local machine with many cores.
# Usage: bash run_local.sh            (uses all cores; NPROC=12 bash run_local.sh to limit)
# Resumable: if interrupted, run it again and each study continues from its CSV.
set -u
cd "$(dirname "$0")"
NPROC=${NPROC:-$(python3 -c "import os; print(os.cpu_count())")}
PYBIN=${PYBIN:-python3}
if [ ! -x .venv/bin/python ]; then
  "$PYBIN" -m venv .venv && .venv/bin/pip install -q --upgrade pip && .venv/bin/pip install -q -r requirements.txt || exit 1
fi
PY=.venv/bin/python
mkdir -p logs
echo "cores: $NPROC  python: $($PY --version)"
$PY -m pytest -q tests/test_revision.py -x || { echo "tests failed, stopping"; exit 1; }
run() { name=$1; shift; echo "=== $name $(date)"; $PY "$@" > "logs/$name.log" 2>&1; echo "    exit $? $(date)"; }
run ratio_study studies/ratio_study.py --nproc "$NPROC"
run consistency_study studies/consistency_study.py --nproc "$NPROC"
run floor_budget_study studies/floor_budget_study.py --nproc "$NPROC"
run robustness_study studies/robustness_study.py --nproc "$NPROC"
run chromatic_study studies/chromatic_study.py --nproc "$NPROC"
run gap_timeseries studies/gap_timeseries.py
run systematics_study studies/systematics_study.py --nproc "$NPROC"
run competitor_study_gap studies/competitor_study.py --part gap --nproc "$NPROC"
run reduced_model_validation_study_full studies/reduced_model_validation_study.py --part full --nproc "$NPROC"
run gap_study studies/gap_study.py --nproc "$NPROC"
run one_over_f_study studies/one_over_f_study.py --nproc "$NPROC"
echo "DONE $(date)"
cd .. && tar czf cmb_results_local.tar.gz cmb-nav-limits/results cmb-nav-limits/logs && echo "wrote $(pwd)/cmb_results_local.tar.gz"
