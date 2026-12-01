# Changelog

## v1.1.0 (2026-12-01) — revision of the IEEE Access article (Access-2026-54536)

- Far-sidelobe pickup of the dipole (ignored, beam model with amplitude error, or amplitude estimated) and
  spin-synchronous signals (constant part and Gauss–Markov drift, optionally estimated) in the full simulator;
  new study `studies/systematics_study.py`.
- Degraded competing sensors: IMU accelerometer bias, scale factor and misalignment; XNAV measurement-noise scale and
  onboard clock (optionally estimated); anomaly of unknown epoch; slow anomaly (ΔV spread over days, invisible to the
  IMU, `anomaly_duration_days`); in the full simulator and in the reduced model;
  new study `studies/competitor_study.py`.
- Validation of the calibrated reduced model (cross-validation, error-model scale, distance):
  `studies/reduced_model_validation_study.py`.
- 24 seeds in the full-simulator studies, 100 in the reduced model; the calibration fit now writes
  `results/cmb_levels_calibrated.json`, which `cmbsim/deep.py` loads; bootstrap intervals at 68 % and 95 %.
- `studies/make_numbers.py` writes every simulated number of the article as a LaTeX macro (`results/numbers.tex`).
- Figures with embedded TrueType fonts, bootstrap error bars and hatched 100 AU projections.
- 8 new tests (`tests/test_revision.py`), 52 in total. Default configurations reproduce v1.0.3.

## v1.0.3 (2026-10-21) — version of the submitted article
