# Changelog

## v1.2.4 (2026-12-03) — figure layout

- Fig. 5(a) (`fig_requirements`): legend no longer overlaps the curves (y axis to 0.62 m/s); Fig. 3(a)
  (`fig_consistency`): room for the legend below the ±3σ band. Same data; no change to the simulator, studies,
  results or tests.

## v1.2.3 (2026-12-03) — test fix

- `tests/test_revision.py::test_truth_filter_mismatch_and_dsn_stations` compared the final filter covariances of two
  runs with different truths at a relative tolerance of 1e-6 and could fail on another platform (difference ~2e-6).
  The covariances are identical only until the first measurement; afterwards the UKF evaluates the measurement model at
  its own estimate, which depends on the truth, so they differ at second order (~1e-5). The test now checks exact
  equality before the first DSN pass and a documented bound of 1e-3 afterwards. No change to the simulator or results.

## v1.2.2 (2026-12-03) — robustness of the 100 AU results

- Truth/filter mismatch of the non-gravitational acceleration without retuning the filter
  (`acc_slow_true_nms`, `acc_slow_true_tau_d`, unmodeled constant `acc_det_nms`; the truth slow acceleration can now
  exist without filter states).
- DSN range and range rate from the three DSN complexes on the rotating Earth (`dsn_stations`).
- `studies/deep_full_study.py`: robustness cases `mm_*` (dynamics mismatch) and `ar_*` (re-pointing interval, tilted
  fixed axis, DSN cadence, pass length, ΔDOR, stations), 12 seeds; new macros in `results/numbers.tex`.
- 1 new test, 54 in total. Default configurations and all v1.2.1 results are unchanged.

## v1.2.1 (2026-12-02) — re-release of v1.2.0

- Same code and results as v1.2.0 below. The GitHub release and Zenodo record named v1.2.0
  (DOI 10.5281/zenodo.24760501) were created before the v1.2.0 commit was pushed and therefore archive the
  v1.1.0 code; use v1.2.1.

## v1.2.0 (2026-12-02) — use case 3 (100 AU) in the full simulator

- Deep-cruise scenario in the full simulator (`deep_r0_au`, `deep_v_kms`, `deep_lon_deg`, `deep_lat_deg`): radial
  hyperbolic cruise from 100 AU with the DE421 Earth for the DSN geometry, no Mars targeting; the 100 AU results of
  the article now come from the full simulator (`studies/deep_full_study.py`), with the reduced model as a cross-check
  on the same cases (`DEEP_CROSSCHECK=1`).
- Slow non-gravitational acceleration (RTG-like Gauss–Markov) in truth and filter, estimated as 3 states
  (`acc_slow_nms`, `acc_slow_tau_d`).
- Initial knowledge of the calibration configurable (`init_sig_km`, `init_sig_mmps`).
- Free scan strategy far from the Sun (`scan_cone_deg`, `scan_step_deg`); at 100 AU the spin axis is not re-pointed.
- Fix: the process noise of an anomaly spread over a window (unknown epoch or slow anomaly) is now applied in
  proportion to the overlap of each filter step with the window; before, it was applied only when the step midpoint
  fell inside it, which could skip a short window in long measurement-free steps (filter covariance only; the
  v1.1.0 results, whose steps are short, are unchanged within the seed scatter).
- 1 new test, 53 in total. Default configurations reproduce v1.1.0.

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
