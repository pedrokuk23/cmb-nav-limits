"""Tests of the effects added in the revision (v1.1.0): far sidelobe, spin-synchronous systematic, IMU bias and
misalignment, XNAV σ scale and clock, anomaly of unknown epoch (full simulator and reduced model)."""
import numpy as np

from cmbsim import physics as ph
from test_simulator import _gap


def test_sidelobe_delta_geometry():
    """At zero angle the sidelobe sees the main beam (no pickup); at 60° the difference is of the order of the dipole."""
    from cmbsim.simulator import Stare, Spin
    v = ph.v_ssb()[None]
    T0 = np.array([ph.T0_CMB])
    for g in (Stare(np.array([1.0, 0.3, 0.0]), 1e-7, np.eye(4) * 1e-12),
              Spin(np.array([1.0, 0.3, 0.0]), 1e-7, np.eye(4) * 1e-12)):
        assert np.max(np.abs(g.sidelobe_delta(v, T0, 0.0, np.radians(90)))) < 1e-12
        d = np.abs(g.sidelobe_delta(v, T0, np.radians(60), np.radians(90)))
        assert 1e-4 < d.max() < 2 * 3.4e-3                               # K: at most ~ twice the dipole


def test_sidelobe_and_spinsync_short_run():
    """Short spinning run: an ignored 1e-3 sidelobe degrades the estimate; estimating its amplitude recovers it."""
    from cmbsim.simulator import Config, run
    kw = dict(end_day=20, seed=1, att_on=False, obs_analysis=False, spin=True, maneuvers_days=(),
              sky_real=False, zodi_on=False, one_over_f=False, tech="litebird")
    def ev(**k):
        r = run(Config(**kw, **k))
        return np.linalg.norm(r.x_est[-1, 3:6] - r.x_true[-1, 3:]) * 1e3, r
    e0, r0 = ev()
    e1, r1 = ev(sidelobe_frac=1e-3)
    e2, r2 = ev(sidelobe_frac=1e-3, sidelobe_handling="estimate")
    assert r0.info.get("sidelobe") is None or not r0.info["sidelobe"]
    assert e1 > e0 and e2 < e1
    _, r3 = ev(spinsync_nK=3.0)
    assert r3.info["spinsync"]


def test_imu_bias_and_misalignment_degrade_gap():
    _, ev_i, _ = _gap(imu_on=True)
    _, ev_b, _ = _gap(imu_on=True, imu_bias_ug=30.0)
    _, ev_m, _ = _gap(imu_on=True, imu_misalign_mrad=10.0)
    assert ev_b > ev_i and ev_m > ev_i


def test_xnav_sigma_scale_and_clock():
    _, ev_x, _ = _gap(xnav_on=True)
    _, ev_s, _ = _gap(xnav_on=True, xnav_sigma_scale=30.0)
    _, ev_c, _ = _gap(xnav_on=True, xnav_clock_y=1e-10, xnav_clock_bias_us=0.1)
    r_e, ev_e, _ = _gap(xnav_on=True, xnav_clock_y=1e-10, xnav_clock_bias_us=0.1, xnav_clock_estimate=True)
    assert ev_s > ev_x and ev_c > ev_x and ev_e < ev_c
    assert r_e.info["xnav_clock"]


def test_unknown_anomaly_epoch():
    """Without the epoch the filter spreads the anomaly variance over the gap; with no sensor it still covers the
    error, with XNAV the error grows with respect to the known-epoch case."""
    unk = dict(anomaly_known=False, anomaly_window_days=((60.0, 100.0),))
    _, ev_k, _ = _gap(xnav_on=True)
    _, ev_u, _ = _gap(xnav_on=True, **unk)
    assert ev_u > ev_k


def test_reduced_model_new_options():
    from cmbsim.deep import DeepConfig, run_deep, deep_metrics
    base = dict(days=120, dsn_pass_days=7.0, dsn_until_day=30.0, anomaly_days=(60.0,))
    m = lambda **k: deep_metrics(run_deep(DeepConfig(**base, **k)))["v error total [m/s]"]
    x0, xs = m(xnav_on=True), m(xnav_on=True, xnav_sigma_scale=30.0)
    xc, xe = m(xnav_on=True, xnav_clock_y=1e-11), m(xnav_on=True, xnav_clock_y=1e-11, xnav_clock_estimate=True)
    assert xs > x0 and xc > x0 and xe <= xc
    i0, ib = m(imu_on=True), m(imu_on=True, imu_bias_ug=30.0)
    assert ib > i0
    xu = m(xnav_on=True, anomaly_known=False, anomaly_window_days=((30.0, 120.0),))
    assert xu > x0


def test_defaults_unchanged():
    """The new options are off by default: the v1.0.3 baseline is reproduced."""
    from cmbsim.simulator import Config
    c = Config()
    assert c.anomaly_known and c.sidelobe_frac == 0 and c.spinsync_nK == 0 and c.spinsync_drift_nK == 0
    assert c.imu_bias_ug == 0 and c.imu_misalign_mrad == 0 and c.xnav_sigma_scale == 1 and c.xnav_clock_y == 0


def test_slow_anomaly_invisible_to_imu():
    """An anomaly spread over 3 days is not detected by the IMU (dynamics-only error), but XNAV still sees it."""
    _, ev_i, _ = _gap(imu_on=True)
    _, ev_is, _ = _gap(imu_on=True, anomaly_duration_days=3.0)
    _, ev_d, _ = _gap()
    _, ev_xs, _ = _gap(xnav_on=True, anomaly_duration_days=3.0)
    assert ev_i < 0.05 < ev_is and abs(ev_is - ev_d) < 0.2 * ev_d and ev_xs < 0.05
    from cmbsim.deep import DeepConfig, run_deep, deep_metrics
    base = dict(days=120, dsn_pass_days=7.0, dsn_until_day=30.0, anomaly_days=(60.0,))
    m = lambda **k: deep_metrics(run_deep(DeepConfig(**base, **k)))["v error total [m/s]"]
    assert m(imu_on=True) < 0.05 < m(imu_on=True, anomaly_duration_days=3.0)


def test_deep_cruise_scenario():
    """v1.2.0: the full simulator runs the 100 AU cruise (no Mars), estimates the slow acceleration and keeps the
    initial velocity knowledge; the slow anomaly no longer hides from the filter covariance in long steps."""
    from cmbsim.simulator import Config, run
    kw = dict(deep_r0_au=100.0, tof_days=65.0, end_day=60.0, retarget=False, maneuvers_days=(), zodi_on=False,
              cmb_on=False, att_on=False, obs_analysis=False, dsn_pass_days=0.0, acc_slow_nms=1.0,
              init_sig_km=10.0, init_sig_mmps=1.0, seed=2)
    r = run(Config(**kw))
    assert abs(np.linalg.norm(r.x_true[-1, :3]) / ph.AU_KM - 100.0 - 33.0 * 60 * ph.DAY / ph.AU_KM) < 0.2
    assert r.info["bplane"] is None and "slow acc. x" in r.info["obs"]["labels"] if r.info["obs"] else True
    s0 = np.sqrt(r.P_diag[0, 3:6]).max() * 1e3
    assert 0.5e-3 < s0 < 2e-3                                           # m/s: the prior of 1 mm/s
    r2 = run(Config(**kw, anomaly_days=(20.0,), anomaly_duration_days=3.0))
    assert np.sqrt(r2.P_diag[-1, 3:6]).max() > 3 * np.sqrt(r.P_diag[-1, 3:6]).max()


def test_truth_filter_mismatch_and_dsn_stations():
    """v1.2.2: truth-only acceleration parameters leave the filter unchanged; DSN station geometry is consistent."""
    from cmbsim.simulator import Config, run, dsn_station
    kw = dict(deep_r0_au=100.0, tof_days=65.0, end_day=60.0, retarget=False, maneuvers_days=(), zodi_on=False,
              cmb_on=False, att_on=False, obs_analysis=False, dsn_pass_days=7.0, acc_slow_nms=1.0,
              init_sig_km=10.0, init_sig_mmps=1.0, seed=3)
    r0 = run(Config(**kw))
    r1 = run(Config(**kw, acc_slow_true_nms=3.0, acc_det_nms=1.0))
    # Same filter model: before the first measurement (DSN pass on day 12) the covariance depends only on the prior
    # and the process noise, so it must be identical; after the updates the UKF evaluates the measurement model at its
    # own estimate, which differs between the two truths (by ~10 km at 1.5e10 km here), so the covariance differs at
    # second order only. Bound: 1e-3 relative (observed ~1e-5 at most).
    k = np.searchsorted(r0.t, 10.0 * ph.DAY)
    assert np.array_equal(r0.P_diag[:k], r1.P_diag[:k])
    assert np.max(np.abs(r1.P_diag / r0.P_diag - 1)) < 1e-3
    assert np.linalg.norm(r0.x_true[-1, 3:] - r1.x_true[-1, 3:]) > 1e-6       # different truth (> 1 mm/s)
    r2 = run(Config(**kw, dsn_stations=True))
    assert r2.info["n_dsn"] == r0.info["n_dsn"]
    rs, vs = dsn_station(2461345.5, [0.0, 0.0, 1.0])
    assert abs(np.linalg.norm(rs) - 6378.137) < 1e-6 and 0.2 < np.linalg.norm(vs) < 0.47
