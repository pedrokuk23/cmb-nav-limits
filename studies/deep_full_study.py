"""Use case 3 in the FULL simulator: one-year cruise at 100 AU (v1.2.0).

The full simulator runs a radial hyperbolic cruise from 100 AU at 33 km/s (``deep_r0_au``), with the same CMB
instrument models, real sky, attitude, gain, reference load, 1/f noise and nuisance states as at 1.5 AU, and the
DE421 Earth for the DSN geometry. Zodiacal emission is off (its brightness at 100 AU is negligible). The
non-gravitational acceleration is that of the reduced model: slow RTG-like Gauss-Markov (1 nm/s², τ = 1000 d,
estimated as 3 filter states) plus fast (0.1 nm/s², τ = 1 d)
and the weekly 1 mm/s attitude impulses are the simulator's desaturations. DSN passes: 8 h, range 10 m, range rate
0.1 mm/s, no ΔDOR; initial knowledge 10 km and 1 mm/s per axis from earlier tracking; all as in the reduced model (cmbsim/deep.py), which is run on the same cases as a cross-check.

Scenarios (as in Table IX):
  dsn  : monthly DSN passes for one year, with and without CMB;
  auto : weekly DSN up to day 30, then autonomous; anomaly of 0.3 m/s per axis on day 100 (known epoch,
         unknown epoch in days 30-365, or spread over 3 days).

Usage: python studies/deep_full_study.py [--seeds 24] [--procs N] [--cases a,b]
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import provenance                                                    # noqa: E402
import ratio_study as R                                              # noqa: E402
import gap_study as EL                                               # noqa: E402
from cmbsim import physics as ph                                     # noqa: E402
from cmbsim.deep import DeepConfig, run_deep, deep_metrics           # noqa: E402
from cmbsim.simulator import Config, run                             # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
# --crosscheck: the assumptions of the reduced-model projection (initial knowledge 1 mm/s per axis, monthly
# re-pointing as at 1.5 AU), with the reduced model run on the same cases; default: the 100 AU operations concept
CROSS = os.environ.get("DEEP_CROSSCHECK") == "1"
CSV = os.path.join(OUT, "deep_full_crosscheck.csv" if CROSS else "deep_full_study.csv")

# common to all cases (full simulator)
DEEP = dict(deep_r0_au=100.0, deep_v_kms=33.0, tof_days=370.0, end_day=365.0, retarget=False, maneuvers_days=(),
            zodi_on=False, obs_analysis=False, dsn_pass_h=8.0, dsn_range_m=10.0, dsn_rate_mmps=0.1, dsn_ddor=False,
            sigma_acel=1e-13, accel_tau_h=24.0, acc_slow_nms=1.0, acc_slow_tau_d=1000.0, desat_days=7.0,
            desat_dv_mmps=1.0, init_sig_km=10.0, init_sig_mmps=1.0 if CROSS else 10.0)
DSN = dict(dsn_pass_days=30.0)
AUTO = dict(dsn_pass_days=7.0, dsn_gaps=((30.0, 400.0),), anomaly_days=(100.0,), anomaly_dv_mps=0.3)
UNK = dict(anomaly_known=False, anomaly_window_days=((30.0, 365.0),))
SLOW3 = dict(anomaly_duration_days=3.0)
NOCMB = dict(EL.NOCMB)
# at 100 AU the anti-Sun direction does not move during the year: the spin axis is never re-pointed, so the sky
# biases of the 4 orientations stay those calibrated at the start (at 1.5 AU it is re-pointed every 30 days)
LV = {k: {**R.LEVELS[k][1], "zodi_on": False, "repoint_days": 30.0 if CROSS else 0.0}
      for k in ("today", "req", "ratio", "metro", "limit")}
LV_NAME = {"today": "present", "req": "requirements", "ratio": "ratio", "metro": "metrology", "limit": "photon limit"}
# equivalent levels of the reduced model (cross-check)
RED_LV = {"today": "today", "req": "requirements_sim", "ratio": "ratio_sim", "metro": "metrology_sim",
          "limit": "limit_sim"}
RED_DSN = dict(dsn_pass_days=30.0)
RED_AUTO = dict(dsn_pass_days=7.0, dsn_until_day=30.0, anomaly_days=(100.0,))
RED_UNK = dict(anomaly_known=False, anomaly_window_days=((30.0, 365.0),))

CASES = {
    "dsn": ("Monthly DSN", {**DSN, **NOCMB}, dict(RED_DSN)),
    **{f"dsn_{k}": (f"Monthly DSN + CMB {LV_NAME[k]}", {**DSN, **LV[k]},
                    dict(RED_DSN, cmb_on=True, cmb_level=RED_LV[k])) for k in LV},
    "a_dyn": ("Dynamics only", {**AUTO, **NOCMB}, dict(RED_AUTO)),
    "a_imu": ("IMU", {**AUTO, **NOCMB, **EL.IMU}, dict(RED_AUTO, imu_on=True)),
    "a_xnav": ("XNAV (Ely, best 4)", {**AUTO, **NOCMB, **EL.XNAV}, dict(RED_AUTO, xnav_on=True)),
    **{f"a_{k}": (f"CMB {LV_NAME[k]}", {**AUTO, **LV[k]}, dict(RED_AUTO, cmb_on=True, cmb_level=RED_LV[k]))
       for k in LV},
    "u_dyn": ("Dynamics only, unknown epoch", {**AUTO, **NOCMB, **UNK}, dict(RED_AUTO, **RED_UNK)),
    "u_imu": ("IMU, unknown epoch", {**AUTO, **NOCMB, **EL.IMU, **UNK}, dict(RED_AUTO, imu_on=True, **RED_UNK)),
    "u_xnav": ("XNAV, unknown epoch", {**AUTO, **NOCMB, **EL.XNAV, **UNK}, dict(RED_AUTO, xnav_on=True, **RED_UNK)),
    "u_metro": ("CMB metrology, unknown epoch", {**AUTO, **LV["metro"], **UNK},
                dict(RED_AUTO, cmb_on=True, cmb_level="metrology_sim", **RED_UNK)),
    "u_limit": ("CMB photon limit, unknown epoch", {**AUTO, **LV["limit"], **UNK},
                dict(RED_AUTO, cmb_on=True, cmb_level="limit_sim", **RED_UNK)),
    "s_imu": ("IMU, anomaly over 3 d", {**AUTO, **NOCMB, **EL.IMU, **SLOW3},
              dict(RED_AUTO, imu_on=True, anomaly_duration_days=3.0)),
    "s_xnav": ("XNAV, anomaly over 3 d", {**AUTO, **NOCMB, **EL.XNAV, **SLOW3},
               dict(RED_AUTO, xnav_on=True, anomaly_duration_days=3.0)),
    "s_metro": ("CMB metrology, anomaly over 3 d", {**AUTO, **LV["metro"], **SLOW3},
                dict(RED_AUTO, cmb_on=True, cmb_level="metrology_sim", anomaly_duration_days=3.0)),
    "s_limit": ("CMB photon limit, anomaly over 3 d", {**AUTO, **LV["limit"], **SLOW3},
                dict(RED_AUTO, cmb_on=True, cmb_level="limit_sim", anomaly_duration_days=3.0)),
    # sensor degradations and references used in the text (Section VI-E)
    **{f"a_imu_b{b:g}": (f"IMU, bias {b:g} µg", {**AUTO, **NOCMB, **EL.IMU, "imu_bias_ug": b},
                         dict(RED_AUTO, imu_on=True, imu_bias_ug=b)) for b in (3.0, 30.0)},
    "a_xnav_s30": ("XNAV, σ × 30", {**AUTO, **NOCMB, **EL.XNAV, "xnav_sigma_scale": 30.0},
                   dict(RED_AUTO, xnav_on=True, xnav_sigma_scale=30.0)),
    "a_xnav_y1e-11": ("XNAV, clock 1e-11 not estimated", {**AUTO, **NOCMB, **EL.XNAV, "xnav_clock_y": 1e-11},
                      dict(RED_AUTO, xnav_on=True, xnav_clock_y=1e-11)),
    **{f"s10_{k}": (f"{n}, anomaly over 10 d", {**AUTO, **kw, "anomaly_duration_days": 10.0},
                    dict(RED_AUTO, anomaly_duration_days=10.0, **rk))
       for k, n, kw, rk in (("imu", "IMU", {**NOCMB, **EL.IMU}, dict(imu_on=True)),
                            ("limit", "CMB photon limit", LV["limit"], dict(cmb_on=True, cmb_level="limit_sim")))},
    "s_dyn": ("Dynamics only, anomaly over 3 d", {**AUTO, **NOCMB, **SLOW3}, dict(RED_AUTO, anomaly_duration_days=3.0)),
    "dsn_w_ddor": ("Weekly DSN + ΔDOR", {**NOCMB, "dsn_pass_days": 7.0, "dsn_ddor": True, "ddor_nrad": 5.0},
                   dict(dsn_pass_days=7.0, dsn_ddor_nrad=5.0)),
}
# sensitivity: initial velocity knowledge (1σ per axis) and monthly re-pointing
for _c in ("dsn", "dsn_limit", "a_imu", "a_limit", "a_xnav"):
    for _iv in (1.0, 3.0, 30.0):
        CASES[f"{_c}_iv{_iv:g}"] = (f"{CASES[_c][0]}, initial knowledge {_iv:g} mm/s", {**CASES[_c][1], "init_sig_mmps": _iv},
                                    None)
for _c in ("dsn_limit", "a_limit"):
    CASES[f"{_c}_rep30"] = (f"{CASES[_c][0]}, re-pointed every 30 d", {**CASES[_c][1], "repoint_days": 30.0}, None)
# robustness (v1.2.2, answers to the scientific review of v1.2.1), 12 seeds
# (1) truth/filter mismatch of the non-gravitational acceleration, without retuning the filter
MISMATCH = {
    "s3": ("slow acc. 3× larger in the truth", dict(acc_slow_true_nms=3.0)),
    "s03": ("slow acc. 3× smaller in the truth", dict(acc_slow_true_nms=0.3)),
    "t100": ("slow acc. correlation 100 d in the truth (filter 1000 d)", dict(acc_slow_true_tau_d=100.0)),
    "f10": ("fast acc. 10× larger in the truth", dict(sigma_acel_true=1e-12)),
    "det": ("unmodeled constant 1 nm/s² along Sun→probe", dict(acc_det_nms=1.0)),
    "nf": ("filter without slow-acc. states; truth: slow acc. + constant 1 nm/s²",
           dict(acc_slow_nms=0.0, acc_slow_true_nms=1.0, acc_slow_true_tau_d=1000.0, acc_det_nms=1.0)),
}
for _m, (_n, _kw) in MISMATCH.items():
    for _c in ("dsn", "dsn_limit", "a_imu", "a_limit", "a_xnav"):
        CASES[f"mm_{_m}_{_c}"] = (f"{CASES[_c][0]}; {_n}", {**CASES[_c][1], **_kw}, None)
# (2) observational architecture: attitude strategy and DSN geometry
for _c in ("dsn_limit", "a_limit"):
    for _r in (60.0, 90.0, 180.0):
        CASES[f"ar_rep{_r:g}_{_c}"] = (f"{CASES[_c][0]}, re-pointed every {_r:g} d", {**CASES[_c][1], "repoint_days": _r},
                                      None)
    for _cone in (20.0, 45.0):
        CASES[f"ar_tilt{_cone:g}_{_c}"] = (f"{CASES[_c][0]}, fixed axis {_cone:g}° from anti-Sun",
                                          {**CASES[_c][1], "scan_cone_deg": _cone, "scan_step_deg": 0.0}, None)
for _d, (_n, _kw) in {"w": ("weekly DSN", dict(dsn_pass_days=7.0)), "q": ("quarterly DSN", dict(dsn_pass_days=91.0)),
                      "h4": ("monthly 4 h passes", dict(dsn_pass_h=4.0)),
                      "ddor": ("monthly DSN + ΔDOR", dict(dsn_ddor=True, ddor_nrad=5.0)),
                      "st": ("monthly DSN from the stations", dict(dsn_stations=True))}.items():
    CASES[f"ar_{_d}_dsn"] = (_n, {**DSN, **NOCMB, **_kw}, None)
    CASES[f"ar_{_d}_dsn_limit"] = (f"{_n} + CMB photon limit", {**DSN, **LV["limit"], **_kw}, None)
CASES["ar_st_a_imu"] = ("IMU, stations in the first 30 d", {**CASES["a_imu"][1], "dsn_stations": True}, None)
CASES["ar_st_a_limit"] = ("CMB photon limit, stations in the first 30 d", {**CASES["a_limit"][1], "dsn_stations": True}, None)
FIELDS = ["model", "case", "seed", "r_au", "v_tot", "v_los", "v_sky", "s_los", "s_sky", "nees", "sec"]


def split(u, e, P):
    T = np.eye(3) - np.outer(u, u)
    return (float(np.linalg.norm(e)), float(abs(u @ e)), float(np.linalg.norm(T @ e)),
            float(np.sqrt(u @ P @ u)), float(np.sqrt(np.trace(T @ P @ T))))


def one(job):
    model, case, seed = job
    t0 = time.time()
    if model == "full":
        r = run(Config(**{**DEEP, **CASES[case][1], "seed": seed}))
        jd = r.info["jd0"] + r.t[-1] / ph.DAY
        u = ph.unit(r.x_true[-1, :3] - ph.planet_position("earth", jd))
        e = (r.x_est[-1, 3:6] - r.x_true[-1, 3:]) * 1e3
        P = r.P[-1][3:6, 3:6] * 1e6 if getattr(r, "P", None) is not None else np.diag(r.P_diag[-1, 3:6]) * 1e6
        vt, vl, vs, sl, ss = split(u, e, P)
        nees = float(e @ np.linalg.solve(P, e) / 3)
        rau = float(np.linalg.norm(r.x_true[-1, :3]) / ph.AU_KM)
    else:
        res = run_deep(DeepConfig(seed=seed, **CASES[case][2]))
        m = deep_metrics(res)
        vt, vl, vs = m["v error total [m/s]"], m["v error line of sight [m/s]"], m["v error plane of sky [m/s]"]
        sl, ss = m["1σ v line of sight [m/s]"], m["1σ v plane of sky [m/s]"]
        e = (res.x_est[-1, 3:6] - res.x_true[-1, 3:6]) * 1e3
        nees = float(e @ np.linalg.solve(res.P[-1, 3:, 3:] * 1e6, e) / 3)
        rau = float(np.linalg.norm(res.x_true[-1, :3]) / ph.AU_KM)
    return dict(model=model, case=case, seed=seed, r_au=round(rau, 3), v_tot=round(vt, 7), v_los=round(vl, 7),
                v_sky=round(vs, 7), s_los=round(sl, 7), s_sky=round(ss, 7), nees=round(nees, 4),
                sec=round(time.time() - t0, 1))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def summarize(rows):
    L = ["# Use case 3 (100 AU) in the full simulator — results", "",
         f"Generated by `studies/deep_full_study.py` on {time.strftime('%Y-%m-%d %H:%M')}. RMS over seeds of the "
         "velocity error after one year [cm/s]; v∥: Earth line of sight, v⊥: plane of sky; reduced model: "
         "calibrated levels of cmbsim/deep.py on the same case.", "",
         "| Case | N | Full v∥ | Full v⊥ | Full total | Filter 1σ v⊥ | NEES/3 | Reduced v⊥ | Reduced/full (v⊥) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c, (name, _, _) in CASES.items():
        f = [r for r in rows if r["model"] == "full" and r["case"] == c]
        d = [r for r in rows if r["model"] == "reduced" and r["case"] == c]
        if not f:
            continue
        g = lambda rs, k: rms([float(r[k]) for r in rs]) * 100
        red = g(d, "v_sky") if d else float("nan")
        L.append(f"| {name} | {len(f)} | {g(f, 'v_los'):.3g} | {g(f, 'v_sky'):.3g} | {g(f, 'v_tot'):.3g} | "
                 f"{g(f, 's_sky'):.3g} | {np.mean([float(r['nees']) for r in f]):.2f} | {red:.3g} | "
                 f"{red / g(f, 'v_sky'):.2f} |")
    return "\n".join(L) + "\n"


def main():
    if CROSS:
        print("cross-check mode", flush=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--seeds-reduced", type=int, default=100 if CROSS else 0)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--cases", default="")
    ap.add_argument("--prefix", default="", help="only cases whose key starts with one of these (comma list)")
    a = ap.parse_args()
    cases = [c for c in (a.cases.split(",") if a.cases else CASES)]
    if a.prefix:
        cases = [c for c in cases if c.startswith(tuple(a.prefix.split(",")))]
    done = set()
    if os.path.exists(CSV):
        with open(CSV) as fh:
            done = {(r["model"], r["case"], int(r["seed"])) for r in csv.DictReader(fh)}
    jobs = [("full", c, s) for c in cases for s in range(1, a.seeds + 1)]
    jobs += [("reduced", c, s) for c in cases if CASES[c][2] is not None for s in range(1, a.seeds_reduced + 1)]
    jobs = [j for j in jobs if j not in done]
    jobs.sort(key=lambda j: (j[0] != "full", "_" not in j[1] or j[1].split("_")[1] not in LV, j[2]))
    new = not os.path.exists(CSV)
    with open(CSV, "a", newline="") as fh, Pool(a.procs) as pool:
        w = csv.DictWriter(fh, FIELDS)
        if new:
            w.writeheader()
        for k, row in enumerate(pool.imap_unordered(one, jobs), 1):
            w.writerow(row); fh.flush()
            if k % 20 == 0:
                print(f"{k}/{len(jobs)}", flush=True)
    with open(CSV) as fh:
        rows = list(csv.DictReader(fh))
    md = summarize(rows)
    with open(CSV.replace(".csv", ".md"), "w") as fh:
        fh.write(md)
    provenance.stamp(CSV, mixed=True)
    print(md)


if __name__ == "__main__":
    main()
