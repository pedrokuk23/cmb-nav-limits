"""Sensitivity of the comparison to the models of the competing sensors and to the anomaly epoch (Sec. VI and VII-D).

The baseline IMU measures each impulsive ΔV with a 1 mm/s floor and a 0.2 % scale factor, and the baseline XNAV
has a resolved phase and a perfect clock; every sensor also knows the epoch of the anomaly. This study relaxes
these assumptions, one at a time:

1. IMU: residual accelerometer bias after the in-flight zero-g calibration, integrated over a 300 s window around
   each TCM or anomaly (10 s for the desaturation pulses); 1 % scale factor; 1 mrad triad misalignment; all of
   them together;
2. XNAV: measurement σ multiplied by 3, 10 and 30 (fewer photons, timing-model noise); on-board clock with a
   fractional frequency offset of 1e-12 (USO), 1e-11 (CSAC) and 1e-10, re-synchronized at each DSN pass, with
   and without clock states in the filter;
3. anomaly of unknown epoch: the filter only knows that one anomaly of the stated size may occur during the
   gap (its variance is spread over the gap as velocity process noise); the IMU still detects the impulse;
4. the same assumptions at 100 AU in the reduced model (autonomous after day 30, anomaly on day 100).

Usage (from the repository root): python studies/competitor_study.py [--nproc N] [--summary] [--part gap|deep]
Outputs: results/competitor_gap.csv, results/competitor_deep.csv and results/competitor_study.md
(run the deep part after the reduced model has been recalibrated: studies/deep_space_calibration_fit.py)
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import provenance                                                    # noqa: E402
import gap_study as EL                                               # noqa: E402
import ratio_study as R                                              # noqa: E402
import deep_space_study as E                                         # noqa: E402
from cmbsim import physics as ph                                     # noqa: E402
from cmbsim.deep import DeepConfig, run_deep, deep_metrics           # noqa: E402
from cmbsim.simulator import Config, run                             # noqa: E402

CSVS = {"gap": os.path.join(EL.OUT, "competitor_gap.csv"), "deep": os.path.join(EL.OUT, "competitor_deep.csv"),
        "slow": os.path.join(EL.OUT, "competitor_slow.csv")}
MD = os.path.join(EL.OUT, "competitor_study.md")
SEEDS_GAP = R.SEEDS
SEEDS_DEEP = E.SEEDS
FIELDS = ["part", "case", "seed", "ev_end", "sv_end", "v_sky", "v_los"]
A, B = EL.GAP_START, EL.GAP_START + R.GAP
IMU = R.REFS_GAP["imu"][1]
XN = R.REFS_GAP["xnav"][1]
UNK = dict(anomaly_known=False, anomaly_window_days=((A, B),))
GAP_CASES = {
    "imu": ("IMU (baseline)", IMU),
    "imu_b1": ("IMU, bias 1 µg", dict(IMU, imu_bias_ug=1.0)),
    "imu_b3": ("IMU, bias 3 µg", dict(IMU, imu_bias_ug=3.0)),
    "imu_b10": ("IMU, bias 10 µg", dict(IMU, imu_bias_ug=10.0)),
    "imu_b30": ("IMU, bias 30 µg", dict(IMU, imu_bias_ug=30.0)),
    "imu_sf1": ("IMU, scale factor 1 %", dict(IMU, imu_scale_pct=1.0)),
    "imu_mis1": ("IMU, misalignment 1 mrad", dict(IMU, imu_misalign_mrad=1.0)),
    "imu_all": ("IMU, bias 3 µg + scale factor 1 % + misalignment 1 mrad",
                dict(IMU, imu_bias_ug=3.0, imu_scale_pct=1.0, imu_misalign_mrad=1.0)),
    "xnav": ("XNAV (baseline)", XN),
    "xnav_s3": ("XNAV, σ × 3", dict(XN, xnav_sigma_scale=3.0)),
    "xnav_s10": ("XNAV, σ × 10", dict(XN, xnav_sigma_scale=10.0)),
    "xnav_s30": ("XNAV, σ × 30", dict(XN, xnav_sigma_scale=30.0)),
    **{f"xnav_y{y:g}{'_est' if est else ''}": (
        f"XNAV, clock {y:g}{', clock states' if est else ', clock not estimated'}",
        dict(XN, xnav_clock_y=y, xnav_clock_bias_us=0.1, xnav_clock_estimate=est))
       for y in (1e-12, 1e-11, 1e-10) for est in (False, True)},
    "dyn": ("Dynamics only", R.REFS_GAP["dyn"][1]),
    "dyn_unk": ("Dynamics only, unknown epoch", dict(R.REFS_GAP["dyn"][1], **UNK)),
    "imu_unk": ("IMU, unknown epoch (impulse detected)", dict(IMU, **UNK)),
    "xnav_unk": ("XNAV, unknown epoch", dict(XN, **UNK)),
    "metro_unk": ("CMB metrology, unknown epoch", dict(R.LEVELS["metro"][1], **UNK)),
    "limit_unk": ("CMB photon limit, unknown epoch", dict(R.LEVELS["limit"][1], **UNK)),
}
# slow anomaly (leak, outgassing): the same ΔV spread over 3 or 10 days, invisible to the IMU (part "slow")
SLOW = lambda d: dict(anomaly_duration_days=d)
SLOW_GAP = {
    **{f"dyn_slow{d:g}": (f"Dynamics only, anomaly over {d:g} d", dict(R.REFS_GAP["dyn"][1], **SLOW(d))) for d in (3.0,)},
    **{f"imu_slow{d:g}": (f"IMU, anomaly over {d:g} d", dict(IMU, **SLOW(d))) for d in (3.0, 10.0)},
    **{f"xnav_slow{d:g}": (f"XNAV, anomaly over {d:g} d", dict(XN, **SLOW(d))) for d in (3.0,)},
    **{f"metro_slow{d:g}": (f"CMB metrology, anomaly over {d:g} d", dict(R.LEVELS["metro"][1], **SLOW(d)))
       for d in (3.0,)},
    **{f"limit_slow{d:g}": (f"CMB photon limit, anomaly over {d:g} d", dict(R.LEVELS["limit"][1], **SLOW(d)))
       for d in (3.0, 10.0)},
}
AN = dict(E.AUTO, anomaly_days=(100.0,))
UNK_D = dict(anomaly_known=False, anomaly_window_days=((30.0, 365.0),))
DEEP_CASES = {
    "d_dyn": ("Dynamics only", AN),
    "d_imu": ("IMU (baseline)", dict(AN, imu_on=True)),
    **{f"d_imu_b{b:g}": (f"IMU, bias {b:g} µg", dict(AN, imu_on=True, imu_bias_ug=b)) for b in (1.0, 3.0, 10.0, 30.0)},
    "d_xnav": ("XNAV (baseline)", dict(AN, xnav_on=True)),
    **{f"d_xnav_s{k:g}": (f"XNAV, σ × {k:g}", dict(AN, xnav_on=True, xnav_sigma_scale=k)) for k in (3.0, 10.0, 30.0)},
    **{f"d_xnav_y{y:g}{'_est' if est else ''}": (
        f"XNAV, clock {y:g}{', clock states' if est else ', clock not estimated'}",
        dict(AN, xnav_on=True, xnav_clock_y=y, xnav_clock_estimate=est))
       for y in (1e-12, 1e-11) for est in (False, True)},
    "d_limit": ("CMB photon limit (calibrated)", dict(AN, cmb_on=True, cmb_level="limit_sim")),
    "d_dyn_unk": ("Dynamics only, unknown epoch", dict(AN, **UNK_D)),
    "d_imu_unk": ("IMU, unknown epoch (impulse detected)", dict(AN, imu_on=True, **UNK_D)),
    "d_xnav_unk": ("XNAV, unknown epoch", dict(AN, xnav_on=True, **UNK_D)),
    "d_limit_unk": ("CMB photon limit, unknown epoch", dict(AN, cmb_on=True, cmb_level="limit_sim", **UNK_D)),
    **{f"d_{k}_slow{d:g}": (f"{n}, anomaly over {d:g} d", dict(AN, **kw, **SLOW(d)))
       for k, n, kw in (("dyn", "Dynamics only", {}), ("imu", "IMU", dict(imu_on=True)),
                        ("xnav", "XNAV", dict(xnav_on=True)),
                        ("limit", "CMB photon limit (calibrated)", dict(cmb_on=True, cmb_level="limit_sim")))
       for d in (3.0, 10.0)},
}


def one(job):
    part, case, seed = job
    if part in ("gap", "slow"):
        kw = {**EL.BASE, **(GAP_CASES if part == "gap" else SLOW_GAP)[case][1], "seed": seed, "dsn_gaps": ((A, B),), "end_day": B + 2.0,
              "anomaly_days": (A + 2.0,), "anomaly_dv_mps": EL.ANOM_DV}
        r = run(Config(**kw))
        d = r.t / ph.DAY
        m = (d >= A) & (d <= B)
        e = (r.x_est[m, 3:6] - r.x_true[m, 3:]) * 1e3
        s = np.sqrt(r.P_diag[m, 3:6]) * 1e3
        return dict(part=part, case=case, seed=seed, ev_end=round(float(np.linalg.norm(e[-1])), 6),
                    sv_end=round(float(np.linalg.norm(s[-1])), 6), v_sky="", v_los="")
    m_ = deep_metrics(run_deep(DeepConfig(seed=seed, **DEEP_CASES[case][1])))
    return dict(part=part, case=case, seed=seed, ev_end=round(m_["v error total [m/s]"], 6), sv_end="",
                v_sky=round(m_["v error plane of sky [m/s]"], 6), v_los=round(m_["v error line of sight [m/s]"], 6))


def rms(x):
    return float(np.sqrt(np.mean(np.square([float(v) for v in x]))))


def summarize(rows):
    L = ["# Competing-sensor assumptions and anomaly epoch — results", "",
         f"Generated by `studies/competitor_study.py` on {time.strftime('%Y-%m-%d %H:%M')}.", "",
         f"## 60-day gap at 1.5 AU (full simulator, anomaly of {EL.ANOM_DV} m/s per axis on day 2; RMS over "
         f"{len(SEEDS_GAP)} seeds)", "", "| Case | v error end of gap [m/s] | Filter 1σ [m/s] |", "|---|---|---|"]
    for part, cases in (("gap", GAP_CASES), ("slow", SLOW_GAP)):
        for c, (name, _) in cases.items():
            s_ = [r for r in rows if r["part"] == part and r["case"] == c]
            if s_:
                L.append(f"| {name} | {rms([r['ev_end'] for r in s_]):.3g} | {rms([r['sv_end'] for r in s_]):.3g} |")
    L += ["", f"## 100 AU, autonomous after day 30, anomaly of 0.3 m/s per axis on day 100 (reduced model; RMS over "
          f"{len(SEEDS_DEEP)} seeds, after 1 year)", "",
          "| Case | v plane of sky [m/s] | v line of sight [m/s] |", "|---|---|---|"]
    for c, (name, _) in DEEP_CASES.items():
        s_ = [r for r in rows if r["part"] == "deep" and r["case"] == c]
        if s_:
            L.append(f"| {name} | {rms([r['v_sky'] for r in s_]):.3g} | {rms([r['v_los'] for r in s_]):.3g} |")
    with open(MD, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nproc", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--part", choices=("gap", "deep", "slow", "all"), default="all")
    ap.add_argument("--resume-anyway", action="store_true")
    a = ap.parse_args()
    rows = [r for p_ in CSVS.values() if os.path.exists(p_) for r in csv.DictReader(open(p_))]
    if a.summary:
        summarize(rows)
        return
    for part in (("gap", "slow", "deep") if a.part == "all" else (a.part,)):
        csv_ = CSVS[part]
        mixed = provenance.check_resume(csv_, a.resume_anyway)
        done = {(r["part"], r["case"], int(r["seed"])) for r in rows}
        cases = {"gap": GAP_CASES, "slow": SLOW_GAP, "deep": DEEP_CASES}[part]
        seeds = SEEDS_DEEP if part == "deep" else SEEDS_GAP
        todo = [(part, c, s) for s in seeds for c in cases if (part, c, s) not in done]
        new = not os.path.exists(csv_)
        with open(csv_, "a", newline="") as fh, Pool(a.nproc) as pool:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            for row in pool.imap_unordered(one, todo, chunksize=4):
                w.writerow(row)
                fh.flush()
                rows.append({k: str(v) for k, v in row.items()})
        provenance.stamp(csv_, mixed)
    summarize(rows)


if __name__ == "__main__":
    main()
