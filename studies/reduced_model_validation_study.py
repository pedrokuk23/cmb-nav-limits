"""How far the calibrated reduced model can be trusted (Sec. V-C and VI-D of the article).

The 100 AU results come from the reduced model (cmbsim/deep.py), whose CMB levels are calibrated against the full
simulator on one case (60-day gap at 1.5 AU, 0.3 m/s per-axis anomaly on day 2). This study:

1. cross-validates the calibration on cases that were NOT used to fit it: gaps of 30 and 85 days, anomalies of
   0.1 and 1.0 m/s per axis, an anomaly on day 20 of the gap, and no zodiacal emission (the only
   distance-dependent term of the full simulator, as a proxy for the outer heliosphere); full simulator against
   the calibrated reduced model, for the requirements, ratio, metrology and photon-limit levels;
2. measures how the 100 AU projections change if the true CMB error model were k times worse (or better) than the
   calibrated one (σ and bias of the photon-limit level scaled by k), to show the margin of the conclusions;
3. repeats the monthly-DSN case at 5, 30, 100 and 300 AU with the calibrated photon-limit level.

Usage (from the repository root): python studies/reduced_model_validation_study.py [--part full|reduced] [--nproc N]
(run the reduced part after studies/deep_space_calibration_fit.py has fixed the calibrated levels)
Outputs: results/validation_full.csv, results/validation_reduced.csv and results/reduced_model_validation_study.md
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
from cmbsim.deep import AU, MU, CMB_LEVELS, DeepConfig, run_deep, deep_metrics   # noqa: E402
from cmbsim.simulator import Config, run                             # noqa: E402

CSVS = {"full": os.path.join(EL.OUT, "validation_full.csv"), "reduced": os.path.join(EL.OUT, "validation_reduced.csv")}
MD = os.path.join(EL.OUT, "reduced_model_validation_study.md")
SEEDS_FULL = tuple(range(1, 13))
SEEDS_RED = E.SEEDS
# scenario: (label, gap length [d], anomaly [m/s per axis], anomaly day within the gap, zodiacal on)
SCEN = {
    "cal": ("Calibration case: 60 d, 0.3 m/s on day 2", 60.0, 0.3, 2.0, True),
    "g30": ("30 d gap", 30.0, 0.3, 2.0, True),
    "g85": ("85 d gap", 85.0, 0.3, 2.0, True),
    "a01": ("Anomaly 0.1 m/s", 60.0, 0.1, 2.0, True),
    "a10": ("Anomaly 1.0 m/s", 60.0, 1.0, 2.0, True),
    "t20": ("Anomaly on day 20 of the gap", 60.0, 0.3, 20.0, True),
    "noz": ("No zodiacal emission", 60.0, 0.3, 2.0, False),
}
LEVELS = {"req": "requirements_sim", "ratio": "ratio_sim", "metro": "metrology_sim", "limit": "limit_sim"}
SCALES = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0)
DISTS = (5.0, 30.0, 100.0, 300.0)
FIELDS = ["part", "case", "level", "param", "seed", "ev_end", "v_sky", "v_los"]


def full_one(job):
    _, sc, lv, seed = job
    _, g, dv, t_an, zodi = SCEN[sc]
    a, b = EL.GAP_START, EL.GAP_START + g
    kw = {**EL.BASE, **R.LEVELS[lv][1], "seed": seed, "dsn_gaps": ((a, b),), "end_day": b + 2.0,
          "anomaly_days": (a + t_an,), "anomaly_dv_mps": dv}
    if not zodi:
        kw["zodi_on"] = False
        kw["zodi_estimate"] = False
    r = run(Config(**kw))
    d = r.t / ph.DAY
    m = (d >= a) & (d <= b)
    e = (r.x_est[m, 3:6] - r.x_true[m, 3:]) * 1e3
    return dict(part="full", case=sc, level=lv, param="", seed=seed, ev_end=round(float(np.linalg.norm(e[-1])), 6),
                v_sky="", v_los="")


def reduced_case(level, seed, g, dv, t_an, **kw):
    """The full-simulator gap case in the reduced model (as deep.calibration_case, with free length and anomaly)."""
    cfg = DeepConfig(r0_au=1.5, days=g, dsn_pass_days=0.0, p0_km=1.0, v0_mmps=1.0, anomaly_days=(t_an,),
                     anomaly_dv_mps=dv, cmb_on=True, cmb_level=level, seed=seed, **kw)
    r = cfg.r0_au * AU
    x0 = np.array([r, 0.0, 0.0, 0.0, np.sqrt(MU / r), 0.0])
    return deep_metrics(run_deep(cfg, x0=x0))["v error total [m/s]"]


def red_one(job):
    _, case, lv, param, seed = job
    if case in SCEN:
        _, g, dv, t_an, _ = SCEN[case]
        v = reduced_case(LEVELS[lv], seed, g, dv, t_an)
        return dict(part="reduced", case=case, level=lv, param="", seed=seed, ev_end=round(v, 6), v_sky="", v_los="")
    sig, bias, tau = CMB_LEVELS["limit_sim"]
    if case in ("scale_dsn", "scale_auto"):
        base = dict(dsn_pass_days=30.0) if case == "scale_dsn" else dict(E.AUTO, anomaly_days=(100.0,))
        kw = dict(base, cmb_on=param > 0, cmb_level="custom", cmb_sig_day_mps=sig * param,
                  cmb_bias_mps=bias * param, cmb_bias_tau_d=tau)
    else:                                                             # distance, monthly DSN, ± photon-limit CMB
        r0, on = param
        kw = dict(r0_au=r0, dsn_pass_days=30.0, cmb_on=bool(on), cmb_level="limit_sim")
    m_ = deep_metrics(run_deep(DeepConfig(seed=seed, **kw)))
    return dict(part="reduced", case=case, level="limit", param=param if np.isscalar(param) else f"{param[0]:g}:{param[1]}",
                seed=seed, ev_end=round(m_["v error total [m/s]"], 6), v_sky=round(m_["v error plane of sky [m/s]"], 6),
                v_los=round(m_["v error line of sight [m/s]"], 6))


def one(job):
    return full_one(job) if job[0] == "full" else red_one(job)


def rms(x):
    return float(np.sqrt(np.mean(np.square([float(v) for v in x]))))


def summarize(rows):
    L = ["# Validation of the calibrated reduced model — results", "",
         f"Generated by `studies/reduced_model_validation_study.py` on {time.strftime('%Y-%m-%d %H:%M')}. Full "
         f"simulator: RMS over {len(SEEDS_FULL)} seeds; reduced model: RMS over {len(SEEDS_RED)} seeds.", "",
         "## 1. Cross-validation at 1.5 AU (velocity error at the end of the gap [m/s]; reduced / full in brackets)", "",
         "| Case | " + " | ".join(LEVELS) + " |", "|---|" + "---|" * len(LEVELS)]
    for sc, (name, *_r) in SCEN.items():
        cells = []
        for lv in LEVELS:
            f_ = [r["ev_end"] for r in rows if r["part"] == "full" and r["case"] == sc and r["level"] == lv]
            r_ = [r["ev_end"] for r in rows if r["part"] == "reduced" and r["case"] == sc and r["level"] == lv]
            if f_ and r_:
                cells.append(f"{rms(f_):.3g} vs {rms(r_):.3g} ({rms(r_) / rms(f_):.2f})")
            elif f_:
                cells.append(f"{rms(f_):.3g} vs —")
            else:
                cells.append("—")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    for case, title in (("scale_dsn", "2a. Monthly DSN at 100 AU: plane-of-sky v error after 1 year vs scale k of the "
                                      "photon-limit error model (k = 0: no CMB)"),
                        ("scale_auto", "2b. Autonomous at 100 AU with anomaly: plane-of-sky v error vs k")):
        L += ["", f"## {title}", "", "| k | v plane of sky [m/s] | v line of sight [m/s] |", "|---|---|---|"]
        for k in (0.0,) + SCALES:
            s_ = [r for r in rows if r["case"] == case and r["param"] != "" and abs(float(r["param"]) - k) < 1e-9]
            if s_:
                L.append(f"| {k:g} | {rms([r['v_sky'] for r in s_]):.3g} | {rms([r['v_los'] for r in s_]):.3g} |")
    L += ["", "## 3. Monthly DSN vs distance, ± photon-limit CMB (plane-of-sky v error after 1 year [m/s])", "",
          "| Distance [AU] | DSN | DSN + CMB |", "|---|---|---|"]
    for d_ in DISTS:
        c0 = [r["v_sky"] for r in rows if r["case"] == "dist" and r["param"] == f"{d_:g}:0"]
        c1 = [r["v_sky"] for r in rows if r["case"] == "dist" and r["param"] == f"{d_:g}:1"]
        if c0 and c1:
            L.append(f"| {d_:g} | {rms(c0):.3g} | {rms(c1):.3g} |")
    with open(MD, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nproc", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--part", choices=("full", "reduced", "all"), default="all")
    ap.add_argument("--resume-anyway", action="store_true")
    a = ap.parse_args()
    rows = [r for p_ in CSVS.values() if os.path.exists(p_) for r in csv.DictReader(open(p_))]
    if a.summary:
        summarize(rows)
        return
    for part in (("full", "reduced") if a.part == "all" else (a.part,)):
        csv_ = CSVS[part]
        mixed = provenance.check_resume(csv_, a.resume_anyway)
        done = {(r["case"], r["level"], str(r["param"]), int(r["seed"])) for r in rows if r["part"] == part}
        if part == "full":
            jobs = [("full", sc, lv, s) for s in SEEDS_FULL for sc in SCEN for lv in LEVELS]
            todo = [j for j in jobs if (j[1], j[2], "", j[3]) not in done]
        else:
            jobs = [("reduced", sc, lv, "", s) for s in SEEDS_RED for sc in SCEN for lv in LEVELS]
            jobs += [("reduced", c, "limit", k, s) for s in SEEDS_RED for c in ("scale_dsn", "scale_auto")
                     for k in (0.0,) + SCALES]
            jobs += [("reduced", "dist", "limit", (d_, on), s) for s in SEEDS_RED for d_ in DISTS for on in (0, 1)]

            def key(j):
                p_ = j[3]
                ps = "" if p_ == "" else (f"{p_[0]:g}:{p_[1]}" if isinstance(p_, tuple) else str(p_))
                return (j[1], j[2], ps, j[4])
            todo = [j for j in jobs if key(j) not in done]
        new = not os.path.exists(csv_)
        with open(csv_, "a", newline="") as fh, Pool(a.nproc) as pool:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            for row in pool.imap_unordered(one, todo, chunksize=2):
                w.writerow(row)
                fh.flush()
                rows.append({k: str(v) for k, v in row.items()})
        provenance.stamp(csv_, mixed)
    summarize(rows)


if __name__ == "__main__":
    main()
