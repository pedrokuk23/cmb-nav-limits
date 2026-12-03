"""Writes the simulated numbers quoted in the article as LaTeX macros, from the files in results/.

Every number of the article that comes from a simulation is a macro defined here (\\newcommand{\\GapLimitCm}{2.97}),
so the text, the tables and the captions cannot drift from the result files. A value whose result file is missing
is written as a red question mark, so a partial run still compiles.

Usage (from the repository root): python studies/make_numbers.py [--out PATH]   (default: results/numbers.tex)
Also writes results/numbers.csv (macro, value, source) for checking.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re

import numpy as np

RES = os.path.join(os.path.dirname(__file__), "..", "results")
MISSING = r"\textcolor{red}{?}"
OUT = {}
SRC = {}


def read(name):
    p = os.path.join(RES, name)
    return list(csv.DictReader(open(p, newline=""))) if os.path.exists(p) else None


def rms(x):
    x = [float(v) for v in x]
    return float(np.sqrt(np.mean(np.square(x)))) if x else float("nan")


def boot(x, n=10_000, seed=2026):
    x = np.asarray([float(v) for v in x])
    rng = np.random.default_rng(seed)
    b = np.sqrt(np.mean(np.square(x[rng.integers(0, x.size, (n, x.size))]), axis=1))
    return np.percentile(b, [16, 84, 2.5, 97.5])


def sig(v, n=2):
    """Round to n significant figures, plain decimal notation."""
    if v is None or not np.isfinite(v):
        return MISSING
    if v == 0:
        return "0"
    d = n - int(np.floor(np.log10(abs(v)))) - 1
    r = round(v, d)
    txt = f"{abs(r):.{max(d, 0)}f}"
    return txt if r >= 0 else r"\ensuremath{-}" + txt


def put(name, value, source, n=2, scale=1.0):
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(name)
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        OUT[name] = MISSING
    elif isinstance(value, str):
        OUT[name] = value
    else:
        OUT[name] = sig(value * scale, n)
    SRC[name] = source


def num_word(k):
    return {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 10: "ten", 12: "twelve"}.get(k, str(k))


# ------------------------------------------------------------------------------------------------ full simulator
def gap_levels():
    rr = read("ratio_study.csv")
    if rr is None:
        return
    lv = lambda c: [float(r["ev_end"]) for r in rr if r["group"] == "levels" and r["case"] == c]
    w3 = lambda c: np.mean([float(r["within3"]) for r in rr if r["group"] == "levels" and r["case"] == c])
    seeds = sorted({int(r["seed"]) for r in rr if r["group"] == "levels"})
    put("NSeedsFull", str(len(seeds)), "ratio_study levels")
    put("NSeedsFullWord", num_word(len(seeds)), "ratio_study levels")
    src = "ratio_study.csv levels"
    for c, m in (("dyn", "Dyn"), ("today", "Today"), ("req", "Req"), ("ratio", "Ratio"), ("metro", "Metro")):
        put(f"Gap{m}", rms(lv(c)), src)
    put("GapLimitCm", rms(lv("limit")), src, 2, 100)
    put("GapLimitMm", rms(lv("limit")), src, 3, 1000)
    put("GapImuMm", rms(lv("imu")), src, 2, 1000)
    put("GapXnavMm", rms(lv("xnav")), src, 2, 1000)
    put("GapLimitZodiRW", rms(lv("limit_z")), src, 2)
    put("GapLimitZodiRWWithin", w3("limit_z"), src, 2)
    put("GapLimitNoZodiCm", rms(lv("limit_no_z")), src, 2, 100)
    put("ReqOverImu", rms(lv("req")) / rms(lv("imu")), src, 1)
    put("LimitOverImu", rms(lv("limit")) / rms(lv("imu")), src, 2)
    put("TodayOverImu", rms(lv("today")) / rms(lv("imu")), src, 2)
    put("TodayOverXnav", rms(lv("today")) / rms(lv("xnav")), src, 2)
    for c, m in (("limit", "Limit"), ("imu", "Imu"), ("xnav", "Xnav"), ("metro", "Metro")):
        lo, hi, lo95, hi95 = boot(lv(c))
        sc, n = (100, 2) if c in ("limit",) else ((1000, 2) if c in ("imu", "xnav") else (1, 2))
        put(f"Gap{m}Lo", lo, src + " bootstrap 68%", n, sc)
        put(f"Gap{m}Hi", hi, src + " bootstrap 68%", n, sc)
        put(f"Gap{m}LoNf", lo95, src + " bootstrap 95%", n, sc)
        put(f"Gap{m}HiNf", hi95, src + " bootstrap 95%", n, sc)

    # gain sweeps (group gain: NET 0.3; gain_met: NET 0.083), load (NET 0.083), attitude
    g = lambda grp, case, p: rms([r["ev_end"] for r in rr if r["group"] == grp and r["case"] == case
                                  and abs(float(r["param"]) - p) < 1e-9])
    for grp, m in (("gain", "A"), ("gain_met", "B")):
        for case, cm in (("differential", "Diff"), ("total", "Tot")):
            for p, pm in ((1.0, "One"), (10.0, "Ten"), (100.0, "Hundred")):
                put(f"Gain{m}{cm}{pm}", g(grp, case, p), f"ratio_study.csv {grp}", 2)
    for p, pm in ((3.0, "Three"), (30.0, "Thirty"), (300.0, "ThreeHundred"), (1000.0, "OneThousand"),
                  (3000.0, "ThreeThousand")):
        put(f"LoadMet{pm}", g("load", "total", p), "ratio_study.csv load", 2)
    cases_att = sorted({r["case"] for r in rr if r["group"] == "attitude"})
    for p, pm in ((1.0, "OneArcsec"), (0.1, "TenthArcsec"), (0.01, "TenMas"), (0.001, "OneMas")):   # arcsec
        put(f"Att{pm}", rms([r["ev_end"] for r in rr if r["group"] == "attitude"
                             and abs(float(r["param"]) - p) < 1e-9]), "ratio_study.csv attitude", 2)
    del cases_att
    ref = g("attitude", "total", 0.001)
    put("AttOneArcsecFac", g("attitude", "total", 1.0) / ref, "ratio_study.csv attitude", 2)
    put("AttTenthArcsecPct", 100 * (g("attitude", "total", 0.1) / ref - 1), "ratio_study.csv attitude", 1)
    put("LoadMetThreeHundredPct", 100 * (g("load", "total", 300.0) / g("load", "total", 3.0) - 1), "ratio_study load", 1)
    put("LoadMetOneThousandPct", 100 * (g("load", "total", 1000.0) / g("load", "total", 3.0) - 1), "ratio_study load", 2)


def recovery():
    p = os.path.join(RES, "ratio_study.md")
    if not os.path.exists(p):
        return
    txt = open(p).read()
    first = txt.split("## 5. Lost-state recovery")[-1].split("Days until the velocity error")[0]
    for line in first.splitlines():
        if line.startswith("| Limit"):
            put("RecLimitDayLast", float(line.strip("|").split("|")[-1].split("/")[0]), "ratio_study.md recovery", 1)
    blk = txt.split("Days until the velocity error drops below the threshold")[-1]
    keys = {"Today": "Today", "Requirements": "Req", "Ratio": "Ratio", "Metrology": "Metro", "Limit": "Limit",
            "Asteroids": "Ast", "XNAV": "Xnav", "CeleNav": "Cele"}
    for line in blk.splitlines():
        if not line.startswith("| ") or line.startswith("| Case"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        k = next((v for kk, v in keys.items() if cells[0].startswith(kk)), None)
        if k is None:
            continue
        for thr, val in zip(("A", "B", "C", "D"), cells[1:5]):
            put(f"Rec{k}{thr}", "---" if val == "not reached" else val, "ratio_study.md recovery")


def consistency():
    rows = read("consistency_study.csv")
    if rows is None:
        return
    src = "consistency_study.csv"
    ukf = lambda c: [r for r in rows if r["case"] == c and r["filter"] == "ukf"]
    nees = {c: np.mean([float(r["nees_full_mean"]) for r in ukf(c)]) / 3
            for c in ("today", "req", "ratio", "metro", "limit", "dyn", "imu", "xnav")}
    cmb = [nees[c] for c in ("today", "ratio", "metro", "limit")]
    put("NeesCmbLo", min(cmb), src, 2)
    put("NeesCmbHi", max(cmb), src, 2)
    put("NeesRefLo", min(nees[c] for c in ("dyn", "imu", "xnav")), src, 2)
    put("NeesRefHi", max(nees[c] for c in ("dyn", "imu", "xnav")), src, 2)
    put("NeesReq", nees["req"], src, 3)
    put("NeesXnav", 3 * nees["xnav"], src, 2)
    put("SigmaInflationMax", float(np.sqrt(max(cmb))), src, 2)
    worst = min(np.mean([float(r[f"within3_{a}"]) for r in ukf("req")]) for a in "xyz")
    put("ReqWithinWorstAxis", worst, src, 2)
    w_cmb = [min(np.mean([float(r[f"within3_{a}"]) for r in ukf(c)]) for a in "xyz")
             for c in ("ratio", "metro", "limit")]
    put("CmbWithinWorstAxis", min(w_cmb), src, 2)
    for f, m in (("ukf", "Ukf"), ("ekf_an", "Ekf"), ("pf", "Pf")):
        s_ = [r for r in rows if r["case"] == "req" and r["filter"] == f and int(r["seed"]) in (1, 2)]
        put(f"Filt{m}Err", rms([r["ev_end"] for r in s_]), src + " req seeds 1-2", 3)
        put(f"Filt{m}Nees", np.mean([float(r["nees_full_mean"]) for r in s_]) if s_ else None, src, 3)
    pf = [r for r in rows if r["filter"] == "pf" and r.get("pf_ess_median")]
    if pf:
        put("PfUpdates", str(int(pf[0]["pf_updates"])), src)
        put("PfFallbacks", str(max(int(r["pf_fallbacks"]) for r in pf)), src)


def floor_budget():
    rows = read("floor_budget_study.csv")
    if rows is None:
        return
    ev = {k: rms([r["ev_end"] for r in rows if r["step"] == k]) for k in "ABCDEFGH"}
    for k, v in ev.items():
        put(f"Budget{k}", v, "floor_budget_study.csv", 3, 1000)
    put("BudgetAB", ev["B"] / ev["A"], "floor_budget_study.csv", 2)
    put("BudgetBC", ev["C"] / ev["B"], "floor_budget_study.csv", 2)
    put("BudgetCD", 100 * (ev["D"] / ev["C"] - 1), "floor_budget_study.csv", 2)
    put("BudgetPenalty", ev["H"] / ev["A"], "floor_budget_study.csv", 2)
    w = lambda k: np.mean([float(r["within3"]) for r in rows if r["step"] == k])
    put("BudgetWithinD", w("D"), "floor_budget_study.csv", 2)
    put("BudgetWithinE", w("E"), "floor_budget_study.csv", 2)


def robustness_chromatic():
    rows = read("robustness_study.csv")
    if rows is not None:
        g = lambda grp, p: rms([r["ev_end"] for r in rows if r["group"] == grp and r["param"] == p])
        for p, pm in (("3.0", "Three"), ("30.0", "Thirty"), ("300.0", "ThreeHundred"), ("1000.0", "OneThousand"),
                      ("3000.0", "ThreeThousand")):
            put(f"LoadLim{pm}", g("load_limit", p), "robustness_study.csv load_limit", 3)
        base = g("load_limit", "3.0")
        put("LoadLimThreeHundredPct", 100 * (g("load_limit", "300.0") / base - 1), "robustness", 2)
        put("LoadLimOneThousandFac", g("load_limit", "1000.0") / base, "robustness", 2)
        comp = {r["case"] for r in rows if r["group"] == "composition"}
        for c in comp:
            put("Comp" + "".join(w.capitalize() for w in re.split(r"[^a-z]+", c.lower()) if w),
                rms([r["ev_end"] for r in rows if r["group"] == "composition" and r["case"] == c]),
                "robustness_study.csv composition", 3)
    rows = read("chromatic_study.csv")
    if rows is not None:
        key = "drift_ppm"
        for p, pm in ((0.01, "Hundredth"), (0.1, "Tenth"), (1.0, "One")):
            put(f"Kappa{pm}Pct", 100 * (rms([r["ev_end"] for r in rows if abs(float(r[key]) - p) < 1e-12])
                                         / rms([r["ev_end"] for r in rows if abs(float(r[key]) - 0.01) < 1e-12]) - 1),
                "chromatic_study.csv", 2)
            put(f"Kappa{pm}Cm", rms([r["ev_end"] for r in rows if abs(float(r[key]) - p) < 1e-12]),
                "chromatic_study.csv", 2, 100)


def gap_study():
    rows = read("gap_study.csv")
    if rows is None:
        return
    src = "gap_study.csv"
    noan = [r for r in rows if r["group"] == "cases" and r["case"] == "A" and r["anomaly"] == "False"]
    vals = [rms([r["ev_end"] for r in noan if float(r["gap_d"]) == g]) for g in (15.0, 30.0, 60.0, 85.0)]
    put("DynNoAnomLoMm", min(vals), src, 1, 1000)
    put("DynNoAnomHiMm", max(vals), src, 1, 1000)
    ideal = [r for r in rows if r["group"] == "net_ideal"]
    dyn60 = rms([r["ev_end"] for r in rows if r["group"] == "cases" and r["case"] == "A"
                 and r["anomaly"] == "True" and float(r["gap_d"]) == 60.0])
    for net, m in ((0.3, "PtThree"), (1.0, "One")):
        v = rms([r["ev_end"] for r in ideal if abs(float(r["net_eff"]) - net) < 1e-9])
        put(f"IdealNet{m}", v, src, 2)
        put(f"IdealNet{m}Ratio", v / dyn60, src, 2)
    put("NSeedsGap", str(len({r["seed"] for r in rows})), src)


def systematics():
    rows = read("systematics_study.csv")
    if rows is None:
        return
    src = "systematics_study.csv"
    seeds = {r["seed"] for r in rows}
    put("NSeedsSys", str(len(seeds)), src)
    v = lambda lv, c, p: rms([r["ev_end"] for r in rows if r["level"] == lv and r["case"] == c
                             and abs(float(r["param"]) - p) <= 1e-12 * max(1, p)])
    w = lambda lv, c, p: np.mean([float(r["within3"]) for r in rows if r["level"] == lv and r["case"] == c
                                  and abs(float(r["param"]) - p) <= 1e-12 * max(1, p)])
    for lv, L in (("limit", "Lim"), ("metro", "Met")):
        b = v(lv, "base", 0.0)
        put(f"Sys{L}Base", b, src, 3)
        for p, pm in ((1e-6, "Six"), (1e-5, "Five"), (1e-4, "Four"), (1e-3, "Three")):
            put(f"Sys{L}SlNone{pm}", v(lv, "sl_none", p), src, 2)
            put(f"Sys{L}SlNone{pm}Pct", 100 * (v(lv, "sl_none", p) / b - 1), src, 2)
        put(f"Sys{L}SlNoneThreeWithin", w(lv, "sl_none", 1e-3), src, 2)
        for p, pm in ((1e-4, "Four"), (1e-3, "Three"), (1e-2, "Two")):
            put(f"Sys{L}SlModel{pm}", v(lv, "sl_model", p), src, 2)
        for p, pm in ((0.03, "PtZeroThree"), (0.1, "PtOne"), (0.3, "PtThree"), (1.0, "One"), (3.0, "Three")):
            put(f"Sys{L}SsDrift{pm}", v(lv, "ss_drift", p), src, 2)
            put(f"Sys{L}SsDrift{pm}Pct", 100 * (v(lv, "ss_drift", p) / b - 1), src, 2)
    put("SysLimSlEstThree", v("limit", "sl_est", 1e-3), src, 2)
    put("SysLimSlEstTwo", v("limit", "sl_est", 1e-2), src, 2)
    for p, pm in ((1.0, "One"), (10.0, "Ten"), (100.0, "Hundred")):
        put(f"SysLimSsConst{pm}", v("limit", "ss_const", p), src, 2)
    put("SysLimSsConstHundredPct", 100 * (v("limit", "ss_const", 100.0) / v("limit", "base", 0.0) - 1), src, 2)
    put("SysLimSsEstPtThree", v("limit", "ss_drift_est", 0.3), src, 2)
    put("SysLimSsEstOne", v("limit", "ss_drift_est", 1.0), src, 2)
    put("SysLimSsEstOneWithin", w("limit", "ss_drift_est", 1.0), src, 2)
    put("SysLimSsDriftOneWithin", w("limit", "ss_drift", 1.0), src, 2)
    put("SysLimSsTwoH", v("limit", "ss_drift_2h", 1.0), src, 2)
    put("SysLimSsTenD", v("limit", "ss_drift_10d", 1.0), src, 2)


def competitor_gap():
    rows = read("competitor_gap.csv")
    if rows is None:
        return
    src = "competitor_gap.csv"
    v = lambda c: rms([r["ev_end"] for r in rows if r["part"] == "gap" and r["case"] == c])
    s = lambda c: rms([r["sv_end"] for r in rows if r["part"] == "gap" and r["case"] == c])
    names = {"imu": "Imu", "imu_b1": "ImuBOne", "imu_b3": "ImuBThree", "imu_b10": "ImuBTen", "imu_b30": "ImuBThirty",
             "imu_sf1": "ImuSf", "imu_mis1": "ImuMis", "imu_all": "ImuAll", "xnav": "Xnav", "xnav_s3": "XnavSThree",
             "xnav_s10": "XnavSTen", "xnav_s30": "XnavSThirty", "dyn": "Dyn", "dyn_unk": "DynUnk",
             "imu_unk": "ImuUnk", "xnav_unk": "XnavUnk", "metro_unk": "MetroUnk", "limit_unk": "LimitUnk"}
    for c, m in names.items():
        put(f"Cg{m}Mm", v(c), src, 2, 1000)
        put(f"Cg{m}", v(c), src, 2)
    for y, ym in (("1e-12", "Twelve"), ("1e-11", "Eleven"), ("1e-10", "Ten")):
        put(f"CgClk{ym}Mm", v(f"xnav_y{y}"), src, 2, 1000)
        put(f"CgClk{ym}EstMm", v(f"xnav_y{y}_est"), src, 2, 1000)
    put("CgXnavUnkSigMm", s("xnav_unk"), src, 2, 1000)
    # IMU bias at which the IMU error equals the photon-limit CMB error (log-log interpolation)
    rr = read("ratio_study.csv")
    if rr is not None:
        lim = rms([r["ev_end"] for r in rr if r["group"] == "levels" and r["case"] == "limit"])
        b = np.array([1.0, 3.0, 10.0, 30.0])
        e = np.array([v(f"imu_b{int(x)}") for x in b])
        put("ImuBiasCross", float(np.exp(np.interp(np.log(lim), np.log(e), np.log(b)))), src, 1)
        k = np.array([1.0, 3.0, 10.0, 30.0])
        ex = np.array([v("xnav"), v("xnav_s3"), v("xnav_s10"), v("xnav_s30")])
        put("XnavScaleCross", float(np.exp(np.interp(np.log(lim), np.log(ex), np.log(k)))), src, 1)
        today = rms([r["ev_end"] for r in rr if r["group"] == "levels" and r["case"] == "today"])
        worst = max(v("imu_b30"), v("imu_all"), v("xnav_s30"), v(f"xnav_y1e-10"))
        put("TodayOverWorstDegraded", today / worst, src, 1)


def competitor_slow():
    rows = read("competitor_slow.csv")
    if rows is None:
        return
    src = "competitor_slow.csv"
    v = lambda c: rms([r["ev_end"] for r in rows if r["case"] == c])
    for c, m in (("dyn_slow3", "DynSlowThree"), ("imu_slow3", "ImuSlowThree"), ("imu_slow10", "ImuSlowTen"),
                 ("xnav_slow3", "XnavSlowThree"), ("metro_slow3", "MetroSlowThree"),
                 ("limit_slow3", "LimitSlowThree"), ("limit_slow10", "LimitSlowTen")):
        put(f"Cs{m}", v(c), src, 2)
        put(f"Cs{m}Mm", v(c), src, 2, 1000)
        put(f"Cs{m}Cm", v(c), src, 2, 100)


# ------------------------------------------------------------------------------------------------ reduced model
def deep():
    cal = read("deep_space_calibrated_study.csv")
    base = read("deep_space_study.csv")
    sky, los, rsky = "v error plane of sky [m/s]", "v error line of sight [m/s]", "r error plane of sky [km]"
    if base is not None:
        pick = lambda grp, case, col: next((float(r[col]) for r in base if r["group"] == grp and r["case"] == case),
                                           None)
        put("DeepMonthlyCm", pick("2", "Monthly DSN", sky), "deep_space_study.csv", 2, 100)
        put("DeepMonthlyKm", pick("2", "Monthly DSN", rsky), "deep_space_study.csv", 2)
        put("DeepWeeklyDdorCm", pick("2", "Weekly DSN + ΔDOR 5 nrad", sky), "deep_space_study.csv", 2, 100)
        put("DeepWeeklyDdorKm", pick("2", "Weekly DSN + ΔDOR 5 nrad", rsky), "deep_space_study.csv", 2)
    if cal is not None:
        pick = lambda grp, case, col: next((float(r[col]) for r in cal if r["group"] == grp and r["case"] == case
                                            and r[col] != ""), None)
        src = "deep_space_calibrated_study.csv"
        put("DeepDsnLimitCm", pick("3", "+ CMB limit_sim", sky), src, 2, 100)
        put("DeepDsnLimitKm", pick("3", "+ CMB limit_sim", rsky), src, 2)
        put("DeepDsnMetroCm", pick("3", "+ CMB metrology_sim", sky), src, 2, 100)
        put("DeepDsnReqCm", pick("3", "+ CMB requirements_sim", sky), src, 2, 100)
        put("DeepDsnRatioCm", pick("3", "+ CMB ratio_sim", sky), src, 2, 100)
        put("DeepDsnAnaMm", pick("3", "+ CMB limit", sky), src, 2, 1000)
        m = pick("3", "Monthly DSN", sky)
        put("DeepDsnGain", m / pick("3", "+ CMB limit_sim", sky) if m else None, src, 2)
        for case, mm in (("Dynamics only", "Dyn"), ("IMU", "Imu"), ("XNAV", "Xnav"), ("CMB requirements_sim", "Req"),
                         ("CMB ratio_sim", "Ratio"), ("CMB metrology_sim", "Metro"), ("CMB limit_sim", "Limit"),
                         ("CMB limit", "Ana")):
            put(f"Auto{mm}SkyMm", pick("4b", case, sky), src, 2, 1000)
            put(f"Auto{mm}LosMm", pick("4b", case, los), src, 2, 1000)
            put(f"Auto{mm}Sky", pick("4b", case, sky), src, 2)
            put(f"Auto{mm}Los", pick("4b", case, los), src, 2)
            put(f"Auto{mm}SkyCm", pick("4b", case, sky), src, 2, 100)
        a = pick("calibration", "limit", "v error total [m/s]")
        put("GapAnaMm", a, src, 2, 1000)
    fit = read("deep_space_calibration_fit.csv")
    if fit is not None:
        for r in fit:
            m = {"requirements_sim": "Req", "ratio_sim": "Ratio", "metrology_sim": "Metro", "limit_sim": "Limit"}[r["level"]]
            put(f"Cal{m}Sig", float(r["fitted_sigma"]), "deep_space_calibration_fit.csv", 2)
            put(f"Cal{m}Bias", float(r["fitted_bias"]), "deep_space_calibration_fit.csv", 2)
            put(f"Cal{m}SigMm", float(r["fitted_sigma"]), "deep_space_calibration_fit.csv", 2, 1000)
            put(f"Cal{m}BiasMm", float(r["fitted_bias"]), "deep_space_calibration_fit.csv", 2, 1000)
    cd = read("competitor_deep.csv")
    if cd is not None:
        src = "competitor_deep.csv"
        v = lambda c, col: rms([r[col] for r in cd if r["case"] == c])
        names = {"d_dyn": "Dyn", "d_imu": "Imu", "d_imu_b1": "ImuBOne", "d_imu_b3": "ImuBThree", "d_imu_b10": "ImuBTen",
                 "d_imu_b30": "ImuBThirty", "d_xnav": "Xnav", "d_xnav_s3": "XnavSThree", "d_xnav_s10": "XnavSTen",
                 "d_xnav_s30": "XnavSThirty", "d_xnav_y1e-12": "ClkTwelve", "d_xnav_y1e-12_est": "ClkTwelveEst",
                 "d_xnav_y1e-11": "ClkEleven", "d_xnav_y1e-11_est": "ClkElevenEst", "d_limit": "Limit",
                 "d_dyn_unk": "DynUnk", "d_imu_unk": "ImuUnk", "d_xnav_unk": "XnavUnk", "d_limit_unk": "LimitUnk",
                 "d_dyn_slow3": "DynSlowThree", "d_imu_slow3": "ImuSlowThree", "d_xnav_slow3": "XnavSlowThree",
                 "d_limit_slow3": "LimitSlowThree", "d_dyn_slow10": "DynSlowTen", "d_imu_slow10": "ImuSlowTen",
                 "d_xnav_slow10": "XnavSlowTen", "d_limit_slow10": "LimitSlowTen"}
        for c, m in names.items():
            put(f"Cd{m}SkyMm", v(c, "v_sky"), src, 2, 1000)
            put(f"Cd{m}SkyCm", v(c, "v_sky"), src, 2, 100)
    val()


# ------------------------------------------------------------------------------------- 100 AU, full simulator (v1.2.0)
def full_deep():
    rows = read("deep_full_study.csv")
    if rows is None:
        return
    src = "deep_full_study.csv"
    F = [r for r in rows if r["model"] == "full"]
    v = lambda c, col="v_sky": rms([r[col] for r in F if r["case"] == c])
    has = lambda c: any(r["case"] == c for r in F)
    put("NSeedsDeep", str(len({r["seed"] for r in F if r["case"] == "a_limit"})), src)
    put("NSeedsDeepSens", str(len({r["seed"] for r in F if r["case"] == "a_limit_iv1"})), src)
    lv = (("today", "Today"), ("req", "Req"), ("ratio", "Ratio"), ("metro", "Metro"), ("limit", "Limit"))
    put("FdDsnCm", v("dsn"), src, 2, 100)
    for k, m in lv:
        put(f"FdDsn{m}Cm", v("dsn_" + k), src, 2, 100)
    put("FdDsnGain", v("dsn") / v("dsn_limit"), src, 2)
    put("FdDsnMetroGain", v("dsn") / v("dsn_metro"), src, 2)
    put("FdWeeklyDdorCm", v("dsn_w_ddor"), src, 2, 100)
    for c, m in (("a_dyn", "Dyn"), ("a_imu", "Imu"), ("a_xnav", "Xnav")) + tuple(("a_" + k, mm) for k, mm in lv):
        put(f"FdAuto{m}SkyCm", v(c), src, 2, 100)
        put(f"FdAuto{m}LosCm", v(c, "v_los"), src, 2, 100)
        put(f"FdAuto{m}SkyMm", v(c), src, 2, 1000)
        put(f"FdAuto{m}LosMm", v(c, "v_los"), src, 2, 1000)
        put(f"FdAuto{m}Sky", v(c), src, 2)
        put(f"FdAuto{m}Los", v(c, "v_los"), src, 2)
    put("FdAutoImuOverLimit", v("a_imu") / v("a_limit"), src, 2)
    for pre, m in (("u_", "Unk"), ("s_", "SlowThree"), ("s10_", "SlowTen")):
        for k, mm in (("dyn", "Dyn"), ("imu", "Imu"), ("xnav", "Xnav"), ("metro", "Metro"), ("limit", "Limit")):
            if has(pre + k):
                put(f"Fd{mm}{m}SkyCm", v(pre + k), src, 2, 100)
                put(f"Fd{mm}{m}SkyMm", v(pre + k), src, 2, 1000)
    for c, m in (("a_imu_b3", "ImuBThree"), ("a_imu_b30", "ImuBThirty"), ("a_xnav_s30", "XnavSThirty"),
                 ("a_xnav_y1e-11", "ClkEleven")):
        put(f"Fd{m}SkyCm", v(c), src, 2, 100)
        put(f"Fd{m}SkyMm", v(c), src, 2, 1000)
    nees = lambda c: float(np.mean([float(r["nees"]) for r in F if r["case"] == c]))
    cm = [c for c in ("dsn_metro", "dsn_limit", "a_metro", "a_limit", "u_limit", "s_limit") if has(c)]
    put("FdNeesMax", max(nees(c) for c in cm), src, 2)
    put("FdNeesLimit", nees("a_limit"), src, 2)
    for c, m in (("dsn", "Dsn"), ("dsn_limit", "DsnLimit"), ("a_imu", "AutoImu"), ("a_limit", "AutoLimit"),
                 ("a_xnav", "AutoXnav"), ("u_limit", "UnkLimit"), ("u_imu", "UnkImu")):
        b = boot([r["v_sky"] for r in F if r["case"] == c])
        for x, cm_ in zip(b, ("Lo", "Hi", "LoNf", "HiNf")):
            put(f"FdInt{m}{cm_}Cm", x, src, 2, 100)
    for iv, im in ((1.0, "One"), (3.0, "Three"), (30.0, "Thirty")):
        for c, m in (("dsn", "Dsn"), ("dsn_limit", "DsnLimit"), ("a_imu", "AutoImu"), ("a_limit", "AutoLimit"),
                     ("a_xnav", "AutoXnav")):
            if has(f"{c}_iv{iv:g}"):
                put(f"FdIv{im}{m}Cm", v(f"{c}_iv{iv:g}"), src, 2, 100)
    for c, m in (("dsn_limit", "DsnLimit"), ("a_limit", "AutoLimit")):
        if has(c + "_rep30"):
            put(f"FdRep{m}Cm", v(c + "_rep30"), src, 2, 100)
    # robustness (v1.2.2): truth/filter mismatch and observational architecture, 12 seeds
    M = {"s3": "SThree", "s03": "SThird", "t100": "THundred", "f10": "FTen", "det": "Det", "nf": "Nf"}
    C = {"dsn": "Dsn", "dsn_limit": "DsnLimit", "a_imu": "AutoImu", "a_limit": "AutoLimit", "a_xnav": "AutoXnav"}
    for m, mm in M.items():
        for c, cc in C.items():
            if has(f"mm_{m}_{c}"):
                put(f"Mm{mm}{cc}Cm", v(f"mm_{m}_{c}"), src, 2, 100)
                put(f"Mm{mm}{cc}Nees", float(np.mean([float(r["nees"]) for r in F if r["case"] == f"mm_{m}_{c}"])), src, 2)
    A = {"rep60": "RepSixty", "rep90": "RepNinety", "rep180": "RepOneEighty", "tilt20": "TiltTwenty",
         "tilt45": "TiltFortyFive", "w": "Weekly", "q": "Quarterly", "h4": "FourH", "ddor": "Ddor", "st": "St"}
    for a_, aa in A.items():
        for c, cc in (("dsn", "Dsn"), ("dsn_limit", "DsnLimit"), ("a_limit", "AutoLimit"), ("a_imu", "AutoImu")):
            if has(f"ar_{a_}_{c}"):
                put(f"Ar{aa}{cc}Cm", v(f"ar_{a_}_{c}"), src, 2, 100)
                put(f"Ar{aa}{cc}LosCm", v(f"ar_{a_}_{c}", "v_los"), src, 2, 100)
        if has(f"ar_{a_}_dsn") and has(f"ar_{a_}_dsn_limit"):
            put(f"Ar{aa}Gain", v(f"ar_{a_}_dsn") / v(f"ar_{a_}_dsn_limit"), src, 2)
    xc = read("deep_full_crosscheck.csv")
    if xc is None:
        return
    src = "deep_full_crosscheck.csv"
    xv = lambda model, c: rms([r["v_sky"] for r in xc if r["model"] == model and r["case"] == c])
    names = {"dsn": "Dsn", "dsn_metro": "DsnMetro", "dsn_limit": "DsnLimit", "a_dyn": "AutoDyn", "a_imu": "AutoImu",
             "a_xnav": "AutoXnav", "a_metro": "AutoMetro", "a_limit": "AutoLimit", "u_limit": "UnkLimit",
             "u_xnav": "UnkXnav", "s_imu": "SlowImu", "s_xnav": "SlowXnav"}
    for c, m in names.items():
        put(f"Xc{m}FullCm", xv("full", c), src, 2, 100)
        put(f"Xc{m}RedCm", xv("reduced", c), src, 2, 100)
    non = ("dsn", "a_dyn", "a_imu", "a_xnav", "u_dyn", "u_imu", "u_xnav", "s_imu", "s_xnav")
    put("XcNonCmbPct", 100 * max(abs(xv("reduced", c) / xv("full", c) - 1) for c in non), src, 2)
    cmb = ("dsn_limit", "dsn_metro", "a_limit", "a_metro", "a_ratio", "a_req", "u_limit", "u_metro", "s_limit")
    q = [xv("full", c) / xv("reduced", c) for c in cmb]
    put("XcCmbMin", min(q), src, 2)
    put("XcCmbMax", max(q), src, 2)
    put("XcNeesLimit", float(np.mean([float(r["nees"]) for r in xc if r["model"] == "full" and r["case"] == "a_limit"])),
        src, 2)


def val():
    full, red = read("validation_full.csv"), read("validation_reduced.csv")
    if full is None:
        return
    src = "validation_full.csv / validation_reduced.csv"
    cases = ("cal", "g30", "g85", "a01", "a10", "t20", "noz")
    lv = ("req", "ratio", "metro", "limit")
    CN = {"cal": "Cal", "g30": "GThirty", "g85": "GEightyFive", "a01": "AOne", "a10": "ATen", "t20": "TTwenty",
          "noz": "Noz"}
    f = {(c, l): rms([r["ev_end"] for r in full if r["case"] == c and r["level"] == l]) for c in cases for l in lv}
    put("NSeedsVal", str(len({r["seed"] for r in full})), src)
    for c in cases:
        for l in lv:
            m = CN[c] + l.capitalize()
            put(f"Vf{m}", f[(c, l)], src, 2)
    put("NoZodiPct", 100 * (f[("noz", "limit")] / f[("cal", "limit")] - 1), src, 1)
    if red is None:
        return
    rr = {(c, l): rms([r["ev_end"] for r in red if r["case"] == c and r["level"] == l]) for c in cases for l in lv}
    dev = {}
    for c in cases:
        for l in lv:
            m = CN[c] + l.capitalize()
            put(f"Vr{m}", rr[(c, l)], src, 2)
            put(f"Vq{m}", rr[(c, l)] / f[(c, l)], src, 2)
            dev[(c, l)] = abs(rr[(c, l)] / f[(c, l)] - 1)
    put("ValDevLimit", 100 * max(dev[(c, "limit")] for c in cases), src, 2)
    put("ValDevMetro", 100 * max(dev[(c, "metro")] for c in cases), src, 2)
    put("ValDevAll", 100 * max(dev.values()), src, 2)
    worst = max(dev, key=dev.get)
    put("ValWorstCase", f"{worst[0]}/{worst[1]}", src)
    sc = lambda case, k, col: rms([r[col] for r in red if r["case"] == case and r["param"] not in ("",)
                                   and abs(float(r["param"]) - k) < 1e-9])
    ks = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0)
    dsn = {k: sc("scale_dsn", k, "v_sky") for k in ks}
    auto = {k: sc("scale_auto", k, "v_sky") for k in ks}
    for k in ks:
        km = {0.0: "Zero", 0.5: "Half", 1.0: "One", 1.5: "OneHalf", 2.0: "Two", 3.0: "Three", 5.0: "Five"}[k]
        put(f"ScaleDsn{km}Cm", dsn[k], src, 2, 100)
        put(f"ScaleAuto{km}Cm", auto[k], src, 2, 100)
    kd = [k for k in ks[1:] if dsn[k] < dsn[0.0]]
    put("ScaleDsnMaxK", f"{max(kd):g}" if kd else "0", src)
    dd = read("deep_space_calibrated_study.csv")
    imu = next((float(r["v error plane of sky [m/s]"]) for r in (dd or []) if r["group"] == "4b" and r["case"] == "IMU"),
               None)
    if imu is not None:
        ka = [k for k in ks[1:] if auto[k] < imu]
        put("ScaleAutoMaxK", f"{max(ka):g}" if ka else "0", src)
    for d_ in (5.0, 30.0, 100.0, 300.0):
        dm = {5.0: "Five", 30.0: "Thirty", 100.0: "Hundred", 300.0: "ThreeHundred"}[d_]
        for on, om in ((0, "Dsn"), (1, "Cmb")):
            put(f"Dist{dm}{om}Cm", rms([r["v_sky"] for r in red if r["case"] == "dist" and r["param"] == f"{d_:g}:{on}"]),
                src, 2, 100)


def intervals():
    rows = read("seed_intervals.csv")
    if rows is None or "lo95" not in rows[0]:
        return
    sel = {("100 AU, monthly DSN", "Monthly DSN"): "DsnOnly", ("100 AU, monthly DSN", "+ CMB limit_sim"): "DsnLimit",
           ("100 AU, autonomous", "IMU"): "AutoImu", ("100 AU, autonomous", "CMB limit_sim"): "AutoLimit",
           ("100 AU, autonomous", "XNAV"): "AutoXnav"}
    for r in rows:
        for (sc, case), m in sel.items():
            if r["scenario"].startswith(sc) and r["case"] == case:
                for col, cm in (("lo68", "Lo"), ("hi68", "Hi"), ("lo95", "LoNf"), ("hi95", "HiNf")):
                    put(f"Int{m}{cm}Cm", float(r[col]), "seed_intervals.csv", 2, 100)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(RES, "numbers.tex"))
    a = ap.parse_args()
    for f in (gap_levels, recovery, consistency, floor_budget, robustness_chromatic, gap_study, systematics,
              competitor_gap, competitor_slow, deep, intervals, full_deep):
        f()
    cal = os.path.join(RES, "cmb_levels_calibrated.json")
    L = ["% Generated by studies/make_numbers.py from the files in results/ -- do not edit by hand.",
         f"% Calibrated reduced-model levels: {json.load(open(cal)) if os.path.exists(cal) else 'not found'}"]
    for k in sorted(OUT):
        L.append(f"\\newcommand{{\\{k}}}{{{OUT[k]}}}")
    open(a.out, "w").write("\n".join(L) + "\n")
    with open(os.path.join(RES, "numbers.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["macro", "value", "source"])
        for k in sorted(OUT):
            w.writerow([k, OUT[k], SRC[k]])
    print(f"{len(OUT)} macros -> {a.out}; missing: {sum(v == MISSING for v in OUT.values())}")


if __name__ == "__main__":
    main()
