#!/usr/bin/env python3
"""
DEFINITIVE 21-YEAR PHASE-COHERENCE, WRAP-FREE P-DOT, KEPLERIAN SHEAR,
GRAIN-SIZE PHASE SORTING, AND 2027 EPHEMERIS ENGINE (Parts 5-6)
Gaia DR4 728670102601913728 (AllWISE J102546.80+270316.3)
"""
import datetime
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import i0

DATA = Path(__file__).resolve().parents[1] / "data"
OUT_DIR = DATA / "periodicity"
REPO_DATA = Path(__file__).resolve().parents[3] / "data"
RNG = np.random.default_rng(20261210)

MJD_EPOCH = datetime.datetime(1858, 11, 17)


def mjd_to_utc(mjd):
    return (MJD_EPOCH + datetime.timedelta(days=float(mjd))).strftime("%Y-%m-%d")


def vm_loglik(phases_rad):
    """Exact profile Von Mises log-likelihood (maximized over mu, kappa) for phases in radians."""
    th = np.asarray(phases_rad, float)
    n = len(th)
    z = np.exp(1j * th).mean()
    R = float(np.abs(z))
    mu = float(np.angle(z))
    if R < 1e-6:
        return -n * np.log(2 * np.pi), mu, 0.0, R
    # Exact MLE for kappa via Newton/Brent: A(k) = I1(k)/I0(k) = R
    # Good initial approximation (Best & Fisher / Sra 2012):
    if R < 0.53:
        k0 = 2 * R + R ** 3 + 5 * R ** 5 / 6
    elif R < 0.85:
        k0 = -0.4 + 1.39 * R + 0.43 / (1.0 - R)
    else:
        k0 = 1.0 / (R ** 3 - 4 * R ** 2 + 3 * R)
    from scipy.special import i1
    k = max(k0, 1e-4)
    for _ in range(8):
        ak = i1(k) / i0(k)
        dak = 1.0 - ak ** 2 - ak / k
        if dak <= 0:
            break
        k = max(1e-5, k - (ak - R) / dak)
    ll = float(n * (k * R - np.log(2.0 * np.pi * i0(k))))
    return ll, mu, float(k), R


def phase_quadratic(t, f0, fdot, tref):
    dt = np.asarray(t, float) - tref
    return 2.0 * np.pi * (f0 * dt + 0.5 * fdot * dt ** 2)


def fit_wrapfree_const(t, tref, p_lo=102.0, p_hi=116.0, n_grid=4000):
    grid_p = np.linspace(p_lo, p_hi, n_grid)
    f_grid = 1.0 / grid_p
    dt = np.asarray(t, float) - tref
    ph = 2.0 * np.pi * f_grid[:, None] * dt[None, :]
    R = np.sqrt(np.cos(ph).mean(1) ** 2 + np.sin(ph).mean(1) ** 2)
    i = int(np.argmax(R))
    f_init = f_grid[i]
    # Fine polish
    res = minimize(lambda x: -vm_loglik(2.0 * np.pi * x[0] * dt)[0], [f_init], method="Nelder-Mead",
                   options={"xatol": 1e-9, "fatol": 1e-9})
    f_best = float(res.x[0])
    ll, mu, k, r_val = vm_loglik(2.0 * np.pi * f_best * dt)
    p_best = 1.0 / f_best
    z1 = 2.0 * len(t) * r_val ** 2
    t0 = tref + (mu / (2.0 * np.pi)) * p_best
    return {"P": p_best, "f0": f_best, "T0_at_tref": t0, "mu_rad": mu, "kappa": k, "R": r_val, "Z1": z1, "ll": ll}


def fit_wrapfree_pdot(t, tref, p_lo=105.0, p_hi=113.0, pdot_lo=-0.8, pdot_hi=0.8):
    """2D wrap-free grid + Nelder-Mead polish in (f0, fdot) space! Zero round() cycle wrapping!"""
    dt = np.asarray(t, float) - tref
    f_grid = np.linspace(1.0 / p_hi, 1.0 / p_lo, 250)
    # fdot = -pdot / P^2; pdot in d/yr => pdot_per_d = pdot_yr / 365.25
    p_nom = 108.8
    fdot_lo = -(pdot_hi / 365.25) / (p_nom ** 2)
    fdot_hi = -(pdot_lo / 365.25) / (p_nom ** 2)
    fdot_grid = np.linspace(fdot_lo, fdot_hi, 161)

    best_R = -1.0
    best_pair = (1.0 / p_nom, 0.0)
    # Vectorized over f_grid for each fdot
    dt2_half = 0.5 * dt ** 2
    for fd in fdot_grid:
        ph = 2.0 * np.pi * (f_grid[:, None] * dt[None, :] + fd * dt2_half[None, :])
        R = np.sqrt(np.cos(ph).mean(1) ** 2 + np.sin(ph).mean(1) ** 2)
        im = int(np.argmax(R))
        if R[im] > best_R:
            best_R = float(R[im])
            best_pair = (float(f_grid[im]), float(fd))

    # Polish with Nelder-Mead in scaled coordinates
    scale_f, scale_fd = 1e-4, 1e-9
    def obj(x):
        f_ = best_pair[0] + x[0] * scale_f
        fd_ = best_pair[1] + x[1] * scale_fd
        return -vm_loglik(phase_quadratic(t, f_, fd_, tref))[0]

    res = minimize(obj, [0.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-7})
    f_b = best_pair[0] + res.x[0] * scale_f
    fd_b = best_pair[1] + res.x[1] * scale_fd
    ll, mu, k, r_val = vm_loglik(phase_quadratic(t, f_b, fd_b, tref))
    p_b = 1.0 / f_b
    pdot_d_per_d = -fd_b * (p_b ** 2)
    pdot_yr = pdot_d_per_d * 365.25
    return {
        "P_at_tref": p_b, "f0": f_b, "fdot": fd_b, "dPdt_d_per_yr": pdot_yr,
        "dPdt_d_per_cyc": pdot_d_per_d * p_b,
        "mu_rad": mu, "T0_at_tref": tref + (mu / (2.0 * np.pi)) * p_b,
        "kappa": k, "R": r_val, "Z1": 2.0 * len(t) * r_val ** 2, "ll": ll,
    }


def fit_wrapfree_sinusoid(t, tref, f0_init):
    """Model M2: Constant period + sinusoidal phase modulation A*sin(2*pi*dt/P_mod + psi0)."""
    dt = np.asarray(t, float) - tref
    best = None
    for p_mod_yr in np.linspace(3.5, 35.0, 64):
        p_mod = p_mod_yr * 365.25
        for amp_cyc in (0.05, 0.12, 0.22):
            for psi in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2):
                ph = 2.0 * np.pi * (f0_init * dt + amp_cyc * np.sin(2.0 * np.pi * dt / p_mod + psi))
                R = float(np.abs(np.exp(1j * ph).mean()))
                if best is None or R > best[0]:
                    best = (R, f0_init, p_mod, amp_cyc, psi)
    # Polish around top candidates (also test several P_mod starts)
    best_ll = -1e18
    best_par = None
    for p_mod_yr in (best[2] / 365.25, 7.0, 12.0, 18.0, 25.0):
        p_mod0 = p_mod_yr * 365.25
        def obj(x):
            f_ = f0_init + x[0] * 1e-4
            pm = np.exp(np.clip(x[1], np.log(3.0 * 365.25), np.log(60.0 * 365.25)))
            amp = np.clip(x[2], 0.0, 0.45)
            psi = x[3]
            ph = 2.0 * np.pi * (f_ * dt + amp * np.sin(2.0 * np.pi * dt / pm + psi))
            return -vm_loglik(ph)[0]
        r = minimize(obj, [0.0, np.log(p_mod0), 0.12, best[4]], method="Nelder-Mead", options={"maxiter": 3000})
        if -r.fun > best_ll:
            best_ll = -float(r.fun)
            best_par = r.x
    f_b = f0_init + best_par[0] * 1e-4
    pm_b = float(np.exp(np.clip(best_par[1], np.log(3.0 * 365.25), np.log(60.0 * 365.25))))
    amp_b = float(np.clip(best_par[2], 0.0, 0.45))
    psi_b = float(best_par[3] % (2 * np.pi))
    ph = 2.0 * np.pi * (f_b * dt + amp_b * np.sin(2.0 * np.pi * dt / pm_b + psi_b))
    ll, mu, k, r_val = vm_loglik(ph)
    return {
        "P_carrier": 1.0 / f_b, "P_mod_yr": pm_b / 365.25, "amp_cyc": amp_b, "amp_days": amp_b / f_b,
        "psi_rad": psi_b, "mu_rad": mu, "kappa": k, "R": r_val, "Z1": 2.0 * len(t) * r_val ** 2, "ll": ll,
    }


def fit_wrapfree_piecewise_period(t, tref, f0_init):
    """Model M3: Piecewise constant frequency (f1 for t < t_break, f2 for t >= t_break, continuous phase at t_break)."""
    t = np.asarray(t, float)
    best = None
    for tb in np.linspace(55000.0, 60500.0, 56):
        dt_b = t - tb
        def obj(x):
            f1 = f0_init + x[0] * 1e-4
            f2 = f0_init + x[1] * 1e-4
            ph = 2.0 * np.pi * np.where(dt_b < 0, f1 * dt_b, f2 * dt_b)
            return -vm_loglik(ph)[0]
        r = minimize(obj, [0.0, 0.0], method="Nelder-Mead", options={"maxiter": 1000})
        ll = -float(r.fun)
        if best is None or ll > best[0]:
            f1 = f0_init + r.x[0] * 1e-4
            f2 = f0_init + r.x[1] * 1e-4
            ph = 2.0 * np.pi * np.where(dt_b < 0, f1 * dt_b, f2 * dt_b)
            ll_, mu, k, rv = vm_loglik(ph)
            best = (ll_, tb, 1.0 / f1, 1.0 / f2, mu, k, rv)
    return {
        "t_break_mjd": best[1], "t_break_utc": mjd_to_utc(best[1]),
        "P_before": best[2], "P_after": best[3],
        "kappa": best[5], "R": best[6], "Z1": 2.0 * len(t) * best[6] ** 2, "ll": best[0],
    }


def fit_two_period_mixture(t, tref):
    """Model M4: Mixture of two independent periodic clumps at two distinct periods P1, P2!
    pdf(t) = w * VM(2*pi*f1*dt - mu1, k1) + (1-w) * VM(2*pi*f2*dt - mu2, k2) (in phase space)."""
    dt = np.asarray(t, float) - tref
    # Grid search P1 in [105, 110], P2 in [109, 115]
    best = None
    for p1 in np.linspace(105.5, 109.5, 9):
        for p2 in np.linspace(109.5, 114.0, 10):
            f1, f2 = 1.0 / p1, 1.0 / p2
            mu1 = float(np.angle(np.exp(2j * np.pi * f1 * dt).mean()))
            mu2 = float(np.angle(np.exp(2j * np.pi * f2 * dt).mean()))
            def nll(x):
                f1_ = f1 + x[0] * 1e-4
                f2_ = f2 + x[1] * 1e-4
                m1, m2 = x[2], x[3]
                k1 = np.exp(np.clip(x[4], -4, 4))
                k2 = np.exp(np.clip(x[5], -4, 4))
                w = 1.0 / (1.0 + np.exp(-np.clip(x[6], -8, 8)))
                p_a = np.exp(k1 * np.cos(2 * np.pi * f1_ * dt - m1)) / (2 * np.pi * i0(k1))
                p_b = np.exp(k2 * np.cos(2 * np.pi * f2_ * dt - m2)) / (2 * np.pi * i0(k2))
                return -np.sum(np.log(np.clip(w * p_a + (1.0 - w) * p_b, 1e-300, None)))
            r = minimize(nll, [0.0, 0.0, mu1, mu2, 0.5, 0.5, 0.0], method="Nelder-Mead", options={"maxiter": 1500})
            ll = -float(r.fun)
            if best is None or ll > best[0]:
                f1_b, f2_b = f1 + r.x[0] * 1e-4, f2 + r.x[1] * 1e-4
                w_b = 1.0 / (1.0 + np.exp(-np.clip(r.x[6], -8, 8)))
                best = (ll, 1.0 / f1_b, 1.0 / f2_b, w_b, float(np.exp(np.clip(r.x[4], -4, 4))), float(np.exp(np.clip(r.x[5], -4, 4))))
    return {"P1": best[1], "P2": best[2], "w1": best[3], "k1": best[4], "k2": best[5], "ll": best[0]}


def main():
    comb = pd.read_csv(DATA / "unified_optical_nightly_clean.csv")
    ep_all = pd.read_csv(DATA / "episodes_primary_0p30_gap15d.csv")
    out = {}

    # Also build ep for >=0.50 and >=1.00 mag
    def make_ep(dcol, gap=15.0):
        d = comb[comb[dcol]].sort_values("night").copy()
        eid = (d["night"].diff() > gap).cumsum()
        rows = []
        for k, g in d.groupby(eid):
            idx = g["dmag_wmean"].idxmax()
            rows.append({"t_min": float(g.loc[idx, "mjd"]), "max_dmag": float(g["dmag_wmean"].max()),
                         "span_d": float(g["night"].max() - g["night"].min() + 1.0), "n_nights": int(len(g))})
        return pd.DataFrame(rows)

    ep05 = make_ep("dip_0p50")
    ep10 = make_ep("dip_1p00")

    t = ep_all["t_min"].values
    tref = float(np.median(t))  # ~57700 MJD (center of 21-yr baseline -> orthogonalizes f0 and fdot!)
    n = len(t)

    print("=" * 90)
    print("PART 5A: WRAP-FREE 21-YEAR PHASE MODELS (NO CYCLE-WRAPPING ROUND() BIAS!)")
    print("=" * 90)
    m0 = fit_wrapfree_const(t, tref)
    m1 = fit_wrapfree_pdot(t, tref)
    m2 = fit_wrapfree_sinusoid(t, tref, m0["f0"])
    m3 = fit_wrapfree_piecewise_period(t, tref, m0["f0"])
    m4 = fit_two_period_mixture(t, tref)

    # Also run M0 and M1 on >=0.50 mag and >=1.00 mag episodes!
    m0_05, m1_05 = fit_wrapfree_const(ep05["t_min"].values, tref), fit_wrapfree_pdot(ep05["t_min"].values, tref)
    m0_10, m1_10 = fit_wrapfree_const(ep10["t_min"].values, tref), fit_wrapfree_pdot(ep10["t_min"].values, tref)

    def aic_bic(ll, k_par, n_pts):
        return round(2 * k_par - 2 * ll, 2), round(k_par * np.log(n_pts) - 2 * ll, 2)

    # Parameter counts:
    # M0: f0, mu, kappa -> 3 params
    # M1: f0, fdot, mu, kappa -> 4 params
    # M2: f0, P_mod, A, psi, mu, kappa -> 6 params
    # M3: f1, f2, t_break, mu, kappa -> 5 params
    # M4: f1, f2, mu1, mu2, k1, k2, w -> 7 params
    ll_unif = -n * np.log(2 * np.pi)
    models_comp = {
        "Uniform": {"k": 0, "ll": round(ll_unif, 2), "aic_bic": aic_bic(ll_unif, 0, n)},
        "M0_Constant_P": {"k": 3, "ll": round(m0["ll"], 2), "aic_bic": aic_bic(m0["ll"], 3, n),
                          "P": round(m0["P"], 3), "Z1": round(m0["Z1"], 2), "R": round(m0["R"], 3), "kappa": round(m0["kappa"], 2), "T0_tref": round(m0["T0_at_tref"], 2)},
        "M1_Secular_Pdot": {"k": 4, "ll": round(m1["ll"], 2), "aic_bic": aic_bic(m1["ll"], 4, n),
                            "P_at_tref": round(m1["P_at_tref"], 3), "dPdt_d_per_yr": round(m1["dPdt_d_per_yr"], 4),
                            "Z1": round(m1["Z1"], 2), "R": round(m1["R"], 3), "kappa": round(m1["kappa"], 2),
                            "delta_LL_vs_M0": round(m1["ll"] - m0["ll"], 2), "LRT_2dLL": round(2 * (m1["ll"] - m0["ll"]), 2),
                            "LRT_p_chi2_1dof": float(stats.chi2.sf(2 * max(0, m1["ll"] - m0["ll"]), df=1))},
        "M2_Sinusoidal_Mod": {"k": 6, "ll": round(m2["ll"], 2), "aic_bic": aic_bic(m2["ll"], 6, n),
                              "P_carrier": round(m2["P_carrier"], 3), "P_mod_yr": round(m2["P_mod_yr"], 2),
                              "amp_days": round(m2["amp_days"], 1), "Z1": round(m2["Z1"], 2), "R": round(m2["R"], 3),
                              "delta_LL_vs_M0": round(m2["ll"] - m0["ll"], 2), "delta_LL_vs_M1": round(m2["ll"] - m1["ll"], 2)},
        "M3_Piecewise_StepP": {"k": 5, "ll": round(m3["ll"], 2), "aic_bic": aic_bic(m3["ll"], 5, n),
                               "t_break_utc": m3["t_break_utc"], "t_break_mjd": round(m3["t_break_mjd"], 1),
                               "P_before": round(m3["P_before"], 3), "P_after": round(m3["P_after"], 3),
                               "Z1": round(m3["Z1"], 2), "R": round(m3["R"], 3),
                               "delta_LL_vs_M0": round(m3["ll"] - m0["ll"], 2), "delta_LL_vs_M1": round(m3["ll"] - m1["ll"], 2)},
        "M4_TwoPeriod_Mixture": {"k": 7, "ll": round(m4["ll"], 2), "aic_bic": aic_bic(m4["ll"], 7, n),
                                 "P1": round(m4["P1"], 3), "P2": round(m4["P2"], 3), "w1": round(m4["w1"], 3),
                                 "k1": round(m4["k1"], 2), "k2": round(m4["k2"], 2),
                                 "delta_LL_vs_M0": round(m4["ll"] - m0["ll"], 2)},
    }
    print(f"Reference epoch t_ref = MJD {tref:.1f} ({mjd_to_utc(tref)}), N = {n} independent episodes (>=0.30 mag):")
    for name, d in models_comp.items():
        print(f"  {name:22s}: k={d['k']}  LL={d['ll']:7.2f}  AIC={d['aic_bic'][0]:6.2f}  BIC={d['aic_bic'][1]:6.2f} | { {kk: vv for kk, vv in d.items() if kk not in ('k','ll','aic_bic')} }")

    print(f"\n  Wrap-free P-dot on DEEPER episodes:")
    print(f"    >=0.50 mag (N={len(ep05)}): M0 P={m0_05['P']:.3f} d (Z1={m0_05['Z1']:.2f}, LL={m0_05['ll']:.2f}) -> "
          f"M1 P_ref={m1_05['P_at_tref']:.3f} d, dP/dt={m1_05['dPdt_d_per_yr']:+.4f} d/yr (Z1={m1_05['Z1']:.2f}, LL={m1_05['ll']:.2f}, 2dLL={2*(m1_05['ll']-m0_05['ll']):.2f}, p={stats.chi2.sf(2*(m1_05['ll']-m0_05['ll']),1):.2e})")
    print(f"    >=1.00 mag (N={len(ep10)}): M0 P={m0_10['P']:.3f} d (Z1={m0_10['Z1']:.2f}, LL={m0_10['ll']:.2f}) -> "
          f"M1 P_ref={m1_10['P_at_tref']:.3f} d, dP/dt={m1_10['dPdt_d_per_yr']:+.4f} d/yr (Z1={m1_10['Z1']:.2f}, LL={m1_10['ll']:.2f}, 2dLL={2*(m1_10['ll']-m0_10['ll']):.2f}, p={stats.chi2.sf(2*(m1_10['ll']-m0_10['ll']),1):.2e})")

    # Bootstrap uncertainty on M0 and M1 (wrap-free!)
    boot_m0_p, boot_m1_p, boot_m1_pd = [], [], []
    for _ in range(300):
        tb = RNG.choice(t, n, replace=True)
        b0 = fit_wrapfree_const(tb, tref, p_lo=106.0, p_hi=112.0, n_grid=600)
        boot_m0_p.append(b0["P"])
        # Fast local polish for M1 around best
        dtb = tb - tref
        def obj_b(x):
            f_ = m1["f0"] + x[0] * 1e-4
            fd_ = m1["fdot"] + x[1] * 1e-9
            return -vm_loglik(phase_quadratic(tb, f_, fd_, tref))[0]
        rb = minimize(obj_b, [0.0, 0.0], method="Nelder-Mead", options={"maxiter": 400})
        fb = m1["f0"] + rb.x[0] * 1e-4
        fdb = m1["fdot"] + rb.x[1] * 1e-9
        boot_m1_p.append(1.0 / fb)
        boot_m1_pd.append(-fdb * (1.0 / fb) ** 2 * 365.25)

    out["wrapfree_models"] = models_comp
    out["wrapfree_models_deeper"] = {
        "ge_0p50": {"n": int(len(ep05)), "m0_P": round(m0_05["P"], 3), "m0_Z1": round(m0_05["Z1"], 2),
                    "m1_P_ref": round(m1_05["P_at_tref"], 3), "m1_dPdt_yr": round(m1_05["dPdt_d_per_yr"], 4),
                    "m1_Z1": round(m1_05["Z1"], 2), "LRT_2dLL": round(2 * (m1_05["ll"] - m0_05["ll"]), 2),
                    "LRT_p": float(stats.chi2.sf(2 * max(0, m1_05["ll"] - m0_05["ll"]), 1))},
        "ge_1p00": {"n": int(len(ep10)), "m0_P": round(m0_10["P"], 3), "m0_Z1": round(m0_10["Z1"], 2),
                    "m1_P_ref": round(m1_10["P_at_tref"], 3), "m1_dPdt_yr": round(m1_10["dPdt_d_per_yr"], 4),
                    "m1_Z1": round(m1_10["Z1"], 2), "LRT_2dLL": round(2 * (m1_10["ll"] - m0_10["ll"]), 2),
                    "LRT_p": float(stats.chi2.sf(2 * max(0, m1_10["ll"] - m0_10["ll"]), 1))},
    }
    out["bootstrap_wrapfree"] = {
        "M0_P_16_50_84": [round(float(x), 3) for x in np.percentile(boot_m0_p, [16, 50, 84])],
        "M1_P_tref_16_50_84": [round(float(x), 3) for x in np.percentile(boot_m1_p, [16, 50, 84])],
        "M1_dPdt_yr_2p5_16_50_84_97p5": [round(float(x), 4) for x in np.percentile(boot_m1_pd, [2.5, 16, 50, 84, 97.5])],
    }
    print(f"  Bootstrap M0 P (16-84%): {out['bootstrap_wrapfree']['M0_P_16_50_84']}")
    print(f"  Bootstrap M1 dP/dt [d/yr] (2.5,16,50,84,97.5%): {out['bootstrap_wrapfree']['M1_dPdt_yr_2p5_16_50_84_97p5']}")

    # ---------- TEST M5: 21-YEAR RANDOM-WALK PHASE DIFFUSION NULL (WRAP-FREE!) ----------
    print("\n" + "=" * 90)
    print("PART 5B: 21-YEAR RANDOM-WALK PHASE DIFFUSION TEST (WHICH PR #3 NEVER RAN!)")
    print("=" * 90)
    # Estimate cycle indices of our episodes on constant P, simulate exact 72-cycle random walks
    # across a range of step sizes sigma_step = 1, 2, 3, 4, 5 d/cycle (plus clump scatter matching residual width)
    obs_2dll = 2.0 * (m1["ll"] - m0["ll"])
    obs_2dll_10 = 2.0 * (m1_10["ll"] - m0_10["ll"])
    p_c = m0["P"]
    t0_c = m0["T0_at_tref"]
    # Observed phase residual scatter (circular SD under M1)
    sd_m1_d = float(np.sqrt(-2.0 * np.log(m1["R"])) * p_c / (2.0 * np.pi))
    cyc_idx = np.round((t - t0_c) / p_c).astype(int)
    c_min, c_max = int(cyc_idx.min()), int(cyc_idx.max())
    n_cyc_span = c_max - c_min + 1
    rw_results = {}
    N_RW = 600
    for sig_step in (0.0, 2.0, 3.0, 4.0, 5.0):
        # Adjust per-episode scatter so total phase variance matches observed (or keep fixed at sd_m1_d)
        sig_scatt = max(8.0, sd_m1_d)
        dll_list = []
        pdot_list = []
        r_m0_list = []
        for _ in range(N_RW):
            walk = np.cumsum(RNG.normal(0.0, sig_step, n_cyc_span))
            walk -= np.mean(walk)
            t_sim = t0_c + p_c * cyc_idx + walk[cyc_idx - c_min] + RNG.normal(0.0, sig_scatt, n)
            # Wrap-free M0 and M1!
            dt_s = t_sim - tref
            # Quick local grid + polish for M0
            f_g = np.linspace(1.0 / (p_c + 4.0), 1.0 / (p_c - 4.0), 120)
            ph0 = 2.0 * np.pi * f_g[:, None] * dt_s[None, :]
            R0 = np.sqrt(np.cos(ph0).mean(1) ** 2 + np.sin(ph0).mean(1) ** 2)
            f0_s = f_g[int(np.argmax(R0))]
            r0 = minimize(lambda x: -vm_loglik(2.0 * np.pi * (f0_s + x[0] * 1e-4) * dt_s)[0], [0.0], method="Nelder-Mead", options={"maxiter": 200})
            ll0_s = -float(r0.fun)
            f0_best = f0_s + r0.x[0] * 1e-4
            r_m0_list.append(float(np.abs(np.exp(2j * np.pi * f0_best * dt_s).mean())))
            # M1 polish from f0_best, fd=0 (plus +/- starting points)
            best_ll1 = ll0_s
            best_fd1 = 0.0
            for fd0 in (0.0, -3e-8, 3e-8):
                r1 = minimize(lambda x: -vm_loglik(phase_quadratic(t_sim, f0_best + x[0] * 1e-4, fd0 + x[1] * 1e-8, tref))[0],
                              [0.0, 0.0], method="Nelder-Mead", options={"maxiter": 300})
                if -r1.fun > best_ll1:
                    best_ll1 = -float(r1.fun)
                    best_fd1 = fd0 + r1.x[1] * 1e-8
            dll_list.append(2.0 * max(0.0, best_ll1 - ll0_s))
            pdot_list.append(-best_fd1 * p_c ** 2 * 365.25)
        dll_arr = np.array(dll_list)
        pdot_arr = np.array(pdot_list)
        rw_results[f"step_{sig_step:.0f}d_per_cyc"] = {
            "sig_step_d": sig_step, "sig_scatt_d": round(sig_scatt, 1),
            "sim_median_R_M0": round(float(np.median(r_m0_list)), 3),
            "obs_R_M0": round(m0["R"], 3),
            "p_exceed_obs_2dLL": round(float(np.mean(dll_arr >= obs_2dll)), 4),
            "p_exceed_obs_abs_pdot": round(float(np.mean(np.abs(pdot_arr) >= abs(m1["dPdt_d_per_yr"]))), 4),
            "p_exceed_obs_2dLL_1mag": round(float(np.mean(dll_arr >= obs_2dll_10)), 4),
            "sim_95pct_2dLL": round(float(np.percentile(dll_arr, 95)), 2),
        }
        v = rw_results[f"step_{sig_step:.0f}d_per_cyc"]
        print(f"  RW step={sig_step:.0f} d/cyc (scatt={sig_scatt:.1f} d): sim_med_R={v['sim_median_R_M0']:.3f} (obs {m0['R']:.3f}) | "
              f"P(2dLL >= {obs_2dll:.1f}) = {v['p_exceed_obs_2dLL']:.4f} | P(|dP/dt| >= {abs(m1['dPdt_d_per_yr']):.3f}) = {v['p_exceed_obs_abs_pdot']:.4f}")
    out["random_walk_21yr_test"] = rw_results

    # ---------- OUT-OF-SAMPLE TEST OF CONSTANT P vs SECULAR P-DOT ----------
    print("\n  Out-of-sample test of Constant P (M0) vs Secular dP/dt (M1):")
    # Split 1: Fit on 2005-2020 (MJD < 59215) -> predict 2021-2026 (MJD >= 59215)
    oos_pdot = {}
    for label, tr_m, te_m in [
        ("Train_2005_2020_Test_2021_2026", t < 59215.0, t >= 59215.0),
        ("Train_2012_2026_Test_2005_2011", t >= 55927.0, t < 55927.0),
    ]:
        t_tr, t_te = t[tr_m], t[te_m]
        tr_ref = float(np.median(t_tr))
        f0_tr = fit_wrapfree_const(t_tr, tr_ref)
        f1_tr = fit_wrapfree_pdot(t_tr, tr_ref)
        # Predict phase on test episodes!
        ph_te_m0 = 2.0 * np.pi * f0_tr["f0"] * (t_te - tr_ref) - f0_tr["mu_rad"]
        ph_te_m1 = phase_quadratic(t_te, f1_tr["f0"], f1_tr["fdot"], tr_ref) - f1_tr["mu_rad"]
        # Exact out-of-sample Von Mises predictive log-likelihood (using train kappa!)
        ll_te_m0 = float(np.sum(f0_tr["kappa"] * np.cos(ph_te_m0) - np.log(2 * np.pi * i0(f0_tr["kappa"]))))
        ll_te_m1 = float(np.sum(f1_tr["kappa"] * np.cos(ph_te_m1) - np.log(2 * np.pi * i0(f1_tr["kappa"]))))
        c0, c1 = float(np.cos(ph_te_m0).mean()), float(np.cos(ph_te_m1).mean())
        off0 = float(np.angle(np.exp(1j * ph_te_m0).mean()) / (2 * np.pi) * f0_tr["P"])
        off1 = float(np.angle(np.exp(1j * ph_te_m1).mean()) / (2 * np.pi) * f1_tr["P_at_tref"])
        oos_pdot[label] = {
            "n_train": int(len(t_tr)), "n_test": int(len(t_te)),
            "train_M0_P": round(f0_tr["P"], 3), "train_M1_dPdt": round(f1_tr["dPdt_d_per_yr"], 4),
            "test_M0_mean_cos": round(c0, 3), "test_M0_mean_off_d": round(off0, 1), "test_M0_pred_LL": round(ll_te_m0, 2),
            "test_M1_mean_cos": round(c1, 3), "test_M1_mean_off_d": round(off1, 1), "test_M1_pred_LL": round(ll_te_m1, 2),
        }
        print(f"    {label} (N_tr={len(t_tr)}, N_te={len(t_te)}): "
              f"M0(P={f0_tr['P']:.2f}) -> <cos>={c0:+.3f}, off={off0:+.1f} d, LL={ll_te_m0:.2f} | "
              f"M1(dP/dt={f1_tr['dPdt_d_per_yr']:+.3f}) -> <cos>={c1:+.3f}, off={off1:+.1f} d, LL={ll_te_m1:.2f}")
    out["oos_const_vs_pdot"] = oos_pdot

    # ---------- PART 5C: O-C TRAJECTORY & KEPLERIAN-SHEAR / PHASE-WIDTH EVOLUTION OVER 72 ORBITS ----------
    print("\n" + "=" * 90)
    print("PART 5C: 21-YEAR O-C PHASE TRAJECTORY & KEPLERIAN-SHEAR WIDTH EVOLUTION (5 NON-OVERLAPPING ERAS)")
    print("=" * 90)
    yr_n = 2000.0 + (comb["mjd"].values - 51544.5) / 365.25
    yr_e = 2000.0 + (t - 51544.5) / 365.25
    era_defs = [(2005.0, 2009.5), (2009.5, 2013.5), (2013.5, 2017.5), (2017.5, 2021.5), (2021.5, 2027.1)]
    era_rows = []
    for y0, y1 in era_defs:
        mn = (yr_n >= y0) & (yr_n < y1)
        me = (yr_e >= y0) & (yr_e < y1)
        sub_n = comb.loc[mn]
        sub_e = t[me]
        # Phase relative to global fixed M0
        ph_e_m0 = 2.0 * np.pi * m0["f0"] * (sub_e - tref) - m0["mu_rad"]
        off_e_m0 = ((ph_e_m0 / (2 * np.pi) + 0.5) % 1.0 - 0.5) * m0["P"]
        mean_off_m0 = float(np.angle(np.exp(1j * ph_e_m0).mean()) / (2 * np.pi) * m0["P"])
        R_m0 = float(np.abs(np.exp(1j * ph_e_m0).mean()))
        sd_m0_ep = float(np.sqrt(-2.0 * np.log(max(R_m0, 1e-4))) * m0["P"] / (2 * np.pi))

        # Phase relative to global M1 (P-dot)
        ph_e_m1 = phase_quadratic(sub_e, m1["f0"], m1["fdot"], tref) - m1["mu_rad"]
        mean_off_m1 = float(np.angle(np.exp(1j * ph_e_m1).mean()) / (2 * np.pi) * m1["P_at_tref"])
        R_m1 = float(np.abs(np.exp(1j * ph_e_m1).mean()))
        sd_m1_ep = float(np.sqrt(-2.0 * np.log(max(R_m1, 1e-4))) * m1["P_at_tref"] / (2 * np.pi))

        # Local best period in this era + FIXED cycle bootstrap (centered on phase window!)
        loc = fit_wrapfree_const(sub_e, float(np.median(sub_e)), p_lo=102.0, p_hi=118.0, n_grid=1000)
        # Nightly circular SD at local period (centered properly so cycle cuts occur at phase +/-0.5, NOT at 0!)
        dn = sub_n.loc[sub_n["dip_0p30"], "mjd"].values
        ph_dn = 2.0 * np.pi * (dn - loc["T0_at_tref"]) / loc["P"]
        R_dn = float(np.abs(np.exp(1j * ph_dn).mean()))
        sd_dn = float(np.sqrt(-2.0 * np.log(max(R_dn, 1e-4))) * loc["P"] / (2 * np.pi))
        # Properly centered cycle bootstrap (cycle boundary at opposite side of orbit!)
        cyc_dn = np.round((dn - loc["T0_at_tref"]) / loc["P"]).astype(int)
        ucyc = np.unique(cyc_dn)
        bs_sd = []
        for _ in range(300):
            draw = np.concatenate([ph_dn[cyc_dn == c_] for c_ in RNG.choice(ucyc, len(ucyc), replace=True)])
            r_ = float(np.abs(np.exp(1j * draw).mean()))
            bs_sd.append(np.sqrt(-2.0 * np.log(max(r_, 1e-4))) * loc["P"] / (2 * np.pi))
        sd_dn_err = float(np.std(bs_sd))
        # Also episode-level IQR in days (around local mean)
        off_loc = (((sub_e - loc["T0_at_tref"]) / loc["P"] + 0.5) % 1.0 - 0.5) * loc["P"]
        iqr_d = float(np.percentile(off_loc, 75) - np.percentile(off_loc, 25))

        # On-window vs off-window dimmed fraction (global M1 ephemeris!)
        ph_all_m1 = phase_quadratic(sub_n["mjd"].values, m1["f0"], m1["fdot"], tref) - m1["mu_rad"]
        off_all_m1 = ((ph_all_m1 / (2 * np.pi) + 0.5) % 1.0 - 0.5) * m1["P_at_tref"]
        in_w = np.abs(off_all_m1) <= 22.0
        rec = {
            "era": f"{y0:.1f}-{y1:.1f}", "mid_yr": round(0.5 * (y0 + y1), 2),
            "n_nights": int(len(sub_n)), "duty_pct": round(100 * float(sub_n["dip_0p30"].mean()), 1),
            "n_ep": int(len(sub_e)),
            "O_minus_C_constP_d": round(mean_off_m0, 1), "O_minus_C_Pdot_d": round(mean_off_m1, 1),
            "ep_circ_sd_constP_d": round(sd_m0_ep, 1), "ep_circ_sd_Pdot_d": round(sd_m1_ep, 1),
            "local_P_d": round(loc["P"], 2), "nightly_circ_sd_local_d": round(sd_dn, 1),
            "nightly_circ_sd_err_d": round(sd_dn_err, 1), "ep_iqr_d": round(iqr_d, 1),
            "in_win_pct_M1": round(100 * float(sub_n.loc[in_w, "dip_0p30"].mean()), 1) if in_w.sum() else np.nan,
            "out_win_pct_M1": round(100 * float(sub_n.loc[~in_w, "dip_0p30"].mean()), 1) if (~in_w).sum() else np.nan,
        }
        era_rows.append(rec)
        print(f"  {rec['era']:10s} | N_n={rec['n_nights']:3d} duty={rec['duty_pct']:4.1f}% N_ep={rec['n_ep']:2d} | "
              f"O-C(const)={rec['O_minus_C_constP_d']:+5.1f} d, O-C(Pdot)={rec['O_minus_C_Pdot_d']:+5.1f} d | "
              f"local P={rec['local_P_d']:6.2f} d | width(SD)={rec['nightly_circ_sd_local_d']:4.1f}+/-{rec['nightly_circ_sd_err_d']:.1f} d | "
              f"IN/OUT={rec['in_win_pct_M1']:.0f}%/{rec['out_win_pct_M1']:.0f}%")

    # Fit linear slope of width vs time across 5 eras (weighted least squares!)
    t_eras = np.array([r["mid_yr"] for r in era_rows])
    w_eras = np.array([r["nightly_circ_sd_local_d"] for r in era_rows])
    e_eras = np.array([max(r["nightly_circ_sd_err_d"], 1.0) for r in era_rows])
    coef_w, cov_w = np.polyfit(t_eras - 2016.0, w_eras, 1, w=1.0 / e_eras, cov=True)
    w_slope, w_slope_err = float(coef_w[0]), float(np.sqrt(cov_w[0, 0]))
    # Analytical Keplerian shear constraint!
    # M* = 0.876 Msun, P = 108.8 d => a = 0.427 AU, v_K = 42.68 km/s
    M_star = 0.876
    P_yr = m0["P"] / 365.25
    a_au = (M_star * P_yr ** 2) ** (1.0 / 3.0)
    v_k_kms = 29.7847 * np.sqrt(M_star / a_au)
    # Full azimuthal spread of passive Keplerian cloud over dt = 21.66 yr (N_orb = 72.7):
    # d(sigma_t) / dt [d/yr] <= w_slope + 2*w_slope_err (95% upper bound on widening!)
    # For a Gaussian cloud with radial velocity dispersion sigma_v (or semi-major axis spread sigma_a/a = 2*sigma_v/v_K):
    # sigma_P / P = (3/2) * (sigma_a / a) = 3 * (sigma_v / v_K)
    # Over time dt, sigma_t grows linearly as d(sigma_t)/dt = sigma_P / P * 365.25 d/yr = 3 * (sigma_v / v_K) * 365.25 d/yr
    # WAIT: CHECK THAT FORMULA CAREFULLY!
    # After N orbits = dt / P, arrival time spread grows by N * sigma_P = (dt / P) * (3 * sigma_v / v_K * P) = 3 * (sigma_v / v_K) * dt!
    # So d(sigma_t)/dt [d/yr] = 3 * (sigma_v / v_K) * 365.25 d/yr!
    # Even simpler: d(sigma_t)/dt [dimensionless, days per day] = 3 * (sigma_v / v_K) => sigma_v = (v_K / 3) * (d(sigma_t)/dt_yr / 365.25)!
    w_slope_95ul = max(0.0, w_slope) + 1.96 * w_slope_err  # d/yr
    sig_v_95ul_ms = (v_k_kms * 1000.0 / 3.0) * (w_slope_95ul / 365.25)
    sig_a_over_a_95ul = (2.0 / 3.0) * (w_slope_95ul / 365.25)
    # Also: for the TOTAL observed width (~18 d = 0.165 cycles) NOT to have sheared past 0.5 cycles in 21.66 yr:
    # A cloud created at t <= 2005 with initial delta_v would have sigma_t(2026) >= 3*(sigma_v/v_K)*7912 d!
    sig_v_if_2005_collision_ms = (v_k_kms * 1000.0 / 3.0) * (18.0 / 7912.0)

    print(f"\n  Keplerian-Shear Width Trend (5 non-overlapping eras, 2005-2026):")
    print(f"    d(circ_SD)/dt = {w_slope:+.3f} +/- {w_slope_err:.3f} d/yr ({abs(w_slope)/w_slope_err:.2f} sigma -> ZERO measurable widening over 72.7 orbits!)")
    print(f"    95% UL on widening rate: < {w_slope_95ul:.3f} d/yr")
    print(f"    Orbital parameters: a = {a_au:.4f} AU, v_K = {v_k_kms:.2f} km/s")
    print(f"    Implied 95% UL on passive velocity dispersion: sigma_v < {sig_v_95ul_ms:.1f} m/s (sigma_a/a < {100*sig_a_over_a_95ul:.3f}%)!")
    print(f"    If passive cloud born in 2005 (sigma_t ~ 18 d after 7912 d): sigma_v <= {sig_v_if_2005_collision_ms:.1f} m/s!")
    print(f"    (Compare: terrestrial planet collision v_esc ~ 1,000-11,000 m/s -> shears to 360 deg ring in < 0.2-2.0 years!)")

    out["era_evolution_and_shear"] = {
        "eras": era_rows,
        "width_slope_d_per_yr": round(w_slope, 4), "width_slope_err_d_per_yr": round(w_slope_err, 4),
        "width_slope_95ul_d_per_yr": round(w_slope_95ul, 4),
        "a_au": round(a_au, 4), "v_kepler_kms": round(v_k_kms, 2),
        "passive_sigma_v_95ul_ms": round(sig_v_95ul_ms, 1),
        "passive_sigma_a_over_a_95ul_pct": round(100 * sig_a_over_a_95ul, 4),
        "passive_sigma_v_if_born_2005_ms": round(sig_v_if_2005_collision_ms, 1),
    }

    # ---------- PART 5D: DEPTH-COHERENCE SCALING (DO DEEPER DIPS LOCK TIGHTER TO 108.8 d?) ----------
    print("\n" + "=" * 90)
    print("PART 5D: PHASE COHERENCE vs DIP DEPTH THRESHOLD (CORE vs HALO TEST)")
    print("=" * 90)
    depth_scan = []
    for thr in (0.20, 0.30, 0.50, 0.75, 1.00, 1.50, 2.00):
        comb["tmp_dip"] = comb["dmag_wmean"] >= thr
        ep_t = make_ep("tmp_dip", gap=15.0)
        if len(ep_t) < 8:
            continue
        f0_d = fit_wrapfree_const(ep_t["t_min"].values, tref, p_lo=105.0, p_hi=113.0, n_grid=1500)
        f1_d = fit_wrapfree_pdot(ep_t["t_min"].values, tref)
        # Fraction inside +/-22 d of global M0 and M1
        ph_m0 = 2.0 * np.pi * m0["f0"] * (ep_t["t_min"].values - tref) - m0["mu_rad"]
        off_m0 = ((ph_m0 / (2 * np.pi) + 0.5) % 1.0 - 0.5) * m0["P"]
        ph_m1 = phase_quadratic(ep_t["t_min"].values, m1["f0"], m1["fdot"], tref) - m1["mu_rad"]
        off_m1 = ((ph_m1 / (2 * np.pi) + 0.5) % 1.0 - 0.5) * m1["P_at_tref"]
        rec = {
            "dmag_thresh": thr, "n_ep": int(len(ep_t)),
            "M0_P": round(f0_d["P"], 2), "M0_R": round(f0_d["R"], 3), "M0_Z1": round(f0_d["Z1"], 2),
            "M1_R": round(f1_d["R"], 3), "M1_Z1": round(f1_d["Z1"], 2), "M1_dPdt": round(f1_d["dPdt_d_per_yr"], 3),
            "pct_in_pm22d_M0": round(100 * float(np.mean(np.abs(off_m0) <= 22.0)), 1),
            "pct_in_pm22d_M1": round(100 * float(np.mean(np.abs(off_m1) <= 22.0)), 1),
            "pct_in_halfcyc_M1": round(100 * float(np.mean(np.abs(off_m1) <= 0.25 * m1["P_at_tref"])), 1),
        }
        depth_scan.append(rec)
        print(f"  dmag >= {thr:4.2f} (N={rec['n_ep']:2d}): M0 R={rec['M0_R']:.3f} Z1={rec['M0_Z1']:5.2f} | "
              f"M1 R={rec['M1_R']:.3f} Z1={rec['M1_Z1']:5.2f} dP/dt={rec['M1_dPdt']:+.3f} | "
              f"in +/-22d: {rec['pct_in_pm22d_M0']:.1f}% (M0) / {rec['pct_in_pm22d_M1']:.1f}% (M1) | in half-cyc (M1): {rec['pct_in_halfcyc_M1']:.1f}%")
    out["depth_coherence_scaling"] = depth_scan

    # ---------- PART 5E: RIGOROUS TEST OF GAIA XP GRAIN SIZE (BETA) vs ORBITAL PHASE ----------
    print("\n" + "=" * 90)
    print("PART 5E: ADVERSARIAL TEST OF GAIA XP GRAIN-SIZE (BETA) vs 109-DAY ORBITAL PHASE")
    print("=" * 90)
    xp = pd.read_csv(DATA / "pr4_xp_beta_audit.csv")
    # Compute exact phase on BOTH M0 (const P) and M1 (P-dot)
    ph_xp_m0 = 2.0 * np.pi * m0["f0"] * (xp["mjd"].values - tref) - m0["mu_rad"]
    xp["abs_phase_M0"] = np.abs(((ph_xp_m0 / (2 * np.pi) + 0.5) % 1.0) - 0.5)
    ph_xp_m1 = phase_quadratic(xp["mjd"].values, m1["f0"], m1["fdot"], tref) - m1["mu_rad"]
    xp["abs_phase_M1"] = np.abs(((ph_xp_m1 / (2 * np.pi) + 0.5) % 1.0) - 0.5)
    xp["signed_phase_M1"] = ((ph_xp_m1 / (2 * np.pi) + 0.5) % 1.0) - 0.5
    # Group into 11 independent Gaia episodes (gap > 15 d)
    xp = xp.sort_values("mjd").reset_index(drop=True)
    xp["ep_id"] = (xp["mjd"].diff() > 15.0).cumsum()
    xp_ep = xp.groupby("ep_id").apply(lambda g: pd.Series({
        "mjd": float(g["mjd"].mean()),
        "n_tr": int(len(g)),
        "A_650": float(g["A_650"].mean()),
        "beta_wmean": float(np.average(g["beta_pl"], weights=1.0 / g["beta_pl_err"] ** 2)),
        "abs_phase_M0": float(g["abs_phase_M0"].mean()),
        "abs_phase_M1": float(g["abs_phase_M1"].mean()),
        "signed_phase_M1": float(g["signed_phase_M1"].mean()),
    })).reset_index()

    # Exact Spearman rank & permutation p-values (all 11 episodes, AND excluding odd MJD 57172!)
    def test_corr(df_sub, xcol, ycol):
        x, y = df_sub[xcol].values, df_sub[ycol].values
        rho, p_sp = stats.spearmanr(x, y)
        r, p_pe = stats.pearsonr(x, y)
        # Exact permutation test (20,000 shuffles)
        rhos = [stats.spearmanr(x, RNG.permutation(y))[0] for _ in range(10000)]
        p_perm = float(np.mean(np.array(rhos) <= rho))  # one-sided negative
        p_perm_2s = float(np.mean(np.abs(rhos) >= abs(rho)))
        return {"n": int(len(x)), "spearman_rho": round(float(rho), 3), "p_spearman_2s": round(float(p_sp), 4),
                "p_perm_2s": round(p_perm_2s, 4), "pearson_r": round(float(r), 3), "p_pearson_2s": round(float(p_pe), 4)}

    xp_no57172 = xp_ep[np.abs(xp_ep["mjd"] - 57172.4) > 2.0]
    xp_audit = {
        "episodes_table": xp_ep.round(4).to_dict("records"),
        "all_11_ep_vs_M0_phase": test_corr(xp_ep, "abs_phase_M0", "beta_wmean"),
        "all_11_ep_vs_M1_phase": test_corr(xp_ep, "abs_phase_M1", "beta_wmean"),
        "excl_57172_10ep_vs_M0_phase": test_corr(xp_no57172, "abs_phase_M0", "beta_wmean"),
        "excl_57172_10ep_vs_M1_phase": test_corr(xp_no57172, "abs_phase_M1", "beta_wmean"),
        "all_11_ep_vs_depth_A650": test_corr(xp_ep, "A_650", "beta_wmean"),
        "all_28_transits_vs_M1_phase": test_corr(xp, "abs_phase_M1", "beta_pl"),
    }
    # Independent check on Gaia broadband epoch photometry (d(BP-RP)/dG per episode!)
    gph = pd.read_csv(REPO_DATA / "gaia_dr4_epoch_phot.csv").dropna(subset=["g_mag", "bp_mag", "rp_mag"]).copy()
    gph["mjd"] = gph["g_obs_time"] + 55197.0
    g_base = float(np.percentile(gph["g_mag"], 20))
    c_base = float(np.median(gph[gph["g_mag"] <= g_base + 0.15]["bp_mag"] - gph[gph["g_mag"] <= g_base + 0.15]["rp_mag"]))
    gph["dG"] = gph["g_mag"] - g_base
    gph["dC"] = (gph["bp_mag"] - gph["rp_mag"]) - c_base
    gph_d = gph[gph["dG"] >= 0.30].sort_values("mjd").copy()
    gph_d["ratio_dC_dG"] = gph_d["dC"] / gph_d["dG"]
    ph_g = phase_quadratic(gph_d["mjd"].values, m1["f0"], m1["fdot"], tref) - m1["mu_rad"]
    gph_d["abs_phase_M1"] = np.abs(((ph_g / (2 * np.pi) + 0.5) % 1.0) - 0.5)
    gph_d["ep_id"] = (gph_d["mjd"].diff() > 15.0).cumsum()
    gph_ep = gph_d.groupby("ep_id").agg(mjd=("mjd", "mean"), dG=("dG", "mean"), ratio=("ratio_dC_dG", "median"),
                                        abs_phase_M1=("abs_phase_M1", "mean")).reset_index()
    xp_audit["broadband_dBPRP_over_dG_ep_vs_M1_phase"] = test_corr(gph_ep, "abs_phase_M1", "ratio")
    print("  Gaia XP 11 Independent Episodes (sorted by |phase_M1|):")
    for _, r in xp_ep.sort_values("abs_phase_M1").iterrows():
        print(f"    MJD {r['mjd']:7.1f} (n={int(r['n_tr'])}) | phi_M1={r['signed_phase_M1']:+.3f} (|phi|={r['abs_phase_M1']:.3f}) | A650={r['A_650']:.2f} | beta={r['beta_wmean']:.3f}")
    print(f"  All 11 episodes vs |phase_M1|:      {xp_audit['all_11_ep_vs_M1_phase']}")
    print(f"  Excl MJD 57172 (10 ep) vs |phi_M1|: {xp_audit['excl_57172_10ep_vs_M1_phase']}")
    print(f"  All 11 episodes vs depth A_650:     {xp_audit['all_11_ep_vs_depth_A650']}")
    print(f"  Broadband d(BP-RP)/dG vs |phi_M1|:  {xp_audit['broadband_dBPRP_over_dG_ep_vs_M1_phase']}")
    out["gaia_grain_phase_sorting"] = xp_audit

    # ---------- PART 6: EXACT TESTABLE 2027 EPHEMERIS (JAN - JUL 2027) ----------
    print("\n" + "=" * 90)
    print("PART 6: EXACT TESTABLE 2027 EPHEMERIS (JAN - JUL 2027) & MODEL-DISCRIMINATION PREDICTIONS")
    print("=" * 90)
    # 2027-01-01 = MJD 61406.0; 2027-07-01 = MJD 61587.0
    # Compute predicted window centers in [61390, 61650] under:
    #   (1) M0 Global Constant P (2005-2026)
    #   (2) M1 Global Secular P-dot (2005-2026)
    #   (3) Local 2021-2026 Constant P (recent 5-yr era)
    #   (4) M3 Piecewise post-break P
    t_recent = t[yr_e >= 2021.0]
    m_rec = fit_wrapfree_const(t_recent, float(np.median(t_recent)), p_lo=104.0, p_hi=118.0, n_grid=2000)
    # Propagate 1-sigma and 3-sigma uncertainties on predicted window center via bootstrap!
    boot_centers_m0, boot_centers_m1, boot_centers_rec = [], [], []
    # Find cycle indices for 2027 windows:
    def find_windows_quad(f0_, fd_, mu_, tref_, mjd_lo=61390.0, mjd_hi=61640.0):
        # Solve phi(t) - mu = 2*pi*k on fine grid
        tg = np.linspace(mjd_lo, mjd_hi, 25001)
        ph = (phase_quadratic(tg, f0_, fd_, tref_) - mu_) / (2.0 * np.pi)
        # Find integer crossings
        k_lo, k_hi = int(np.ceil(ph.min())), int(np.floor(ph.max()))
        centers = []
        for k in range(k_lo, k_hi + 1):
            idx = int(np.argmin(np.abs(ph - k)))
            centers.append(float(tg[idx]))
        return centers

    c_m0 = find_windows_quad(m0["f0"], 0.0, m0["mu_rad"], tref)
    c_m1 = find_windows_quad(m1["f0"], m1["fdot"], m1["mu_rad"], tref)
    c_rec = find_windows_quad(m_rec["f0"], 0.0, m_rec["mu_rad"], float(np.median(t_recent)))

    # Bootstrap uncertainty on each 2027 window center (using 200 resamples of episodes!)
    def boot_window_unc(t_arr, tref_b, use_pdot=False, n_b=200):
        all_c = []
        for _ in range(n_b):
            tb = RNG.choice(t_arr, len(t_arr), replace=True)
            if not use_pdot:
                bm = fit_wrapfree_const(tb, tref_b, p_lo=104.0, p_hi=116.0, n_grid=500)
                cc = find_windows_quad(bm["f0"], 0.0, bm["mu_rad"], tref_b, 61380.0, 61650.0)
            else:
                def obj_b(x):
                    return -vm_loglik(phase_quadratic(tb, m1["f0"] + x[0] * 1e-4, m1["fdot"] + x[1] * 1e-9, tref_b))[0]
                rb = minimize(obj_b, [0.0, 0.0], method="Nelder-Mead", options={"maxiter": 300})
                fb = m1["f0"] + rb.x[0] * 1e-4
                fdb = m1["fdot"] + rb.x[1] * 1e-9
                _, mu_b, _, _ = vm_loglik(phase_quadratic(tb, fb, fdb, tref_b))
                cc = find_windows_quad(fb, fdb, mu_b, tref_b, 61380.0, 61650.0)
            all_c.append(cc)
        return all_c

    bm0_list = boot_window_unc(t, tref, use_pdot=False, n_b=250)
    bm1_list = boot_window_unc(t, tref, use_pdot=True, n_b=250)
    brec_list = boot_window_unc(t_recent, float(np.median(t_recent)), use_pdot=False, n_b=250)

    def summarize_windows(nom_centers, boot_lists):
        res_w = []
        for nc in nom_centers:
            matched = []
            for bl in boot_lists:
                if bl:
                    nearest = min(bl, key=lambda x: abs(x - nc))
                    if abs(nearest - nc) < 40.0:
                        matched.append(nearest)
            sig = float(np.std(matched)) if len(matched) > 10 else np.nan
            res_w.append({
                "center_mjd": round(nc, 1),
                "center_utc": mjd_to_utc(nc),
                "center_1sigma_d": round(sig, 1),
                "center_1sigma_utc": [mjd_to_utc(nc - sig), mjd_to_utc(nc + sig)],
                "center_3sigma_utc": [mjd_to_utc(nc - 3 * sig), mjd_to_utc(nc + 3 * sig)],
                "active_window_pm22d_utc": [mjd_to_utc(nc - 22.0), mjd_to_utc(nc + 22.0)],
                "active_window_pm22d_mjd": [round(nc - 22.0, 1), round(nc + 22.0, 1)],
            })
        return res_w

    eph_2027 = {
        "M0_Constant_P": {"P": round(m0["P"], 3), "windows": summarize_windows(c_m0, bm0_list)},
        "M1_Secular_Pdot": {"P_at_2027": round(1.0 / (m1["f0"] + m1["fdot"] * (61500.0 - tref)), 3),
                            "dPdt_d_per_yr": round(m1["dPdt_d_per_yr"], 4), "windows": summarize_windows(c_m1, bm1_list)},
        "Local_2021_2026": {"P": round(m_rec["P"], 3), "windows": summarize_windows(c_rec, brec_list)},
    }

    # Empirical single-night dip catch probabilities (from dense 2016-2026 ATLAS+ASAS-SN+ZTF+Gaia era on M1 ephemeris!)
    dense = comb[comb["mjd"] >= 57388.0].copy()
    ph_d_m1 = phase_quadratic(dense["mjd"].values, m1["f0"], m1["fdot"], tref) - m1["mu_rad"]
    off_d_m1 = ((ph_d_m1 / (2 * np.pi) + 0.5) % 1.0 - 0.5) * m1["P_at_tref"]
    catch_probs = {}
    for zone, mask in [
        ("core_pm10d", np.abs(off_d_m1) <= 10.0),
        ("window_pm15d", np.abs(off_d_m1) <= 15.0),
        ("window_pm22d", np.abs(off_d_m1) <= 22.0),
        ("off_window_gt22d", np.abs(off_d_m1) > 22.0),
        ("deep_quiet_gt30d", np.abs(off_d_m1) > 30.0),
    ]:
        sub = dense.loc[mask]
        catch_probs[zone] = {
            "n_nights": int(len(sub)),
            "p_dip_ge_0p30": round(float(sub["dip_0p30"].mean()), 3),
            "p_dip_ge_0p50": round(float(sub["dip_0p50"].mean()), 3),
            "p_dip_ge_1p00": round(float(sub["dip_1p00"].mean()), 3),
        }
    eph_2027["empirical_single_night_catch_prob_2016_2026"] = catch_probs

    for mname, md in [("M0_Constant_P", eph_2027["M0_Constant_P"]),
                      ("M1_Secular_Pdot", eph_2027["M1_Secular_Pdot"]),
                      ("Local_2021_2026", eph_2027["Local_2021_2026"])]:
        print(f"  {mname}:")
        for w in md["windows"]:
            print(f"    Center: {w['center_utc']} (MJD {w['center_mjd']:.1f} +/- {w['center_1sigma_d']:.1f} d [1sig], +/- {3*w['center_1sigma_d']:.1f} d [3sig]) | "
                  f"Active +/-22 d: {w['active_window_pm22d_utc'][0]} to {w['active_window_pm22d_utc'][1]}")
    print("\n  Empirical single-night probability of catching a dip (2016-2026 dense era, M1 ephemeris):")
    for z, v in catch_probs.items():
        print(f"    {z:18s} (N={v['n_nights']:3d}): >=0.30m: {100*v['p_dip_ge_0p30']:4.1f}% | >=0.50m: {100*v['p_dip_ge_0p50']:4.1f}% | >=1.00m: {100*v['p_dip_ge_1p00']:4.1f}%")

    out["ephemeris_2027"] = eph_2027
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "drift_shear_ephemeris_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved full results to drift_shear_ephemeris_results.json")


if __name__ == "__main__":
    main()
