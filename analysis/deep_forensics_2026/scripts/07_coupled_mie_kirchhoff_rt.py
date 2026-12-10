#!/usr/bin/env python3
"""
Step 3B: Complete Coupled Mie + Kirchhoff Radiative Transfer Breakthrough Analysis.

Tests BOTH:
  (I)  Compact spherical grains (10 pure & Bruggeman composite compositions)
       in BOTH regimes:
         - Unconstrained a_min >= 0.03 um (testing sub-blowout/freshly-created grains!)
         - Strictly blowout-truncated a_min >= a_blow (exposing the Sub-Blowout Extinction Paradox!)
  (II) Porous / Fluffy Impact-Debris Aggregates (Bruggeman vacuum porosity P = 0.60, 0.75, 0.85)
       testing whether realistic fluffy planetary-impact aggregates (lower n_eff -> shorter
       Mie resonance wavelength lambda_peak ~ 3.1*(n_eff-1)*a) simultaneously satisfy:
         - Blowout stability (a_min >= a_blow)
         - Positive optical reddening d(BP-RP)/dG = +0.147 & ZTF d(g-r)/dg = +0.100
         - SPHEREx Apr 25 & Apr 26 extinction (0.75 - 3.90 um)
         - NEOWISE Nov 2016 dip WITH un-eclipsed thermal floor
         - Full thermal SED (W1, W2, SPHEREx 3-5 um, W3 10 um feature, W4 UL)!
  (III) Also computes exact beta(a) curves down to a = 0.01 um (checking whether tiny
        a < 0.08 um grains re-enter beta < 0.5!), synthetic JWST/MIRI 5-28 um spectra,
        and UV (GALEX NUV, Swift UVM2/UVW1, SDSS u) extinction discriminators!
"""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

ROOT = Path("analysis/deep_forensics_2026/data")
sys.path.insert(0, str(ROOT))

import importlib.util
s2 = importlib.util.spec_from_file_location("rt", ROOT / "02_mie_rt_engine.py")
rt = importlib.util.module_from_spec(s2); s2.loader.exec_module(rt)
s3 = importlib.util.spec_from_file_location("m3", ROOT / "03_coupled_rt_model.py")
m3 = importlib.util.module_from_spec(s3); s3.loader.exec_module(m3)
m3.rt = rt

M_STAR = 0.86
TEFF = 5450.0
D_PC = 777.0
R_STAR = 0.885

# Add porous aggregate species dynamically into rt.SPECIES_PROPS and a wrapper refractive_index!
POROUS_DEFS = {
    # key: (base_species, porosity_P, label)
    "por75_astrosil":    ("astrosil",          0.75, "Porous Astrosil (P=75%)"),
    "por85_astrosil":    ("astrosil",          0.85, "Fluffy Astrosil (P=85%)"),
    "por75_sil_carb":    ("sil_carb_85_15",    0.75, "Porous Sil+15%C (P=75%)"),
    "por85_sil_carb":    ("sil_carb_85_15",    0.85, "Fluffy Sil+15%C (P=85%)"),
    "por75_forst_carb":  ("forst_carb_85_15",  0.75, "Porous Forst+15%C (P=75%)"),
    "por85_forst_carb":  ("forst_carb_85_15",  0.85, "Fluffy Forst+15%C (P=85%)"),
    "por75_silica_carb": ("silica_carb_85_15", 0.75, "Porous SiO2+15%C (P=75%)"),
    "por85_carbon":      ("carbon",            0.85, "Fluffy Carbon (P=85%)"),
}

for pkey, (base_sp, P_vac, pname) in POROUS_DEFS.items():
    bp = rt.SPECIES_PROPS[base_sp]
    rt.SPECIES_PROPS[pkey] = {
        "name": pname,
        "rho": bp["rho"] * (1.0 - P_vac),
        "mu": bp["mu"], "P0": bp["P0"], "TA": bp["TA"],
    }

_orig_ref = rt.refractive_index
def refractive_index_ext(species, lam_um):
    if species in POROUS_DEFS:
        base_sp, P_vac, _ = POROUS_DEFS[species]
        m_mat = _orig_ref(base_sp, lam_um)
        m_vac = np.ones_like(m_mat)
        return rt.bruggeman_emt(m_mat, m_vac, P_vac)
    return _orig_ref(species, lam_um)
rt.refractive_index = refractive_index_ext


def fit_species_robust(engine, sc, amin_floor, r_fixed=None):
    """
    Robust multi-start global optimizer:
      1. Dense 2D scan in (a_min, q) across BOTH sub-micron [amin_floor, 0.5] and micron [0.5, 5.0]
         at a set of radii (or r_fixed), scaling M_dust analytically to match W2+W3!
      2. Refine TOP 4 distinct local minima with Nelder-Mead (using smooth barrier penalty so
         it NEVER jumps out of narrow valleys!).
    """
    if amin_floor < 0.35:
        am_grid = np.unique(np.concatenate([
            np.geomspace(amin_floor, 0.35, 16),
            np.geomspace(0.35, 4.0, 10),
        ]))
    else:
        am_grid = np.geomspace(amin_floor, 8.0, 18)

    q_grid = [2.6, 3.0, 3.3, 3.6, 3.9, 4.3, 4.8]
    r_grid = [r_fixed] if r_fixed is not None else np.geomspace(0.11, 1.5, 14)

    cands = []
    for am in am_grid:
        for qv in q_grid:
            for rv in r_grid:
                pop0 = engine.eval_pop(sc, am, qv, rv, 1e20)
                if pop0 is None or pop0["wise_dust"]["W3"] <= 1e-12:
                    continue
                # Optimal M_dust combining W2 excess (~0.32 mJy) and W3 excess (~1.25 mJy)
                w2d = pop0["wise_dust"]["W2"]
                w3d = pop0["wise_dust"]["W3"]
                # Weighted least squares for single scale factor s:
                s_num = (w2d * 0.324 / 0.035**2) + (w3d * 1.249 / 0.166**2)
                s_den = (w2d / 0.035)**2 + (w3d / 0.166)**2
                m_opt = 1e20 * max(s_num / max(s_den, 1e-30), 1e-4)
                c, _ = engine.eval_joint(sc, am, qv, rv, m_opt)
                cands.append((c, am, qv, rv, m_opt))

    cands.sort(key=lambda x: x[0])
    # Pick up to 4 well-separated starting points
    starts = []
    for cand in cands:
        if len(starts) >= 4:
            break
        if all(abs(np.log10(cand[1]) - np.log10(s[1])) > 0.15 or abs(cand[2] - s[2]) > 0.3 for s in starts):
            starts.append(cand)

    best_overall = (1e18, None)
    for _, am0, q0, r0, m0 in starts:
        if r_fixed is None:
            p_init = [np.log10(am0), q0, np.log10(r0), np.log10(m0)]
            def obj(p):
                lam_v, qv, lr_v, lm_v = p
                am = 10**lam_v
                rv = 10**lr_v
                pen = 0.0
                if am < amin_floor:
                    pen += 1e6 * (np.log10(amin_floor) - lam_v)**2 + 1e4
                    am = amin_floor
                if am > 20.0:
                    pen += 1e6 * (lam_v - np.log10(20.0))**2 + 1e4
                    am = 20.0
                if qv < 2.2:
                    pen += 1e5 * (2.2 - qv)**2 + 1e4
                    qv = 2.2
                if qv > 5.8:
                    pen += 1e5 * (qv - 5.8)**2 + 1e4
                    qv = 5.8
                if rv < 0.085:
                    pen += 1e6 * (np.log10(0.085) - lr_v)**2 + 1e4
                    rv = 0.085
                if rv > 2.9:
                    pen += 1e6 * (lr_v - np.log10(2.9))**2 + 1e4
                    rv = 2.9
                c, _ = engine.eval_joint(sc, am, qv, rv, 10**np.clip(lm_v, 14, 29))
                return c + pen
            res = minimize(obj, p_init, method="Nelder-Mead", options={"maxiter": 800, "xatol": 1e-3, "fatol": 1e-3})
            am_b = max(amin_floor, min(20.0, 10**res.x[0]))
            q_b = max(2.2, min(5.8, float(res.x[1])))
            r_b = max(0.085, min(2.9, 10**res.x[2]))
            M_b = 10**np.clip(res.x[3], 14, 29)
        else:
            p_init = [np.log10(am0), q0, np.log10(m0)]
            def obj_rf(p):
                lam_v, qv, lm_v = p
                am = 10**lam_v
                pen = 0.0
                if am < amin_floor:
                    pen += 1e6 * (np.log10(amin_floor) - lam_v)**2 + 1e4
                    am = amin_floor
                if am > 20.0:
                    pen += 1e6 * (lam_v - np.log10(20.0))**2 + 1e4
                    am = 20.0
                if qv < 2.2:
                    pen += 1e5 * (2.2 - qv)**2 + 1e4
                    qv = 2.2
                if qv > 5.8:
                    pen += 1e5 * (qv - 5.8)**2 + 1e4
                    qv = 5.8
                c, _ = engine.eval_joint(sc, am, qv, r_fixed, 10**np.clip(lm_v, 14, 29))
                return c + pen
            res = minimize(obj_rf, p_init, method="Nelder-Mead", options={"maxiter": 700, "xatol": 1e-3, "fatol": 1e-3})
            am_b = max(amin_floor, min(20.0, 10**res.x[0]))
            q_b = max(2.2, min(5.8, float(res.x[1])))
            r_b = r_fixed
            M_b = 10**np.clip(res.x[2], 14, 29)

        c_fin, det_fin = engine.eval_joint(sc, am_b, q_b, r_b, M_b)
        if c_fin < best_overall[0]:
            best_overall = (c_fin, (am_b, q_b, r_b, M_b, det_fin))

    return best_overall[1]


def main():
    with open(ROOT / "audit_observables.json") as f:
        aud = json.load(f)

    sph25 = [x for x in aud["spherex_extinction"] if x["epoch"] == "Apr25"]
    sph26 = [x for x in aud["spherex_extinction"] if x["epoch"] == "Apr26"]
    sph_ir = [x for x in aud["spherex_ir_bins"] if x["lam_um"] >= 3.0]

    obs = {
        "gaia_slope": aud["gaia_reddening"]["slope_all"], "gaia_slope_err": 0.0080,
        "ztf_slope": aud["ztf_reddening"]["slope_free"], "ztf_slope_err": aud["ztf_reddening"]["slope_free_err"],
        "sph25_lam": np.array([x["lam_um"] for x in sph25]),
        "sph25_A":   np.array([x["A_mag"] for x in sph25]),
        "sph25_err": np.array([max(x["A_err"], 0.04) for x in sph25]),
        "sph26_lam": np.array([x["lam_um"] for x in sph26]),
        "sph26_A":   np.array([x["A_mag"] for x in sph26]),
        "sph26_err": np.array([max(x["A_err"], 0.04) for x in sph26]),
        "nw_dw1": aud["neowise"]["nov16_peak_dw1"], "nw_ew1": max(aud["neowise"]["nov16_peak_dw1_err"], 0.06),
        "nw_dw2": aud["neowise"]["nov16_peak_dw2"], "nw_ew2": max(aud["neowise"]["nov16_peak_dw2_err"], 0.06),
        "w1_mjy": aud["wise_sed"]["f_w1_obs_mjy"], "w1_err": 0.045,
        "w2_mjy": aud["wise_sed"]["f_w2_obs_mjy"], "w2_err": 0.035,
        "w3_mjy": aud["wise_sed"]["f_w3_obs_mjy"], "w3_err": aud["wise_sed"]["f_w3_err_mjy"],
        "w4_mjy": aud["wise_sed"]["f_w4_val_mjy"], "w4_err": aud["wise_sed"]["f_w4_1sig_mjy"],
        "sph_ir_lam": np.array([x["lam_um"] for x in sph_ir]),
        "sph_ir_f":   np.array([x["flux_mjy"] for x in sph_ir]),
        "sph_ir_e":   np.array([max(x["err_mjy"], 0.035 * x["flux_mjy"]) for x in sph_ir]),
    }

    # Grain size grid down to 0.02 um to capture exact beta(a) turnover & sub-micron extinction!
    a_grid = np.geomspace(0.02, 500.0, 76)
    r_grid = np.geomspace(0.08, 3.0, 45)
    lam_grid = np.unique(np.concatenate([
        np.geomspace(0.16, 2.6, 55),
        np.geomspace(2.6, 7.2, 42),
        np.linspace(7.2, 26.0, 115),
        np.geomspace(26.0, 38.0, 18),
    ]))
    f_star_grid = m3.calibrated_photosphere_fnu_mjy(lam_grid)
    engine = m3.FastCoupledRT(lam_grid, f_star_grid, obs)

    compact_list = [
        "astrosil", "forsterite", "silica", "carbon", "iron", "water_ice",
        "sil_carb_85_15", "forst_carb_85_15", "sil_iron_85_15", "silica_carb_85_15"
    ]
    porous_list = list(POROUS_DEFS.keys())
    all_species = compact_list + porous_list

    T_bb_0427 = TEFF * np.sqrt(R_STAR * rt.R_SUN / (2.0 * 0.427 * rt.AU_CM))
    print("="*112)
    print(f"PART 1: EXACT RADIATION-PRESSURE BLOWOUT & SUPERHEATING FOR COMPACT + POROUS GRAINS (r = 0.427 AU, T_BB = {T_bb_0427:.1f} K)")
    print("="*112)
    print(f"{'Species':<28} {'rho':>4} {'beta_max':>8} {'a_blow_lo':>9} {'a_blow_hi':>9} {'T(0.5um)':>8} {'T(1um)':>7} {'T(3um)':>7} {'t_sub(1um)':>14}")

    caches = {}
    phys = {}
    beta_curves = {"a_um": a_grid.tolist()}
    for sp in all_species:
        g = rt.compute_beta_and_Tdust(sp, a_grid, r_grid, lam_grid=lam_grid,
                                      M_star_msun=M_STAR, R_star_rsun=R_STAR, Teff=TEFF)
        caches[sp] = engine.prepare_species(g)
        beta = g["beta"]
        beta_curves[sp] = beta.tolist()
        bmax = float(np.max(beta))
        idx_ge = np.where(beta >= 0.5)[0]
        if len(idx_ge) > 0:
            i_lo, i_hi = idx_ge[0], idx_ge[-1]
            # Upper blowout bound a_blow_hi
            if i_hi + 1 < len(a_grid):
                fb = (0.5 - beta[i_hi]) / (beta[i_hi + 1] - beta[i_hi])
                a_hi = float(10**(np.log10(a_grid[i_hi]) + fb * (np.log10(a_grid[i_hi+1]) - np.log10(a_grid[i_hi]))))
            else:
                a_hi = float(a_grid[-1])
            # Lower blowout bound a_blow_lo (if beta drops back below 0.5 for tiny Rayleigh grains!)
            if i_lo > 0:
                fb0 = (0.5 - beta[i_lo - 1]) / (beta[i_lo] - beta[i_lo - 1])
                a_lo = float(10**(np.log10(a_grid[i_lo - 1]) + fb0 * (np.log10(a_grid[i_lo]) - np.log10(a_grid[i_lo - 1]))))
            else:
                a_lo = 0.0
        else:
            a_lo, a_hi = 0.0, 0.0

        def T_at(a_val, r_val):
            return float(np.interp(np.log10(r_val), np.log10(r_grid), [np.interp(np.log10(a_val), np.log10(a_grid), g["T_dust"][:, k]) for k in range(len(r_grid))]))
        T05, T1, T3 = T_at(0.5, 0.427), T_at(1.0, 0.427), T_at(3.0, 0.427)
        props = rt.SPECIES_PROPS[sp]
        Pv = props["P0"] * np.exp(-props["TA"] / T1)
        ddt = (Pv / props["rho"]) * np.sqrt(props["mu"] * rt.M_H / (2.0 * np.pi * rt.K_B * T1))
        ts1 = 1e-4 / max(ddt, 1e-99)
        ts_str = f"{ts1:.2e} s" if ts1 < 1e4 else (f"{ts1/rt.YR_S:.2e} yr" if ts1 < 1e9 else f"{ts1/(1e9*rt.YR_S):.1e} Gyr")
        slo = f"{a_lo:.3f}" if a_lo > 0 else ("<0.02" if a_hi > 0 else "NONE")
        shi = f"{a_hi:.3f}" if a_hi > 0 else "NONE"
        print(f"{props['name']:<28} {props['rho']:>4.2f} {bmax:>8.3f} {slo:>9} {shi:>9} {T05:>8.1f} {T1:>7.1f} {T3:>7.1f} {ts_str:>14}")
        phys[sp] = {
            "name": props["name"], "rho": props["rho"], "beta_max": bmax,
            "a_blow_lo_um": a_lo, "a_blow_hi_um": a_hi,
            "T_0p5um_0427": T05, "T_1um_0427": T1, "T_3um_0427": T3,
            "t_sub_1um_0427_s": float(ts1),
        }

    # ------------------------------------------------------------------
    # PART 2: ROBUST GLOBAL COUPLED EXTINCTION + THERMAL SED FITS
    # ------------------------------------------------------------------
    print("\n" + "="*132)
    print("PART 2: GLOBAL COUPLED EXTINCTION + KIRCHHOFF THERMAL SED FITS (21 data pts, 7 params -> dof = 14)")
    print("  Testing BOTH free a_min >= 0.03 um AND strict blowout a_min >= a_blow_hi!")
    print("="*132)
    print(f"{'Model':<30} {'a_min':>6} {'q':>5} {'r(AU)':>6} {'P(d)':>6} {'T_eff':>6} {'Lir/L*':>7} {'M_d(M_L)':>9} {'H/R':>6} {'W2':>6} {'W3':>6} {'W4':>6} {'c2_ex':>6} {'c2_sd':>6} {'c2_TOT':>7}")

    results_free = {}
    results_blow = {}
    results_r109 = {}
    spectra_save = {}

    for sp in all_species:
        sc = caches[sp]
        ab = phys[sp]["a_blow_hi_um"]
        props = rt.SPECIES_PROPS[sp]

        def pack_result(am_b, q_b, r_b, M_b, det, tag):
            pop = det["pop"]
            H_R = pop["f_ir"] / (0.2358 * max(1.0 - pop["omega_eff"], 1e-4))
            M_L = M_b / 7.342e25
            P_d = 365.256 * (r_b**1.5) / np.sqrt(M_STAR)
            print(f"{tag:<30} {am_b:>6.3f} {q_b:>5.2f} {r_b:>6.3f} {P_d:>6.1f} {pop['T_eff']:>6.1f} {pop['f_ir']*100:>6.2f}% {M_L:>9.2e} {H_R:>6.3f} {pop['wise_tot']['W2']:>6.3f} {pop['wise_tot']['W3']:>6.3f} {pop['wise_tot']['W4']:>6.3f} {det['chi2_ext']:>6.1f} {det['chi2_sed']:>6.1f} {det['chi2_tot']:>7.1f}")

            # UV predictions for Delta G = 1.50 mag
            tau_15 = (1.5 / 1.0857) * pop["k_norm"]
            dG_ref = engine.band_dm("G", tau_15)
            uv_p = {}
            for ub in ["NUV", "UVM2", "UVW1", "u", "zg", "zr", "BP", "RP"]:
                dm_u = engine.band_dm(ub, tau_15)
                uv_p[ub] = {"A_at_dG1p5": float(dm_u), "A_over_AG": float(dm_u / dG_ref)}
            k081 = float(np.interp(0.8091, lam_grid, pop["k_norm"]))
            k265 = float(np.interp(2.6544, lam_grid, pop["k_norm"]))

            # MIRI 5-28 um feature diagnostics
            mm = (lam_grid >= 5.0) & (lam_grid <= 28.0)
            l_m, f_m = lam_grid[mm], pop["F_tot"][mm]
            pm = (l_m >= 8.0) & (l_m <= 13.5)
            ipk = int(np.argmax(f_m[pm]))
            l_pk, f_pk = float(l_m[pm][ipk]), float(f_m[pm][ipk])
            f_c7, f_c14 = float(np.interp(7.0, l_m, f_m)), float(np.interp(14.5, l_m, f_m))
            f_cpk = f_c7 + (f_c14 - f_c7) * (l_pk - 7.0) / (14.5 - 7.0)

            return {
                "species": sp, "name": props["name"],
                "a_min_um": float(am_b), "q": float(q_b), "r_au": float(r_b), "P_orb_d": float(P_d),
                "a_blow_hi_um": float(ab), "violates_blowout": bool(ab > 0 and am_b < ab),
                "M_dust_g": float(M_b), "M_dust_M_lunar": float(M_L),
                "T_area_weighted_K": float(pop["T_eff"]), "omega_eff": float(pop["omega_eff"]),
                "L_IR_over_L_star": float(pop["f_ir"]), "H_over_R_implied": float(H_R),
                "wise_tot_mjy": pop["wise_tot"], "wise_dust_mjy": pop["wise_dust"],
                "chi2_tot": float(det["chi2_tot"]), "chi2_ext": float(det["chi2_ext"]), "chi2_sed": float(det["chi2_sed"]),
                "chi2_breakdown": {
                    "gaia": det["chi2_gaia"], "ztf": det["chi2_ztf"],
                    "sph25": det["chi2_sph25"], "sph26": det["chi2_sph26"], "nw_dip": det["chi2_nw_dip"],
                    "w1": det["chi2_w1"], "w2": det["chi2_w2"], "w3": det["chi2_w3"], "w4": det["chi2_w4"],
                    "sph_ir": det["chi2_sph_ir"],
                },
                "model_preds": {
                    "gaia_slope": det["gaia_slope_mod"], "ztf_slope": det["ztf_slope_mod"],
                    "A_265_over_A_081": float(k265 / k081),
                    "a25_mod": det["a25_mod"], "a26_mod": det["a26_mod"],
                    "nov16_dW1": det["dw1_mod"], "nov16_dW2": det["dw2_mod"],
                    "tau_G_apr25": det["tau_G_apr25"], "tau_G_apr26": det["tau_G_apr26"], "tau_G_nov16": det["tau_G_nov16"],
                },
                "miri_diagnostics": {
                    "lam_peak_10um": l_pk, "flux_peak_10um_mjy": f_pk,
                    "peak_to_continuum_10um": float(f_pk / max(f_cpk, 1e-6)),
                    "flux_18p5um_mjy": float(np.interp(18.5, l_m, f_m)),
                    "flux_22um_mjy": float(np.interp(22.0, l_m, f_m)),
                },
                "uv_predictions": uv_p,
            }, pop

        # Mode 1: Free a_min >= 0.03 um
        am_b, q_b, r_b, M_b, det = fit_species_robust(engine, sc, amin_floor=0.03, r_fixed=None)
        rec_f, pop_f = pack_result(am_b, q_b, r_b, M_b, det, sp)
        results_free[sp] = rec_f
        spectra_save[sp] = {"f_tot": pop_f["F_tot"].tolist(), "f_dust": pop_f["F_dust"].tolist(), "k_norm": pop_f["k_norm"].tolist()}

        # Mode 2: Blowout-enforced a_min >= a_blow_hi (when ab > 0.03)
        if ab > 0.03:
            am_bl, q_bl, r_bl, M_bl, det_bl = fit_species_robust(engine, sc, amin_floor=ab, r_fixed=None)
            rec_bl, pop_bl = pack_result(am_bl, q_bl, r_bl, M_bl, det_bl, f"{sp} [a>=ab]")
            results_blow[sp] = rec_bl
            spectra_save[f"{sp}_blow"] = {"f_tot": pop_bl["F_tot"].tolist(), "f_dust": pop_bl["F_dust"].tolist(), "k_norm": pop_bl["k_norm"].tolist()}

    # ------------------------------------------------------------------
    # PART 3: COUPLED FITS LOCKED AT r = 0.427 AU (P = 109.15 d TEST!)
    # ------------------------------------------------------------------
    print("\n" + "="*132)
    print("PART 3: COUPLED FITS LOCKED AT r = 0.427 AU (P = 109.15 d) — Free a_min >= 0.03 um (Checking Both Compact & Porous!)")
    print("="*132)
    print(f"{'Species (@0.427 AU)':<30} {'a_min':>6} {'q':>5} {'T_eff':>6} {'Lir/L*':>7} {'H/R':>6} {'W1':>6} {'W2':>6} {'W3':>6} {'W4':>6} {'c2_ex':>6} {'c2_sd':>6} {'c2_TOT':>7}")
    for sp in ["astrosil", "forsterite", "silica", "carbon", "iron", "sil_carb_85_15", "forst_carb_85_15", "sil_iron_85_15", "silica_carb_85_15", "por75_astrosil", "por75_sil_carb", "por85_sil_carb", "por75_forst_carb", "por75_silica_carb", "por85_carbon"]:
        sc = caches[sp]
        am_b, q_b, r_b, M_b, det = fit_species_robust(engine, sc, amin_floor=0.03, r_fixed=0.427)
        pop = det["pop"]
        H_R = pop["f_ir"] / (0.2358 * max(1.0 - pop["omega_eff"], 1e-4))
        print(f"{sp:<30} {am_b:>6.3f} {q_b:>5.2f} {pop['T_eff']:>6.1f} {pop['f_ir']*100:>6.2f}% {H_R:>6.3f} {pop['wise_tot']['W1']:>6.3f} {pop['wise_tot']['W2']:>6.3f} {pop['wise_tot']['W3']:>6.3f} {pop['wise_tot']['W4']:>6.3f} {det['chi2_ext']:>6.1f} {det['chi2_sed']:>6.1f} {det['chi2_tot']:>7.1f}")
        results_r109[sp] = {
            "a_min_um": float(am_b), "q": float(q_b), "M_dust_g": float(M_b), "M_dust_M_lunar": float(M_b/7.342e25),
            "T_area_weighted_K": float(pop["T_eff"]), "L_IR_over_L_star": float(pop["f_ir"]),
            "H_over_R": float(H_R), "wise_tot": pop["wise_tot"],
            "chi2_ext": float(det["chi2_ext"]), "chi2_sed": float(det["chi2_sed"]), "chi2_tot": float(det["chi2_tot"]),
        }

    # ------------------------------------------------------------------
    # PART 4: UV & JWST/MIRI PREDICTIONS FOR TOP SURVIVING MODELS!
    # ------------------------------------------------------------------
    print("\n" + "="*118)
    print("PART 4: JWST/MIRI (5-28 um) & UV (NUV/UVM2/UVW1/u) DISCRIMINATOR TABLE FOR TOP SURVIVING MODELS")
    print("="*118)
    ranked = sorted(results_free.items(), key=lambda kv: kv[1]["chi2_tot"])
    print(f"{'Model (ranked by chi2_TOT)':<28} {'c2_TOT':>6} {'r(AU)':>6} {'a_min':>6} {'A(NUV)/AG':>9} {'A(UVW1)/AG':>10} {'A(u)/AG':>8} {'d(u-G)@1.5':>10} {'MIRI pk':>9} {'Pk/Cont':>8} {'F_22um':>7}")
    for sp, fr in ranked[:12]:
        u = fr["uv_predictions"]
        md = fr["miri_diagnostics"]
        dug = u["u"]["A_at_dG1p5"] - 1.5
        print(f"{sp:<28} {fr['chi2_tot']:>6.1f} {fr['r_au']:>6.3f} {fr['a_min_um']:>6.3f} {u['NUV']['A_over_AG']:>9.3f} {u['UVW1']['A_over_AG']:>10.3f} {u['u']['A_over_AG']:>8.3f} {dug:>+10.3f} {md['lam_peak_10um']:>6.2f} um {md['peak_to_continuum_10um']:>7.2f}x {md['flux_22um_mjy']:>6.2f}")

    # Save complete results
    with open(ROOT / "coupled_rt_breakthrough.json", "w") as f:
        json.dump({
            "grain_physics": phys,
            "beta_curves": beta_curves,
            "fits_free_amin": results_free,
            "fits_blowout_enforced": results_blow,
            "fits_locked_0427AU": results_r109,
            "obs_targets": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in obs.items()},
        }, f, indent=2)
    with open(ROOT / "miri_and_ext_breakthrough.json", "w") as f:
        json.dump({"lam_um": lam_grid.tolist(), "f_star_mjy": f_star_grid.tolist(), "models": spectra_save}, f)
    print(f"\nSaved breakthrough RT results to {ROOT / 'coupled_rt_breakthrough.json'}")


if __name__ == "__main__":
    main()
