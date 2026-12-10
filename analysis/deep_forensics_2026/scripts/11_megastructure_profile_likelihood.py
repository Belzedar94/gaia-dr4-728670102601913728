#!/usr/bin/env python3
"""
Round 3A — Script 3:
Re-Verification of the Opaque-Megastructure / Technosignature Rejection & Profile-Likelihood
Upper Limit on Hidden Macroscopic Opaque Fraction w_op using the Full New 20-Band 0.23-3.9 um
Dataset (GALEX NUV + Decontaminated 13-Band Gaia DR4 XP_EPOCH with Covariance + SPHEREx
Apr 25 & Apr 26 + NEOWISE Nov 2016 + Full Quiescent Thermal SED), 100% Consistent with
Round 2C's Fluffy Porous Dust Champion (por85_sil_carb20 & por75_sil_carb15).
"""
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

import sys
WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
import importlib.util
spec = importlib.util.spec_from_file_location("rt2c", WORK / "01_grand_unified_rt_fit.py")
rt2c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt2c)


class MegastructureProfileRT(rt2c.GrandUnifiedRT):
    """
    Extends GrandUnifiedRT with an exact hidden macroscopic opaque structure fraction
    w_op in [0, 1], defined as the fraction of 550 nm optical extinction contributed by
    achromatic opaque occulting structures:
      T_*(lam) = (1 - f_op) * exp(-tau_dust * k_dust(lam))
               = exp(-tau_tot * [w_op + (1 - w_op) * k_dust(lam)])
    so that k_eff(lam; w_op) = w_op + (1 - w_op) * k_dust(lam) (at 550 nm, k_eff = 1.0)!
    Optionally also adds thermodynamic blackbody waste heat F_mega_BB(lam, T_eq=390 K)
    proportional to w_op * f_IR_tot if mega_waste_heat=True!
    """
    def eval_joint_wop(self, sc, a_min_um, q, r_au, M_dust_g, w_op,
                       C_inv_override=None, mega_waste_heat=False, T_mega_K=390.0):
        pop = self.eval_pop(sc, a_min_um, q, r_au, M_dust_g)
        if pop is None:
            return 1e9, None
        obs = self.obs
        C_inv = self.xp_C_inv if C_inv_override is None else C_inv_override

        # Effective normalized extinction law at 550 nm and 622 nm
        k_eff_550 = w_op + (1.0 - w_op) * pop["k_550"]
        k_eff_622 = k_eff_550 / float(np.interp(0.622, self.lam, k_eff_550))

        # Thermal emission: dust + optional thermodynamic blackbody waste heat from opaque collector!
        f_dust = pop["F_dust"].copy()
        w_dust = dict(pop["wise_dust"])
        if mega_waste_heat and w_op > 0.0:
            # If fraction w_op of absorbed starlight is intercepted by an opaque collector at r_au
            # (with albedo ~ 0, isothermal T_mega_K ~ 390 K), its bolometric thermal flux equals
            # [w_op / (1 - w_op)] * F_bol_dust (capped for w_op -> 1 using total f_IR = 1.4%!).
            # Equivalently, let M_dust_g parameterize dust mass, and add a blackbody with bolometric
            # flux f_bol_mega = w_op * (f_bol_dust / max(1 - w_op, 0.05))? Better: parameterize directly
            # so for a given f_bol_dust, mega adds L_mega / L_dust = [w_op / (1 - w_op)] * (1 / (1 - omega_bol))!
            # Wait: more cleanly and without divergence at w_op->1, we pass total dust+mega thermal
            # normalization via M_dust_g representing total IR emitter scale!
            # Specifically: F_th(lam) = (1 - w_op) * F_dust_unit(lam) + w_op * F_BB_unit(lam) scaled by M_dust_g!
            # Here F_dust is already scaled by M_dust_g, with bolometric flux F_bol_d.
            # Construct unit-bolometric BB spectrum at T_mega_K:
            bb_raw = rt2c.planck_B_nu(self.lam, T_mega_K)
            bb_bol = float(bb_raw @ self.bol_nu_fac)
            f_bol_d = float(f_dust @ self.bol_nu_fac)
            # Total bolometric IR flux = f_bol_d (scaled by M_dust_g); fraction (1-w_op) from dust, w_op from BB!
            # Wait: at optical depth fraction w_op, dust absorbs (1 - omega_bol)*(1 - w_op) while dark opaque panel absorbs ~1.0*w_op!
            abs_d = (1.0 - pop["omega_bol"]) * (1.0 - w_op)
            abs_m = 1.0 * w_op
            f_m_frac = abs_m / max(abs_d + abs_m, 1e-12)
            f_d_frac = 1.0 - f_m_frac
            f_bb = (f_m_frac * f_bol_d / max(bb_bol, 1e-30)) * bb_raw
            f_dust = f_d_frac * f_dust + f_bb
            w_dust = {b: float(self.wise_vec[b] @ f_dust) for b in ("W1", "W2", "W3", "W4")}

        f_tot = self.f_star + f_dust
        w_tot = {b: self.wise_star[b] + w_dust[b] for b in ("W1", "W2", "W3", "W4")}

        # 1. Gaia DR4 XP_EPOCH 13-band curve (350-990 nm) with covariance & analytic scale marginalization
        k_xp_raw = np.interp(obs["xp_lam"], self.lam, k_eff_550)
        k_xp_norm = k_xp_raw / (0.5 * (k_xp_raw[5] + k_xp_raw[6]))
        y_xp = obs["xp_A"]
        s_xp = float((k_xp_norm @ C_inv @ y_xp) / max(float(k_xp_norm @ C_inv @ k_xp_norm), 1e-30))
        res_xp = s_xp * k_xp_norm - y_xp
        chi2_xp_cov = float(res_xp @ C_inv @ res_xp)
        chi2_xp_diag = float(np.sum(((s_xp * k_xp_norm - y_xp) / obs["xp_err"])**2))

        # 2. SPHEREx Apr 25 (4 bands, coupled thermal floor)
        k25 = np.interp(obs["sph25_lam"], self.lam, k_eff_622)
        r25 = np.interp(obs["sph25_lam"], self.lam, f_dust / self.f_star)
        t25_0 = obs["sph25_A"][0] / (1.0857 * max(k25[0], 1e-4))
        t25_g = np.linspace(max(0.15, 0.45 * t25_0), 1.85 * t25_0, 61)
        a25_g = -2.5 * np.log10((np.exp(-np.clip(t25_g[:, None] * k25[None, :], 0, 50)) + r25[None, :]) / (1.0 + r25[None, :]))
        c25_g = np.sum(((a25_g - obs["sph25_A"][None, :]) / obs["sph25_err"][None, :])**2, axis=1)
        i25 = int(np.argmin(c25_g))
        chi2_25 = float(c25_g[i25])

        # 3. SPHEREx Apr 26 (4 bands, coupled thermal floor)
        k26 = np.interp(obs["sph26_lam"], self.lam, k_eff_622)
        r26 = np.interp(obs["sph26_lam"], self.lam, f_dust / self.f_star)
        t26_0 = obs["sph26_A"][0] / (1.0857 * max(k26[0], 1e-4))
        t26_g = np.linspace(max(0.05, 0.35 * t26_0), 2.0 * t26_0, 61)
        a26_g = -2.5 * np.log10((np.exp(-np.clip(t26_g[:, None] * k26[None, :], 0, 50)) + r26[None, :]) / (1.0 + r26[None, :]))
        c26_g = np.sum(((a26_g - obs["sph26_A"][None, :]) / obs["sph26_err"][None, :])**2, axis=1)
        i26 = int(np.argmin(c26_g))
        chi2_26 = float(c26_g[i26])

        # 4. NEOWISE Nov 2016 peak dip (2 bands, coupled thermal floor)
        kw1 = float(np.interp(3.353, self.lam, k_eff_622))
        kw2 = float(np.interp(4.603, self.lam, k_eff_622))
        rw1 = w_dust["W1"] / self.wise_star["W1"]
        rw2 = w_dust["W2"] / self.wise_star["W2"]
        tnw_0 = obs["nw_dw1"] / (1.0857 * max(kw1, 1e-4))
        tnw_g = np.linspace(max(0.1, 0.30 * tnw_0), min(120.0, 3.0 * tnw_0), 61)
        dw1_g = -2.5 * np.log10((np.exp(-np.clip(tnw_g * kw1, 0, 50)) + rw1) / (1.0 + rw1))
        dw2_g = -2.5 * np.log10((np.exp(-np.clip(tnw_g * kw2, 0, 50)) + rw2) / (1.0 + rw2))
        cnw_g = ((dw1_g - obs["nw_dw1"]) / obs["nw_ew1"])**2 + ((dw2_g - obs["nw_dw2"]) / obs["nw_ew2"])**2
        inw = int(np.argmin(cnw_g))
        chi2_nw = float(cnw_g[inw])

        # 5. Quiescent Thermal SED (9 bands)
        chi2_w1 = ((w_tot["W1"] - obs["w1_mjy"]) / obs["w1_err"])**2
        chi2_w2 = ((w_tot["W2"] - obs["w2_mjy"]) / obs["w2_err"])**2
        chi2_w3 = ((w_tot["W3"] - obs["w3_mjy"]) / obs["w3_err"])**2
        chi2_w4 = ((w_tot["W4"] - obs["w4_mjy"]) / obs["w4_err"])**2
        f_sph_m = np.interp(obs["sph_ir_lam"], self.lam, f_tot)
        chi2_sph_ir = float(np.sum(((f_sph_m - obs["sph_ir_f"]) / obs["sph_ir_e"])**2))

        chi2_ext = float(chi2_xp_cov + chi2_25 + chi2_26 + chi2_nw)
        chi2_sed = float(chi2_w1 + chi2_w2 + chi2_w3 + chi2_w4 + chi2_sph_ir)
        chi2_tot = chi2_ext + chi2_sed

        # UV & red slopes
        m_uv = obs["xp_lam"] <= 0.55
        m_rd = obs["xp_lam"] >= 0.52
        beta_uv = float(-np.polyfit(np.log(obs["xp_lam"][m_uv]), np.log(k_xp_norm[m_uv]), 1)[0])
        beta_red = float(-np.polyfit(np.log(obs["xp_lam"][m_rd]), np.log(k_xp_norm[m_rd]), 1)[0])
        a_nuv_550 = float(np.interp(0.231, self.lam, k_eff_550))

        return chi2_tot, {
            "chi2_tot": chi2_tot, "chi2_ext": chi2_ext, "chi2_sed": chi2_sed,
            "chi2_xp_cov": chi2_xp_cov, "chi2_xp_diag": chi2_xp_diag,
            "chi2_sph25": chi2_25, "chi2_sph26": chi2_26, "chi2_nw_dip": chi2_nw,
            "beta_uv": beta_uv, "beta_red": beta_red, "A_nuv_over_A550": a_nuv_550,
            "a25_mod": a25_g[i25].tolist(), "a26_mod": a26_g[i26].tolist(),
        }


def profile_fit_at_wop(engine, sc, w_op, amin_floor=0.03, r_fixed=0.427,
                       C_inv_override=None, mega_waste_heat=False, start_prev=None):
    # Quick coarse grid + Nelder-Mead polish at fixed w_op
    am_grid = np.geomspace(max(amin_floor, 0.03), 3.0, 14)
    q_grid = [2.6, 3.4, 4.1, 4.8, 5.5]
    cands = []
    if start_prev is not None:
        c0, _ = engine.eval_joint_wop(sc, start_prev[0], start_prev[1], r_fixed, start_prev[2],
                                      w_op, C_inv_override=C_inv_override, mega_waste_heat=mega_waste_heat)
        cands.append((c0, start_prev[0], start_prev[1], start_prev[2]))
    for am in am_grid:
        for qv in q_grid:
            pop0 = engine.eval_pop(sc, am, qv, r_fixed, 1e20)
            if pop0 is None or pop0["wise_dust"]["W3"] <= 1e-12:
                continue
            w2d, w3d = pop0["wise_dust"]["W2"], pop0["wise_dust"]["W3"]
            s_num = (w2d * 0.324 / 0.035**2) + (w3d * 1.249 / 0.166**2)
            s_den = (w2d / 0.035)**2 + (w3d / 0.166)**2
            m_opt = 1e20 * max(s_num / max(s_den, 1e-30), 1e-4)
            c, _ = engine.eval_joint_wop(sc, am, qv, r_fixed, m_opt, w_op,
                                         C_inv_override=C_inv_override, mega_waste_heat=mega_waste_heat)
            cands.append((c, am, qv, m_opt))
    cands.sort(key=lambda x: x[0])

    best = (1e18, None)
    for _, am0, q0, m0 in cands[:3]:
        p0 = [math.log10(am0), q0, math.log10(m0)]
        def obj(p):
            lam_v, qv, lm_v = p
            am, pen = 10**lam_v, 0.0
            if am < amin_floor: pen += 1e6 * (math.log10(amin_floor) - lam_v)**2 + 1e4; am = amin_floor
            if am > 20.0:       pen += 1e6 * (lam_v - math.log10(20.0))**2 + 1e4; am = 20.0
            if qv < 2.2:        pen += 1e5 * (2.2 - qv)**2 + 1e4; qv = 2.2
            if qv > 6.0:        pen += 1e5 * (qv - 6.0)**2 + 1e4; qv = 6.0
            c, _ = engine.eval_joint_wop(sc, am, qv, r_fixed, 10**np.clip(lm_v, 15, 28), w_op,
                                         C_inv_override=C_inv_override, mega_waste_heat=mega_waste_heat)
            return c + pen
        res = minimize(obj, p0, method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-3, "fatol": 1e-3})
        am_b = max(amin_floor, min(20.0, 10**res.x[0]))
        q_b = max(2.2, min(6.0, float(res.x[1])))
        M_b = 10**float(np.clip(res.x[2], 15, 28))
        cf, det = engine.eval_joint_wop(sc, am_b, q_b, r_fixed, M_b, w_op,
                                        C_inv_override=C_inv_override, mega_waste_heat=mega_waste_heat)
        if cf < best[0]:
            best = (cf, (am_b, q_b, M_b, det))
    return best[1]


def interp_ul(w_arr, dchi2_arr, thresh):
    """Find upper limit w_op where profile Delta chi2 crosses thresh."""
    for i in range(1, len(w_arr)):
        if dchi2_arr[i] >= thresh and dchi2_arr[i - 1] < thresh:
            frac = (thresh - dchi2_arr[i - 1]) / max(dchi2_arr[i] - dchi2_arr[i - 1], 1e-12)
            return float(w_arr[i - 1] + frac * (w_arr[i] - w_arr[i - 1]))
    return float(w_arr[-1])


def main():
    lam_grid = np.unique(np.concatenate([
        np.geomspace(0.16, 0.34, 24),
        np.linspace(0.34, 1.05, 48),
        np.geomspace(1.06, 2.75, 28),
        np.geomspace(2.76, 7.20, 36),
        np.linspace(7.25, 26.0, 105),
        np.geomspace(26.2, 38.0, 15),
    ]))
    a_grid = np.geomspace(0.02, 500.0, 74)
    r_grid = np.array([0.30, 0.427, 0.55])

    _, C_inv_fid, _, neff_fid, _ = rt2c.build_xp_covariance(rt2c.XP_CLEAN_13, 0.065, 0.085, 0.10)
    _, C_inv_diag, _, neff_diag, _ = rt2c.build_xp_covariance(rt2c.XP_CLEAN_13, 0.0, 0.0, 0.0)
    _, C_inv_str, _, neff_str, _ = rt2c.build_xp_covariance(rt2c.XP_CLEAN_13, 0.110, 0.140, 0.15)

    engine = MegastructureProfileRT(lam_grid, rt2c.OBS_ROUND2, C_inv_fid)
    sc_por85 = engine.prepare_species("por85_sil_carb20", a_grid, r_grid)
    sc_por75 = engine.prepare_species("por75_sil_carb15", a_grid, r_grid)
    sc_comp  = engine.prepare_species("sil_carb_85_15", a_grid, r_grid)
    sc_carb  = engine.prepare_species("carbon", a_grid, r_grid)

    # ==========================================================================
    # 1. PURE OPAQUE MEGASTRUCTURE (w_op = 1.0, ZERO MICRON DUST) REJECTION
    # ==========================================================================
    print("=" * 120)
    print("1. PURE OPAQUE MEGASTRUCTURE (w_op = 1.0, ACHROMATIC OCCULTER) REJECTION ON NEW 20-BAND 0.23-3.9 um DATASET")
    print("=" * 120)
    # Fit baseline w_op = 0 champion first
    am0, q0, M0, det0_fid = profile_fit_at_wop(engine, sc_por85, 0.0, amin_floor=0.03, r_fixed=0.427, C_inv_override=C_inv_fid)
    _, det0_diag = engine.eval_joint_wop(sc_por85, am0, q0, 0.427, M0, 0.0, C_inv_override=C_inv_diag)
    _, det0_str  = engine.eval_joint_wop(sc_por85, am0, q0, 0.427, M0, 0.0, C_inv_override=C_inv_str)

    # Evaluate pure opaque (w_op = 1.0) WITH the champion thermal dust SED still present (best-case for opaque occulter,
    # since thermal floor helps flatten SPHEREx 2.65-3.90 um and NEOWISE W1/W2!)
    _, det1_fid  = engine.eval_joint_wop(sc_por85, am0, q0, 0.427, M0, 1.0, C_inv_override=C_inv_fid)
    _, det1_diag = engine.eval_joint_wop(sc_por85, am0, q0, 0.427, M0, 1.0, C_inv_override=C_inv_diag)
    _, det1_str  = engine.eval_joint_wop(sc_por85, am0, q0, 0.427, M0, 1.0, C_inv_override=C_inv_str)
    # AND evaluate pure opaque with 390 K blackbody Dyson swarm waste heat!
    am1b, q1b, M1b, det1_bb = profile_fit_at_wop(engine, sc_por85, 1.0, amin_floor=0.03, r_fixed=0.427, C_inv_override=C_inv_fid, mega_waste_heat=True)

    pure_opaque = {}
    for cname, d0, d1 in [("Fiducial_Cov(Neff=7.78)", det0_fid, det1_fid),
                          ("Diagonal_Cov(Neff=13.0)", det0_diag, det1_diag),
                          ("Strong_Cov(Neff=5.49)",   det0_str, det1_str)]:
        dc2_xp = d1["chi2_xp_cov"] - d0["chi2_xp_cov"]
        dc2_sph = (d1["chi2_sph25"] + d1["chi2_sph26"]) - (d0["chi2_sph25"] + d0["chi2_sph26"])
        dc2_ext = d1["chi2_ext"] - d0["chi2_ext"]
        dc2_tot = d1["chi2_tot"] - d0["chi2_tot"]
        print(f"  [{cname}]:")
        print(f"    XP_EPOCH (350-990 nm) alone:  chi2 = {d1['chi2_xp_cov']:.1f} vs {d0['chi2_xp_cov']:.1f} -> Delta_chi2 = +{dc2_xp:.1f} ({math.sqrt(max(dc2_xp,0)):.1f} sigma!)")
        print(f"    SPHEREx Apr25+26 alone:       chi2 = {d1['chi2_sph25']+d1['chi2_sph26']:.1f} vs {d0['chi2_sph25']+d0['chi2_sph26']:.1f} -> Delta_chi2 = +{dc2_sph:.1f} ({math.sqrt(max(dc2_sph,0)):.1f} sigma!)")
        print(f"    Full 0.23-3.9 um Extinction:  chi2 = {d1['chi2_ext']:.1f} vs {d0['chi2_ext']:.1f} -> Delta_chi2 = +{dc2_ext:.1f} ({math.sqrt(max(dc2_ext,0)):.1f} sigma!)")
        print(f"    Full Joint (Ext + SED):       chi2 = {d1['chi2_tot']:.1f} vs {d0['chi2_tot']:.1f} -> Delta_chi2 = +{dc2_tot:.1f} ({math.sqrt(max(dc2_tot,0)):.1f} sigma!)")
        pure_opaque[cname] = {
            "chi2_xp_op": d1["chi2_xp_cov"], "dchi2_xp": dc2_xp, "sigma_xp": math.sqrt(max(dc2_xp, 0)),
            "chi2_sph_op": d1["chi2_sph25"] + d1["chi2_sph26"], "dchi2_sph": dc2_sph, "sigma_sph": math.sqrt(max(dc2_sph, 0)),
            "chi2_ext_op": d1["chi2_ext"], "dchi2_ext": dc2_ext, "sigma_ext": math.sqrt(max(dc2_ext, 0)),
            "chi2_tot_op": d1["chi2_tot"], "dchi2_tot": dc2_tot, "sigma_tot": math.sqrt(max(dc2_tot, 0)),
        }
    print(f"  [Thermodynamic 390K Dyson BB Waste Heat, w_op=1.0, Fiducial Cov]: chi2_SED = {det1_bb['chi2_sed']:.1f}, chi2_TOT = {det1_bb['chi2_tot']:.1f} (Delta_chi2 = +{det1_bb['chi2_tot']-det0_fid['chi2_tot']:.1f}, {math.sqrt(det1_bb['chi2_tot']-det0_fid['chi2_tot']):.1f} sigma!)")

    # ==========================================================================
    # 2. FULL PROFILE-LIKELIHOOD UPPER LIMIT ON HIDDEN w_op (5 REGIMES!)
    # ==========================================================================
    print("\n" + "=" * 120)
    print("2. PROFILE-LIKELIHOOD UPPER LIMITS ON HIDDEN MACROSCOPIC OPAQUE FRACTION w_op (5 RIGOROUS REGIMES)")
    print("=" * 120)
    w_grid = np.array([0.00, 0.04, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.36, 0.42, 0.50, 0.60, 0.72, 0.85, 1.00])

    # Regime A: Fixed champion dust (por85_sil_carb20 @ a_min=0.847, q=4.18)
    c_fix = []
    for wv in w_grid:
        c, _ = engine.eval_joint_wop(sc_por85, am0, q0, 0.427, M0, float(wv), C_inv_override=C_inv_fid)
        c_fix.append(c)
    c_fix = np.array(c_fix)
    dc_fix = c_fix - np.min(c_fix)

    regimes = [
        ("A_FixedChampion_por85_FidCov",           sc_por85, C_inv_fid,  False, True),
        ("B_Profile_por85_BlowoutSafe_FidCov",     sc_por85, C_inv_fid,  False, False),
        ("C_Profile_por85_BlowoutSafe_DiagCov",    sc_por85, C_inv_diag, False, False),
        ("D_Profile_por85_BlowoutSafe_StrongCov",  sc_por85, C_inv_str,  False, False),
        ("E_Profile_por75_BlowoutSafe_FidCov",     sc_por75, C_inv_fid,  False, False),
        ("F_Profile_por85_390K_WasteHeat_FidCov",  sc_por85, C_inv_fid,  True,  False),
        ("G_Adversarial_CompactSubBlowout_FidCov", sc_comp,  C_inv_fid,  False, False),
    ]

    prof_results = {}
    print(f"  {'Regime':<40} {'c2(0)':>6} {'c2(min)':>7} {'w_best':>6} {'UL95_1s':>8} {'UL95_2s':>8} {'UL99_3s':>8} {'c2(0.5)':>8} {'c2(1.0)':>8}")
    for rname, sc_use, cinv, wh, is_fixed in regimes:
        c_arr = []
        d_rows = []
        prev = None
        for wv in w_grid:
            if is_fixed:
                cf, det = engine.eval_joint_wop(sc_use, am0, q0, 0.427, M0, float(wv), C_inv_override=cinv, mega_waste_heat=wh)
                am_b, q_b, M_b = am0, q0, M0
            else:
                am_b, q_b, M_b, det = profile_fit_at_wop(
                    engine, sc_use, float(wv), amin_floor=0.03, r_fixed=0.427,
                    C_inv_override=cinv, mega_waste_heat=wh, start_prev=prev
                )
                cf = det["chi2_tot"]
                prev = (am_b, q_b, M_b)
            c_arr.append(cf)
            d_rows.append({
                "w_op": float(wv), "chi2_tot": float(cf), "chi2_xp": det["chi2_xp_cov"],
                "chi2_sph": det["chi2_sph25"] + det["chi2_sph26"], "chi2_sed": det["chi2_sed"],
                "a_min_um": float(am_b), "q": float(q_b), "beta_uv": det["beta_uv"], "beta_red": det["beta_red"],
            })
        c_arr = np.array(c_arr)
        i_min = int(np.argmin(c_arr))
        dc_arr = c_arr - c_arr[i_min]
        # One-sided 95% CL (Delta chi2 = 2.706), Two-sided 95% CL (Delta chi2 = 3.841), 3-sigma (Delta chi2 = 9.00)
        ul95_1s = interp_ul(w_grid[i_min:], dc_arr[i_min:], 2.7055)
        ul95_2s = interp_ul(w_grid[i_min:], dc_arr[i_min:], 3.8415)
        ul3s    = interp_ul(w_grid[i_min:], dc_arr[i_min:], 9.0000)
        c05 = float(c_arr[np.argmin(np.abs(w_grid - 0.50))])
        c10 = float(c_arr[-1])
        print(f"  {rname:<40} {c_arr[0]:>6.2f} {c_arr[i_min]:>7.2f} {w_grid[i_min]:>6.2f} "
              f"{ul95_1s:>8.3f} {ul95_2s:>8.3f} {ul3s:>8.3f} {c05:>8.1f} {c10:>8.1f}")
        prof_results[rname] = {
            "chi2_w0": float(c_arr[0]), "chi2_min": float(c_arr[i_min]), "w_best": float(w_grid[i_min]),
            "UL_95_onesided_dchi2_2p71": ul95_1s,
            "UL_95_twosided_dchi2_3p84": ul95_2s,
            "UL_99p7_3sigma_dchi2_9p00": ul3s,
            "dchi2_at_w0p50": float(c05 - c_arr[i_min]),
            "dchi2_at_w1p00": float(c10 - c_arr[i_min]),
            "curve": d_rows,
        }

    # Print detailed trajectory of how profile likelihood breaks at rising w_op for Regime B (por85 champion)!
    print("\n  [Detailed Breakdown of Profile Likelihood Regime B (por85_sil_carb20, Fiducial XP Covariance)]:")
    print(f"  {'w_op':>5} {'c2_TOT':>7} {'d_c2':>6} {'c2_XP':>6} {'c2_SPH':>6} {'c2_SED':>6} {'a_min':>6} {'q':>5} {'b_UV':>6} {'b_RED':>6}")
    c_min_b = prof_results["B_Profile_por85_BlowoutSafe_FidCov"]["chi2_min"]
    for row in prof_results["B_Profile_por85_BlowoutSafe_FidCov"]["curve"]:
        print(f"  {row['w_op']:>5.2f} {row['chi2_tot']:>7.2f} {row['chi2_tot']-c_min_b:>+6.2f} "
              f"{row['chi2_xp']:>6.2f} {row['chi2_sph']:>6.2f} {row['chi2_sed']:>6.2f} "
              f"{row['a_min_um']:>6.3f} {row['q']:>5.2f} {row['beta_uv']:>+6.3f} {row['beta_red']:>+6.3f}")

    # ==========================================================================
    # 3. INDEPENDENT GAIA XP_EPOCH DEPTH-INVARIANCE BOUND ON OPAQUE CORE FRACTION
    # ==========================================================================
    # Suppose deep dips (dG = 2.0 m) differ from moderate dips (dG = 0.6 m) by adding an opaque core
    # contributing w_op_deep of the deep dip depth (while moderate dips have pure dust ratio R0 = 1.255):
    #   R_deep = [w_op_deep * 1.0 + (1 - w_op_deep) * R0]  => delta(R_deep - R_mod) = -w_op_deep * (R0 - 1.0)
    # Observed (Round 2C): delta(deep - mod) = +0.0213 +/- 0.0333 (for 475/840 nm, R0 = 1.245)
    # => -w_op_deep * 0.245 >= +0.0213 - 1.645 * 0.0333 = -0.0335 => w_op_deep <= 0.137 (95% CL)!
    obs_dR = 0.02127
    obs_eR = 0.03329
    R0_475_840 = 1.2448
    # Lower 95% CL on obs_dR is obs_dR - 1.64485 * obs_eR = -0.0335
    ul95_wop_depth = max(0.0, -(obs_dR - 1.64485 * obs_eR) / (R0_475_840 - 1.0))
    ul3s_wop_depth = max(0.0, -(obs_dR - 3.0 * obs_eR) / (R0_475_840 - 1.0))
    print(f"\n  [Independent Depth-Invariance Bound (clean XP_EPOCH k_deep - k_mod = {obs_dR:+.4f} +/- {obs_eR:.4f})]:")
    print(f"    Any extra opaque core appearing in deep (2.0m) vs moderate (0.6m) dips: w_op_extra <= {ul95_wop_depth:.3f} (95% CL), <= {ul3s_wop_depth:.3f} (3 sigma)!")

    out = {
        "covariance_N_eff": {"fiducial": neff_fid, "diagonal": neff_diag, "strong": neff_str},
        "pure_opaque_w1_rejection": pure_opaque,
        "pure_opaque_390K_dyson_bb_chi2_tot": det1_bb["chi2_tot"],
        "pure_opaque_390K_dyson_bb_sigma": math.sqrt(det1_bb["chi2_tot"] - det0_fid["chi2_tot"]),
        "profile_likelihood_regimes": prof_results,
        "depth_invariance_bound": {
            "obs_delta_deep_minus_mod_475_840": obs_dR, "err": obs_eR,
            "UL_95_extra_opaque_in_deep_dips": ul95_wop_depth,
            "UL_3sig_extra_opaque_in_deep_dips": ul3s_wop_depth,
        },
    }
    with open(WORK / "task4_megastructure_profile_likelihood.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {WORK / 'task4_megastructure_profile_likelihood.json'}")


if __name__ == "__main__":
    main()
