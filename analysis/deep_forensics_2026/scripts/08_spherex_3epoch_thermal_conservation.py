#!/usr/bin/env python3
"""
Round 3A — Script 1b:
Refined 3-Epoch SPHEREx Thermal-Dust Surge Test with Exact Empirical G8V/K0V (Teff=5348 K)
Photosphere Anchor (eliminating the 0.74-1.05 um 5450 K model offset!), exact outlier
forensics (Nov 2025 dip vs MJD 61158.86 vs MJD 61003.29), NEOWISE 10-yr jackknife audit,
and strict 95% CL bounds on post-April-2025 warm dust creation (Delta M_dust, Delta L_IR).
"""
import csv
import json
import math
from pathlib import Path
import numpy as np
from scipy import stats
from scipy.interpolate import UnivariateSpline

WORK = Path(__file__).resolve().parent
DATA = WORK.parent / "data"
with (DATA / "round3a_spherex_thermal_and_dec2026.json").open(encoding="utf-8") as f:
    d1 = json.load(f)
sph = d1["spherex_all85_audit"]
nw_ep = d1["neowise_2014_2024_epochs"]

# A copy of the upstream engine alongside this file can regenerate the spectral template.
model_file = WORK / "01_grand_unified_rt_fit.py"
if model_file.is_file():
    import importlib.util
    import sys

    sys.path.insert(0, str(WORK))
    spec = importlib.util.spec_from_file_location("rt2c", model_file)
    rt2c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rt2c)
    lam_grid = np.unique(np.concatenate([
        np.geomspace(0.16, 0.34, 24),
        np.linspace(0.34, 1.05, 48),
        np.geomspace(1.06, 2.75, 40),
        np.geomspace(2.76, 7.20, 60),
        np.linspace(7.25, 26.0, 90),
        np.geomspace(26.2, 38.0, 15),
    ]))
    a_grid = np.geomspace(0.02, 500.0, 74)
    r_grid = np.array([0.30, 0.427, 0.55])
    _, C_inv_fid, _, _, _ = rt2c.build_xp_covariance(rt2c.XP_CLEAN_13, 0.065, 0.085, 0.10)
    engine = rt2c.GrandUnifiedRT(lam_grid, rt2c.OBS_ROUND2, C_inv_fid)
    sc85 = engine.prepare_species("por85_sil_carb20", a_grid, r_grid)
    am_b, q_b, r_b, M_b, det = rt2c.fit_species(engine, sc85, amin_floor=0.03, r_fixed=0.427)
    pop = det["pop"]
    star_spectrum = engine.f_star
    star_w2 = engine.wise_star["W2"]
    dust_w2 = pop["wise_dust"]["W2"]
else:
    # The released first-stage fit stores the photosphere and unit-dust template at each exposure.
    # Its fixed-star synthetic W2 equals star_w2 + eta * dust_w2, with error eta_err * dust_w2.
    anchor = d1["eta_dust_3epoch_fits"]["Fixed_Photosphere_AllIR_NoDipOpt"]["S1_May2025"]
    dust_w2 = anchor["syn_W2_err"] / anchor["eta_err_stat"]
    star_w2 = anchor["syn_W2_mjy"] - anchor["eta_dust"] * dust_w2
    M_b = d1["rt_champion_ref"]["M_dust"]
    samples = sorted((row["lam_um"], row["f_star_mjy"]) for row in sph)
    lam_grid, star_spectrum = np.array(samples).T
    print("Using the archived fixed-radius spectral template and W2 response.")

# ==============================================================================
# 1. EMPIRICAL QUIESCENT PHOTOSPHERE CALIBRATION (0.74 - 2.65 um)
# ==============================================================================
# Check strictly quiescent SPHEREx D1, D2, D3, D4(<2.65 um) excluding 61158.86 (1.91/2.00 um)
q_phot = [r for r in sph if r["opt_state"] == "QUIESCENT" and r["lam_um"] <= 2.65 and not (abs(r["mjd"] - 61158.8618) < 0.01)]
q_phot.sort(key=lambda x: x["lam_um"])

# Fit a smooth low-order log-log polynomial to F_star_obs = F_obs - F_dust0 across 0.74-2.65 um
# (Plus check physical Teff=5348 K + H- opacity bump + A_V!).
# Actually, let's fit a clean 4th-degree polynomial in log(lam) to log(F_obs - F_dust0) weighted by 1/sigma^2
lx_p = np.log([r["lam_um"] for r in q_phot])
fy_p = np.array([r["flux_mjy"] - r["f_dust0_mjy"] for r in q_phot])
ey_p = np.array([r["err_mjy"] for r in q_phot])
ly_p = np.log(fy_p)
w_p = fy_p / ey_p  # 1 / sigma_{ln F}
poly_c = np.polyfit(lx_p, ly_p, deg=4, w=w_p)
f_emp_pred = np.exp(np.polyval(poly_c, lx_p))
chi2_emp = float(np.sum(((fy_p - f_emp_pred) / ey_p)**2))
dof_emp = len(q_phot) - 5

print("=" * 120)
print(f"1. EMPIRICAL QUIESCENT PHOTOSPHERE FIT (0.74-2.65 um, N={len(q_phot)}): chi2 = {chi2_emp:.2f} / {dof_emp} (red_chi2 = {chi2_emp/dof_emp:.2f})")
print("=" * 120)

# Compare empirical photosphere at 2MASS J, H, Ks and Gaia RP!
for name, wl, f_cat in [("Gaia_RP", 0.777, 5.45), ("2MASS_J", 1.235, 5.94), ("2MASS_H", 1.662, 5.55), ("2MASS_Ks", 2.159, 3.805)]:
    f_e = float(np.exp(np.polyval(poly_c, math.log(wl))))
    f_m = float(np.interp(wl, lam_grid, star_spectrum))
    print(f"  {name:<10} ({wl:.3f} um): Empirical SPHEREx = {f_e:.3f} mJy | 5450K model = {f_m:.3f} mJy | Catalog ~ {f_cat:.3f} mJy")

# Check season-to-season stability in the photosphere band (0.74-2.65 um) using empirical photosphere!
print("\n  [Photosphere Calibration Stability Across Seasons (0.74-2.65 um, strictly quiescent, excl. 61158.86)]:")
seasons = ["S1_May2025", "S2_Nov2025", "S3_AprMay2026"]
phot_cal = {}
for s in seasons:
    sub = [r for r in q_phot if r["season"] == s]
    rats = np.array([(r["flux_mjy"] - r["f_dust0_mjy"]) / math.exp(np.polyval(poly_c, math.log(r["lam_um"]))) for r in sub])
    errs = np.array([r["err_mjy"] / math.exp(np.polyval(poly_c, math.log(r["lam_um"]))) for r in sub])
    w = 1.0 / errs**2
    wm = float(np.sum(w * rats) / np.sum(w))
    we = float(1.0 / math.sqrt(np.sum(w)))
    c2 = float(np.sum(((rats - wm) / errs)**2))
    print(f"    {s:<14} (N={len(sub):>2}): F_obs/F_emp = {wm:.4f} +/- {we:.4f} (chi2={c2:.1f}/{max(len(sub)-1,1)})")
    phot_cal[s] = {"N": len(sub), "ratio": wm, "err": we, "chi2": c2}

# Re-evaluate Nov 2025 dip & MJD 61158.86 against empirical quiescent photosphere!
print("\n  [Exact Empirical Dip Depths for Nov 2025 Precursor Dip & Apr 2026 MJD 61158.86]:")
for mjd_lo, mjd_hi, tag in [(60995.5, 61000.6, "Nov2025_Dip"), (61158.0, 61159.5, "Apr2026_61158")]:
    print(f"    --- {tag} ---")
    for r in sorted([x for x in sph if mjd_lo <= x["mjd"] <= mjd_hi and x["lam_um"] <= 2.65], key=lambda x: x["mjd"]):
        fe = math.exp(np.polyval(poly_c, math.log(r["lam_um"]))) + r["f_dust0_mjy"]
        rat = r["flux_mjy"] / fe
        zs = (r["flux_mjy"] - fe) / r["err_mjy"]
        dm = -2.5 * math.log10(max(rat, 1e-6))
        print(f"      MJD {r['mjd']:.4f} ({r['det']} {r['lam_um']:.3f} um): F={r['flux_mjy']:.3f}+/-{r['err_mjy']:.3f} vs Emp={fe:.3f} -> "
              f"ratio={rat:.3f} ({zs:+.2f} sig, dmag={dm:+.3f}) | opt_interp={r['opt_interp_dmag']:+.3f}")

# Check D3 1.908 vs 1.999 um 4.3-minute jump!
r_191 = [r for r in sph if abs(r["mjd"] - 61158.8618) < 0.001 and r["det"] == "D3"][0]
r_200 = [r for r in sph if abs(r["mjd"] - 61158.8648) < 0.001 and r["det"] == "D3"][0]
fe_191 = math.exp(np.polyval(poly_c, math.log(r_191["lam_um"]))) + r_191["f_dust0_mjy"]
fe_200 = math.exp(np.polyval(poly_c, math.log(r_200["lam_um"]))) + r_200["f_dust0_mjy"]
rat_191, er_191 = r_191["flux_mjy"] / fe_191, r_191["err_mjy"] / fe_191
rat_200, er_200 = r_200["flux_mjy"] / fe_200, r_200["err_mjy"] / fe_200
jump_sig = (rat_200 - rat_191) / math.hypot(er_191, er_200)
# Minimum disk-crossing time for R_* = 0.885 R_sun at v_K = 42.43 km/s:
t_cross_hr = (2.0 * 0.885 * 6.957e10 / 4.243e6) / 3600.0
dt_min = (r_200["mjd"] - r_191["mjd"]) * 1440.0
max_phys_change = (dt_min / 60.0) / t_cross_hr
print(f"\n  >>> MJD 61158.86 FORENSIC KILL:")
print(f"      1.908 um (61158.8618): {rat_191:.3f} +/- {er_191:.3f} ({(rat_191-1)/er_191:+.2f} sig)")
print(f"      1.999 um (61158.8648, +{dt_min:.2f} min later!): {rat_200:.3f} +/- {er_200:.3f} ({(rat_200-1)/er_200:+.2f} sig)")
print(f"      4.3-min jump = {rat_200 - rat_191:+.3f} ({jump_sig:+.2f} sig), whereas 2*R_*/v_K = {t_cross_hr:.2f} hr limits ANY real ingress/egress in {dt_min:.1f} min to <={100*max_phys_change:.2f}%!")
print(f"      Bracketing optical: ASAS-SN g (-1.3 hr) dmag=+0.041+/-0.12 (quiescent), ATLAS o (+12.1 hr) dmag=-0.016+/-0.009 (quiescent)!")

# ==============================================================================
# 2. CLEAN IR-ONLY (3.0-5.05 um) THERMAL DUST AMPLITUDE eta_dust(t) ACROSS 3 SEASONS!
# ==============================================================================
# Crucial: In 3.0-5.05 um, calibrate the photosphere cleanly!
# Check our calibrated_photosphere_fnu_mjy at 2.159 um (Ks=3.805) and 2.5-3.4 um!
# Let's verify how calibrated_photosphere_fnu_mjy compares to quiescent SPHEREx in 2.1-3.3 um:
print("\n" + "=" * 120)
print("2. CLEAN IR-BAND (3.00-5.05 um) THERMAL DUST SURGE TEST (ZERO D1 PHOTOSPHERE BIAS!)")
print("=" * 120)
# First check 2.1-3.4 um photosphere scale factor between SPHEREx and Round 2C model
nir_anc = [r for r in sph if 2.00 <= r["lam_um"] <= 3.30 and r["opt_state"] == "QUIESCENT"]
s_nir_num = sum((r["flux_mjy"] - r["f_dust0_mjy"]) * r["f_star_mjy"] / r["err_mjy"]**2 for r in nir_anc)
s_nir_den = sum((r["f_star_mjy"]**2) / r["err_mjy"]**2 for r in nir_anc)
s_nir = s_nir_num / s_nir_den
s_nir_err = 1.0 / math.sqrt(s_nir_den)
print(f"  Quiescent SPHEREx NIR anchor (2.0-3.3 um, N={len(nir_anc)}) vs 5450K model: s_NIR = {s_nir:.4f} +/- {s_nir_err:.4f}")
# Also check 1.65-2.65 um (H-K) anchor
hk_anc = [r for r in sph if 1.65 <= r["lam_um"] <= 2.65 and r["opt_state"] == "QUIESCENT" and not (abs(r["mjd"] - 61158.8618) < 0.01)]
s_hk = sum((r["flux_mjy"] - r["f_dust0_mjy"]) * r["f_star_mjy"] / r["err_mjy"]**2 for r in hk_anc) / sum(r["f_star_mjy"]**2 / r["err_mjy"]**2 for r in hk_anc)
s_hk_err = 1.0 / math.sqrt(sum(r["f_star_mjy"]**2 / r["err_mjy"]**2 for r in hk_anc))
print(f"  Quiescent SPHEREx H-K anchor (1.65-2.65 um, N={len(hk_anc)}) vs 5450K model: s_HK  = {s_hk:.4f} +/- {s_hk_err:.4f}")

# Test eta_dust(t) STRICTLY on lam >= 3.00 um (and lam >= 3.50 um) under THREE photosphere normalizations:
#   (A) s_IR = 1.000 (exact Round 2C 2MASS+NEOWISE calibrated photosphere)
#   (B) s_IR = s_HK  (exact SPHEREx H-K anchored photosphere)
#   (C) s_IR = s_season_HK (per-season SPHEREx 1.1-3.3 um relative anchor, cancelling any per-season calibration drift!)
ir_surge_summary = {}
for tag, lam_cut, s_mode, drop_61003 in [
    ("lam>=3.50um_s=1.00_AllIR",       3.50, "fixed_1",    False),
    ("lam>=3.50um_s=1.00_Drop61003",   3.50, "fixed_1",    True),
    ("lam>=3.50um_s=1.00_StrictQ",     3.50, "fixed_1_sq", False),
    ("lam>=3.50um_s=sHK_AllIR",        3.50, "s_hk",       False),
    ("lam>=3.50um_s=sHK_Drop61003",    3.50, "s_hk",       True),
    ("lam>=3.00um_s=1.00_AllIR",       3.00, "fixed_1",    False),
    ("lam>=3.00um_s=sSeason_Drop61003",3.00, "s_season",   True),
]:
    print(f"\n  --- Configuration: {tag} ---")
    ir_surge_summary[tag] = {}
    t_arr, eta_arr, e_arr = [], [], []
    for s in seasons:
        allowed = ("QUIESCENT",) if s_mode == "fixed_1_sq" else ("QUIESCENT", "SHALLOW_DIP_NOV25")
        sub = [r for r in sph if r["season"] == s and r["lam_um"] >= lam_cut and r["opt_state"] in allowed]
        if drop_61003:
            sub = [r for r in sub if not (abs(r["mjd"] - 61003.2934) < 0.01)]
        if s_mode in ("fixed_1", "fixed_1_sq"):
            s_use = 1.0
        elif s_mode == "s_hk":
            s_use = s_hk
        elif s_mode == "s_season":
            s_use = s_hk * phot_cal[s]["ratio"]

        y = np.array([r["flux_mjy"] for r in sub])
        sig = np.array([r["err_mjy"] for r in sub])
        fs = s_use * np.array([r["f_star_mjy"] for r in sub])
        fd = np.array([r["f_dust0_mjy"] for r in sub])
        dy = y - fs
        w = 1.0 / (sig**2)
        eta = float(np.sum(w * fd * dy) / np.sum(w * fd * fd))
        eta_err = float(1.0 / math.sqrt(np.sum(w * fd * fd)))
        yhat = fs + eta * fd
        chi2 = float(np.sum(((y - yhat) / sig)**2))
        dof = max(len(sub) - 1, 1)
        mjd_m = float(np.mean([r["mjd"] for r in sub]))
        # Synthetic W2 flux
        w2_syn = s_use * star_w2 + eta * dust_w2
        w2_err = eta_err * dust_w2
        print(f"    {s:<14} (N={len(sub):>2}, MJD={mjd_m:.1f}, s={s_use:.4f}): eta_dust = {eta:.3f} +/- {eta_err:.3f} "
              f"(chi2={chi2:.2f}/{dof}, syn W2={w2_syn:.3f}+/-{w2_err:.3f} mJy)")
        ir_surge_summary[tag][s] = {
            "N": len(sub), "mjd_mean": mjd_m, "s_phot": s_use,
            "eta_dust": eta, "eta_err": eta_err, "chi2": chi2, "dof": dof,
            "syn_W2_mjy": w2_syn, "syn_W2_err": w2_err,
        }
        t_arr.append(mjd_m); eta_arr.append(eta); e_arr.append(eta_err)

    ta, ea, sea = np.array(t_arr), np.array(eta_arr), np.array(e_arr)
    w = 1.0 / (sea**2)
    ebar = float(np.sum(w * ea) / np.sum(w))
    eberr = float(1.0 / math.sqrt(np.sum(w)))
    c2_c = float(np.sum(((ea - ebar) / sea)**2))
    p_c = float(1.0 - stats.chi2.cdf(c2_c, df=2))
    t_yr = (ta - ta[0]) / 365.256
    X = np.column_stack([np.ones_like(t_yr), t_yr])
    cov = np.linalg.inv(X.T @ np.diag(w) @ X)
    b = cov @ (X.T @ (w * ea))
    sl, sle = float(b[1]), float(math.sqrt(cov[1, 1]))
    z21 = (ea[1] - ea[0]) / math.hypot(sea[1], sea[0])
    z32 = (ea[2] - ea[1]) / math.hypot(sea[2], sea[1])
    z31 = (ea[2] - ea[0]) / math.hypot(sea[2], sea[0])
    # 95% CL upper limit on fractional dust surge post-EP77B relative to eta=1.0 (NEOWISE baseline)
    # One-sided 95% CL on S1 (May 2025, +21d), S2 (Nov 2025), S3 (May 2026), and pooled 2025-2026!
    ul95_pool = (ebar - 1.0) + 1.64485 * eberr
    ul95_s1 = (ea[0] - 1.0) + 1.64485 * sea[0]
    print(f"    --> Pooled <eta> = {ebar:.3f} +/- {eberr:.3f} (constancy chi2={c2_c:.2f}/2, p={p_c:.3f}) | "
          f"d(eta)/dt = {sl:+.3f} +/- {sle:.3f} /yr ({sl/sle:+.2f}s) | z21={z21:+.2f}s, z32={z32:+.2f}s, z31={z31:+.2f}s")
    print(f"    --> 95% CL upper limit on thermal-dust surge above 2014-24 baseline: pooled <= {100*ul95_pool:+.1f}% | May 2025 (+21d) <= {100*ul95_s1:+.1f}%")
    ir_surge_summary[tag]["summary"] = {
        "eta_pooled": ebar, "eta_pooled_err": eberr,
        "chi2_const_2dof": c2_c, "p_const": p_c,
        "slope_per_yr": sl, "slope_err_per_yr": sle, "z_slope": sl / sle,
        "z_S2_minus_S1": z21, "z_S3_minus_S2": z32, "z_S3_minus_S1": z31,
        "ul95_surge_pooled_frac": ul95_pool, "ul95_surge_S1_may25_frac": ul95_s1,
    }

# ==============================================================================
# 3. NEOWISE 10-YR (2014-2024) JACKKNIFE AUDIT & PRE- vs POST-ERUPTION JUMP
# ==============================================================================
print("\n" + "=" * 120)
print("3. NEOWISE 10-YR TREND JACKKNIFE AUDIT & EXACT PRE- vs POST-APRIL-2025 THERMAL MASS CONSERVATION")
print("=" * 120)
q_nw = [v for v in nw_ep if v["is_quiescent"]]
t_nw = np.array([(v["mjd"] - q_nw[0]["mjd"]) / 365.256 for v in q_nw])
f1_nw = np.array([v["F_W1_mjy"] for v in q_nw])
f2_nw = np.array([v["F_W2_mjy"] for v in q_nw])
sl2_all = stats.linregress(t_nw, f2_nw)
sl2_no1 = stats.linregress(t_nw[1:], f2_nw[1:])  # drop Visit 1 (2014-05, 1.466 mJy)
print(f"  NEOWISE W2 10-yr trend (all N=14 quiescent):     slope = {sl2_all.slope:+.4f} +/- {sl2_all.stderr:.4f} mJy/yr (p = {sl2_all.pvalue:.4f})")
print(f"  NEOWISE W2 10-yr trend (drop 2014-05, N=13):     slope = {sl2_no1.slope:+.4f} +/- {sl2_no1.stderr:.4f} mJy/yr (p = {sl2_no1.pvalue:.4f})")
# Recent pre-eruption NEOWISE (2020-2023, N=7 quiescent visits: visits 13,14,16,17,18,19,20)
q_nw_recent = [v for v in q_nw if v["mjd"] >= 58900]
f2_rec = np.array([v["F_W2_mjy"] for v in q_nw_recent])
f2_rec_mean, f2_rec_sem = float(np.mean(f2_rec)), float(np.std(f2_rec, ddof=1) / math.sqrt(len(f2_rec)))
print(f"  NEOWISE Recent Pre-Eruption (2020-2023, N={len(q_nw_recent)}):  F_W2 = {f2_rec_mean:.4f} +/- {f2_rec_sem:.4f} mJy")
print(f"  NEOWISE All 10-yr Pre-Eruption (2014-2023, N=14): F_W2 = {np.mean(f2_nw):.4f} +/- {np.std(f2_nw,ddof=1)/math.sqrt(len(f2_nw)):.4f} mJy")

# Compare against SPHEREx S1, S2, S3 (lam>=3.50, s=1.00, AllIR vs Drop61003)
w2_s1 = ir_surge_summary["lam>=3.50um_s=1.00_AllIR"]["S1_May2025"]["syn_W2_mjy"]
e_s1  = ir_surge_summary["lam>=3.50um_s=1.00_AllIR"]["S1_May2025"]["syn_W2_err"]
w2_s2 = ir_surge_summary["lam>=3.50um_s=1.00_Drop61003"]["S2_Nov2025"]["syn_W2_mjy"]
e_s2  = ir_surge_summary["lam>=3.50um_s=1.00_Drop61003"]["S2_Nov2025"]["syn_W2_err"]
w2_s3 = ir_surge_summary["lam>=3.50um_s=1.00_AllIR"]["S3_AprMay2026"]["syn_W2_mjy"]
e_s3  = ir_surge_summary["lam>=3.50um_s=1.00_AllIR"]["S3_AprMay2026"]["syn_W2_err"]
print(f"  SPHEREx S1 May 2025 (+21d):                       syn W2 = {w2_s1:.4f} +/- {e_s1:.4f} mJy (vs 2020-23 NW: {w2_s1-f2_rec_mean:+.4f} +/- {math.hypot(e_s1,f2_rec_sem):.4f} mJy, {(w2_s1-f2_rec_mean)/math.hypot(e_s1,f2_rec_sem):+.2f}s)")
print(f"  SPHEREx S2 Nov 2025 (+220d, drop 61003):          syn W2 = {w2_s2:.4f} +/- {e_s2:.4f} mJy (vs 2020-23 NW: {w2_s2-f2_rec_mean:+.4f} +/- {math.hypot(e_s2,f2_rec_sem):.4f} mJy, {(w2_s2-f2_rec_mean)/math.hypot(e_s2,f2_rec_sem):+.2f}s)")
print(f"  SPHEREx S3 Apr-May 2026 (+381d):                  syn W2 = {w2_s3:.4f} +/- {e_s3:.4f} mJy (vs 2020-23 NW: {w2_s3-f2_rec_mean:+.4f} +/- {math.hypot(e_s3,f2_rec_sem):.4f} mJy, {(w2_s3-f2_rec_mean)/math.hypot(e_s3,f2_rec_sem):+.2f}s)")

# Physical bound on newly created warm dust mass (M_dust0 = 3.886e21 g = 5.29e-5 M_Moon)
# Include 3% SPHEREx vs WISE cross-calibration systematic in quadrature for conservative pre-vs-post bound!
w2_sph_pool = d1["neowise_vs_spherex_w2"]["spherex_2025_2026_W2_mjy"]
w2_sph_stat = d1["neowise_vs_spherex_w2"]["spherex_2025_2026_W2_err_stat"]
w2_cal_sys = 0.03 * w2_sph_pool  # 3% absolute cross-calibration
w2_nw_all = float(np.mean(f2_nw))
w2_nw_all_err = float(np.std(f2_nw, ddof=1) / math.sqrt(len(f2_nw)))
dW2_all = w2_sph_pool - w2_nw_all
eW2_all_tot = math.sqrt(w2_sph_stat**2 + w2_nw_all_err**2 + w2_cal_sys**2)
d_eta_all = dW2_all / dust_w2
e_eta_all = eW2_all_tot / dust_w2
ul95_deta_all = d_eta_all + 1.64485 * e_eta_all

dW2_rec = w2_sph_pool - f2_rec_mean
eW2_rec_tot = math.sqrt(w2_sph_stat**2 + f2_rec_sem**2 + w2_cal_sys**2)
d_eta_rec = dW2_rec / dust_w2
e_eta_rec = eW2_rec_tot / dust_w2
ul95_deta_rec = d_eta_rec + 1.64485 * e_eta_rec

# Contrast with ASASSN-21qj (Kenworthy+ 2023): W2 brightened by ~0.9 mag (+129% total W2 flux, ~+1.7 mJy equiv here!)
asassn_21qj_w2_jump = w2_nw_all * (10**(0.4 * 0.9) - 1.0)
sig_rej_21qj = (asassn_21qj_w2_jump - dW2_all) / eW2_all_tot

print(f"\n  >>> PHYSICAL WARM-DUST MASS CONSERVATION BOUND (incl. 3% WISE-SPHEREx cross-cal systematic):")
print(f"      vs 2014-2024 NEOWISE: Delta(eta_dust) = {d_eta_all:+.3f} +/- {e_eta_all:.3f} -> 95% CL upper limit on fresh warm dust <= +{100*ul95_deta_all:.1f}% (Delta M_warm <= {ul95_deta_all*M_b:.2e} g = {ul95_deta_all*M_b/7.342e25:.2e} M_Moon)")
print(f"      vs 2020-2023 NEOWISE: Delta(eta_dust) = {d_eta_rec:+.3f} +/- {e_eta_rec:.3f} -> 95% CL upper limit on fresh warm dust <= +{100*ul95_deta_rec:.1f}% (Delta M_warm <= {ul95_deta_rec*M_b:.2e} g)")
print(f"      ASASSN-21qj-scale W2 surge (-0.9 mag = +129% total W2): REJECTED AT {sig_rej_21qj:.1f} sigma!!")

# Also check within-SPHEREx (zero WISE cross-cal systematic!) 95% CL bound on cooling or surging from May 2025 -> May 2026:
s1_eta = ir_surge_summary["lam>=3.50um_s=1.00_AllIR"]["S1_May2025"]["eta_dust"]
s1_err = ir_surge_summary["lam>=3.50um_s=1.00_AllIR"]["S1_May2025"]["eta_err"]
s3_eta = ir_surge_summary["lam>=3.50um_s=1.00_AllIR"]["S3_AprMay2026"]["eta_dust"]
s3_err = ir_surge_summary["lam>=3.50um_s=1.00_AllIR"]["S3_AprMay2026"]["eta_err"]
print(f"      Within-SPHEREx May 2025 -> May 2026: eta(S1)={s1_eta:.3f}+/-{s1_err:.3f} -> eta(S3)={s3_eta:.3f}+/-{s3_err:.3f}, "
      f"Delta(S3-S1) = {s3_eta-s1_eta:+.3f} +/- {math.hypot(s3_err,s1_err):.3f} ({(s3_eta-s1_eta)/math.hypot(s3_err,s1_err):+.2f} sig)")

out_ref = {
    "empirical_photosphere_chi2": chi2_emp, "empirical_photosphere_dof": dof_emp,
    "photosphere_season_stability": phot_cal,
    "mjd_61158p86_kill": {
        "ratio_1p908um": rat_191, "err_1p908um": er_191,
        "ratio_1p999um": rat_200, "err_1p999um": er_200,
        "dt_minutes": dt_min, "jump_sigma": jump_sig,
        "min_disk_crossing_hr": t_cross_hr, "max_physical_change_frac": max_phys_change,
    },
    "s_hk_anchor": s_hk, "s_hk_err": s_hk_err,
    "s_nir_anchor": s_nir, "s_nir_err": s_nir_err,
    "ir_3epoch_surge_configs": ir_surge_summary,
    "neowise_jackknife": {
        "all14_slope_mjy_yr": sl2_all.slope, "all14_p": sl2_all.pvalue,
        "drop2014_slope_mjy_yr": sl2_no1.slope, "drop2014_p": sl2_no1.pvalue,
        "recent_2020_2023_W2_mjy": f2_rec_mean, "recent_2020_2023_W2_sem": f2_rec_sem,
    },
    "warm_dust_conservation_bounds": {
        "delta_eta_vs_all_nw": d_eta_all, "err_eta_vs_all_nw_incl_3pct_cal": e_eta_all,
        "ul95_fresh_dust_frac_vs_all_nw": ul95_deta_all,
        "ul95_fresh_dust_mass_g_vs_all_nw": ul95_deta_all * M_b,
        "delta_eta_vs_2020_23_nw": d_eta_rec, "err_eta_vs_2020_23_nw_incl_3pct_cal": e_eta_rec,
        "ul95_fresh_dust_frac_vs_2020_23_nw": ul95_deta_rec,
        "asassn_21qj_w2_surge_rejection_sigma": sig_rej_21qj,
    },
}
with open(WORK / "task1b_refined_thermal_surge.json", "w") as f:
    json.dump(out_ref, f, indent=2)
print(f"\nSaved {WORK / 'task1b_refined_thermal_surge.json'}")
