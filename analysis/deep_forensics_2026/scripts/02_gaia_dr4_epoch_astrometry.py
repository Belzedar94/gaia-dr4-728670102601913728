#!/usr/bin/env python3
"""Step 2: Deep Gaia DR4 Epoch Astrometry + Raw Epoch Image PSF + CCD Photometry Forensics.
Tests:
1. Exact verification of 5-param & 6-param AGIS astrometric solution from individual CCD AL measurements.
2. Variability-Induced Mover (VIM) test (exact flux-ratio model + linear dG model + chromaticity control).
3. Joint 9-parameter Thiele-Innes Astrometric Keplerian Orbit search (P = 20..2500 d + targeted P=109.15 d) + MC FAP + M2(P) limits.
4. Raw 1D PSF width/skewness/wing analysis from EpochImageGoldenSample vs scan_pos_angle & eclipse depth.
5. Intra-transit 4.4s-cadence CCD photometry variability audit from EpochPhotometryCcdGoldenSample.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

WORK = Path("analysis/deep_forensics_2026/data")
PROD = WORK / "dr4_products"

ea = pd.read_parquet(PROD / "EpochAstrometryGoldenSample_728670102601913728.parquet")
ep = pd.read_parquet(PROD / "EpochPhotometry_728670102601913728.parquet")
ei = pd.read_parquet(PROD / "EpochImageGoldenSample_728670102601913728.parquet")
ec = pd.read_parquet(PROD / "EpochPhotometryCcdGoldenSample_728670102601913728.parquet")

# Published DR4 values for verification
DR4_PUB = {
    "ra": 156.44496174584967,
    "dec": 27.0545272167579,
    "parallax": 1.2304672059775583,
    "parallax_error": 0.021241846,
    "pmra": -12.657215603311608,
    "pmra_error": 0.011998784,
    "pmdec": 8.015377014829626,
    "pmdec_error": 0.0099906195,
    "pseudocolour": 1.5218698,
    "nu_eff": 1.5261838,
    "astrometric_n_obs_al": 682,
    "astrometric_n_good_obs_al": 679,
    "astrometric_chi2_al": 793.12836,
    "astrometric_gof_al": 1.9528517,
    "astrometric_excess_noise": 0.048702683,
    "ruwe": 1.0531943,
}

# Build CCD-level table joined with EpochPhotometry
ep_map = ep.set_index("transit_id").to_dict("index")

# Compute clean out-of-eclipse G baseline (brightest 30% of transits)
g_mags_all = ep["g_mag"].dropna().values
G_BASE = float(np.percentile(g_mags_all, 20))  # ~14.76 mag
F_BASE = float(np.percentile(ep["g_flux"].dropna().values, 80))
BPRP_BASE = float(np.nanpercentile((ep["bp_mag"] - ep["rp_mag"]).dropna().values, 20))
print(f"Baseline: G_base={G_BASE:.4f}, F_base={F_BASE:.1f} e-/s, (BP-RP)_base={BPRP_BASE:.4f}")

rows = []
T_REF_DAYS = 7.5 * 365.25  # J2017.5 in days since J2010.0

for idx, r in ea.iterrows():
    tid = int(r["transit_id"])
    t_ns = np.array(r["obs_time_tcb"], dtype=np.float64)
    t_bary = float(r["obs_time_bary_corr"]) if pd.notna(r["obs_time_bary_corr"]) else 0.0
    pa = np.array(r["scan_pos_angle"], dtype=np.float64)
    w = np.array(r["centroid_pos_al"], dtype=np.float64)
    we = np.array(r["centroid_pos_error_al"], dtype=np.float64)
    ipde = np.array(r["ipd_error_al"], dtype=np.float64)
    used = list(r["used_by_agis_al"])
    cf = np.array(r["colour_factor_al"], dtype=np.float64)
    pf_al = float(r["parallax_factor_al"])
    flags = np.array(r["ccd_proc_flags"], dtype=np.int64)
    aen_t = float(r["agis_source_excess_noise"])

    ep_r = ep_map.get(tid, {})
    g_mag = ep_r.get("g_mag", np.nan)
    g_flux = ep_r.get("g_flux", np.nan)
    bp_mag = ep_r.get("bp_mag", np.nan)
    rp_mag = ep_r.get("rp_mag", np.nan)
    bprp = (bp_mag - rp_mag) if (pd.notna(bp_mag) and pd.notna(rp_mag)) else np.nan
    dg = (g_mag - G_BASE) if pd.notna(g_mag) else np.nan
    inv_f_minus_1 = (F_BASE / g_flux - 1.0) if (pd.notna(g_flux) and g_flux > 0) else np.nan

    for ccd in range(len(w)):
        if np.isnan(w[ccd]) or np.isnan(we[ccd]) or np.isnan(t_ns[ccd]):
            continue
        t_days = (t_ns[ccd] + t_bary) / (86400.0 * 1e9)
        t_yr = (t_days - T_REF_DAYS) / 365.25
        rows.append({
            "transit_id": tid,
            "ccd": ccd,  # 0=SM, 1..9=AF1..AF9
            "t_days": t_days,
            "t_yr": t_yr,
            "theta_deg": pa[ccd],
            "theta_rad": np.deg2rad(pa[ccd]),
            "pf_al": pf_al,
            "cf_al": cf[ccd],
            "w_al": w[ccd],
            "w_err": we[ccd],
            "ipd_err": ipde[ccd],
            "used": bool(used[ccd]) if used[ccd] is not None else False,
            "ccd_flag": int(flags[ccd]),
            "g_mag": g_mag,
            "g_flux": g_flux,
            "dg": dg,
            "bprp": bprp,
            "dbprp": (bprp - BPRP_BASE) if pd.notna(bprp) else np.nan,
            "vim_lev": inv_f_minus_1,
            "aen": aen_t,
        })

df = pd.DataFrame(rows)
df_af = df[df["ccd"] >= 1].copy()
df_good = df[df["used"]].copy()
print(f"\nTotal finite CCD AL obs: {len(df)} (AF only: {len(df_af)}, used_by_agis_al=True: {len(df_good)}, unique transits in good: {df_good['transit_id'].nunique()})")
print(f"Time span (good): {df_good['t_days'].min():.2f} to {df_good['t_days'].max():.2f} d ({(df_good['t_days'].max()-df_good['t_days'].min())/365.25:.3f} yr)")

# =========================================================================
# 1. VERIFY 5-PARAMETER AND 6-PARAMETER ASTROMETRIC SOLUTIONS
# =========================================================================
def fit_wls(X, y, sigma):
    W = 1.0 / (sigma ** 2)
    XtW = X.T * W
    cov = np.linalg.inv(XtW @ X)
    beta = cov @ (XtW @ y)
    resid = y - X @ beta
    chi2 = float(np.sum((resid / sigma) ** 2))
    return beta, np.sqrt(np.diag(cov)), cov, resid, chi2

def build_design(d, include_color=False, sin_sign=+1.0):
    s = sin_sign * np.sin(d["theta_rad"].values)
    c = np.cos(d["theta_rad"].values)
    t = d["t_yr"].values
    pf = d["pf_al"].values
    cols = [s, c, pf, s * t, c * t]
    if include_color:
        cols.append(d["cf_al"].values)
    return np.column_stack(cols)

# Test sign convention & whether w_al is total position or residual!
X5_p = build_design(df_good, include_color=False, sin_sign=+1.0)
X6_p = build_design(df_good, include_color=True, sin_sign=+1.0)
y = df_good["w_al"].values
sig = df_good["w_err"].values
sig_tot = np.sqrt(sig**2 + DR4_PUB["astrometric_excess_noise"]**2)

b5, se5, cov5, res5, chi2_5 = fit_wls(X5_p, y, sig)
b6, se6, cov6, res6, chi2_6 = fit_wls(X6_p, y, sig)
b6_aen, se6_aen, _, res6_aen, chi2_6_aen = fit_wls(X6_p, y, sig_tot)

print("\n=== [1] ASTROMETRIC SOLUTION VERIFICATION ===")
print("5-param WLS (no AEN):   da*={:+.4f}+-{:.4f}, dd={:+.4f}+-{:.4f}, plx={:.4f}+-{:.4f}, pmra={:.4f}+-{:.4f}, pmdec={:.4f}+-{:.4f} | chi2={:.2f} (dof={})".format(
    b5[0], se5[0], b5[1], se5[1], b5[2], se5[2], b5[3], se5[3], b5[4], se5[4], chi2_5, len(y)-5))
print("6-param WLS (no AEN):   da*={:+.4f}+-{:.4f}, dd={:+.4f}+-{:.4f}, plx={:.4f}+-{:.4f}, pmra={:.4f}+-{:.4f}, pmdec={:.4f}+-{:.4f}, dnu={:+.5f}+-{:.5f} | chi2={:.2f} (dof={})".format(
    b6[0], se6[0], b6[1], se6[1], b6[2], se6[2], b6[3], se6[3], b6[4], se6[4], b6[5], se6[5], chi2_6, len(y)-6))
print("6-param WLS (+0.0487):  da*={:+.4f}+-{:.4f}, dd={:+.4f}+-{:.4f}, plx={:.4f}+-{:.4f}, pmra={:.4f}+-{:.4f}, pmdec={:.4f}+-{:.4f}, dnu={:+.5f}+-{:.5f} | chi2={:.2f}".format(
    b6_aen[0], se6_aen[0], b6_aen[1], se6_aen[1], b6_aen[2], se6_aen[2], b6_aen[3], se6_aen[3], b6_aen[4], se6_aen[4], b6_aen[5], se6_aen[5], chi2_6_aen))
print("Published DR4:          da*=0, dd=0, plx={:.4f}+-{:.4f}, pmra={:.4f}+-{:.4f}, pmdec={:.4f}+-{:.4f}, dnu_eff={:+.5f} | chi2={:.2f} (N_good={})".format(
    DR4_PUB["parallax"], DR4_PUB["parallax_error"], DR4_PUB["pmra"], DR4_PUB["pmra_error"], DR4_PUB["pmdec"], DR4_PUB["pmdec_error"],
    DR4_PUB["pseudocolour"] - DR4_PUB["nu_eff"], DR4_PUB["astrometric_chi2_al"], DR4_PUB["astrometric_n_good_obs_al"]))

# Check Gaia's exact chi2 scaling (UWE = sqrt(chi2 / dof))
uwe_6 = np.sqrt(chi2_6 / (len(y) - 6))
print(f"Computed UWE (6-param, formal w_err) = {uwe_6:.4f} (published RUWE = {DR4_PUB['ruwe']:.4f})")
# Check if using ipd_error_al instead of centroid_pos_error_al matches astrometric_chi2_al even closer
_, _, _, _, chi2_ipd = fit_wls(X6_p, y, df_good["ipd_err"].values)
print(f"6-param chi2 using ipd_error_al = {chi2_ipd:.2f} (published astrometric_chi2_al = {DR4_PUB['astrometric_chi2_al']:.2f})")

# Attach residuals to df_good
df_good["res6"] = res6
df_good["res5"] = res5
df_good["z6"] = res6 / sig

# Also check rejected observations (used == False, ccd >= 1)! Are eclipses preferentially rejected?!
df_af_all = df[df["ccd"] >= 1].copy()
X6_all = build_design(df_af_all, include_color=True, sin_sign=+1.0)
df_af_all["res6"] = df_af_all["w_al"].values - X6_all @ b6
df_af_all["z6"] = df_af_all["res6"] / df_af_all["w_err"]

rej = df_af_all[~df_af_all["used"]]
print(f"\nAF observations rejected by AGIS: {len(rej)} / {len(df_af_all)}")
if len(rej) > 0:
    print(rej[["transit_id", "ccd", "t_days", "g_mag", "dg", "res6", "w_err", "z6", "ccd_flag"]].to_string(index=False))

# Check transit-level summary (inverse-variance weighted AL residual per transit!)
def transit_agg(grp):
    w = 1.0 / (grp["w_err"].values ** 2)
    r_mean = np.sum(w * grp["res6"].values) / np.sum(w)
    r_err = 1.0 / np.sqrt(np.sum(w))
    r_chi2 = np.sum(((grp["res6"].values - r_mean) / grp["w_err"].values) ** 2)
    return pd.Series({
        "n_ccd": len(grp),
        "t_days": grp["t_days"].mean(),
        "t_yr": grp["t_yr"].mean(),
        "theta_deg": grp["theta_deg"].mean(),
        "pf_al": grp["pf_al"].mean(),
        "cf_al": grp["cf_al"].mean(),
        "res_al": r_mean,
        "res_err": r_err,
        "z_al": r_mean / r_err,
        "intra_chi2": r_chi2,
        "g_mag": grp["g_mag"].iloc[0],
        "g_flux": grp["g_flux"].iloc[0],
        "dg": grp["dg"].iloc[0],
        "bprp": grp["bprp"].iloc[0],
        "dbprp": grp["dbprp"].iloc[0],
        "vim_lev": grp["vim_lev"].iloc[0],
        "med_w_err": grp["w_err"].median(),
    })

tr = df_good.groupby("transit_id").apply(transit_agg, include_groups=False).reset_index().sort_values("t_days")
tr.to_csv(WORK / "epoch_astrometry_transit_residuals.csv", index=False)

print("\n=== TRANSIT RESIDUALS DURING DEEPEST ECLIPSES (dg > 1.0 mag) ===")
deep_tr = tr[tr["dg"] > 1.0].sort_values("dg", ascending=False)
print(deep_tr[["transit_id", "t_days", "theta_deg", "g_mag", "dg", "vim_lev", "res_al", "res_err", "z_al", "n_ccd"]].to_string(index=False))

# =========================================================================
# 2. VARIABILITY-INDUCED MOVER (VIM) BREAKTHROUGH TESTS!
# =========================================================================
print("\n=== [2] VARIABILITY-INDUCED MOVER (VIM) BREAKTHROUGH TESTS ===")
# Filter rows with simultaneous EpochPhotometry (virtually all of df_good!)
df_v = df_good.dropna(subset=["dg", "vim_lev"]).copy()
print(f"CCD obs with simultaneous G photometry: {len(df_v)} across {df_v['transit_id'].nunique()} transits (max dg = {df_v['dg'].max():.3f} mag, max F0/F-1 = {df_v['vim_lev'].max():.2f})")

y_v = df_v["w_al"].values
# Inflate error slightly by UWE (~1.08) for conservative/realistic uncertainties, AND report formal!
sig_v = df_v["w_err"].values
sig_v_aen = np.sqrt(sig_v**2 + DR4_PUB["astrometric_excess_noise"]**2)

s_v = np.sin(df_v["theta_rad"].values)
c_v = np.cos(df_v["theta_rad"].values)
lev = df_v["vim_lev"].values
dg_v = df_v["dg"].values
cf_v = df_v["cf_al"].values

X6_v = build_design(df_v, include_color=True)
b6_v, se6_v, _, res6_v, chi2_base = fit_wls(X6_v, y_v, sig_v)
_, _, _, _, chi2_base_aen = fit_wls(X6_v, y_v, sig_v_aen)

# Model 2A: Exact physical VIM (Wielen 1996 / Gaia NSS VIM):
# dw = (D_alpha * sin(theta) + D_delta * cos(theta)) * (F0/F - 1)
X_vim = np.column_stack([X6_v, s_v * lev, c_v * lev])
bv, sev, covv, resv, chi2_vim = fit_wls(X_vim, y_v, sig_v)
bv_aen, sev_aen, covv_aen, _, chi2_vim_aen = fit_wls(X_vim, y_v, sig_v_aen)

D_ra, D_dec = bv[6], bv[7]
eD_ra, eD_dec = sev[6], sev[7]
D_amp = float(np.hypot(D_ra, D_dec))
D_pa = float(np.rad2deg(np.arctan2(D_ra, D_dec)) % 360.0)
dchi2_vim = chi2_base - chi2_vim
dchi2_vim_aen = chi2_base_aen - chi2_vim_aen
# Exact 2-dof p-value (using F-test to account for UWE > 1!)
dof_v = len(y_v) - X_vim.shape[1]
F_vim = (dchi2_vim / 2.0) / (chi2_vim / dof_v)
p_vim_F = float(stats.f.sf(F_vim, 2, dof_v))
p_vim_chi2 = float(stats.chi2.sf(dchi2_vim_aen, 2))

# Model 2B: Exact physical VIM + TIME-VARYING CHROMATICITY CONTROL (cf_al * dg)!
# (Because reddening d(BP-RP) ~ 0.144 * dG shifts nu_eff by ~ -0.05 * dG um^-1!)
X_vim_chr = np.column_stack([X6_v, s_v * lev, c_v * lev, cf_v * dg_v])
bvc, sevc, _, _, chi2_vim_chr = fit_wls(X_vim_chr, y_v, sig_v)
bvc_aen, sevc_aen, _, _, chi2_vim_chr_aen = fit_wls(X_vim_chr, y_v, sig_v_aen)
dchi2_chr_only = chi2_base - fit_wls(np.column_stack([X6_v, cf_v * dg_v]), y_v, sig_v)[4]
dchi2_vim_given_chr = fit_wls(np.column_stack([X6_v, cf_v * dg_v]), y_v, sig_v)[4] - chi2_vim_chr
F_vim_chr = (dchi2_vim_given_chr / 2.0) / (chi2_vim_chr / (len(y_v) - 9))
p_vim_chr = float(stats.f.sf(F_vim_chr, 2, len(y_v) - 9))

# Model 2C: Linear-in-dG VIM model: dw = (A_ra * sin(theta) + A_dec * cos(theta)) * dG
X_lin = np.column_stack([X6_v, s_v * dg_v, c_v * dg_v])
bl, sel, _, _, chi2_lin = fit_wls(X_lin, y_v, sig_v)
bl_aen, sel_aen, _, _, chi2_lin_aen = fit_wls(X_lin, y_v, sig_v_aen)
dchi2_lin = chi2_base - chi2_lin
F_lin = (dchi2_lin / 2.0) / (chi2_lin / (len(y_v) - 8))
p_lin = float(stats.f.sf(F_lin, 2, len(y_v) - 8))

# Model 2D: Projected VIM specifically along PA = 121.39 deg (IPD harmonic phase!) and 31.39 deg (perp)
pa121 = np.deg2rad(121.3866)
proj_121 = np.cos(df_v["theta_rad"].values - pa121)
X_121 = np.column_stack([X6_v, proj_121 * lev])
b121, se121, _, _, chi2_121 = fit_wls(X_121, y_v, sig_v_aen)
X_121_dg = np.column_stack([X6_v, proj_121 * dg_v])
b121_dg, se121_dg, _, _, chi2_121_dg = fit_wls(X_121_dg, y_v, sig_v_aen)

# Model 2E: Direct scalar correlation between AL residual (and |AL residual| and z^2) and dG!
tr_v = tr.dropna(subset=["dg"]).copy()
r_res_dg, p_res_dg = stats.pearsonr(tr_v["dg"], tr_v["res_al"])
r_abs_dg, p_abs_dg = stats.pearsonr(tr_v["dg"], np.abs(tr_v["res_al"]))
r_z2_dg, p_z2_dg = stats.spearmanr(tr_v["dg"], tr_v["z_al"]**2)
# Compare astrometric excess scatter in-eclipse (dg > 0.5) vs out-of-eclipse (dg < 0.1)
in_ecl = df_v[df_v["dg"] > 0.5]
out_ecl = df_v[df_v["dg"] < 0.1]
chi2_red_in = float(np.mean((in_ecl["res6"] / in_ecl["w_err"])**2))
chi2_red_out = float(np.mean((out_ecl["res6"] / out_ecl["w_err"])**2))
rms_in = float(np.sqrt(np.mean(in_ecl["res6"]**2)))
rms_out = float(np.sqrt(np.mean(out_ecl["res6"]**2)))
med_err_in = float(in_ecl["w_err"].median())
med_err_out = float(out_ecl["w_err"].median())

# Exact 95% and 99.7% (3-sigma) upper limits on 2D VIM amplitude D = sqrt(D_ra^2 + D_dec^2)
# Use Monte Carlo draws from the 2D Gaussian posterior (with AEN-inflated covariance)!
rng = np.random.default_rng(42)
draws_D = rng.multivariate_normal([bv_aen[6], bv_aen[7]], covv_aen[6:8, 6:8], size=100000)
amps_D = np.hypot(draws_D[:, 0], draws_D[:, 1])
D_ul95 = float(np.percentile(amps_D, 95))
D_ul997 = float(np.percentile(amps_D, 99.7))

# Also 3-sigma upper limit on linear shift per mag A = sqrt(A_ra^2 + A_dec^2)
cov_lin_aen = fit_wls(X_lin, y_v, sig_v_aen)[2]
draws_A = rng.multivariate_normal([bl_aen[6], bl_aen[7]], cov_lin_aen[6:8, 6:8], size=100000)
amps_A = np.hypot(draws_A[:, 0], draws_A[:, 1])
A_ul95 = float(np.percentile(amps_A, 95))
A_ul997 = float(np.percentile(amps_A, 99.7))

print(f"VIM exact (F0/F - 1) [formal]:  D_ra={D_ra:+.4f}+-{eD_ra:.4f}, D_dec={D_dec:+.4f}+-{eD_dec:.4f} mas | |D|={D_amp:.4f} mas @ PA={D_pa:.1f} deg | dchi2={dchi2_vim:.2f}, F={F_vim:.2f}, p={p_vim_F:.4f}")
print(f"VIM exact (F0/F - 1) [+AEN]:    D_ra={bv_aen[6]:+.4f}+-{sev_aen[6]:.4f}, D_dec={bv_aen[7]:+.4f}+-{sev_aen[7]:.4f} mas | dchi2={dchi2_vim_aen:.2f}, p={p_vim_chi2:.4f} | 95% UL={D_ul95:.4f} mas, 99.7% UL={D_ul997:.4f} mas")
print(f"VIM + chromaticity (cf*dG):     D_ra={bvc_aen[6]:+.4f}+-{sevc_aen[6]:.4f}, D_dec={bvc_aen[7]:+.4f}+-{sevc_aen[7]:.4f}, gamma_chr={bvc_aen[8]:+.5f}+-{sevc_aen[8]:.5f} | dchi2_chr_only={dchi2_chr_only:.2f} | p_vim|chr={p_vim_chr:.4f}")
print(f"VIM linear-in-dG [+AEN]:        A_ra={bl_aen[6]:+.4f}+-{sel_aen[6]:.4f}, A_dec={bl_aen[7]:+.4f}+-{sel_aen[7]:.4f} mas/mag | dchi2={dchi2_lin:.2f}, p={p_lin:.4f} | 95% UL={A_ul95:.4f}, 99.7% UL={A_ul997:.4f} mas/mag")
print(f"VIM along PA=121.4 deg [+AEN]:  D_121={b121[6]:+.4f}+-{se121[6]:.4f} mas (z={b121[6]/se121[6]:+.2f}) | A_121={b121_dg[6]:+.4f}+-{se121_dg[6]:.4f} mas/mag (z={b121_dg[6]/se121_dg[6]:+.2f})")
print(f"Scalar transit corr:            r(dG, res_al)={r_res_dg:+.3f} (p={p_res_dg:.3f}), r(dG, |res|)={r_abs_dg:+.3f} (p={p_abs_dg:.3f}), rho(dG, z^2)={r_z2_dg:+.3f} (p={p_z2_dg:.3f})")
print(f"Scatter In-Eclipse (dG>0.5, N={len(in_ecl)}):   RMS={rms_in:.3f} mas, med_err={med_err_in:.3f} mas, red_chi2={chi2_red_in:.3f}")
print(f"Scatter Out-of-Eclipse (dG<0.1, N={len(out_ecl)}): RMS={rms_out:.3f} mas, med_err={med_err_out:.3f} mas, red_chi2={chi2_red_out:.3f}")

# Check exact physical meaning of D_ul997!
# If a faint companion has flux fraction f2 = F2/F0 (say 1%, 5%, 10%, 25%, 50%), separation rho < D_ul / f2!
d_pc = 1000.0 / DR4_PUB["parallax"]  # 812.70 pc
print(f"\nPhysical VIM separation upper limits (99.7% CL, D < {D_ul997:.4f} mas at d = {d_pc:.1f} pc):")
for f2 in [0.01, 0.05, 0.10, 0.20, 0.50]:
    rho_mas = D_ul997 / f2
    rho_au = rho_mas * 1e-3 * d_pc
    print(f"  Companion/halo flux frac f2={f2*100:4.1f}% -> rho < {rho_mas:6.2f} mas ({rho_au:5.2f} AU)")

# =========================================================================
# 3. ASTROMETRIC KEPLERIAN ORBIT SEARCH (P = 20..2500 d + targeted 109.15 d)
# =========================================================================
print("\n=== [3] ASTROMETRIC KEPLERIAN ORBIT SEARCH (JOINT 10-PARAM THIELE-INNES WLS) ===")
# Use all 679 good CCD obs with AEN-inflated errors (so baseline chi2_red ~ 1.00!)
# For circular orbit (e=0): x(t) = A cos(wt) + F sin(wt), y(t) = B cos(wt) + G sin(wt)
# Projection along scan angle: dw(t) = sin(theta)*x(t) + cos(theta)*y(t)
#  = A*(sin*cos_wt) + F*(sin*sin_wt) + B*(cos*cos_wt) + G*(cos*sin_wt)
# Linear in (da*, dd, plx, pmra, pmdec, dnu, A, B, F, G)! Exact joint fit at EVERY period!

y_o = df_good["w_al"].values
sig_o = np.sqrt(df_good["w_err"].values**2 + DR4_PUB["astrometric_excess_noise"]**2)
# Scale sig_o by exact empirical UWE so reduced chi2 = 1.000
X6_o = build_design(df_good, include_color=True)
_, _, _, res6_o, chi2_0_raw = fit_wls(X6_o, y_o, sig_o)
scale_uwe = np.sqrt(chi2_0_raw / (len(y_o) - 6))
sig_cal = sig_o * scale_uwe
_, _, _, res6_cal, chi2_0 = fit_wls(X6_o, y_o, sig_cal)
print(f"Calibrated astrometric noise scale = {scale_uwe:.4f} (baseline chi2 = {chi2_0:.2f} for dof = {len(y_o)-6})")

t_o = df_good["t_days"].values
s_o = np.sin(df_good["theta_rad"].values)
c_o = np.cos(df_good["theta_rad"].values)
W_o = 1.0 / (sig_cal ** 2)

# Fine frequency grid from P=20 d to P=2500 d (T_span ~ 1880 d -> df = 1/(10*T_span))
T_span = float(t_o.max() - t_o.min())
f_min, f_max = 1.0 / 2500.0, 1.0 / 20.0
df_grid = 1.0 / (8.0 * T_span)
freqs = np.arange(f_min, f_max, df_grid)
# Add exact targeted frequencies
target_periods = [109.15, 109.937, 95.0, 26.15, 365.25]
freqs = np.unique(np.concatenate([freqs, 1.0 / np.array(target_periods)]))
periods = 1.0 / freqs

def eval_orbit_grid(y_vec, freqs_arr):
    # Pre-orthogonalize wrt X6_o? Even cleaner: exact 10x10 WLS per frequency (~800 freqs takes <0.15s!)
    # Actually we can project out X6_o via QR decomposition in weighted space!
    sw = np.sqrt(W_o)
    yw = y_vec * sw
    Xw = X6_o * sw[:, None]
    Q, _ = np.linalg.qr(Xw)
    y_perp = yw - Q @ (Q.T @ yw)
    chi2_null = float(np.dot(y_perp, y_perp))

    dchi2 = np.zeros(len(freqs_arr))
    a_semimaj = np.zeros(len(freqs_arr))
    for i, f in enumerate(freqs_arr):
        ph = 2.0 * np.pi * f * (t_o - T_REF_DAYS)
        cp, sp = np.cos(ph), np.sin(ph)
        Z = np.column_stack([s_o * cp, s_o * sp, c_o * cp, c_o * sp]) * sw[:, None]
        Z_perp = Z - Q @ (Q.T @ Z)
        # Solve Z_perp @ theta = y_perp via lstsq / normal eq
        ZtZ = Z_perp.T @ Z_perp
        Zty = Z_perp.T @ y_perp
        try:
            th = np.linalg.solve(ZtZ, Zty)
        except np.linalg.LinAlgError:
            th = np.linalg.lstsq(ZtZ, Zty, rcond=None)[0]
        dchi2[i] = float(np.dot(th, Zty))
        # Exact semi-major axis a0 (mas) from Thiele-Innes (A, F, B, G) for circular orbit:
        # Note x = th[0]*cos + th[1]*sin, y = th[2]*cos + th[3]*sin
        # Semi-major axis a0 = sqrt(0.5*(u + sqrt(u^2 - 4*v^2))) where u = A^2+F^2+B^2+G^2, v = A*G - F*B
        A_, F_, B_, G_ = th[0], th[1], th[2], th[3]
        u = A_**2 + F_**2 + B_**2 + G_**2
        v = A_*G_ - F_*B_
        disc = max(0.0, u*u - 4.0*v*v)
        a_semimaj[i] = np.sqrt(0.5 * (u + np.sqrt(disc)))
    return dchi2, a_semimaj, chi2_null

dchi2_grid, a0_grid, chi2_null = eval_orbit_grid(y_o, freqs)

best_idx = int(np.argmax(dchi2_grid))
best_P = float(periods[best_idx])
best_dchi2 = float(dchi2_grid[best_idx])
best_a0 = float(a0_grid[best_idx])

# Monte Carlo global FAP (500 Gaussian + transit-level residual bootstrap trials!)
N_MC = 500
# Compute transit-level empirical residual dispersion to preserve intra-transit correlation!
# Generate synthetic datasets with realistic per-CCD white noise (sig_cal)
mc_max_dchi2 = np.zeros(N_MC)
for m in range(N_MC):
    y_sim = rng.normal(0.0, sig_cal)
    dc_sim, _, _ = eval_orbit_grid(y_sim, freqs)
    mc_max_dchi2[m] = dc_sim.max()
fap_global_white = float(np.mean(mc_max_dchi2 >= best_dchi2))

# Also run transit-grouped bootstrap (randomly flip signs of entire transits' residuals — Rademacher wild bootstrap! Preserves ALL intra-transit correlated noise!)
tids_unique = df_good["transit_id"].unique()
tid_idx_map = df_good["transit_id"].map({tid: i for i, tid in enumerate(tids_unique)}).values
mc_wild_max = np.zeros(N_MC)
for m in range(N_MC):
    signs = rng.choice([-1.0, 1.0], size=len(tids_unique))
    y_wild = res6_cal * signs[tid_idx_map]
    dc_sim, _, _ = eval_orbit_grid(y_wild, freqs)
    mc_wild_max[m] = dc_sim.max()
fap_global_wild = float(np.mean(mc_wild_max >= best_dchi2))

print(f"Blind search P in [20, 2500] d ({len(freqs)} freqs): MAX dchi2 = {best_dchi2:.2f} at P = {best_P:.2f} d (a0 = {best_a0:.4f} mas)")
print(f"  Global FAP (500 white-noise MC):         p = {fap_global_white:.4f} (99.7% thresh = {np.percentile(mc_max_dchi2, 99.7):.2f})")
print(f"  Global FAP (500 transit wild-bootstrap): p = {fap_global_wild:.4f} (99.7% thresh = {np.percentile(mc_wild_max, 99.7):.2f})")

print("\nTargeted periods:")
targeted_res = {}
for tp in [95.0, 109.15, 109.937, 26.15, 365.25]:
    idx_t = int(np.argmin(np.abs(periods - tp)))
    dc_t = float(dchi2_grid[idx_t])
    a0_t = float(a0_grid[idx_t])
    p_single = float(stats.chi2.sf(dc_t, 4))
    print(f"  P = {periods[idx_t]:7.2f} d: dchi2 = {dc_t:6.2f}, a0 = {a0_t:.4f} mas, single-trial p = {p_single:.4f}")
    targeted_res[f"{tp:.2f}d"] = {"P_d": float(periods[idx_t]), "dchi2": dc_t, "a0_mas": a0_t, "p_single": p_single}

# Exact Astrometric Companion Mass Upper Limits M2(P) via Injection-Recovery!
# Using M_* = 0.86 M_sun, d = 812.7 pc (plx = 1.2305 mas)
# Photocenter semi-major axis for dark companion (f2=0):
#   a_0 [mas] = (M2 / (M* + M2)) * a_rel [AU] * plx [mas]
#   where a_rel [AU] = ((M* + M2) * P_yr^2)^(1/3)
# => a_0 = plx * M2 * (M* + M2)^(-2/3) * P_yr^(2/3)
M_STAR = 0.86  # M_sun (Gaia DR4 FLAME)
PLX_MAS = DR4_PUB["parallax"]
MJ_PER_MSUN = 1047.565

# Compute exact 95% and 99.7% upper limits on a0(P) via injection-recovery with random isotropic orientation (cos i ~ U[-1,1], omega, Omega, phi0 ~ U[0, 2pi])
# Threshold: either dchi2_det > max(dchi2_obs(P), 95%/99.7% null) — specifically, find minimum M2 such that 95% (or 99%) of random-orientation orbits produce dchi2 > max(dchi2_obs(P), thresh_99)
thresh_997_blind = float(np.percentile(mc_wild_max, 99.7))
thresh_95_single = float(stats.chi2.ppf(0.95, 4))
thresh_997_single = float(stats.chi2.ppf(0.997, 4))

sw = np.sqrt(W_o)
Xw = X6_o * sw[:, None]
Q_o, _ = np.linalg.qr(Xw)

def solve_m2_from_a0(a0_mas, P_days, m_star=M_STAR, plx=PLX_MAS):
    P_yr = P_days / 365.25
    # Solve plx * m2 * (m_star + m2)^(-2/3) * P_yr^(2/3) = a0_mas
    from scipy.optimize import brentq
    def fn(m2):
        return plx * m2 * ((m_star + m2) ** (-2.0 / 3.0)) * (P_yr ** (2.0 / 3.0)) - a0_mas
    if fn(0.0) >= 0:
        return 0.0
    if fn(10.0) < 0:
        return np.nan
    return float(brentq(fn, 0.0, 10.0))

test_P_list = [30.0, 50.0, 95.0, 109.15, 180.0, 300.0, 500.0, 750.0, 1000.0, 1500.0, 2000.0, 2500.0]
mass_limits = []
print("\n=== ASTROMETRIC COMPANION MASS UPPER LIMITS M2(P) (DARK COMPANION, ISOTROPIC ORBITS) ===")
print(f"{'P [d]':>8s} | {'a_rel [AU]':>10s} | {'a0_obs':>7s} | {'a0_UL95':>8s} | {'a0_UL997':>8s} | {'M2_UL95 [MJ]':>12s} | {'M2_UL997 [MJ]':>13s} | {'M2_UL997 [Msun]':>15s}")
for P_t in test_P_list:
    f_t = 1.0 / P_t
    ph = 2.0 * np.pi * f_t * (t_o - T_REF_DAYS)
    cp, sp = np.cos(ph), np.sin(ph)
    Z = np.column_stack([s_o * cp, s_o * sp, c_o * cp, c_o * sp]) * sw[:, None]
    Z_perp = Z - Q_o @ (Q_o.T @ Z)
    ZtZ = Z_perp.T @ Z_perp
    y_perp_obs = (y_o * sw) - Q_o @ (Q_o.T @ (y_o * sw))
    th_obs = np.linalg.solve(ZtZ, Z_perp.T @ y_perp_obs)
    cov_th = np.linalg.inv(ZtZ)
    dchi2_obs_P = float(np.dot(th_obs, Z_perp.T @ y_perp_obs))
    # Exact posterior on a0 at this period via sampling th ~ N(th_obs, cov_th)
    th_draws = rng.multivariate_normal(th_obs, cov_th, size=20000)
    u = np.sum(th_draws**2, axis=1)
    v = th_draws[:, 0]*th_draws[:, 3] - th_draws[:, 1]*th_draws[:, 2]
    a0_draws = np.sqrt(0.5 * (u + np.sqrt(np.maximum(0.0, u*u - 4.0*v*v))))
    a0_ul95_post = float(np.percentile(a0_draws, 95))
    a0_ul997_post = float(np.percentile(a0_draws, 99.7))

    # Also injection-recovery for 95% detection at blind threshold (dchi2 > thresh_997_blind)
    # Using exact signal norm ||Z_perp @ th_inj||^2 for 400 random orientations of unit a0=1 mas!
    cos_i = rng.uniform(-1.0, 1.0, 500)
    Om = rng.uniform(0.0, 2*np.pi, 500)
    om = rng.uniform(0.0, 2*np.pi, 500)
    # Circular Thiele-Innes for unit a0=1:
    # A = cos(om)cos(Om) - sin(om)sin(Om)cos_i -> wait: in RA/Dec (x=RA*, y=Dec),
    # standard Binnendijk / Gaia convention:
    # x(t) = (sin(Om)cos(om) + cos(Om)sin(om)cos_i)*cos(M) + (-sin(Om)sin(om) + cos(Om)cos(om)cos_i)*sin(M)
    # y(t) = (cos(Om)cos(om) - sin(Om)sin(om)cos_i)*cos(M) + (-cos(Om)sin(om) - sin(Om)cos(om)cos_i)*sin(M)
    A_u = np.sin(Om)*np.cos(om) + np.cos(Om)*np.sin(om)*cos_i
    F_u = -np.sin(Om)*np.sin(om) + np.cos(Om)*np.cos(om)*cos_i
    B_u = np.cos(Om)*np.cos(om) - np.sin(Om)*np.sin(om)*cos_i
    G_u = -np.cos(Om)*np.sin(om) - np.sin(Om)*np.cos(om)*cos_i
    TH_u = np.column_stack([A_u, F_u, B_u, G_u])
    # Quadratic form th^T ZtZ th = non-centrality lambda for a0 = 1 mas
    lam_unit = np.einsum("ij,jk,ik->i", TH_u, ZtZ, TH_u)
    # 5th percentile of lam_unit gives 95%-orientation-complete detection sensitivity!
    # For non-central chi2(4, lam) to exceed thresh_997_blind 50% of time needs lam ~ thresh_997_blind - 4
    a0_inj95 = float(np.sqrt(max(1.0, thresh_997_blind - 4.0) / np.percentile(lam_unit, 10)))

    # Posterior 95% and 99.7% mass limits at fixed period P_t (and blind injection limit)
    m2_95 = solve_m2_from_a0(a0_ul95_post, P_t)
    m2_997 = solve_m2_from_a0(a0_ul997_post, P_t)
    m2_inj = solve_m2_from_a0(a0_inj95, P_t)
    a_rel = (M_STAR * (P_t / 365.25)**2)**(1.0 / 3.0)
    a0_obs_P = float(np.sqrt(0.5*(np.sum(th_obs**2) + np.sqrt(max(0.0, np.sum(th_obs**2)**2 - 4*(th_obs[0]*th_obs[3]-th_obs[1]*th_obs[2])**2)))))
    print(f"{P_t:8.2f} | {a_rel:10.3f} | {a0_obs_P:7.4f} | {a0_ul95_post:8.4f} | {a0_ul997_post:8.4f} | {m2_95*MJ_PER_MSUN:12.1f} | {m2_997*MJ_PER_MSUN:13.1f} | {m2_997:15.4f}  (blind inj90={m2_inj*MJ_PER_MSUN:.1f} MJ)")
    mass_limits.append({
        "P_d": P_t, "a_rel_au": round(a_rel, 4), "dchi2_obs": round(dchi2_obs_P, 3),
        "a0_obs_mas": round(a0_obs_P, 5), "a0_ul95_mas": round(a0_ul95_post, 5), "a0_ul997_mas": round(a0_ul997_post, 5),
        "m2_ul95_mjup": round(m2_95 * MJ_PER_MSUN, 2), "m2_ul997_mjup": round(m2_997 * MJ_PER_MSUN, 2),
        "m2_ul997_msun": round(m2_997, 4), "m2_blind_inj90_mjup": round(m2_inj * MJ_PER_MSUN, 2),
    })

# Save periodogram
pd.DataFrame({"period_d": periods, "dchi2": dchi2_grid, "a0_mas": a0_grid}).to_csv(WORK / "astrometric_orbit_periodogram.csv", index=False)

# =========================================================================
# 4. RAW 1D EPOCH PSF SHAPE AUDIT (EpochImageGoldenSample — 81 transits!)
# =========================================================================
print("\n=== [4] RAW 1D EPOCH PSF SHAPE AUDIT (EpochImageGoldenSample) ===")
# Each transit has 9 AF windows (`af19_samples`), 12 or 18 samples AL at 58.92 mas/sample!
# Compute flux-weighted centroid, second central moment (sigma_psf in mas), skewness, and wing fraction (>2.5 pix from centroid)
psf_rows = []
for idx, r in ei.iterrows():
    tid = int(r["transit_id"])
    ep_r = ep_map.get(tid, {})
    g_mag = ep_r.get("g_mag", np.nan)
    dg = (g_mag - G_BASE) if pd.notna(g_mag) else np.nan
    pa_arr = np.array(r["scan_pos_angle"], dtype=np.float64)
    bg_arr = np.array(r["background"], dtype=np.float64)
    ss_al = np.array(r["sample_size_al"], dtype=np.float64)
    n_al = np.array(r["n_samp_al"], dtype=np.int64)
    af_samps = r["af19_samples"]  # array of 9 arrays (AF1..AF9)
    sigmas = []
    skews = []
    wings = []
    snrs = []
    for k in range(len(af_samps)):
        arr = af_samps[k]
        if arr is None or len(arr) < 8:
            continue
        arr = np.array(arr, dtype=np.float64)
        # Background subtract using edge samples (first 2 and last 2 samples) for clean local sky!
        edge_bg = np.median(np.concatenate([arr[:2], arr[-2:]]))
        prof = arr - edge_bg
        tot = np.sum(prof)
        if tot <= 50:
            continue
        x = np.arange(len(prof), dtype=np.float64)
        # Core-weighted centroid using positive samples within +-3 samples of peak
        pk = int(np.argmax(prof))
        lo, hi = max(0, pk - 3), min(len(prof), pk + 4)
        p_core = np.maximum(prof[lo:hi], 0.0)
        if np.sum(p_core) <= 0:
            continue
        xc = np.sum(x[lo:hi] * p_core) / np.sum(p_core)
        dx = x - xc
        # Restrict variance to +-4 samples to avoid noisy far wings
        m4 = np.abs(dx) <= 4.0
        p4 = np.maximum(prof[m4], 0.0)
        if np.sum(p4) <= 0:
            continue
        var = np.sum(p4 * (dx[m4] ** 2)) / np.sum(p4)
        sig_pix = np.sqrt(var)
        sig_mas = sig_pix * ss_al[k + 1]
        skew = np.sum(p4 * (dx[m4] ** 3)) / (np.sum(p4) * (sig_pix ** 3 + 1e-9))
        wing = np.sum(prof[np.abs(dx) >= 2.5]) / tot
        sigmas.append(sig_mas)
        skews.append(skew)
        wings.append(wing)
        snrs.append(tot)
    if len(sigmas) >= 5:
        psf_rows.append({
            "transit_id": tid,
            "theta_deg": float(np.nanmean(pa_arr[1:])),
            "g_mag": g_mag,
            "dg": dg,
            "n_af": len(sigmas),
            "psf_sig_mas": float(np.median(sigmas)),
            "psf_sig_err": float(np.std(sigmas) / np.sqrt(len(sigmas))),
            "psf_skew": float(np.median(skews)),
            "psf_wing": float(np.median(wings)),
            "mean_af_counts": float(np.mean(snrs)),
        })

df_psf = pd.DataFrame(psf_rows).dropna(subset=["dg"])
df_psf.to_csv(WORK / "epoch_psf_shape_audit.csv", index=False)

# Fit 2nd harmonic cos(2*theta) + sin(2*theta) to PSF width (direct test of PA=121.4 deg binary elongation!)
th_p = np.deg2rad(df_psf["theta_deg"].values)
Xp = np.column_stack([np.ones(len(df_psf)), np.cos(2 * th_p), np.sin(2 * th_p)])
bp, sep, _, resp, chi2_p = fit_wls(Xp, df_psf["psf_sig_mas"].values, np.maximum(df_psf["psf_sig_err"].values, 0.5))
amp2_mas = float(np.hypot(bp[1], bp[2]))
e_amp2 = float(np.sqrt((bp[1]*sep[1])**2 + (bp[2]*sep[2])**2) / (amp2_mas + 1e-12))
pa2_deg = float((0.5 * np.rad2deg(np.arctan2(bp[2], bp[1]))) % 180.0)
# Test PSF width vs eclipse depth dG!
r_psf_dg, p_psf_dg = stats.pearsonr(df_psf["dg"], df_psf["psf_sig_mas"])
r_wing_dg, p_wing_dg = stats.pearsonr(df_psf["dg"], df_psf["psf_wing"])
psf_in = df_psf[df_psf["dg"] > 0.8]["psf_sig_mas"]
psf_out = df_psf[df_psf["dg"] < 0.1]["psf_sig_mas"]
t_psf, p_psf_io = stats.ttest_ind(psf_in, psf_out, equal_var=False)

print(f"Raw 1D AF PSF width (N={len(df_psf)} transits): mean sigma_AL = {bp[0]:.2f} mas (FWHM ~ {2.355*bp[0]:.1f} mas)")
print(f"  2nd harmonic elongation vs scan angle: amp = {amp2_mas:.2f} +- {e_amp2:.2f} mas ({amp2_mas/e_amp2:.1f} sigma) at PA = {pa2_deg:.1f} deg (vs IPD phase 121.4 deg!)")
print(f"  PSF width In-Eclipse (dG>0.8, N={len(psf_in)}): {psf_in.mean():.2f} +- {psf_in.std()/np.sqrt(len(psf_in)):.2f} mas vs Out-of-Eclipse (dG<0.1, N={len(psf_out)}): {psf_out.mean():.2f} +- {psf_out.std()/np.sqrt(len(psf_out)):.2f} mas (p={p_psf_io:.4f})")
print(f"  Corr(dG, psf_sig_mas): r={r_psf_dg:+.3f} (p={p_psf_dg:.4f}) | Corr(dG, wing_frac): r={r_wing_dg:+.3f} (p={p_wing_dg:.4f})")

# =========================================================================
# 5. RAPID 4.4-SECOND CCD-LEVEL PHOTOMETRY AUDIT (EpochPhotometryCcdGoldenSample)
# =========================================================================
print("\n=== [5] 4.4-SECOND CCD-LEVEL PHOTOMETRY AUDIT ===")
ccd_rows = []
for idx, r in ec.iterrows():
    tid = int(r["transit_id"])
    t_af = np.array(r["af_obs_time"], dtype=np.float64)
    f_af = np.array(r["af_flux"], dtype=np.float64)
    fe_af = np.array(r["af_flux_error"], dtype=np.float64)
    ok = np.isfinite(t_af) & np.isfinite(f_af) & np.isfinite(fe_af) & (fe_af > 0)
    if np.sum(ok) < 5:
        continue
    t_s = (t_af[ok] - t_af[ok][0]) * 86400.0
    f_v = f_af[ok]
    fe_v = fe_af[ok]
    f_mean = np.sum(f_v / fe_v**2) / np.sum(1.0 / fe_v**2)
    chi2_flat = float(np.sum(((f_v - f_mean) / fe_v)**2))
    dof_f = int(np.sum(ok) - 1)
    # Linear slope across ~40 seconds (% per minute)
    slope, intercept = np.polyfit(t_s, f_v / f_mean, 1)
    ep_r = ep_map.get(tid, {})
    dg = ep_r.get("g_mag", np.nan) - G_BASE
    ccd_rows.append({
        "transit_id": tid, "t_days": float(t_af[ok][0]), "dg": dg,
        "n_af": int(np.sum(ok)), "chi2_red": chi2_flat / dof_f,
        "p_flat": float(stats.chi2.sf(chi2_flat, dof_f)),
        "slope_pct_per_min": float(slope * 60.0 * 100.0),
        "frac_rms_pct": float(np.std(f_v / f_mean) * 100.0),
    })
df_ccd = pd.DataFrame(ccd_rows)
in_c = df_ccd[df_ccd["dg"] > 0.5]
out_c = df_ccd[df_ccd["dg"] < 0.1]
print(f"4.4s-cadence intra-transit variability (N={len(df_ccd)} transits):")
print(f"  Out-of-eclipse (N={len(out_c)}): median chi2_red = {out_c['chi2_red'].median():.2f}, median RMS = {out_c['frac_rms_pct'].median():.2f}%")
print(f"  In-eclipse (dG>0.5, N={len(in_c)}): median chi2_red = {in_c['chi2_red'].median():.2f}, median RMS = {in_c['frac_rms_pct'].median():.2f}%")
top_var = df_ccd.sort_values("chi2_red", ascending=False).head(5)
print("  Top 5 highest intra-transit chi2_red:")
print(top_var.to_string(index=False))

# Save full JSON summary!
out_json = {
    "verification_6param": {
        "n_good": int(len(y)), "n_transits": int(df_good["transit_id"].nunique()),
        "time_span_days": round(T_span, 2),
        "plx_fit": float(b6[2]), "plx_err": float(se6[2]), "plx_pub": DR4_PUB["parallax"],
        "pmra_fit": float(b6[3]), "pmra_err": float(se6[3]), "pmra_pub": DR4_PUB["pmra"],
        "pmdec_fit": float(b6[4]), "pmdec_err": float(se6[4]), "pmdec_pub": DR4_PUB["pmdec"],
        "chi2_6_formal": float(chi2_6), "chi2_6_ipd": float(chi2_ipd), "chi2_pub": DR4_PUB["astrometric_chi2_al"],
        "uwe_6": float(uwe_6), "ruwe_pub": DR4_PUB["ruwe"],
        "n_multipeak_transits": int(ea["multipeak"].sum()),
        "n_blended_transits": int(ea["blended"].sum()),
    },
    "vim_analysis": {
        "n_ccd": int(len(df_v)), "n_transits": int(df_v["transit_id"].nunique()),
        "max_dg_mag": float(df_v["dg"].max()), "max_flux_leverage": float(df_v["vim_lev"].max()),
        "D_ra_mas": float(bv_aen[6]), "D_ra_err": float(sev_aen[6]),
        "D_dec_mas": float(bv_aen[7]), "D_dec_err": float(sev_aen[7]),
        "D_amp_mas": float(np.hypot(bv_aen[6], bv_aen[7])),
        "D_pa_deg": float(np.rad2deg(np.arctan2(bv_aen[6], bv_aen[7])) % 360.0),
        "dchi2_formal": float(dchi2_vim), "F_stat": float(F_vim), "p_F": float(p_vim_F),
        "dchi2_aen": float(dchi2_vim_aen), "p_chi2_aen": float(p_vim_chi2),
        "D_ul95_mas": D_ul95, "D_ul997_mas": D_ul997,
        "chromaticity_control": {
            "D_ra_mas": float(bvc_aen[6]), "D_ra_err": float(sevc_aen[6]),
            "D_dec_mas": float(bvc_aen[7]), "D_dec_err": float(sevc_aen[7]),
            "gamma_chr": float(bvc_aen[8]), "gamma_chr_err": float(sevc_aen[8]),
            "dchi2_chr_only": float(dchi2_chr_only), "p_vim_given_chr": float(p_vim_chr),
        },
        "linear_dG_vim": {
            "A_ra_mas_per_mag": float(bl_aen[6]), "A_ra_err": float(sel_aen[6]),
            "A_dec_mas_per_mag": float(bl_aen[7]), "A_dec_err": float(sel_aen[7]),
            "p_F": float(p_lin), "A_ul95": A_ul95, "A_ul997": A_ul997,
        },
        "pa121_projection": {
            "D_121_mas": float(b121[6]), "D_121_err": float(se121[6]),
            "A_121_mas_per_mag": float(b121_dg[6]), "A_121_err": float(se121_dg[6]),
        },
        "in_vs_out_eclipse_scatter": {
            "rms_in_mas": rms_in, "med_err_in_mas": med_err_in, "red_chi2_in": chi2_red_in,
            "rms_out_mas": rms_out, "med_err_out_mas": med_err_out, "red_chi2_out": chi2_red_out,
        },
    },
    "orbit_search": {
        "n_freqs": int(len(freqs)), "P_min_d": 20.0, "P_max_d": 2500.0,
        "best_P_d": best_P, "best_dchi2": best_dchi2, "best_a0_mas": best_a0,
        "fap_global_white_mc500": fap_global_white,
        "fap_global_wild_mc500": fap_global_wild,
        "thresh_997_wild": thresh_997_blind,
        "targeted": targeted_res,
        "mass_limits_dark_companion": mass_limits,
    },
    "raw_psf_audit": {
        "n_transits": int(len(df_psf)),
        "mean_sigma_al_mas": float(bp[0]), "fwhm_al_mas": float(2.355 * bp[0]),
        "harmonic2_amp_mas": amp2_mas, "harmonic2_amp_err": e_amp2, "harmonic2_pa_deg": pa2_deg,
        "psf_in_ecl_mean": float(psf_in.mean()), "psf_out_ecl_mean": float(psf_out.mean()),
        "p_in_vs_out": float(p_psf_io), "r_dg_psf": float(r_psf_dg), "p_dg_psf": float(p_psf_dg),
    },
    "ccd_4s_photometry": {
        "n_transits": int(len(df_ccd)),
        "out_med_chi2_red": float(out_c["chi2_red"].median()),
        "in_med_chi2_red": float(in_c["chi2_red"].median()),
        "out_med_rms_pct": float(out_c["frac_rms_pct"].median()),
        "in_med_rms_pct": float(in_c["frac_rms_pct"].median()),
    },
}
(WORK / "step2_epoch_astrometry_results.json").write_text(json.dumps(out_json, indent=2))
print("\nSaved step2_epoch_astrometry_results.json!")
