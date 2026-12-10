#!/usr/bin/env python3
"""
Attack #4: Independent Red-Team Audit of the 4.19-sigma Gaia DR4 XP_EPOCH Near-UV Turnover,
Additive Background / BP Stray-Light Floor Hypothesis, Correlated-Epoch Covariance Bootstrap,
Compact Sub-Blowout vs Fluffy Porous Dust Fairness, and NEOWISE W2 1.67-sigma Fading.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats, optimize, interpolate

BASE = "analysis/deep_forensics_2026/data"
G4 = f"{BASE}/gaia_dr4"
PROD = f"{G4}/dr4_products"
OUT_DIR = f"{BASE}/round3_red_team"

# 1. Load raw DR4 parquets directly
disp = pd.read_csv(f"{G4}/gx_TabulatedDispersionFunction-DR4-v461zv198u.csv", comment="#")
bp_d = disp.dropna(subset=["bp_pwl"]).sort_values("bp_pwl")
rp_d = disp.dropna(subset=["rp_pwl"]).sort_values("rp_pwl")
bp_pwl_to_wl = interpolate.interp1d(bp_d["bp_pwl"].values, bp_d["wl_nm"].values, bounds_error=False, fill_value=np.nan)
rp_pwl_to_wl = interpolate.interp1d(rp_d["rp_pwl"].values, rp_d["wl_nm"].values, bounds_error=False, fill_value=np.nan)

xp = pd.read_parquet(f"{PROD}/XpEpochSpectrumGoldenSample_728670102601913728.parquet")
ep = pd.read_parquet(f"{PROD}/EpochPhotometry_728670102601913728.parquet")
vf = pd.read_parquet(f"{PROD}/VariEpochFlags_728670102601913728.parquet")

df = xp.merge(
    ep[["transit_id", "g_obs_time", "g_mag", "g_flux", "g_flux_error",
        "bp_mag", "bp_flux", "bp_flux_error", "rp_mag", "rp_flux", "rp_flux_error"]],
    on="transit_id", how="left", suffixes=("_xp", "_ep")
).merge(vf[["transit_id", "bp_used", "rp_used"]], on="transit_id", how="left")

G_BASE = float(np.percentile(df["g_mag"].dropna().values, 20))
df["dg"] = df["g_mag"] - G_BASE
df["sum_bp"] = [np.nansum(a) if a is not None else np.nan for a in df["bp_flux_xp"]]
df["sum_rp"] = [np.nansum(a) if a is not None else np.nan for a in df["rp_flux_xp"]]
df["rat_bp"] = df["sum_bp"] / df["bp_flux_ep"]
df["rat_rp"] = df["sum_rp"] / df["rp_flux_ep"]

clean_bp = df["bp_used"].fillna(False).values & df["rat_bp"].between(0.90, 1.12).values & np.isfinite(df["dg"].values)
clean_rp = df["rp_used"].fillna(False).values & df["rat_rp"].between(0.90, 1.12).values & np.isfinite(df["dg"].values)
clean_both = clean_bp & clean_rp

print(f"=== 1. Raw XP_EPOCH Clean Sample Overview ===")
print(f"Total XP transits: {len(df)} | clean_bp={clean_bp.sum()}, clean_rp={clean_rp.sum()}, clean_both={clean_both.sum()}")
dips_df = df[clean_both & (df['dg'] >= 0.40)].sort_values('dg')
print(f"Clean dips (dg >= 0.40): N={len(dips_df)}")
print(f"  MODERATE (0.40 <= dg <= 1.05): N={((dips_df['dg']>=0.40)&(dips_df['dg']<=1.05)).sum()} -> dg={np.round(dips_df[(dips_df['dg']>=0.40)&(dips_df['dg']<=1.05)]['dg'].values, 2)}")
print(f"  MID      (1.05 <  dg <  1.45): N={((dips_df['dg']>1.05)&(dips_df['dg']<1.45)).sum()} -> dg={np.round(dips_df[(dips_df['dg']>1.05)&(dips_df['dg']<1.45)]['dg'].values, 2)}")
print(f"  DEEP     (dg >= 1.45):         N={(dips_df['dg']>=1.45).sum()} -> dg={np.round(dips_df[dips_df['dg']>=1.45]['dg'].values, 2)}")

# Group transits into independent VISITS (gap > 2 days = separate visit!)
df = df.sort_values('g_obs_time').reset_index(drop=True)
clean_bp = df["bp_used"].fillna(False).values & df["rat_bp"].between(0.90, 1.12).values & np.isfinite(df["dg"].values)
clean_rp = df["rp_used"].fillna(False).values & df["rat_rp"].between(0.90, 1.12).values & np.isfinite(df["dg"].values)
clean_both = clean_bp & clean_rp

t_vals = df['g_obs_time'].values
visit_id = np.zeros(len(df), dtype=int)
vid = 0
for i in range(1, len(df)):
    if t_vals[i] - t_vals[i-1] > 2.0:
        vid += 1
    visit_id[i] = vid
df['visit_id'] = visit_id

bins_13 = [
    ("BP", 336, 365, "NUV1_350nm"),
    ("BP", 365, 390, "NUV2_378nm"),
    ("BP", 390, 415, "CaHK_402nm"),
    ("BP", 415, 450, "B1_432nm"),
    ("BP", 450, 500, "B2_475nm"),
    ("BP", 500, 550, "V1_525nm"),
    ("BP", 550, 600, "V2_575nm"),
    ("BP", 600, 645, "R1_622nm"),
    ("RP", 678, 730, "R2_704nm"),
    ("RP", 730, 800, "I1_765nm"),
    ("RP", 800, 880, "I2_840nm"),
    ("RP", 880, 960, "Z1_920nm"),
    ("RP", 960, 1020, "Z2_990nm"),
]

def extract_bin_matrix(df_in, normalize=True):
    n = len(df_in)
    nb = len(bins_13)
    F = np.full((n, nb), np.nan)
    E = np.full((n, nb), np.nan)
    for j, (band, wlo, whi, lbl) in enumerate(bins_13):
        b = band.lower()
        fn = bp_pwl_to_wl if band == "BP" else rp_pwl_to_wl
        for i in range(n):
            pwl = df_in[f"{b}_pseudo_wavelength"].iloc[i]
            flx = df_in[f"{b}_flux_xp"].iloc[i]
            err = df_in[f"{b}_flux_error_xp"].iloc[i]
            msk = df_in[f"{b}_masked_samples"].iloc[i]
            if pwl is None or flx is None or len(pwl) < 10: continue
            pwl, flx, err = np.array(pwl, float), np.array(flx, float), np.array(err, float)
            scale = 1.0
            if normalize:
                epf = df_in[f"{b}_flux_ep"].iloc[i]
                sxp = np.nansum(flx)
                if pd.notna(epf) and sxp > 0:
                    scale = epf / sxp
            wl = fn(pwl)
            good = np.isfinite(wl) & np.isfinite(flx) & np.isfinite(err) & (err > 0) & (wl >= wlo) & (wl < whi)
            if msk is not None and len(msk) > 0:
                for mi in msk:
                    if 0 <= int(mi) < len(good):
                        good[int(mi)] = False
            if np.sum(good) >= 1:
                F[i, j] = float(np.mean(flx[good]) * scale)
                E[i, j] = float((np.sqrt(np.sum(err[good]**2)) / np.sum(good)) * scale)
    return F, E

F_norm, E_norm = extract_bin_matrix(df, normalize=True)
F_raw,  E_raw  = extract_bin_matrix(df, normalize=False)
wls = np.array([0.5*(b[1]+b[2]) for b in bins_13])
dg = df["dg"].values

# Inspect raw e-/s flux levels in quiescence vs moderate vs deep dips at 350-450 nm!!
print("\n=== 2. Raw BP Flux Levels (e-/s per sample) in Quiescence vs Moderate vs Deep Dips ===")
m_base = clean_both & (dg < 0.08)
m_mod  = clean_both & (dg >= 0.40) & (dg <= 1.05)
m_mid  = clean_both & (dg >  1.05) & (dg <  1.45)
m_deep = clean_both & (dg >= 1.45)
print(f"{'Band':12s} | {'Base (e-/s)':>13s} | {'Mod(0.4-1.05)':>14s} | {'Deep(>=1.45)':>14s} | {'Deep SNR/tr':>11s}")
for j, (_, _, _, lbl) in enumerate(bins_13[:8]):
    fb = np.nanmedian(F_raw[m_base, j])
    fm = np.nanmedian(F_raw[m_mod, j])
    fd = np.nanmedian(F_raw[m_deep, j])
    ed = np.nanmedian(E_raw[m_deep, j])
    print(f"{lbl:12s} | {fb:7.2f}±{np.nanmedian(E_raw[m_base,j]):4.2f} | {fm:7.2f} ({fm/fb*100:4.1f}%) | {fd:7.2f} ({fd/fb*100:4.1f}%) | {fd/ed:8.2f}")

# 3. CRITICAL ADDITIVE BACKGROUND / BP STRAY-LIGHT ATTACK:
# Compare A(lambda)/A(550 nm) in MODERATE (0.40-1.05 mag), MOD-WIDE (0.40-1.30 mag), and DEEP (>=1.45 mag) dips!
def fit_curve_on_mask(F, E, mask_ep, mask_base):
    ks = np.full(len(bins_13), np.nan)
    eks = np.full(len(bins_13), np.nan)
    f0s = np.full(len(bins_13), np.nan)
    bg_es = np.full(len(bins_13), np.nan)
    bg_err = np.full(len(bins_13), np.nan)
    for j in range(len(bins_13)):
        mb = mask_base & np.isfinite(F[:, j]) & np.isfinite(E[:, j]) & (E[:, j] > 0)
        w0 = 1.0 / (E[mb, j]**2)
        f0 = float(np.sum(w0 * F[mb, j]) / np.sum(w0))
        e0 = float(1.0 / np.sqrt(np.sum(w0)))
        f0s[j] = f0
        vm = mask_ep & np.isfinite(F[:, j]) & np.isfinite(E[:, j]) & (E[:, j] > 0)
        rf = F[vm, j] / f0
        re = np.hypot(E[vm, j] / f0, np.abs(rf) * (e0 / f0))
        dgm = dg[vm]
        popt, pcov = optimize.curve_fit(lambda x, k: 10.0**(-0.4*k*x), dgm, rf, p0=[1.0], sigma=re, absolute_sigma=True)
        c2 = float(np.sum(((rf - 10.0**(-0.4*popt[0]*dgm))/re)**2))
        rc2 = c2 / max(1, len(dgm) - 1)
        ks[j] = float(popt[0])
        eks[j] = float(np.sqrt(pcov[0, 0]) * max(1.0, np.sqrt(rc2)))
        # Additive background floor fit: F(dG) = (f0 - b)*10^(-0.4*k*dG) + b  (in raw e-/s units!)
        if len(dgm) >= 6 and np.max(dgm) > 1.5 and np.min(dgm) < 0.2:
            try:
                pu, pcu = optimize.curve_fit(
                    lambda x, k, b: (f0 - b)*(10.0**(-0.4*k*x)) + b,
                    dgm, F[vm, j], p0=[ks[j], 0.0], sigma=E[vm, j], absolute_sigma=True,
                    bounds=([0.2, -0.5*f0], [3.0, 0.5*f0])
                )
                c2u = float(np.sum(((F[vm, j] - ((f0-pu[1])*10**(-0.4*pu[0]*dgm)+pu[1]))/E[vm, j])**2))
                rc2u = c2u / max(1, len(dgm) - 2)
                bg_es[j] = float(pu[1])
                bg_err[j] = float(np.sqrt(pcu[1, 1]) * max(1.0, np.sqrt(rc2u)))
            except Exception:
                pass
    k550 = 0.5 * (ks[5] + ks[6])
    ek550 = 0.5 * np.hypot(eks[5], eks[6])
    A_rel = ks / k550
    eA_rel = A_rel * np.hypot(eks/ks, ek550/k550)
    return ks, eks, A_rel, eA_rel, f0s, bg_es, bg_err

print("\n=== 3. CRITICAL TEST: MODERATE (0.40-1.05m) vs DEEP (>=1.45m) Near-UV Turnover & Additive BG Floor ===")
k_all, ek_all, A_all, eA_all, f0_all, bg_all, ebg_all = fit_curve_on_mask(F_norm, E_norm, clean_both, m_base)
k_raw, ek_raw, A_raw, eA_raw, _, bg_raw, ebg_raw = fit_curve_on_mask(F_raw, E_raw, clean_both, m_base)
k_mod, ek_mod, A_mod, eA_mod, _, _, _ = fit_curve_on_mask(F_norm, E_norm, m_base | m_mod, m_base)
k_mw,  ek_mw,  A_mw,  eA_mw,  _, _, _ = fit_curve_on_mask(F_norm, E_norm, m_base | (clean_both & (dg>=0.40) & (dg<=1.30)), m_base)
k_dp,  ek_dp,  A_dp,  eA_dp,  _, _, _ = fit_curve_on_mask(F_norm, E_norm, m_base | m_deep, m_base)

print(f"{'Band':11s} {'wl':>4s} | {'All A/A550':>13s} | {'RAW A/A550':>13s} | {'Mod(0.4-1.05)':>13s} | {'Deep(>=1.45)':>13s} | {'Deep-Mod (σ)':>13s} | {'BG floor (e-/s)':>15s}")
print("-" * 112)
for j, (_, _, _, lbl) in enumerate(bins_13):
    diff = A_dp[j] - A_mod[j]
    ediff = np.hypot(eA_dp[j], eA_mod[j])
    zdiff = diff / ediff if ediff > 0 else np.nan
    bg_s = f"{bg_raw[j]:+5.2f}±{ebg_raw[j]:4.2f}" if np.isfinite(bg_raw[j]) else "     N/A     "
    print(f"{lbl:11s} {wls[j]:4.0f} | {A_all[j]:.4f}±{eA_all[j]:.4f} | {A_raw[j]:.4f}±{eA_raw[j]:.4f} | {A_mod[j]:.4f}±{eA_mod[j]:.4f} | {A_dp[j]:.4f}±{eA_dp[j]:.4f} | {diff:+.3f} ({zdiff:+.2f}σ) | {bg_s}")

# Compute UV slope beta_UV (350-525 nm, NON-OVERLAPPING!) vs beta_red (575-990 nm, NON-OVERLAPPING!)
# AND also compare with 06b's overlapping definition (<=550 vs >=520)
def fit_pl_uncorr(w, y, e):
    p, pc = optimize.curve_fit(lambda x, c, b: c*(x/550.0)**(-b), w, y, p0=[1.0, 0.3], sigma=e, absolute_sigma=True)
    return float(p[1]), float(np.sqrt(pc[1, 1]))

print("\n=== 4. UV Turnover Beta_UV vs Beta_Red Across Subsets (Uncorrelated vs Exact Visit-Bootstrap Covariance!) ===")
for name, kk, ekk in [
    ("ALL (PhotPipe-norm)", k_all, ek_all),
    ("ALL (RAW unnormalized)", k_raw, ek_raw),
    ("MODERATE ONLY (0.40-1.05m)", k_mod, ek_mod),
    ("MOD-WIDE (0.40-1.30m)", k_mw, ek_mw),
    ("DEEP ONLY (>=1.45m)", k_dp, ek_dp),
]:
    # Non-overlapping: UV = 350..525 (idx 0..5), Red = 575..990 (idx 6..12)
    buv, ebuv = fit_pl_uncorr(wls[:6], kk[:6], ekk[:6])
    brd, ebrd = fit_pl_uncorr(wls[6:], kk[6:], ekk[6:])
    z_noov = (buv - brd) / np.hypot(ebuv, ebrd)
    # Also test 350..475 (idx 0..4) vs 525..990 (idx 5..12)
    buv2, ebuv2 = fit_pl_uncorr(wls[:5], kk[:5], ekk[:5])
    brd2, ebrd2 = fit_pl_uncorr(wls[5:], kk[5:], ekk[5:])
    z_noov2 = (buv2 - brd2) / np.hypot(ebuv2, ebrd2)
    # Single-power-law chi2 across all 13 bands
    p1, pc1 = optimize.curve_fit(lambda x, c, b: c*(x/550.0)**(-b), wls, kk, p0=[1.0, 0.3], sigma=ekk, absolute_sigma=True)
    c2_1pl = float(np.sum(((kk - p1[0]*(wls/550.0)**(-p1[1]))/ekk)**2))
    print(f"  {name:26s}: β_UV(350-525)={buv:+.3f}±{ebuv:.3f}, β_red(575-990)={brd:+.3f}±{ebrd:.3f}, Δβ={buv-brd:+.3f} ({z_noov:+.2f}σ) | 350-475 vs 525-990: Δβ={buv2-brd2:+.3f} ({z_noov2:+.2f}σ) | 1-PL χ²={c2_1pl:.2f}/11")

# 5. EXACT CORRELATED COVARIANCE & VISIT-LEVEL BOOTSTRAP (THE KILLER STATISTICAL TEST!)
# Compute the exact 13x13 covariance of (k_0..k_12) by bootstrapping INDEPENDENT VISITS (not correlated consecutive transits!)
# PLUS compute the exact correlated GLS test of (broken power law vs single power law) using BOTH:
#   (a) Empirical visit-bootstrap 13x13 covariance matrix
#   (b) Round 2C's physical Gaia XP Hermite correlation matrix (L_BP=65nm, L_RP=85nm, rho_cross=0.10)
print("\n=== 5. Exact Correlated-Covariance Audit of the 4.19-sigma UV Turnover Claim ===")
# First: analytical correlated GLS using Round 2C's Hermite prism correlation matrix!
def gls_uv_turnover(kk, ekk, L_bp=65.0, L_rp=85.0, rho_cross=0.10):
    n = len(wls)
    R = np.eye(n)
    for i in range(n):
        for j in range(i+1, n):
            same_bp = (i < 8) and (j < 8)
            same_rp = (i >= 8) and (j >= 8)
            if same_bp:
                r = np.exp(-abs(wls[i] - wls[j]) / L_bp)
            elif same_rp:
                r = np.exp(-abs(wls[i] - wls[j]) / L_rp)
            else:
                r = rho_cross
            R[i, j] = R[j, i] = r
    C = np.outer(ekk, ekk) * R
    Cinv = np.linalg.inv(C)
    # Fit log(k) = a + b1 * log(wl/550) [single power law]
    # vs broken power law at 525 nm: log(k) = a + b_red * x + (b_uv - b_red) * min(x, 0) where x = log(wl/525)
    # Using fractional log errors: sigma_logk = ekk / kk -> C_log = (1/k)(1/k)^T * C
    y = np.log(kk)
    C_log = C / np.outer(kk, kk)
    W = np.linalg.inv(C_log)
    x = np.log(wls / 525.0)
    # Model 0: single power law y = c0 - b * x
    X0 = np.column_stack([np.ones(n), -x])
    th0 = np.linalg.solve(X0.T @ W @ X0, X0.T @ W @ y)
    r0 = y - X0 @ th0
    chi2_0 = float(r0 @ W @ r0)
    # Model 1: broken power law at 525 nm: y = c0 - b_red * x - db * np.minimum(x, 0)  [where db = b_uv - b_red]
    X1 = np.column_stack([np.ones(n), -x, -np.minimum(x, 0.0)])
    cov1 = np.linalg.inv(X1.T @ W @ X1)
    th1 = cov1 @ (X1.T @ W @ y)
    r1 = y - X1 @ th1
    chi2_1 = float(r1 @ W @ r1)
    dchi2 = chi2_0 - chi2_1
    db = float(th1[2])
    edb = float(np.sqrt(cov1[2, 2]))
    z_db = db / edb
    return {'chi2_1pl': chi2_0, 'chi2_bpl': chi2_1, 'dchi2': dchi2, 'b_red': float(th1[1]), 'b_uv': float(th1[1]+db), 'db': db, 'edb': edb, 'z_db': z_db}

for lbl, lbp, lrp, rc in [
    ("Uncorrelated (L=0, rho=0)", 1e-6, 1e-6, 0.0),
    ("Mild XP corr (L_BP=35, L_RP=50, r=0.05)", 35.0, 50.0, 0.05),
    ("Round 2C Fiducial (L_BP=65, L_RP=85, r=0.10)", 65.0, 85.0, 0.10),
    ("Strong XP corr (L_BP=110, L_RP=140, r=0.15)", 110.0, 140.0, 0.15),
]:
    g = gls_uv_turnover(k_all, ek_all, lbp, lrp, rc)
    print(f"  {lbl:46s}: χ²_1PL={g['chi2_1pl']:5.2f} -> χ²_BPL={g['chi2_bpl']:5.2f} | Δχ²={g['dchi2']:5.2f} | Δβ={g['db']:+.3f}±{g['edb']:.3f} ({g['z_db']:+.2f}σ)")

# Second: EXACT TRANSIT-BY-TRANSIT & VISIT-BY-VISIT BOOTSTRAP (directly on the raw F_norm matrix!)
# Measure UV turnover on EVERY individual dip transit (dg > 0.45)!
print("\n=== 6. Individual Dip-Transit Near-UV Turnover Audit (Checking Single-Epoch Outliers!) ===")
dip_idx = np.where(clean_both & (dg > 0.45))[0]
f0_med = np.array([np.nanmedian(F_norm[m_base, j]) for j in range(len(bins_13))])
# Weighted mean baseline matching 06b
f0_wm = f0_all.copy()

# For each individual clean dip transit, compute A(365-450nm) / A(525-600nm) and A(730-960nm) / A(525-600nm)
# AND check whether beta_UV < beta_red holds transit-by-transit!
tr_rows = []
for idx in dip_idx:
    # Combine bins with inverse variance weighting into 3 broad regions:
    # UV (365-450 nm: idx 1,2,3), V (500-600 nm: idx 5,6), NIR (730-960 nm: idx 9,10,11)
    def reg_A(jlist):
        f_rat = np.nanmean(F_norm[idx, jlist] / f0_wm[jlist])
        # exact sum of fluxes
        num = np.nansum(F_norm[idx, jlist])
        den = np.nansum(f0_wm[jlist])
        enum = np.sqrt(np.nansum(E_norm[idx, jlist]**2))
        if num <= 0: return np.nan, np.nan
        A = -2.5 * np.log10(num / den)
        eA = 1.0857 * enum / num
        return A, eA
    A_uv, e_uv = reg_A([0, 1, 2, 3])   # 336-450 nm (mean ~405 nm)
    A_b,  e_b  = reg_A([4])            # 450-500 nm (475 nm)
    A_v,  e_v  = reg_A([5, 6])         # 500-600 nm (550 nm)
    A_ir, e_ir = reg_A([9, 10, 11])    # 730-960 nm (840 nm)
    # Extrapolated power-law prediction at 405 nm from 550->840 nm slope!
    if np.isfinite(A_uv) and A_v > 0 and A_ir > 0:
        beta_red_i = np.log(A_v / A_ir) / np.log(840.0 / 550.0)
        beta_uv_i  = np.log(A_uv / A_v) / np.log(550.0 / 405.0)
        # Error propagation on beta_uv_i - beta_red_i
        e_buv_i = np.hypot(e_uv/A_uv, e_v/A_v) / np.log(550.0 / 405.0)
        e_brd_i = np.hypot(e_v/A_v, e_ir/A_ir) / np.log(840.0 / 550.0)
        tr_rows.append({
            'visit': int(df['visit_id'].iloc[idx]), 't': float(df['g_obs_time'].iloc[idx]),
            'dg': float(dg[idx]), 'A_uv': A_uv, 'A_v': A_v, 'A_ir': A_ir,
            'r_uv_v': A_uv/A_v, 'r_v_ir': A_v/A_ir,
            'b_uv': beta_uv_i, 'b_red': beta_red_i, 'db': beta_uv_i - beta_red_i,
            'e_db': np.hypot(e_buv_i, e_brd_i)
        })
tr_df = pd.DataFrame(tr_rows)
print(tr_df[['visit', 't', 'dg', 'r_uv_v', 'r_v_ir', 'b_uv', 'b_red', 'db', 'e_db']].to_string(index=False))

# Visit-level summary (averaging transits within each of the 8 independent visits!)
v_means = tr_df.groupby('visit').apply(lambda g: pd.Series({
    'n_tr': len(g), 'dg_mean': g['dg'].mean(),
    'db_wmean': np.sum(g['db']/g['e_db']**2)/np.sum(1/g['e_db']**2),
    'db_err': 1.0/np.sqrt(np.sum(1/g['e_db']**2)),
    'b_uv': np.mean(g['b_uv']), 'b_red': np.mean(g['b_red'])
}))
print("\nIndependent Visit-Level UV Turnover (db = beta_UV(405-550) - beta_red(550-840)):")
print(v_means.to_string())
# Weighted mean and t-test across the 8 independent visits!
n_vis = len(v_means)
mean_db_v = float(v_means['db_wmean'].mean())
sem_db_v = float(v_means['db_wmean'].std(ddof=1) / np.sqrt(n_vis))
t_vis = mean_db_v / sem_db_v
p_vis = float(stats.t.cdf(t_vis, df=n_vis-1))  # one-sided (<0)
print(f"Across {n_vis} independent visits: mean(Δβ) = {mean_db_v:+.3f} ± {sem_db_v:.3f} | t = {t_vis:+.2f} (dof={n_vis-1}, 1-sided p={p_vis:.4e}, 2-sided p={2*p_vis:.4e})")
print(f"Sign check: {(v_means['db_wmean'] < 0).sum()}/{n_vis} independent visits have β_UV < β_red!")
# Check correlation of db with dip depth dg!
r_dg_db, p_dg_db = stats.spearmanr(tr_df['dg'], tr_df['db'])
r_dg_ruv, p_dg_ruv = stats.spearmanr(tr_df['dg'], tr_df['r_uv_v'])
print(f"Depth correlation check (tests additive BG artifact!): Spearman(dg, Δβ): r={r_dg_db:+.3f} (p={p_dg_db:.3f}) | Spearman(dg, A_uv/A_v): r={r_dg_ruv:+.3f} (p={p_dg_ruv:.3f})")

# Visit-cluster bootstrap (1,000 draws of the 8 dip visits + baseline visits!) of the FULL 13-band curve
rng = np.random.default_rng(42)
base_vis = np.unique(df.loc[m_base, 'visit_id'].values)
dip_vis  = np.unique(df.loc[clean_both & (dg >= 0.40), 'visit_id'].values)
# Pre-index rows per visit
vis_rows = {v: np.where((df['visit_id'].values == v) & clean_both)[0] for v in np.unique(df['visit_id'].values)}
boot_db = []
for _ in range(500):
    b_sel = np.concatenate([vis_rows[v] for v in rng.choice(base_vis, size=len(base_vis), replace=True)])
    d_sel = np.concatenate([vis_rows[v] for v in rng.choice(dip_vis, size=len(dip_vis), replace=True)])
    all_sel = np.concatenate([b_sel, d_sel])
    ks_b = np.zeros(len(bins_13))
    for j in range(len(bins_13)):
        wb = 1.0 / (E_norm[b_sel, j]**2)
        f0 = np.sum(wb * F_norm[b_sel, j]) / np.sum(wb)
        rf = F_norm[all_sel, j] / f0
        re = E_norm[all_sel, j] / f0
        # fast log-weighted estimate on dips or curve_fit
        dgm = dg[all_sel]
        try:
            p, _ = optimize.curve_fit(lambda x, k: 10.0**(-0.4*k*x), dgm, rf, p0=[k_all[j]], sigma=re, absolute_sigma=True)
            ks_b[j] = p[0]
        except Exception:
            ks_b[j] = np.nan
    if np.all(np.isfinite(ks_b)) and np.all(ks_b > 0):
        # Fit broken power law on log(ks_b) with unweighted/fiducial weights
        y = np.log(ks_b)
        x = np.log(wls / 525.0)
        # simple GLS with diagonal 1/ek_all^2
        w_diag = (k_all / ek_all)**2
        X1 = np.column_stack([np.ones(len(wls)), -x, -np.minimum(x, 0.0)])
        W = np.diag(w_diag)
        th1 = np.linalg.solve(X1.T @ W @ X1, X1.T @ W @ y)
        boot_db.append(th1[2])
boot_db = np.array(boot_db)
print(f"\n500-Draw Independent-Visit Cluster Bootstrap of 13-band Δβ = β_UV - β_red:")
print(f"  Δβ = {np.mean(boot_db):+.4f} ± {np.std(boot_db):.4f} (median {np.median(boot_db):+.4f}, 95% CI [{np.percentile(boot_db,2.5):+.4f}, {np.percentile(boot_db,97.5):+.4f}])")
print(f"  Z_boot = {np.mean(boot_db)/np.std(boot_db):+.2f}σ | P(Δβ >= 0) = {(np.sum(boot_db >= 0)+1)/(len(boot_db)+1):.4e}")

# 7. Compact Sub-Blowout vs Fluffy Porous Blowout-Timescale Audit!
print("\n=== 7. Compact Sub-Blowout vs Fluffy Porous Fairness & Blowout-Timescale Check ===")
with open(f"{BASE}/round2_unified_physics/round2c_rt_summary.json") as f:
    r2c_rt = json.load(f)
# Compute exact blowout escape time for beta = 0.84 at r = 0.427 AU:
# Radial equation of motion from circular velocity v_K: r'' = -(1 - beta) GM/r^2 + v_K^2 r_0^2 / r^3
# Time to double radius (r0 -> 2 r0) or leave the 0.35-0.65 AU warm dust zone:
G = 6.67430e-11; MS = 1.98847e30; AU = 1.495978707e11
M_star = 0.860 * MS
r0 = 0.427 * AU
vK = np.sqrt(G * M_star / r0)
for beta in [0.60, 0.77, 0.84, 1.00]:
    # Integrate radial orbit dr/dt = sqrt(2*(E_eff - U_eff)) = vK * sqrt((2*beta - 1)*(1 - r0/r) + (1 - (r0/r)^2) ... )
    # Wait: E_eff = 0.5*vK^2 - (1-beta)*GM/r0 = (beta - 0.5)*vK^2; L = r0*vK
    # At radius r = u*r0: (dr/dt)^2 / vK^2 = 2*(beta - 0.5) + 2*(1-beta)/u - 1/u^2 = (u-1)*((2*beta-1)*u + 1)/u^2 !!
    # Let's check: at u=1, RHS = 0! For beta > 0.5, (2*beta-1) > 0 so unbound!
    us = np.linspace(1.0001, 2.5, 50000)
    vr_over_vK = np.sqrt(np.maximum((us - 1.0) * ((2.0*beta - 1.0)*us + 1.0), 1e-12)) / us
    # t(u) = (r0/vK) * integral(du / (vr/vK))
    dt_arr = np.cumsum(np.gradient(us) / vr_over_vK) * (r0 / vK) / 86400.0
    t_1p5 = float(dt_arr[np.argmin(np.abs(us - 1.5))])
    t_2p0 = float(dt_arr[np.argmin(np.abs(us - 2.0))])
    print(f"  Compact sub-blowout β={beta:.2f} from r0=0.427 AU: t(r->1.5 r0) = {t_1p5:.1f} d, t(r->2.0 r0) = {t_2p0:.1f} d  (vs porous t_coll = 26 d!!)")

# 8. NEOWISE W2 1.67-sigma Secular Fading Audit!
print("\n=== 8. NEOWISE W1 & W2 Secular Fading Audit (unified_ir_visits.csv) ===")
ir = pd.read_csv(f"{BASE}/periodicity/unified_ir_visits.csv")
print("unified_ir_visits cols:", list(ir.columns), "rows:", len(ir))
print(ir.head(5).to_string())
# Fit quiescent W1 & W2 trends directly!
# Check audit_observables.json for how quiescent NEOWISE visits were defined
with open(f"{BASE}/physics_theory/audit_observables.json") as f:
    aud = json.load(f)
for k in aud:
    if 'wise' in k.lower() or 'fad' in k.lower() or 'w2' in k.lower() or 'sed' in k.lower():
        print(f"  audit_observables[{k}]:", str(aud[k])[:300])

if 'w2_med' in ir.columns or 'w2mpro' in ir.columns or 'W2' in ir.columns:
    w2c = [c for c in ir.columns if 'w2' in c.lower() and 'err' not in c.lower() and 'sig' not in c.lower() and 'd' not in c.lower()[:2]][0]
    w1c = [c for c in ir.columns if 'w1' in c.lower() and 'err' not in c.lower() and 'sig' not in c.lower() and 'd' not in c.lower()[:2]][0]
    mc = [c for c in ir.columns if 'mjd' in c.lower()][0]
    # Quiescent visits: W1 within 0.15 mag of brightest 30th percentile
    w1_base = np.nanpercentile(ir[w1c], 30)
    q_ir = ir[(ir[w1c] < w1_base + 0.15) & (ir[mc] > 56500)].dropna(subset=[mc, w1c, w2c])
    t_dec = (q_ir[mc].values - q_ir[mc].mean()) / 3652.5
    s1 = stats.linregress(t_dec, q_ir[w1c].values)
    s2 = stats.linregress(t_dec, q_ir[w2c].values)
    print(f"  Quiescent NEOWISE visits (N={len(q_ir)}): W1 slope = {s1.slope:+.4f} ± {s1.stderr:.4f} mag/dec ({s1.slope/s1.stderr:+.2f}σ, p={s1.pvalue:.3f})")
    print(f"  Quiescent NEOWISE visits (N={len(q_ir)}): W2 slope = {s2.slope:+.4f} ± {s2.stderr:.4f} mag/dec ({s2.slope/s2.stderr:+.2f}σ, p={s2.pvalue:.3f})")

out = {
    'mod_vs_deep': {
        'wls': wls.tolist(),
        'A_all': A_all.tolist(), 'eA_all': eA_all.tolist(),
        'A_raw': A_raw.tolist(), 'eA_raw': eA_raw.tolist(),
        'A_mod_040_105': A_mod.tolist(), 'eA_mod_040_105': eA_mod.tolist(),
        'A_deep_145': A_dp.tolist(), 'eA_deep_145': eA_dp.tolist(),
        'bg_raw_es': [None if np.isnan(x) else float(x) for x in bg_raw],
        'ebg_raw_es': [None if np.isnan(x) else float(x) for x in ebg_raw],
    },
    'visit_level_t_test': {'n_vis': n_vis, 'mean_db': mean_db_v, 'sem_db': sem_db_v, 't': float(t_vis), 'p_1sided': p_vis},
    'visit_cluster_bootstrap': {'mean_db': float(np.mean(boot_db)), 'std_db': float(np.std(boot_db)), 'z_boot': float(np.mean(boot_db)/np.std(boot_db))},
}
with open(f"{OUT_DIR}/attack4_xp_dust_results.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nSaved attack4_xp_dust_results.json")
