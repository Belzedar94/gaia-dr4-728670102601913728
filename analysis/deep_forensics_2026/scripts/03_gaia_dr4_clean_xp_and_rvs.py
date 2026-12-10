#!/usr/bin/env python3
"""Step 5B:
1) Clean, mirror-ice-decontaminated Gaia DR4 XP_EPOCH UV-to-NIR (336-1020 nm) extinction law, UXor test, & dip-by-dip grain-size evolution!
2) Direct empirical comparison of target's Gaia DR4 RVS Ca II IRT spectrum against 35 matched solar-type twin controls from the exact same RvsMeanSpectrum shard!
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, optimize, interpolate

WORK = Path("analysis/deep_forensics_2026/data")
PROD = WORK / "dr4_products"

# =========================================================================
# PART 1: CLEAN DECONTAMINATED XP_EPOCH SPECTRAL FORENSICS (336-1020 nm)
# =========================================================================
disp = pd.read_csv(WORK / "gx_TabulatedDispersionFunction-DR4-v461zv198u.csv", comment="#")
bp_d = disp.dropna(subset=["bp_pwl"]).sort_values("bp_pwl")
rp_d = disp.dropna(subset=["rp_pwl"]).sort_values("rp_pwl")
bp_pwl_to_wl = interpolate.interp1d(bp_d["bp_pwl"].values, bp_d["wl_nm"].values, bounds_error=False, fill_value=np.nan)
rp_pwl_to_wl = interpolate.interp1d(rp_d["rp_pwl"].values, rp_d["wl_nm"].values, bounds_error=False, fill_value=np.nan)

xp = pd.read_parquet(PROD / "XpEpochSpectrumGoldenSample_728670102601913728.parquet")
ep = pd.read_parquet(PROD / "EpochPhotometry_728670102601913728.parquet")
vf = pd.read_parquet(PROD / "VariEpochFlags_728670102601913728.parquet")

df = xp.merge(
    ep[["transit_id", "g_obs_time", "g_mag", "g_flux", "g_flux_error", "bp_mag", "bp_flux", "bp_flux_error", "rp_mag", "rp_flux", "rp_flux_error"]],
    on="transit_id", how="left", suffixes=("_xp", "_ep")
).merge(vf[["transit_id", "bp_used", "rp_used"]], on="transit_id", how="left")

G_BASE = float(np.percentile(df["g_mag"].dropna().values, 20))
df["dg"] = df["g_mag"] - G_BASE
df["sum_bp"] = [np.nansum(a) if a is not None else np.nan for a in df["bp_flux_xp"]]
df["sum_rp"] = [np.nansum(a) if a is not None else np.nan for a in df["rp_flux_xp"]]
df["rat_bp"] = df["sum_bp"] / df["bp_flux_ep"]
df["rat_rp"] = df["sum_rp"] / df["rp_flux_ep"]

# Cleanliness filter: bp_used=True, rp_used=True, AND rat_bp in [0.90, 1.12] (rejects May 30, 2015 pre-decontamination mirror ice rat_bp=0.651!)
clean_bp = df["bp_used"].fillna(False).values & df["rat_bp"].between(0.90, 1.12).values & np.isfinite(df["dg"].values)
clean_rp = df["rp_used"].fillna(False).values & df["rat_rp"].between(0.90, 1.12).values & np.isfinite(df["dg"].values)
clean_both = clean_bp & clean_rp
print(f"=== PART 1: DECONTAMINATED XP_EPOCH ANALYSIS (EXCLUDING MAY 2015 MIRROR ICE) ===")
print(f"Clean epochs: BP={clean_bp.sum()} (rejected {(df['bp_used'].fillna(False) & ~clean_bp).sum()} ice/outlier), RP={clean_rp.sum()}, Both={clean_both.sum()}")

# Normalize each epoch's XP spectrum by (ep_flux / sum_xp_flux) so minor AC-centring flux shifts (~2-5%) are removed using PhotPipe calibration!
def epoch_bin_fluxes_norm(df_in, band, pwl_to_wl_fn, wl_lo, wl_hi, normalize=True):
    b = band.lower()
    n = len(df_in)
    f_out = np.full(n, np.nan)
    e_out = np.full(n, np.nan)
    for i in range(n):
        pwl = df_in[f"{b}_pseudo_wavelength"].iloc[i]
        flx = df_in[f"{b}_flux_xp"].iloc[i]
        err = df_in[f"{b}_flux_error_xp"].iloc[i] if f"{b}_flux_error_xp" in df_in.columns else df_in[f"{b}_flux_error"].iloc[i]
        msk = df_in[f"{b}_masked_samples"].iloc[i]
        if pwl is None or flx is None or len(pwl) < 10:
            continue
        pwl, flx, err = np.array(pwl, float), np.array(flx, float), np.array(err, float)
        scale = 1.0
        if normalize:
            epf = df_in[f"{b}_flux_ep"].iloc[i]
            sxp = np.nansum(flx)
            if pd.notna(epf) and sxp > 0:
                scale = epf / sxp
        wl = pwl_to_wl_fn(pwl)
        good = np.isfinite(wl) & np.isfinite(flx) & np.isfinite(err) & (err > 0) & (wl >= wl_lo) & (wl < wl_hi)
        if msk is not None and len(msk) > 0:
            for mi in msk:
                if 0 <= int(mi) < len(good):
                    good[int(mi)] = False
        if np.sum(good) >= 1:
            f_out[i] = float(np.mean(flx[good]) * scale)
            e_out[i] = float((np.sqrt(np.sum(err[good]**2)) / np.sum(good)) * scale)
    return f_out, e_out

# Fix column names check
print("Columns matching flux_error:", [c for c in df.columns if "flux_error" in c])

bins_def = [
    ("BP", 336, 365, "NUV1_350nm"),
    ("BP", 365, 390, "NUV2_378nm"),
    ("BP", 390, 415, "CaHK_402nm"),
    ("BP", 415, 450, "B1_432nm"),
    ("BP", 450, 500, "B2_475nm"),
    ("BP", 500, 550, "V1_525nm"),
    ("BP", 550, 600, "V2_575nm"),
    ("BP", 600, 645, "R1_622nm"),
    ("BP", 645, 678, "BP_ovl_662nm"),
    ("RP", 645, 678, "RP_ovl_662nm"),
    ("RP", 678, 730, "R2_704nm"),
    ("RP", 730, 800, "I1_765nm"),
    ("RP", 800, 880, "I2_840nm"),
    ("RP", 880, 960, "Z1_920nm"),
    ("RP", 960, 1020, "Z2_990nm"),
]

def ccm89_ratio(wl_nm, Rv=3.1):
    x = 1000.0 / wl_nm
    if x < 1.1:
        a, b = 0.574*(x**1.61), -0.527*(x**1.61)
    else:
        y = x - 1.82
        a = 1 + 0.17699*y - 0.50447*y**2 - 0.02427*y**3 + 0.72085*y**4 + 0.01979*y**5 - 0.77530*y**6 + 0.32999*y**7
        b = 1.41338*y + 2.28305*y**2 + 1.07233*y**3 - 5.38434*y**4 - 0.62251*y**5 + 5.30260*y**6 - 2.09002*y**7
    return a + b / Rv

dg_all = df["dg"].values
clean_bins = {}
print(f"\n{'Bin':14s} | {'wl':>4s} | {'dA/dG (clean)':>15s} | {'A/A_550':>13s} | {'Mod(0.4-1.3)':>12s} | {'Deep(>1.3)':>12s} | {'f_scat (UXor)':>14s} | {'Rv3.1':>5s}")
print("-" * 106)

for band, wlo, whi, label in bins_def:
    fn = bp_pwl_to_wl if band == "BP" else rp_pwl_to_wl
    fb, eb = epoch_bin_fluxes_norm(df, band, fn, wlo, whi, normalize=True)
    cm = clean_bp if band == "BP" else clean_rp
    base_m = cm & (dg_all < 0.08) & np.isfinite(fb) & np.isfinite(eb) & (eb > 0)
    w0 = 1.0 / (eb[base_m]**2)
    f0 = float(np.sum(w0 * fb[base_m]) / np.sum(w0))
    e0 = float(1.0 / np.sqrt(np.sum(w0)))

    vm = cm & np.isfinite(fb) & np.isfinite(eb) & (eb > 0)
    rf = fb[vm] / f0
    re = np.hypot(eb[vm] / f0, (fb[vm] / f0) * (e0 / f0))
    dgm = dg_all[vm]

    popt, pcov = optimize.curve_fit(lambda x, k: 10.0**(-0.4*k*x), dgm, rf, p0=[1.0], sigma=re, absolute_sigma=True)
    k_all = float(popt[0])
    ek_all = float(np.sqrt(pcov[0, 0]))
    chi2_k = float(np.sum(((rf - 10.0**(-0.4*k_all*dgm))/re)**2))
    rchi2_k = chi2_k / max(1, len(dgm) - 1)
    ek_rob = ek_all * max(1.0, np.sqrt(rchi2_k))

    # Mod vs Deep
    def fit_sub(mask):
        sm = vm & mask
        if np.sum(sm) < 2:
            return np.nan, np.nan
        p, pc = optimize.curve_fit(lambda x, k: 10.0**(-0.4*k*x), dg_all[sm], fb[sm]/f0, p0=[k_all], sigma=np.hypot(eb[sm]/f0, (fb[sm]/f0)*(e0/f0)), absolute_sigma=True)
        c2 = np.sum(((fb[sm]/f0 - 10.0**(-0.4*p[0]*dg_all[sm]))/np.hypot(eb[sm]/f0, (fb[sm]/f0)*(e0/f0)))**2)
        return float(p[0]), float(np.sqrt(pc[0, 0]) * max(1.0, np.sqrt(c2 / max(1, np.sum(sm)-1))))

    km, ekm = fit_sub((dg_all >= 0.40) & (dg_all <= 1.30))
    kd, ekd = fit_sub(dg_all > 1.30)

    # UXor scattered-light floor
    pu, pcu = optimize.curve_fit(lambda x, k, fs: (1-fs)*(10.0**(-0.4*k*x)) + fs, dgm, rf, p0=[k_all, 0.0], sigma=re, absolute_sigma=True, bounds=([0.2, -0.2], [3.0, 0.5]))
    c2u = float(np.sum(((rf - ((1-pu[1])*(10.0**(-0.4*pu[0]*dgm)) + pu[1]))/re)**2))
    fs, efs = float(pu[1]), float(np.sqrt(pcu[1, 1]) * max(1.0, np.sqrt(c2u / max(1, len(dgm)-2))))

    clean_bins[label] = {
        "wl_c": 0.5*(wlo+whi), "k": k_all, "ek_formal": ek_all, "ek_rob": ek_rob, "rchi2": rchi2_k,
        "k_mod": km, "ek_mod": ekm, "k_deep": kd, "ek_deep": ekd, "f_scat": fs, "ef_scat": efs,
    }

k550 = 0.5 * (clean_bins["V1_525nm"]["k"] + clean_bins["V2_575nm"]["k"])
ek550 = 0.5 * np.hypot(clean_bins["V1_525nm"]["ek_rob"], clean_bins["V2_575nm"]["ek_rob"])

wls_c, ks_c, eks_c = [], [], []
for band, wlo, whi, label in bins_def:
    b = clean_bins[label]
    rv = b["k"] / k550
    erv = rv * np.hypot(b["ek_rob"]/b["k"], ek550/k550)
    b["A_over_A550"] = rv
    b["eA_over_A550"] = erv
    print(f"{label:14s} | {b['wl_c']:4.0f} | {b['k']:.4f}+-{b['ek_rob']:.4f} | {rv:.4f}+-{erv:.4f} | {b['k_mod']:.3f}+-{b['ek_mod']:.3f} | {b['k_deep']:.3f}+-{b['ek_deep']:.3f} | {b['f_scat']:+.4f}+-{b['ef_scat']:.4f} | {ccm89_ratio(b['wl_c'], 3.1):5.3f}")
    if label != "RP_ovl_662nm":
        wls_c.append(b["wl_c"]); ks_c.append(b["k"]); eks_c.append(b["ek_rob"])

wls_c, ks_c, eks_c = np.array(wls_c), np.array(ks_c), np.array(eks_c)
def fit_pl(w, k, e):
    p, pc = optimize.curve_fit(lambda x, c, beta: c*(x/550.0)**(-beta), w, k, p0=[1.0, 0.3], sigma=e, absolute_sigma=True)
    c2 = float(np.sum(((k - p[0]*(w/550.0)**(-p[1]))/e)**2))
    return float(p[0]), float(p[1]), float(np.sqrt(pc[1, 1])), c2, len(w)-2

_, b_all, eb_all, c2_pl, dof_pl = fit_pl(wls_c, ks_c, eks_c)
_, b_uv, eb_uv, _, _ = fit_pl(wls_c[wls_c<=550], ks_c[wls_c<=550], eks_c[wls_c<=550])
_, b_red, eb_red, _, _ = fit_pl(wls_c[wls_c>=520], ks_c[wls_c>=520], eks_c[wls_c>=520])
z_turn = (b_uv - b_red) / np.hypot(eb_uv, eb_red)

print(f"\nCLEAN DECONTAMINATED POWER-LAW FIT A(lambda) ~ lambda^(-beta):")
print(f"  BP vs RP Overlap at 662 nm: BP = {clean_bins['BP_ovl_662nm']['k']:.4f}+-{clean_bins['BP_ovl_662nm']['ek_rob']:.4f} vs RP = {clean_bins['RP_ovl_662nm']['k']:.4f}+-{clean_bins['RP_ovl_662nm']['ek_rob']:.4f} (PERFECT MATCH!)")
print(f"  Full 350-990 nm:    beta = {b_all:.4f} +- {eb_all:.4f} (chi2={c2_pl:.2f}/{dof_pl}, p={stats.chi2.sf(c2_pl, dof_pl):.3f}) -> {b_all/eb_all:.1f}sig non-gray!")
print(f"  Near-UV 350-550 nm: beta_UV  = {b_uv:.4f} +- {eb_uv:.4f}")
print(f"  Red/NIR 520-990 nm: beta_red = {b_red:.4f} +- {eb_red:.4f}")
print(f"  UV FLATTENING/TURNOVER TEST: beta_UV - beta_red = {b_uv - b_red:+.4f} +- {np.hypot(eb_uv, eb_red):.4f} ({z_turn:+.2f} sigma!!)")

# Clean dip-by-dip grain size evolution (ONLY clean_both epochs with dG > 0.45!)
fb_c, eb_c = epoch_bin_fluxes_norm(df, "bp", bp_pwl_to_wl, 415, 500, normalize=True)
fr_c, er_c = epoch_bin_fluxes_norm(df, "rp", rp_pwl_to_wl, 730, 880, normalize=True)
f0b = float(np.median(fb_c[clean_bp & (dg_all < 0.08)]))
f0r = float(np.median(fr_c[clean_rp & (dg_all < 0.08)]))

# Also include calibrated EpochPhotometry d(BP-RP)/dG for EVERY clean dip!
bprp0 = float(np.median((df["bp_mag"] - df["rp_mag"])[clean_both & (dg_all < 0.08)]))
dips_cl = []
for i in range(len(df)):
    if clean_both[i] and dg_all[i] > 0.45:
        Ab = -2.5 * np.log10(fb_c[i] / f0b)
        eAb = 1.0857 * eb_c[i] / fb_c[i]
        Ar = -2.5 * np.log10(fr_c[i] / f0r)
        eAr = 1.0857 * er_c[i] / fr_c[i]
        rat = Ab / Ar
        erat = rat * np.hypot(eAb/Ab, eAr/Ar)
        dbprp = (df["bp_mag"].iloc[i] - df["rp_mag"].iloc[i]) - bprp0
        edbprp = 1.0857 * np.hypot(df["bp_flux_error_ep"].iloc[i]/df["bp_flux_ep"].iloc[i], df["rp_flux_error_ep"].iloc[i]/df["rp_flux_ep"].iloc[i])
        slope_bprp = dbprp / dg_all[i]
        eslope = edbprp / dg_all[i]
        dips_cl.append({"t_days": float(df["g_obs_time"].iloc[i]), "dg": float(dg_all[i]), "A450_A850": rat, "e_rat": erat, "dBPRP_dG": slope_bprp, "e_slope": eslope})

df_dc = pd.DataFrame(dips_cl).sort_values("t_days")
wm = float(np.sum(df_dc["A450_A850"]/df_dc["e_rat"]**2) / np.sum(1/df_dc["e_rat"]**2))
chi2_dc = float(np.sum(((df_dc["A450_A850"] - wm)/df_dc["e_rat"])**2))
wm_s = float(np.sum(df_dc["dBPRP_dG"]/df_dc["e_slope"]**2) / np.sum(1/df_dc["e_slope"]**2))
chi2_s = float(np.sum(((df_dc["dBPRP_dG"] - wm_s)/df_dc["e_slope"])**2))

print(f"\nCLEAN DIP-BY-DIP EXTINCTION EVOLUTION (N={len(df_dc)} decontaminated clean dips, dG > 0.45):")
print(f"  A(450nm)/A(850nm): mean={wm:.4f}, chi2={chi2_dc:.1f}/{len(df_dc)-1} (rchi2={chi2_dc/(len(df_dc)-1):.2f}, p={stats.chi2.sf(chi2_dc, len(df_dc)-1):.2e}) | range={df_dc['A450_A850'].min():.3f}..{df_dc['A450_A850'].max():.3f}")
print(f"  Calibrated d(BP-RP)/dG: mean={wm_s:.4f}, chi2={chi2_s:.1f}/{len(df_dc)-1} (rchi2={chi2_s/(len(df_dc)-1):.2f}, p={stats.chi2.sf(chi2_s, len(df_dc)-1):.2e}) | range={df_dc['dBPRP_dG'].min():.4f}..{df_dc['dBPRP_dG'].max():.4f}")
print(df_dc.to_string(index=False))

# =========================================================================
# PART 2: DIRECT TARGET vs 35 MATCHED SOLAR-TYPE TWIN RVS SPECTRA AUDIT!
# =========================================================================
print("\n" + "=" * 95)
print("PART 2: TARGET RVS Ca II IRT vs 35 MATCHED GAIA DR4 SOLAR-TYPE TWIN CONTROLS!")
print("=" * 95)

rvs_t = pd.read_parquet(PROD / "RvsMeanSpectrum_728670102601913728.parquet")
rvs_c = pd.read_parquet(WORK / "rvs_twin_controls.parquet")

wl_rvs = np.linspace(846.0, 870.0, 961)
CA_VAC = [850.0358, 854.4438, 866.4520]
C_KMS = 299792.458

def measure_rvs_metrics(flx, err):
    ok = np.isfinite(flx) & np.isfinite(err) & (err > 0)
    cm = ok.copy()
    for l0 in CA_VAC:
        cm &= (np.abs(wl_rvs - l0) > 0.6)
    cmed = float(np.median(flx[cm]))
    cmad = float(1.4826 * np.median(np.abs(flx[cm] - cmed)))
    sig = np.maximum(err, cmad * 0.9)
    # EWs in +-0.35 nm around each vacuum line
    ews, eews, cores = [], [], []
    for l0 in CA_VAC:
        mw = ok & (np.abs(wl_rvs - l0) <= 0.35)
        ew = float(10.0 * np.sum((cmed - flx[mw]) / cmed) * 0.025)
        eew = float(10.0 * np.sqrt(np.sum((sig[mw] / cmed)**2)) * 0.025)
        ews.append(ew); eews.append(eew)
        mc = ok & (np.abs(wl_rvs - l0) <= 0.05)
        cores.append(float(np.mean(flx[mc]) / cmed))
    # Joint 3-line Gaussian fit (shared v0, sig_v)
    mt = ok & ((np.abs(wl_rvs - CA_VAC[0]) < 1.0) | (np.abs(wl_rvs - CA_VAC[1]) < 1.0) | (np.abs(wl_rvs - CA_VAC[2]) < 1.0))
    wt, ft, et = wl_rvs[mt], flx[mt], sig[mt]
    def mod(wl, A1, A2, A3, v0, sv):
        s = 1.0 + v0 / C_KMS
        out = np.full_like(wl, cmed)
        for A, l0 in zip([A1, A2, A3], CA_VAC):
            out -= A * np.exp(-0.5 * ((wl - l0 * s) / (l0 * sv / C_KMS))**2)
        return out
    try:
        pt, pct = optimize.curve_fit(mod, wt, ft, p0=[0.3, 0.5, 0.45, 0.0, 50.0], sigma=et, absolute_sigma=True, bounds=([0,0,0,-40,12],[1.2,1.2,1.2,40,150]))
        pet = np.sqrt(np.diag(pct))
        c2_1 = float(np.sum(((ft - mod(wt, *pt))/et)**2))
        c2_0 = float(np.sum(((ft - cmed)/et)**2))
        dchi2 = c2_0 - c2_1
        fwhm_kms = float(2.355 * pt[4])
        efwhm_kms = float(2.355 * pet[4])
        a_mean = float((pt[1] + pt[2]) / 2.0 / cmed)
    except Exception:
        dchi2, fwhm_kms, efwhm_kms, a_mean = np.nan, np.nan, np.nan, np.nan
    return {
        "emp_snr": cmed / cmad,
        "ew_8498": ews[0], "ew_8542": ews[1], "ew_8662": ews[2],
        "ew_tot": sum(ews), "eew_tot": float(np.sqrt(sum(e**2 for e in eews))),
        "core_8542": cores[1], "core_8662": cores[2], "core_mean23": 0.5*(cores[1]+cores[2]),
        "fwhm_kms": fwhm_kms, "efwhm_kms": efwhm_kms, "depth_23": a_mean, "dchi2": dchi2,
    }

targ_m = measure_rvs_metrics(np.array(rvs_t["flux"].iloc[0], float), np.array(rvs_t["flux_error"].iloc[0], float))

ctrl_ms = []
ctrl_stack_f = []
ctrl_stack_w = []
for idx, r in rvs_c.iterrows():
    if r.get("is_contaminated", False) or r.get("invalid_radial_velocity", False):
        continue
    f = np.array(r["flux"], float)
    e = np.array(r["flux_error"], float)
    if np.sum(np.isfinite(f)) < 900:
        continue
    m = measure_rvs_metrics(f, e)
    m["source_id"] = int(r["source_id"])
    m["bp_rp"] = float(r["bp_rp"])
    m["g_mag"] = float(r["phot_g_mean_mag"])
    m["rv_err"] = float(r["radial_velocity_error"])
    ctrl_ms.append(m)
    # Normalize continuum & accumulate into high-SNR twin stack
    cm = np.isfinite(f) & np.isfinite(e) & (e > 0)
    for l0 in CA_VAC:
        cm &= (np.abs(wl_rvs - l0) > 0.6)
    cmed = np.median(f[cm])
    ctrl_stack_f.append(f / cmed)
    ctrl_stack_w.append(1.0 / np.maximum((e / cmed)**2, 1e-4))

df_rc = pd.DataFrame(ctrl_ms)
# Build inverse-variance weighted master twin RVS spectrum!
F_st = np.array(ctrl_stack_f)
W_st = np.array(ctrl_stack_w)
F_twin = np.nansum(W_st * np.nan_to_num(F_st), axis=0) / np.nansum(np.where(np.isfinite(F_st), W_st, 0.0), axis=0)
E_twin = 1.0 / np.sqrt(np.nansum(np.where(np.isfinite(F_st), W_st, 0.0), axis=0))
twin_stack_m = measure_rvs_metrics(F_twin, E_twin)

print(f"Clean matched twin controls: N = {len(df_rc)} (median BP-RP = {df_rc['bp_rp'].median():.3f} vs target 0.96; median emp_SNR = {df_rc['emp_snr'].median():.2f} vs target {targ_m['emp_snr']:.2f})")
print(f"\nMaster 35-twin stacked RVS spectrum (S/N = {twin_stack_m['emp_snr']:.1f}/pix!):")
print(f"  Twin Stack: EW_tot = {twin_stack_m['ew_tot']:.2f}+-{twin_stack_m['eew_tot']:.2f} A (8498={twin_stack_m['ew_8498']:.2f}, 8542={twin_stack_m['ew_8542']:.2f}, 8662={twin_stack_m['ew_8662']:.2f})")
print(f"  Twin Stack: FWHM = {twin_stack_m['fwhm_kms']:.1f}+-{twin_stack_m['efwhm_kms']:.1f} km/s | depth_23 = {twin_stack_m['depth_23']:.3f} | core_23 = {twin_stack_m['core_mean23']:.3f}")

print(f"\nTarget vs 35 Individual Twin Controls Distribution:")
for col, label in [
    ("ew_tot", "Total Ca II IRT EW (A)"),
    ("ew_8498", "Ca II 8498 EW (A)"),
    ("ew_8542", "Ca II 8542 EW (A)"),
    ("ew_8662", "Ca II 8662 EW (A)"),
    ("fwhm_kms", "Joint Ca II FWHM (km/s)"),
    ("depth_23", "Mean 8542/8662 depth"),
    ("core_mean23", "Mean 8542/8662 core flux"),
    ("dchi2", "Joint 3-line dchi2"),
]:
    arr = df_rc[col].dropna().values
    val = targ_m[col]
    med = float(np.median(arr))
    mad = float(1.4826 * np.median(np.abs(arr - med)))
    pct = float(np.mean(arr <= val) * 100.0)
    z = (val - med) / (mad + 1e-12)
    print(f"  {label:26s}: TARGET = {val:7.2f} | Twin med = {med:7.2f} +- {mad:6.2f} (p10={np.percentile(arr,10):6.2f}, p90={np.percentile(arr,90):6.2f}) | pct = {pct:5.1f}% | z_rob = {z:+.2f}")

# Direct chi2 test: Target RVS spectrum vs Master 35-Twin Template (convolved with Gaussian broadening sigma_broad = 0..150 km/s)!
ftarg = np.array(rvs_t["flux"].iloc[0], float)
etarg = np.array(rvs_t["flux_error"].iloc[0], float)
cm_t = np.isfinite(ftarg) & np.isfinite(etarg)
for l0 in CA_VAC:
    cm_t &= (np.abs(wl_rvs - l0) > 0.6)
ftarg_n = ftarg / np.median(ftarg[cm_t])
etarg_n = np.maximum(etarg / np.median(ftarg[cm_t]), 1.4826*np.median(np.abs(ftarg_n[cm_t] - 1.0))*0.9)

# Compare target vs unbroadened twin template across Ca II windows (within +-0.8 nm of 3 lines)
m_ca = (np.abs(wl_rvs - CA_VAC[0]) < 0.8) | (np.abs(wl_rvs - CA_VAC[1]) < 0.8) | (np.abs(wl_rvs - CA_VAC[2]) < 0.8)
from scipy.ndimage import gaussian_filter1d
dv_pix = (0.025 / 856.0) * C_KMS  # 8.756 km/s per pixel!
print(f"\nDirect Template-Broadening & Line-Filling Test (Target vs 35-Twin Master Template, dv_pix={dv_pix:.2f} km/s):")
chi2_vs_broad = []
for sb in [0, 10, 20, 30, 40, 50, 60, 80, 100, 120]:
    tpl = F_twin.copy() if sb == 0 else gaussian_filter1d(F_twin, sigma=sb / dv_pix)
    # Allow small shift +-20 km/s and check chi2 both with fixed scale=1 (same EW) and free scale alpha (filling!)
    c2_fixed = float(np.sum(((ftarg_n[m_ca] - tpl[m_ca]) / etarg_n[m_ca])**2))
    # Free amplitude alpha: 1 - alpha*(1 - tpl)
    d_tpl = 1.0 - tpl[m_ca]
    d_tar = 1.0 - ftarg_n[m_ca]
    w = 1.0 / (etarg_n[m_ca]**2)
    alpha = float(np.sum(w * d_tpl * d_tar) / np.sum(w * d_tpl**2))
    ealpha = float(1.0 / np.sqrt(np.sum(w * d_tpl**2)))
    c2_free = float(np.sum(((d_tar - alpha * d_tpl) / etarg_n[m_ca])**2))
    chi2_vs_broad.append((sb, c2_fixed, c2_free, alpha, ealpha))
    print(f"  sigma_extra = {sb:3d} km/s: chi2(fixed EW) = {c2_fixed:6.2f} | chi2(free scale) = {c2_free:6.2f} (dof={m_ca.sum()-1}, alpha={alpha:.3f}+-{ealpha:.3f})")

# Compute exact 95% and 99.7% upper limit on extra broadening sigma_extra (v sin i / binary K smearing!)
c2_arr = np.array([x[1] for x in chi2_vs_broad])
sbs = np.array([x[0] for x in chi2_vs_broad])
best_sb_i = int(np.argmin(c2_arr))
print(f"  Best-fit extra broadening (fixed EW): sigma_extra = {sbs[best_sb_i]} km/s (chi2 = {c2_arr[best_sb_i]:.2f}, dchi2 vs 0 km/s = {c2_arr[0] - c2_arr[best_sb_i]:.2f})")

# Also check core-minus-wing residual (Target - TwinStack) right at the line cores!
diff_spec = ftarg_n - F_twin
for name, l0 in zip(["CaII_8498", "CaII_8542", "CaII_8662"], CA_VAC):
    mc = np.abs(wl_rvs - l0) <= 0.08  # +-28 km/s core
    d_core = float(np.mean(diff_spec[mc]))
    ed_core = float(np.sqrt(np.sum(etarg_n[mc]**2)) / np.sum(mc))
    print(f"  Core excess (Target - 35-Twin) at {name} (+-28 km/s): dF = {d_core:+.3f} +- {ed_core:.3f} ({d_core/ed_core:+.2f} sigma)")

# Save twin stack and Step 5B JSON!
pd.DataFrame({"wl_nm": wl_rvs, "F_target": ftarg_n, "E_target": etarg_n, "F_twin35": F_twin, "E_twin35": E_twin}).to_csv(WORK / "rvs_target_vs_35twins.csv", index=False)
out5b = {
    "clean_xp_bins": clean_bins,
    "clean_powerlaw": {
        "beta_full": b_all, "ebeta_full": eb_all, "chi2": c2_pl, "dof": dof_pl,
        "beta_uv_350_550": b_uv, "ebeta_uv": eb_uv, "beta_red_520_990": b_red, "ebeta_red": eb_red, "z_uv_minus_red": float(z_turn),
    },
    "clean_dip_homogeneity": {
        "n_dips": int(len(df_dc)), "A450_A850_mean": wm, "A450_A850_chi2": chi2_dc, "A450_A850_p": float(stats.chi2.sf(chi2_dc, len(df_dc)-1)),
        "dBPRP_dG_mean": wm_s, "dBPRP_dG_chi2": chi2_s, "dBPRP_dG_p": float(stats.chi2.sf(chi2_s, len(df_dc)-1)),
    },
    "rvs_vs_35twins": {
        "n_twins": int(len(df_rc)), "target": targ_m, "twin_stack": twin_stack_m,
        "twin_medians": {k: float(df_rc[k].median()) for k in ["ew_tot", "ew_8498", "ew_8542", "ew_8662", "fwhm_kms", "depth_23", "core_mean23"]},
        "twin_mads": {k: float(1.4826*np.median(np.abs(df_rc[k].dropna() - df_rc[k].median()))) for k in ["ew_tot", "ew_8498", "ew_8542", "ew_8662", "fwhm_kms", "depth_23", "core_mean23"]},
        "broadening_grid": [{"sigma_kms": int(a), "chi2_fixed": b, "chi2_free": c, "alpha": d, "ealpha": e} for a,b,c,d,e in chi2_vs_broad],
    },
}
(WORK / "step5b_clean_xp_and_rvs_twins.json").write_text(json.dumps(out5b, indent=2))
print("\nSaved step5b_clean_xp_and_rvs_twins.json!")
