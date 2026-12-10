#!/usr/bin/env python3
"""Step 3: THE KILLER AUDIT OF THE 3.24-sigma GAIA DR4 RVS LINE BROADENING!
Runs on:
  - Target Gaia DR4 728670102601913728
  - Sample A: Strict faint-S/N matched Gaia DR4 G8V/K0V dwarf twins (grvs 13.95-14.35, S/N 3.5-5.8, method=2, nb_transits 15-35)
  - Sample B: High rv_single_outlier_probability (>=0.50) faint Gaia DR4 G8V/K0V dwarf twins
  - Round-1 26 dwarf twins (to directly reproduce & audit the Round-1 '0/26' claim!)
Tests:
  1) Continuum pixel-to-pixel autocorrelation (lags 1..6) & effective correlation factor f_corr!
  2) Leave-one-out master template broadening fits (dv=0, free dv, SB1 arcsine, per-line 8498/8542/8662, leave-8542-out 8498+8662, worst-line-masked, and top-3-pixel jackknife) on EVERY SINGLE TWIN!
  3) Exact empirical p-values in Sample A, Sample B, and Round-1 26 twins!
  4) Correlation of dchi2 & sigma_extra with rv_single_outlier_probability, rv_nb_transits, emp_snr, radial_velocity_error, and grvs_mag_std_dev!
  5) 5,000-trial correlated-noise Monte Carlo (matching exact measured RVS continuum autocorrelation!) vs uncorrelated white-noise Monte Carlo!
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, optimize
from scipy.ndimage import gaussian_filter1d

BASE = Path("analysis/deep_forensics_2026/data")
GAIA_DIR = BASE / "gaia_dr4"
PROD = GAIA_DIR / "dr4_products"
OUT = BASE / "round2_binary_rvs"

CA_VAC = [850.0358, 854.4438, 866.4520]
CA_NAMES = ["CaII_8498", "CaII_8542", "CaII_8662"]
C_KMS = 299792.458
wl = np.linspace(846.0, 870.0, 961)
dv_pix = (0.025 / 856.0) * C_KMS  # 8.756 km/s per pixel

m_8498 = np.abs(wl - CA_VAC[0]) < 0.8
m_8542 = np.abs(wl - CA_VAC[1]) < 0.8
m_8662 = np.abs(wl - CA_VAC[2]) < 0.8
m_ca = m_8498 | m_8542 | m_8662
m_cont_base = np.ones_like(wl, dtype=bool)
for l0 in CA_VAC:
    m_cont_base &= (np.abs(wl - l0) > 0.6)
# Trim edge pixels
m_cont_base &= (wl > 847.0) & (wl < 869.0)

def prep_spectrum(flx_raw, err_raw):
    f = np.array(flx_raw, dtype=float)
    e = np.array(err_raw, dtype=float)
    ok = np.isfinite(f) & np.isfinite(e) & (e > 0)
    cm = ok & m_cont_base
    if cm.sum() < 200 or (ok & m_ca).sum() < 180:
        return None
    cmed = float(np.median(f[cm]))
    if not np.isfinite(cmed) or cmed <= 0:
        return None
    fn = f / cmed
    ef = e / cmed
    cmad = float(1.4826 * np.median(np.abs(fn[cm] - 1.0)))
    if not np.isfinite(cmad) or cmad <= 0:
        return None
    er1 = np.maximum(ef, cmad * 0.9)
    # Autocorrelation on longest contiguous continuum block (855.3 .. 865.5 nm -> ~408 pixels!)
    m_blk = (wl >= 855.3) & (wl <= 865.5) & ok
    x_blk = fn[m_blk] - np.mean(fn[m_blk])
    var_blk = np.var(x_blk)
    ac = []
    for lag in range(1, 7):
        if var_blk > 0 and len(x_blk) > lag + 10:
            ac.append(float(np.mean(x_blk[:-lag] * x_blk[lag:]) / var_blk))
        else:
            ac.append(np.nan)
    return {
        "fn": fn, "ef": ef, "er1": er1, "ok": ok,
        "emp_snr": 1.0 / cmad, "formal_snr": 1.0 / float(np.median(ef[cm])),
        "cmad": cmad, "ac": ac,
        "cont_rchi2_form": float(np.mean(((fn[cm] - 1.0) / ef[cm])**2)),
        "cont_rchi2_r1": float(np.mean(((fn[cm] - 1.0) / er1[cm])**2)),
    }

def build_arcsine_kernel(K):
    n_k = int(np.ceil(K / dv_pix)) + 1
    edges = np.linspace(-n_k - 0.5, n_k + 0.5, 2 * n_k + 2) * dv_pix
    u_lo = np.clip(edges[:-1] / K, -1.0, 1.0)
    u_hi = np.clip(edges[1:] / K, -1.0, 1.0)
    ker = (np.arcsin(u_hi) - np.arcsin(u_lo)) / np.pi
    s = np.sum(ker)
    return ker / s if s > 0 else np.array([1.0])

# Precompute a dense grid of broadened templates (sigma = 0..120 km/s in 2 km/s steps) AND shifted versions for ULTRA-FAST exact global optimization!
SB_GRID = np.concatenate([[0.0], np.arange(4.0, 122.0, 2.0)])
DV_GRID = np.arange(-34.0, 35.0, 2.0)

def make_template_bank(F_tpl):
    """Precompute bank[i_sb, i_dv, pix] on m_ca for lightning-fast EXACT global minimum (no local-min traps!)."""
    idx_ca = np.where(m_ca)[0]
    bank = np.empty((len(SB_GRID), len(DV_GRID), len(idx_ca)), dtype=float)
    for isb, sb in enumerate(SB_GRID):
        t_b = F_tpl if sb == 0.0 else gaussian_filter1d(F_tpl, sigma=sb / dv_pix)
        for idv, dv in enumerate(DV_GRID):
            t_s = np.interp(wl[idx_ca], wl * (1.0 + dv / C_KMS), t_b)
            bank[isb, idv] = t_s
    return bank, idx_ca

def eval_star_fast(sp, bank, idx_ca, use_formal=False):
    fn = sp["fn"][idx_ca]
    et = sp["ef"][idx_ca] if use_formal else sp["er1"][idx_ca]
    ok = sp["ok"][idx_ca]
    w = np.where(ok, 1.0 / (et**2), 0.0)
    # Vectorized chi2[isb, idv] across ALL (sb, dv) grid points!
    diff = fn[None, None, :] - bank
    chi2_pix = (diff ** 2) * w[None, None, :]
    chi2_all = np.sum(chi2_pix, axis=2)  # shape (n_sb, n_dv)

    # Identify dv=0 index
    idv0 = int(np.argmin(np.abs(DV_GRID - 0.0)))

    # 1. Fixed dv=0:
    c0_dv0 = float(chi2_all[0, idv0])
    isb_dv0 = int(np.argmin(chi2_all[:, idv0]))
    c1_dv0 = float(chi2_all[isb_dv0, idv0])
    dchi2_dv0 = c0_dv0 - c1_dv0
    sb_dv0 = float(SB_GRID[isb_dv0])

    # 2. Free dv:
    idv_m0 = int(np.argmin(chi2_all[0, :]))
    c0_free = float(chi2_all[0, idv_m0])
    dv0_free = float(DV_GRID[idv_m0])
    flat_best = int(np.argmin(chi2_all))
    isb_f, idv_f = divmod(flat_best, len(DV_GRID))
    c1_free = float(chi2_all[isb_f, idv_f])
    dchi2_free = c0_free - c1_free
    sb_free = float(SB_GRID[isb_f])
    dv1_free = float(DV_GRID[idv_f])

    # 3. Per-line masks inside idx_ca
    wl_ca = wl[idx_ca]
    lmasks = [np.abs(wl_ca - l0) < 0.8 for l0 in CA_VAC]
    # Per-line dchi2 at dv=0 (using global sb_dv0, AND own best sb), plus free-dv own best!
    line_dchi2_dv0_at40 = []
    isb40 = int(np.argmin(np.abs(SB_GRID - 40.0)))
    line_dchi2_dv0_own = []
    line_dchi2_free_own = []
    line_dv0 = []
    for lm in lmasks:
        c2_l = np.sum(chi2_pix[:, :, lm], axis=2)
        line_dchi2_dv0_at40.append(float(c2_l[0, idv0] - c2_l[isb40, idv0]))
        line_dchi2_dv0_own.append(float(c2_l[0, idv0] - np.min(c2_l[:, idv0])))
        idv_l0 = int(np.argmin(c2_l[0, :]))
        line_dv0.append(float(DV_GRID[idv_l0]))
        line_dchi2_free_own.append(float(c2_l[0, idv_l0] - np.min(c2_l)))

    # 4. Leave-one-line-out (specifically: drop 8542 -> 8498+8662; AND drop whichever single line contributes MOST!)
    # Drop 8542:
    m_no8542 = lmasks[0] | lmasks[2]
    c2_n85 = np.sum(chi2_pix[:, :, m_no8542], axis=2)
    dchi2_no8542_dv0 = float(c2_n85[0, idv0] - np.min(c2_n85[:, idv0]))
    dchi2_no8542_free = float(np.min(c2_n85[0, :]) - np.min(c2_n85))

    # Drop whichever single line has the largest contribution at dv=0 (tests multi-line coherence!)
    worst_l = int(np.argmax(line_dchi2_dv0_at40))
    m_noworst = np.zeros_like(wl_ca, dtype=bool)
    for j in range(3):
        if j != worst_l:
            m_noworst |= lmasks[j]
    c2_nw = np.sum(chi2_pix[:, :, m_noworst], axis=2)
    dchi2_noworst_dv0 = float(c2_nw[0, idv0] - np.min(c2_nw[:, idv0]))
    dchi2_noworst_free = float(np.min(c2_nw[0, :]) - np.min(c2_nw))

    # 5. Pixel-jackknife: drop top-3 pixels contributing to (chi2(0, dv0) - chi2(sb_dv0, dv0))!
    pix_dc = chi2_pix[0, idv0, :] - chi2_pix[isb_dv0, idv0, :]
    top3_i = np.argsort(pix_dc)[-3:]
    m_jk = np.ones(len(idx_ca), dtype=bool)
    m_jk[top3_i] = False
    c2_jk = np.sum(chi2_pix[:, :, m_jk], axis=2)
    dchi2_jk3_dv0 = float(c2_jk[0, idv0] - np.min(c2_jk[:, idv0]))
    dchi2_jk3_free = float(np.min(c2_jk[0, :]) - np.min(c2_jk))

    # 6. Core residual at 8542 and 8662 (within +-0.06 nm of line core)
    c_8542 = float(np.mean(fn[np.abs(wl_ca - CA_VAC[1]) <= 0.06]))
    c_8662 = float(np.mean(fn[np.abs(wl_ca - CA_VAC[2]) <= 0.06]))

    # 7. Total Ca II depth scale alpha vs unbroadened template at dv=0
    dtpl0 = 1.0 - bank[0, idv0]
    dobs = 1.0 - fn
    alpha0 = float(np.sum(w * dtpl0 * dobs) / np.sum(w * dtpl0**2))

    return {
        "c0_dv0": c0_dv0, "c1_dv0": c1_dv0, "dchi2_dv0": dchi2_dv0, "sb_dv0": sb_dv0,
        "c0_free": c0_free, "c1_free": c1_free, "dchi2_free": dchi2_free, "sb_free": sb_free,
        "dv0_free": dv0_free, "dv1_free": dv1_free,
        "dchi2_8498_at40": line_dchi2_dv0_at40[0], "dchi2_8542_at40": line_dchi2_dv0_at40[1], "dchi2_8662_at40": line_dchi2_dv0_at40[2],
        "dchi2_8498_free": line_dchi2_free_own[0], "dchi2_8542_free": line_dchi2_free_own[1], "dchi2_8662_free": line_dchi2_free_own[2],
        "dv0_8498": line_dv0[0], "dv0_8542": line_dv0[1], "dv0_8662": line_dv0[2],
        "dchi2_no8542_dv0": dchi2_no8542_dv0, "dchi2_no8542_free": dchi2_no8542_free,
        "dchi2_noworst_dv0": dchi2_noworst_dv0, "dchi2_noworst_free": dchi2_noworst_free,
        "dchi2_jk3_dv0": dchi2_jk3_dv0, "dchi2_jk3_free": dchi2_jk3_free,
        "core_8542": c_8542, "core_8662": c_8662, "alpha0": alpha0,
        "rchi2_ca_0": c0_dv0 / float(ok.sum()),
    }

# =========================================================================
# LOAD TARGET, NEW STRICT FAINT TWINS (SAMPLES A & B), AND ROUND-1 26 DWARFS
# =========================================================================
print("=" * 95)
print("STEP 3: STRICT FAINT-S/N MATCHED GAIA DR4 RVS TWIN CONTROL AUDIT")
print("=" * 95)

rvs_t = pd.read_parquet(PROD / "RvsMeanSpectrum_728670102601913728.parquet")
sp_targ = prep_spectrum(rvs_t["flux"].iloc[0], rvs_t["flux_error"].iloc[0])

df_new = pd.read_parquet(OUT / "faint_twins_rvs_spectra.parquet")
# Clean flags check: non_single_star==0 (or null), not contaminated, not invalid_radial_velocity, not has_spikes
clean_flag = (~df_new["is_contaminated"].fillna(False)) & (~df_new["invalid_radial_velocity"].fillna(False)) & (~df_new["has_spikes"].fillna(False))
if "non_single_star" in df_new.columns:
    clean_flag &= (df_new["non_single_star"].fillna(0) == 0)
if "rv_single_method_used" in df_new.columns:
    clean_flag &= (df_new["rv_single_method_used"] == 2)

df_clean = df_new[clean_flag].copy().reset_index(drop=True)
print(f"Loaded {len(df_new)} extracted faint twins -> {len(df_clean)} clean method=2, NSS=0, uncontaminated, spike-free twins!")
print(f"  Clean Sample A (strict faint-S/N): {int(df_clean['in_sample_A'].sum())}")
print(f"  Clean Sample B (outlier_prob>=0.5): {int(df_clean['in_sample_B'].sum())}")
print(f"  Clean Sample A with outlier_prob < 0.2: {int((df_clean['in_sample_A'] & (df_clean['rv_single_outlier_probability'] < 0.2)).sum())}")

# Also load Round-1 26 dwarfs
r1_c = pd.read_parquet(GAIA_DIR / "rvs_twin_controls.parquet")
c4 = pd.read_csv(GAIA_DIR / "field_controls_2deg_dr4.csv")
r1_rvs = pd.read_csv(OUT / "round1_twins_all_source_rvs.csv") if (OUT / "round1_twins_all_source_rvs.csv").exists() else None
r1_m = r1_c.merge(c4[["source_id", "parallax"]], on="source_id", how="left")
if r1_rvs is not None:
    r1_m = r1_m.merge(r1_rvs[["source_id", "grvs_mag", "rv_single_method_used", "rv_single_outlier_probability", "rv_nb_transits"]], on="source_id", how="left")
r1_m["M_G"] = r1_m["phot_g_mean_mag"] + 5.0 * np.log10(np.maximum(r1_m["parallax"], 1e-4) / 100.0)
r1_dw = r1_m[(r1_m["M_G"].between(4.5, 6.2)) & (~r1_m["is_contaminated"]) & (~r1_m["invalid_radial_velocity"])].copy().reset_index(drop=True)
print(f"Loaded Round-1 26 dwarf twins (N={len(r1_dw)})")

# Prep all spectra
sps_new = []
valid_rows = []
for idx, r in df_clean.iterrows():
    sp = prep_spectrum(r["flux"], r["flux_error"])
    if sp is not None:
        sps_new.append(sp)
        valid_rows.append(idx)
df_clean = df_clean.loc[valid_rows].reset_index(drop=True)

sps_r1 = [prep_spectrum(r["flux"], r["flux_error"]) for _, r in r1_dw.iterrows()]

# -------------------------------------------------------------------------
# 1. CONTINUUM AUTOCORRELATION & NOISE CALIBRATION AUDIT!
# -------------------------------------------------------------------------
print("\n" + "-" * 95)
print("1. PIXEL-TO-PIXEL CONTINUUM AUTOCORRELATION & FORMAL ERROR AUDIT (CRITICAL!!)")
print("-" * 95)
ac_mat = np.array([sp["ac"] for sp in sps_new])
ac_med = np.nanmedian(ac_mat, axis=0)
ac_iqr = np.nanpercentile(ac_mat, 75, axis=0) - np.nanpercentile(ac_mat, 25, axis=0)
# Bartlett effective noise-variance inflation factor for summed residuals: f_corr = 1 + 2 * sum_{k=1..K} rho_k (positive lags)
f_corr_twins = 1.0 + 2.0 * np.sum(np.maximum(ac_med[:4], 0.0))
f_corr_targ = 1.0 + 2.0 * np.sum(np.maximum(np.array(sp_targ["ac"][:4]), 0.0))
print(f"  Target continuum autocorrelation lags 1..6: {[round(x, 3) for x in sp_targ['ac']]} -> Bartlett f_corr = {f_corr_targ:.2f}")
print(f"  {len(sps_new)} Faint Twins median autocorr lags 1..6: {[round(x, 3) for x in ac_med]} (IQR {[round(x, 3) for x in ac_iqr]}) -> Bartlett f_corr = {f_corr_twins:.2f}")
print(f"  Target continuum chi2/dof: formal_err = {sp_targ['cont_rchi2_form']:.3f}, R1_err = {sp_targ['cont_rchi2_r1']:.3f}")
print(f"  Faint Twins median continuum chi2/dof: formal_err = {np.median([s['cont_rchi2_form'] for s in sps_new]):.3f}, R1_err = {np.median([s['cont_rchi2_r1'] for s in sps_new]):.3f}")
print(f"  Target emp_SNR = {sp_targ['emp_snr']:.2f}, formal_SNR = {sp_targ['formal_snr']:.2f}")
print(f"  Sample A median emp_SNR = {np.median([s['emp_snr'] for i, s in enumerate(sps_new) if df_clean['in_sample_A'].iloc[i]]):.2f}, formal_SNR = {np.median([s['formal_snr'] for i, s in enumerate(sps_new) if df_clean['in_sample_A'].iloc[i]]):.2f}")

# -------------------------------------------------------------------------
# 2. BUILD ULTRA-HIGH-S/N MASTER G8V/K0V DWARF TEMPLATE (SAMPLE A CLEAN LOW-OUTLIER!)
# -------------------------------------------------------------------------
# Use Sample A stars with rv_single_outlier_probability < 0.25 for the master template (pure, unbroadened, well-centered dwarfs!)
tpl_mask = (df_clean["in_sample_A"].values) & (df_clean["rv_single_outlier_probability"].fillna(1.0).values < 0.25)
if tpl_mask.sum() < 30:
    tpl_mask = df_clean["in_sample_A"].values

tpl_idx = np.where(tpl_mask)[0]
F_mat = np.array([sps_new[i]["fn"] for i in tpl_idx])
W_mat = np.array([np.where(sps_new[i]["ok"], 1.0 / np.maximum(sps_new[i]["ef"]**2, 1e-4), 0.0) for i in tpl_idx])
W_sum_all = np.sum(W_mat, axis=0)
WF_sum_all = np.sum(W_mat * np.nan_to_num(F_mat), axis=0)
F_master = WF_sum_all / W_sum_all
E_master = 1.0 / np.sqrt(W_sum_all)
sp_master = prep_spectrum(F_master, E_master)
print(f"\nBuilt Ultra-High-S/N Master G8V/K0V Template from N = {len(tpl_idx)} strict faint Sample-A dwarfs: emp_SNR = {sp_master['emp_snr']:.1f}/pix!")

# Also build Round-1 26-dwarf master template for exact comparison!
F_r1_mat = np.array([s["fn"] for s in sps_r1])
W_r1_mat = np.array([np.where(s["ok"], 1.0 / np.maximum(s["ef"]**2, 1e-4), 0.0) for s in sps_r1])
F_r1_master = np.sum(W_r1_mat * np.nan_to_num(F_r1_mat), axis=0) / np.sum(W_r1_mat, axis=0)
# Check agreement between F_master (new 100+ faint dwarfs) and F_r1_master (Round-1 26 dwarfs)!
rms_tpl_diff = float(np.sqrt(np.mean((F_master[m_ca] - F_r1_master[m_ca])**2)))
print(f"  RMS difference in Ca II windows between New Master ({len(tpl_idx)} dwarfs) and Round-1 Master (26 dwarfs) = {rms_tpl_diff:.4f}")

# Precompute template bank for New Master AND Round-1 Master
bank_new, idx_ca = make_template_bank(F_master)
bank_r1, _ = make_template_bank(F_r1_master)

# Evaluate TARGET against BOTH templates (and both R1 err and formal err)!
t_res_new_r1err = eval_star_fast(sp_targ, bank_new, idx_ca, use_formal=False)
t_res_new_form = eval_star_fast(sp_targ, bank_new, idx_ca, use_formal=True)
t_res_r1_r1err = eval_star_fast(sp_targ, bank_r1, idx_ca, use_formal=False)

print("\nTARGET BROADENING METRICS (vs New Ultra-High-S/N Master Template vs Round-1 26-Dwarf Template):")
for lbl, r in [("New Master (R1 err)", t_res_new_r1err), ("New Master (formal err)", t_res_new_form), ("Round-1 Master (R1 err)", t_res_r1_r1err)]:
    print(f"  [{lbl:24s}]:")
    print(f"    dv=0  : dchi2={r['dchi2_dv0']:+6.2f} ({np.sqrt(max(0,r['dchi2_dv0'])):4.2f}sig) | sb={r['sb_dv0']:5.1f} km/s | no8542={r['dchi2_no8542_dv0']:+5.2f} | noworst={r['dchi2_noworst_dv0']:+5.2f} | jk3={r['dchi2_jk3_dv0']:+5.2f}")
    print(f"    free  : dchi2={r['dchi2_free']:+6.2f} ({np.sqrt(max(0,r['dchi2_free'])):4.2f}sig) | sb={r['sb_free']:5.1f} km/s | dv0={r['dv0_free']:+5.1f}, dv1={r['dv1_free']:+5.1f} | no8542={r['dchi2_no8542_free']:+5.2f} | noworst={r['dchi2_noworst_free']:+5.2f} | jk3={r['dchi2_jk3_free']:+5.2f}")
    print(f"    lines (dv=0 @40): 8498={r['dchi2_8498_at40']:+5.2f}, 8542={r['dchi2_8542_at40']:+5.2f}, 8662={r['dchi2_8662_at40']:+5.2f} | own free-dv: 8498={r['dchi2_8498_free']:+5.2f}(dv={r['dv0_8498']:+.0f}), 8542={r['dchi2_8542_free']:+5.2f}(dv={r['dv0_8542']:+.0f}), 8662={r['dchi2_8662_free']:+5.2f}(dv={r['dv0_8662']:+.0f})")

# -------------------------------------------------------------------------
# 3. RUN EXACT SAME BROADENING FIT ON EVERY SINGLE TWIN (LEAVE-ONE-OUT TEMPLATE!!)
# -------------------------------------------------------------------------
print("\n" + "-" * 95)
print("2. EVALUATING ALL STRICT FAINT TWINS (SAMPLES A & B) + ROUND-1 26 DWARFS (LEAVE-ONE-OUT!)")
print("-" * 95)

# Note: For any twin i in tpl_idx, subtracting its ~1% weight from F_master shifts F_master by <0.002 (<0.01 sigma),
# STILL let's do EXACT leave-one-out template subtraction for 100% rigor!
tpl_pos_map = {orig_i: k for k, orig_i in enumerate(tpl_idx)}

def eval_all_twins(sps_list, df_meta, use_formal=False, use_r1_master=False):
    rows = []
    for i, sp in enumerate(sps_list):
        if use_r1_master:
            # Leave-one-out on R1 26 dwarfs (much bigger 1/26 = 4% self-weight — MUST leave out!)
            w_i = np.where(sp["ok"], 1.0 / np.maximum(sp["ef"]**2, 1e-4), 0.0)
            F_loo = (np.sum(W_r1_mat * np.nan_to_num(F_r1_mat), axis=0) - w_i * np.nan_to_num(sp["fn"])) / np.maximum(np.sum(W_r1_mat, axis=0) - w_i, 1e-9)
            bk, _ = make_template_bank(F_loo)
        else:
            if i in tpl_pos_map:
                k = tpl_pos_map[i]
                F_loo = (WF_sum_all - W_mat[k] * np.nan_to_num(F_mat[k])) / np.maximum(W_sum_all - W_mat[k], 1e-9)
                bk, _ = make_template_bank(F_loo)
            else:
                bk = bank_new
        res = eval_star_fast(sp, bk, idx_ca, use_formal=use_formal)
        res["source_id"] = int(df_meta["source_id"].iloc[i])
        res["emp_snr"] = sp["emp_snr"]
        res["formal_snr"] = sp["formal_snr"]
        res["cont_rchi2_form"] = sp["cont_rchi2_form"]
        for c in ["in_sample_A", "in_sample_B", "grvs_mag", "rvs_spec_sig_to_noise", "rv_nb_transits",
                  "combined_transits", "radial_velocity_error", "rv_single_outlier_probability",
                  "bp_rp", "M_G", "ruwe", "rv_uwe", "rv_mean_ccf_max", "grvs_mag_std_dev", "phot_variable_flag"]:
            if c in df_meta.columns:
                res[c] = df_meta[c].iloc[i]
        rows.append(res)
    return pd.DataFrame(rows)

df_res_new_r1err = eval_all_twins(sps_new, df_clean, use_formal=False, use_r1_master=False)
df_res_new_form = eval_all_twins(sps_new, df_clean, use_formal=True, use_r1_master=False)
df_res_r1_loo = eval_all_twins(sps_r1, r1_dw, use_formal=False, use_r1_master=True)

df_res_new_r1err.to_csv(OUT / "faint_twins_broadening_results_r1err.csv", index=False)
df_res_new_form.to_csv(OUT / "faint_twins_broadening_results_formalerr.csv", index=False)
df_res_r1_loo.to_csv(OUT / "round1_26dwarfs_broadening_loo.csv", index=False)

def summarize_control_group(name, df_g, t_res):
    n = len(df_g)
    print(f"\n=== EMPIRICAL COMPARISON: TARGET vs [{name}] (N = {n}) ===")
    if n == 0:
        return {}
    metrics = [
        ("dchi2_free", "dchi2 (free dv, all 3 lines)"),
        ("dchi2_dv0", "dchi2 (fixed dv=0, all 3 lines)"),
        ("sb_free", "best sigma_extra (free dv, km/s)"),
        ("sb_dv0", "best sigma_extra (dv=0, km/s)"),
        ("dchi2_no8542_dv0", "dchi2 LEAVE-OUT 8542 (dv=0)"),
        ("dchi2_no8542_free", "dchi2 LEAVE-OUT 8542 (free dv)"),
        ("dchi2_noworst_dv0", "dchi2 DROP WORST LINE (dv=0)"),
        ("dchi2_noworst_free", "dchi2 DROP WORST LINE (free dv)"),
        ("dchi2_jk3_dv0", "dchi2 DROP TOP-3 PIX (dv=0)"),
        ("dchi2_jk3_free", "dchi2 DROP TOP-3 PIX (free dv)"),
        ("dchi2_8542_at40", "dchi2 Ca II 8542 alone (dv=0 @40)"),
        ("dchi2_8662_at40", "dchi2 Ca II 8662 alone (dv=0 @40)"),
    ]
    out_m = {"N": int(n)}
    for col, lbl in metrics:
        arr = df_g[col].dropna().values
        tv = float(t_res[col])
        n_ge = int(np.sum(arr >= tv))
        p_emp = n_ge / len(arr)
        p_lap = (n_ge + 1) / (len(arr) + 1)
        med = float(np.median(arr))
        p90 = float(np.percentile(arr, 90))
        p95 = float(np.percentile(arr, 95))
        mx = float(np.max(arr))
        print(f"  {lbl:34s}: TARG={tv:6.2f} | med={med:5.2f}, p90={p90:5.2f}, p95={p95:5.2f}, max={mx:6.2f} | exceed={n_ge:3d}/{len(arr):3d} (p_emp={p_emp:.4f}, p_lap={p_lap:.4f})")
        out_m[col] = {"target": tv, "med": med, "p90": p90, "p95": p95, "max": mx, "n_ge": n_ge, "n": int(len(arr)), "p_emp": p_emp, "p_lap": p_lap}
    # Also report joint criteria: dchi2_free >= target AND sb_free >= 20 km/s
    n_both = int(((df_g["dchi2_free"] >= t_res["dchi2_free"]) & (df_g["sb_free"] >= 20)).sum())
    print(f"  [ABS(dv0_free) check]: TARG |dv0|={abs(t_res['dv0_free']):.1f} km/s | Twin med={df_g['dv0_free'].abs().median():.1f}, p90={df_g['dv0_free'].abs().quantile(0.90):.1f}, max={df_g['dv0_free'].abs().max():.1f} | exceed={(df_g['dv0_free'].abs() >= abs(t_res['dv0_free'])).sum()}/{n}")
    return out_m

summary_groups = {}
sub_A = df_res_new_r1err[df_res_new_r1err["in_sample_A"]]
sub_A_lowout = sub_A[sub_A["rv_single_outlier_probability"].fillna(0) < 0.20]
sub_B = df_res_new_r1err[df_res_new_r1err["in_sample_B"]]
sub_A_form = df_res_new_form[df_res_new_form["in_sample_A"]]
sub_B_form = df_res_new_form[df_res_new_form["in_sample_B"]]

summary_groups["SampleA_StrictFaint_R1err"] = summarize_control_group("Sample A: Strict Faint-S/N Twins (R1 err)", sub_A, t_res_new_r1err)
summary_groups["SampleA_LowOutlier_R1err"] = summarize_control_group("Sample A Low-Outlier (<0.20) Twins (R1 err)", sub_A_lowout, t_res_new_r1err)
summary_groups["SampleB_HighOutlier_R1err"] = summarize_control_group("Sample B: High rv_single_outlier_prob >= 0.50 Twins (R1 err)", sub_B, t_res_new_r1err)
summary_groups["SampleA_StrictFaint_FormalErr"] = summarize_control_group("Sample A: Strict Faint-S/N Twins (RAW Formal Err)", sub_A_form, t_res_new_form)
summary_groups["SampleB_HighOutlier_FormalErr"] = summarize_control_group("Sample B: High Outlier-Prob Twins (RAW Formal Err)", sub_B_form, t_res_new_form)
summary_groups["Round1_26Dwarfs_LOO_R1err"] = summarize_control_group("Round-1 26 Dwarfs (Exact Leave-One-Out, R1 err)", df_res_r1_loo, t_res_r1_r1err)

# Print TOP 15 highest-dchi2 faint twins in Sample A and Sample B so we can inspect them!
print("\n--- TOP 15 HIGHEST dchi2_free TWINS IN SAMPLE A + B ---")
top_tw = df_res_new_r1err.sort_values("dchi2_free", ascending=False).head(15)
cols_top = ["source_id", "in_sample_A", "in_sample_B", "emp_snr", "grvs_mag", "rv_nb_transits", "radial_velocity_error", "rv_single_outlier_probability", "dchi2_free", "sb_free", "dv0_free", "dchi2_dv0", "dchi2_no8542_dv0", "dchi2_noworst_dv0"]
print(top_tw[[c for c in cols_top if c in top_tw.columns]].to_string(index=False))

# Check whether dchi2 correlates with outlier_prob, emp_snr, rv_nb_transits, rv_err, or grvs_mag_std_dev!
print("\n--- CORRELATION AUDIT: WHAT DRIVES HIGH dchi2 IN FAINT GAIA DR4 RVS TWINS? ---")
for col in ["rv_single_outlier_probability", "emp_snr", "grvs_mag", "rv_nb_transits", "radial_velocity_error", "grvs_mag_std_dev", "rv_uwe", "rv_mean_ccf_max", "ruwe", "bp_rp"]:
    if col in df_res_new_r1err.columns:
        valid = df_res_new_r1err[[col, "dchi2_free", "dchi2_dv0"]].dropna()
        if len(valid) > 15 and valid[col].nunique() > 3:
            r1, p1 = stats.spearmanr(valid[col], valid["dchi2_free"])
            r2, p2 = stats.spearmanr(valid[col], valid["dchi2_dv0"])
            print(f"  {col:30s} (N={len(valid):3d}): vs dchi2_free rho={r1:+.3f} (p={p1:.3e}) | vs dchi2_dv0 rho={r2:+.3f} (p={p2:.3e})")

# Mann-Whitney U test: Sample B (high outlier_prob >= 0.5) vs Sample A low-outlier (< 0.2)!
if len(sub_B) >= 10 and len(sub_A_lowout) >= 10:
    u_f, pu_f = stats.mannwhitneyu(sub_B["dchi2_free"], sub_A_lowout["dchi2_free"], alternative="greater")
    u_0, pu_0 = stats.mannwhitneyu(sub_B["dchi2_dv0"], sub_A_lowout["dchi2_dv0"], alternative="greater")
    u_dv, pu_dv = stats.mannwhitneyu(sub_B["dv0_free"].abs(), sub_A_lowout["dv0_free"].abs(), alternative="greater")
    print(f"\n  Sample B (outlier>=0.5, N={len(sub_B)}) vs Sample A (outlier<0.2, N={len(sub_A_lowout)}) Mann-Whitney U (B > A):")
    print(f"    dchi2_free: med_B={sub_B['dchi2_free'].median():.2f} vs med_A={sub_A_lowout['dchi2_free'].median():.2f} (p={pu_f:.4f})")
    print(f"    dchi2_dv0 : med_B={sub_B['dchi2_dv0'].median():.2f} vs med_A={sub_A_lowout['dchi2_dv0'].median():.2f} (p={pu_0:.4f})")
    print(f"    |dv0_free|: med_B={sub_B['dv0_free'].abs().median():.1f} vs med_A={sub_A_lowout['dv0_free'].abs().median():.1f} km/s (p={pu_dv:.4f})")

# -------------------------------------------------------------------------
# 4. 5,000-TRIAL CORRELATED vs WHITE NOISE MONTE CARLO!
# -------------------------------------------------------------------------
print("\n" + "-" * 95)
print("3. 5,000-TRIAL CORRELATED vs WHITE NOISE MONTE CARLO (EXACT MEASURED RVS AUTOCORRELATION!)")
print("-" * 95)

# Match exact empirical lag-1, lag-2 autocorrelation of the faint twins by convolving white noise with a Gaussian kernel!
# For white noise convolved with Gaussian of width sigma_k pixels, autocorr(lag) = exp(-lag^2 / (4 * sigma_k^2))!
# Check what sigma_k reproduces ac_med[0] (lag 1):
rho1 = float(np.clip(ac_med[0], 0.01, 0.95))
sig_k = float(np.sqrt(-1.0 / (4.0 * np.log(rho1)))) if rho1 > 0.05 else 0.0
print(f"  Empirical faint-twin lag-1 autocorr = {rho1:.3f} -> Gaussian correlation kernel sigma_k = {sig_k:.2f} pix (expected lag-2 = {np.exp(-4/(4*sig_k**2)) if sig_k>0 else 0:.3f} vs observed {ac_med[1]:.3f})")

rng = np.random.default_rng(2026)
N_MC = 5000
et_ca = sp_targ["er1"][idx_ca]
w_ca = 1.0 / (et_ca**2)
idv0 = int(np.argmin(np.abs(DV_GRID - 0.0)))
# Wait: scale the noise amplitude to match the target's empirical continuum MAD (cmad = 0.234) so continuum variance matches target!
sig_emp = sp_targ["cmad"]

# Run 3 MC scenarios:
# (a) Uncorrelated white noise (sigma = et_ca), dv_true = 0
# (b) Empirically correlated noise (kernel sig_k, scaled to std = sig_emp), dv_true = 0
# (c) Empirically correlated noise + Gaia RV shift error dv_true ~ N(0, 4.9 km/s)
mc_summary = {}
for mc_name, corr_sig, dv_jit in [
    ("White_Noise_dv0", 0.0, 0.0),
    ("Correlated_Noise_dv0", sig_k, 0.0),
    ("Correlated_Noise_dv4p9", sig_k, 4.89),
    ("Correlated_Noise_dv15", sig_k, 15.0),
]:
    dc_free_arr = np.zeros(N_MC)
    dc_dv0_arr = np.zeros(N_MC)
    sb_free_arr = np.zeros(N_MC)
    # Generate noise on full 961-pixel array, filter if corr_sig > 0, rescale to target continuum std!
    raw_n = rng.normal(0.0, 1.0, size=(N_MC, len(wl)))
    if corr_sig > 0.0:
        filt_n = gaussian_filter1d(raw_n, sigma=corr_sig, axis=1)
        filt_n *= (sig_emp / np.std(filt_n))
    else:
        filt_n = raw_n * sig_emp
    dvs_true = rng.normal(0.0, dv_jit, size=N_MC) if dv_jit > 0 else np.zeros(N_MC)
    # Batch evaluate on bank_new
    for j in range(N_MC):
        if dv_jit > 0:
            base_s = np.interp(wl[idx_ca], wl * (1.0 + dvs_true[j] / C_KMS), F_master)
        else:
            base_s = F_master[idx_ca]
        fn_sim = base_s + filt_n[j, idx_ca]
        # Fast chi2 vs bank_new
        diff = fn_sim[None, None, :] - bank_new
        c2 = np.sum((diff ** 2) * w_ca[None, None, :], axis=2)
        c0_0 = c2[0, idv0]
        c1_0 = np.min(c2[:, idv0])
        dc_dv0_arr[j] = c0_0 - c1_0
        c0_f = np.min(c2[0, :])
        flat_b = int(np.argmin(c2))
        isb_b, _ = divmod(flat_b, len(DV_GRID))
        dc_free_arr[j] = c0_f - c2.flat[flat_b]
        sb_free_arr[j] = SB_GRID[isb_b]
    pf_free = float(np.mean(dc_free_arr >= t_res_new_r1err["dchi2_free"]))
    pf_dv0 = float(np.mean(dc_dv0_arr >= t_res_new_r1err["dchi2_dv0"]))
    mc_summary[mc_name] = {
        "dchi2_free_med": float(np.median(dc_free_arr)), "dchi2_free_p95": float(np.percentile(dc_free_arr, 95)),
        "dchi2_free_p99": float(np.percentile(dc_free_arr, 99)), "p_ge_targ_free": pf_free,
        "dchi2_dv0_med": float(np.median(dc_dv0_arr)), "dchi2_dv0_p95": float(np.percentile(dc_dv0_arr, 95)),
        "dchi2_dv0_p99": float(np.percentile(dc_dv0_arr, 99)), "p_ge_targ_dv0": pf_dv0,
    }
    print(f"  [{mc_name:24s}]: free-dv med={np.median(dc_free_arr):4.2f}, p95={np.percentile(dc_free_arr,95):5.2f}, p99={np.percentile(dc_free_arr,99):5.2f}, P(>={t_res_new_r1err['dchi2_free']:.2f})={pf_free:.5f} | dv=0 med={np.median(dc_dv0_arr):4.2f}, p95={np.percentile(dc_dv0_arr,95):5.2f}, p99={np.percentile(dc_dv0_arr,99):5.2f}, P(>={t_res_new_r1err['dchi2_dv0']:.2f})={pf_dv0:.5f}")

# Save complete JSON summary
out_s3 = {
    "autocorrelation": {
        "target_lags_1_6": sp_targ["ac"], "target_bartlett_fcorr": f_corr_targ,
        "twins_median_lags_1_6": [float(x) for x in ac_med], "twins_bartlett_fcorr": float(f_corr_twins),
        "gaussian_kernel_sigma_pix": sig_k,
    },
    "target_metrics": {
        "vs_new_master_r1err": t_res_new_r1err,
        "vs_new_master_formalerr": t_res_new_form,
        "vs_round1_master_r1err": t_res_r1_r1err,
    },
    "control_groups": summary_groups,
    "monte_carlo_5000": mc_summary,
}
(OUT / "step3_faint_twin_broadening_audit.json").write_text(json.dumps(out_s3, indent=2))
print("\nSaved step3_faint_twin_broadening_audit.json!")
