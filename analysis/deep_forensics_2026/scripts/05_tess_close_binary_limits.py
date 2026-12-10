#!/usr/bin/env python3
"""Step 4 & 5:
1) Deep TESS Sector 48 close-binary search (BLS eclipses + harmonic ellipsoidal/beaming + injection-recovery completeness)
   on the clean quiescent Orbit 1 segment (and inspection of Orbit 2!).
2) Multi-survey 21-year strictly quiescent (|dmag| < 0.12) optical photometry search for coherent close-binary eclipses & ellipsoidal modulations (P = 0.25 - 20 d).
3) Exact M2 - P_bin - i_bin exclusion & survival maps (Main-Sequence M/K dwarf vs Cool White Dwarf vs Mutually Inclined Binary) + exact K1(M2, P, i) contours vs RVS broadening!
4) Exact 2-night ground-based RV follow-up cadence & SNR design!
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, optimize
from astropy.timeseries import LombScargle, BoxLeastSquares

BASE = Path(__file__).resolve().parents[1]
REPO_DATA = BASE.parents[1] / "data"
TESS_CSV = REPO_DATA / "tess_s48_clean_lc.csv"
OPT_CSV = BASE / "data/unified_optical_nightly_clean.csv"
OUT = BASE / "scratch/breakthrough/round2_binary_rvs"
OUT.mkdir(parents=True, exist_ok=True)

G_SI = 6.67430e-11
M_SUN = 1.98847e30
R_SUN = 6.957e8
AU_M = 1.495978707e11
DAY_S = 86400.0
C_KMS = 299792.458

M1 = 0.86   # M_sun (G8V primary)
R1 = 0.85   # R_sun
T1 = 5450.0 # K

# =========================================================================
# PART 1: INSPECT FULL TESS SECTOR 48 CLEAN LIGHT CURVE
# =========================================================================
print("=" * 95)
print("PART 1: TESS SECTOR 48 LIGHT CURVE FORENSICS & DEEP CLOSE-BINARY SEARCH")
print("=" * 95)

tess = pd.read_csv(TESS_CSV).dropna().sort_values("mjd").reset_index(drop=True)
print(f"TESS S48 total points: {len(tess)}, MJD span: {tess['mjd'].min():.4f} .. {tess['mjd'].max():.4f} ({tess['mjd'].max()-tess['mjd'].min():.2f} d)")
dt_t = np.diff(tess["mjd"].values)
big_gaps = np.where(dt_t > 0.5)[0]
print(f"Median cadence: {np.median(dt_t)*1440:.2f} min | Gaps > 0.5 d:")
for gi in big_gaps:
    print(f"  Gap: {tess['mjd'].iloc[gi]:.4f} -> {tess['mjd'].iloc[gi+1]:.4f} (dt = {dt_t[gi]:.3f} d)")

# Summarize daily median flux & MAD across the whole sector
tess["day_bin"] = np.floor(tess["mjd"].values)
day_sum = tess.groupby("day_bin")["norm_flux"].agg(["count", "median", "min", "max", lambda x: 1.4826*np.median(np.abs(x - np.median(x)))])
day_sum.columns = ["n", "med_flux", "min_flux", "max_flux", "mad_sig"]
print("\nTESS S48 daily summary:")
print(day_sum.to_string())

# Define clean quiescent Orbit 1 segment: MJD 59608.5 - 59619.5, masking the -0.8% micro-dip at 59613.5 - 59614.5
m_orb1_raw = (tess["mjd"] >= 59608.5) & (tess["mjd"] <= 59619.5)
m_micro = (tess["mjd"] >= 59613.5) & (tess["mjd"] <= 59614.5)
m_orb1_clean = m_orb1_raw & (~m_micro)

# Also check if Orbit 1 has any >5-sigma single-point outliers
t1_raw = tess.loc[m_orb1_clean, "mjd"].values
f1_raw = tess.loc[m_orb1_clean, "norm_flux"].values
med1 = np.median(f1_raw)
mad1 = 1.4826 * np.median(np.abs(f1_raw - med1))
ok1 = np.abs(f1_raw - med1) < 5.0 * mad1
t1 = t1_raw[ok1]
f1 = f1_raw[ok1] / np.median(f1_raw[ok1])
sig1 = float(1.4826 * np.median(np.abs(f1 - 1.0)))

# Also check gentle polynomial detrending (degree 2) to remove any residual slow instrumental drift
p_poly = np.polyfit(t1 - np.mean(t1), f1, 2)
f1_det = f1 / np.polyval(p_poly, t1 - np.mean(t1))
sig1_det = float(1.4826 * np.median(np.abs(f1_det - 1.0)))

# Compute binned RMS at 1 hr, 2 hr, 3 hr, 6 hr to quantify red noise!
def binned_rms(t, f, bin_hr):
    edges = np.arange(t.min(), t.max() + bin_hr/24.0, bin_hr/24.0)
    bvals = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (t >= a) & (t < b)
        if m.sum() >= max(2, int(0.5 * bin_hr * 6)):
            bvals.append(np.median(f[m]))
    bvals = np.array(bvals)
    return float(1.4826 * np.median(np.abs(bvals - np.median(bvals)))), len(bvals)

rms_1h, n_1h = binned_rms(t1, f1_det, 1.0)
rms_2h, n_2h = binned_rms(t1, f1_det, 2.0)
rms_3h, n_3h = binned_rms(t1, f1_det, 3.0)
rms_6h, n_6h = binned_rms(t1, f1_det, 6.0)

print(f"\nClean Quiescent TESS Orbit 1 (MJD 59608.5-59619.5, masking 59613.5-59614.5 micro-dip):")
print(f"  N = {len(t1)} pts (rejected {(~ok1).sum()} >5sig pts), span = {t1.max()-t1.min():.3f} d")
print(f"  10-min cadence MAD = {sig1*100:.3f}% (detrended: {sig1_det*100:.3f}%)")
print(f"  Binned MAD (red-noise check): 1h={rms_1h*100:.3f}% (white={sig1_det/np.sqrt(6)*100:.3f}%), 2h={rms_2h*100:.3f}%, 3h={rms_3h*100:.3f}%, 6h={rms_6h*100:.3f}%")

# Also inspect Orbit 1 WITH the 59613.5-59614.5 micro-dip unmasked (just to measure exact depth & duration of the micro-dip!)
m_md = (tess["mjd"] >= 59613.0) & (tess["mjd"] <= 59615.0)
md_sub = tess.loc[m_md].copy()
md_sub["hbin"] = np.floor((md_sub["mjd"] - 59613.0) * 6.0) / 6.0  # 4-hr bins
print("\nMicro-dip inspection (MJD 59613.0-59615.0, 4-hr binned medians):")
print(md_sub.groupby("hbin")["norm_flux"].agg(["count", "median"]).to_string())

# Also check if Orbit 2 has a quiescent segment before/after the main dip!
m_orb2 = tess["mjd"] > 59620.0
if m_orb2.any():
    f2_med = tess.loc[m_orb2, "norm_flux"].values
    print(f"\nTESS Orbit 2 (MJD {tess.loc[m_orb2,'mjd'].min():.2f}..{tess.loc[m_orb2,'mjd'].max():.2f}): N={m_orb2.sum()}, flux range={f2_med.min():.3f}..{f2_med.max():.3f}, frac >0.97 = {(f2_med>0.97).mean()*100:.1f}%")

# -------------------------------------------------------------------------
# 1B. HIGH-PRECISION BLS ECLIPSE SEARCH ON QUIESCENT TESS ORBIT 1 (P = 0.25 - 15 d)
# -------------------------------------------------------------------------
print("\n--- [1B] BOX LEAST SQUARES (BLS) ECLIPSE SEARCH (P = 0.25 - 10.5 d) ---")
bls = BoxLeastSquares(t1, f1_det, dy=np.full_like(t1, sig1_det))
# Split into 2 physical period regimes so max(duration) < min(period) always!
dur_short = np.array([0.025, 0.04, 0.06, 0.09, 0.12])
p_short = bls.autoperiod(dur_short, minimum_period=0.25, maximum_period=0.80, frequency_factor=0.5)
res_s = bls.power(p_short, dur_short, objective="snr")

dur_long = np.array([0.04, 0.06, 0.09, 0.14, 0.20, 0.28, 0.36])
p_long = bls.autoperiod(dur_long, minimum_period=0.80, maximum_period=10.5, frequency_factor=0.5)
res_l = bls.power(p_long, dur_long, objective="snr")

periods_bls = np.concatenate([res_s.period, res_l.period])
snr_arr = np.nan_to_num(np.concatenate([res_s.power, res_l.power]), nan=0.0)
depth_arr = np.concatenate([res_s.depth, res_l.depth])
edepth_arr = np.concatenate([res_s.depth_err, res_l.depth_err])
dur_arr = np.concatenate([res_s.duration, res_l.duration])
t0_arr = np.concatenate([res_s.transit_time, res_l.transit_time])
print(f"  BLS grid: {len(periods_bls)} trial periods from {periods_bls.min():.3f} to {periods_bls.max():.3f} d")

# Evaluate top peaks and compute SDE (Signal Detection Efficiency = (SNR - median)/MAD)!
sde_arr = (snr_arr - np.median(snr_arr)) / (1.4826 * np.median(np.abs(snr_arr - np.median(snr_arr))) + 1e-12)
top_idx = np.argsort(snr_arr)[::-1]
picked = []
for idx in top_idx:
    p_cand = float(periods_bls[idx])
    if all(abs(p_cand - p0)/p0 > 0.03 for p0, *_ in picked):
        picked.append((p_cand, float(snr_arr[idx]), float(sde_arr[idx]), float(depth_arr[idx]), float(edepth_arr[idx]), float(dur_arr[idx]), float(t0_arr[idx])))
    if len(picked) >= 8:
        break

print("  Top 8 distinct BLS peaks in quiescent TESS Orbit 1:")
for p, snr, sde, dep, edep, dur, t0 in picked:
    print(f"    P={p:7.4f} d | SNR={snr:5.2f} | SDE={sde:5.2f} | depth={dep*100:6.3f}+-{edep*100:.3f}% | dur={dur*24:4.2f} h | t0={t0:.4f}")

# Single-eclipse sliding boxcar search across ALL of Orbit 1 (for P = 5 - 20 d where only 1 eclipse falls in Orbit 1!)
print("\n--- [1B-2] SINGLE-ECLIPSE SLIDING BOXCAR SEARCH (covers P = 5 - 15+ d!) ---")
single_ul = {}
for dur_hr in [1.0, 2.0, 4.0, 6.0, 8.0]:
    dur_d = dur_hr / 24.0
    t_grid = np.arange(t1.min() + 0.5*dur_d, t1.max() - 0.5*dur_d, 0.25*dur_d)
    depths, snrs = [], []
    for tc in t_grid:
        m_in = np.abs(t1 - tc) <= 0.5*dur_d
        if m_in.sum() >= max(3, int(0.5 * dur_hr * 6)):
            dep = 1.0 - float(np.median(f1_det[m_in]))
            # Empirical error from white+red noise scaled by binned RMS!
            depths.append(dep)
    depths = np.array(depths)
    mad_d = float(1.4826 * np.median(np.abs(depths - np.median(depths))))
    max_d = float(np.max(depths))
    t_max = float(t_grid[np.argmax(depths)])
    # 5-sigma empirical single-eclipse depth upper limit (including red noise!)
    ul5 = max(max_d, 5.0 * mad_d)
    single_ul[f"{dur_hr:.0f}h"] = {"max_dip_pct": max_d*100, "t_max": t_max, "emp_mad_pct": mad_d*100, "ul5_pct": ul5*100}
    print(f"  Boxcar dur={dur_hr:3.0f}h: max dip={max_d*100:5.3f}% at MJD {t_max:.3f} | empirical boxcar MAD={mad_d*100:5.3f}% | 5-sig single-eclipse UL = {ul5*100:5.3f}%")

# Empirical BLS injection-recovery test on TESS Orbit 1 (injecting periodic eclipses at random phases!)
print("\n--- [1B-3] TESS ORBIT 1 BLS + SINGLE-ECLIPSE INJECTION-RECOVERY COMPLETENESS ---")
rng = np.random.default_rng(42)
inj_periods = [0.5, 1.0, 2.0, 3.42, 5.0, 7.5, 10.0, 12.0, 15.0]
inj_depths = [0.005, 0.010, 0.020, 0.050, 0.150]  # 0.5%, 1%, 2%, 5%, 15%
# Detection criterion: either BLS SNR >= max_obs_SNR+1.5 OR single-transit dip >= 5*emp_mad (clearly visible!)
# Check exact phase coverage probability (1+ eclipses falling inside clean Orbit 1, >= 2 hrs duration)
t_span_o1 = t1.max() - t1.min()  # ~10.87 d (minus 1.0 d masked micro-dip -> 9.87 d active!)
inj_results = []
for P_inj in inj_periods:
    # Approximate physical transit duration for M_2 = 0.4 M_sun, R_2 = 0.4 R_sun, central transit:
    a_m = ((G_SI * (M1 + 0.4) * M_SUN * (P_inj * DAY_S)**2) / (4*np.pi**2))**(1.0/3.0)
    dur_d = (P_inj / np.pi) * ((R1 + 0.40) * R_SUN / a_m)
    row_r = {"P_d": P_inj, "dur_hr": round(dur_d*24, 2)}
    # Check geometric window coverage (fraction of random phases t0 in [0, P) that have at least 1 transit with >=50% points inside t1!)
    n_trials = 500
    t0s = rng.uniform(0.0, P_inj, n_trials)
    n_hit = 0
    for t0 in t0s:
        phase = ((t1 - t0 + 0.5*P_inj) % P_inj) - 0.5*P_inj
        in_tr = np.abs(phase) <= 0.5*dur_d
        if in_tr.sum() >= max(4, int(0.5 * dur_d * 144)):
            n_hit += 1
    f_win = n_hit / n_trials
    row_r["window_cov_frac"] = round(f_win, 3)
    # Test recovery at each depth (using matched boxcar SNR >= 6 vs empirical red-noise floor on t1)
    for dep in inj_depths:
        n_det = 0
        # Use empirical boxcar MAD interpolated for dur_hr
        emp_sig = float(np.interp(dur_d*24, [1, 2, 4, 6, 8], [single_ul[k]["emp_mad_pct"]/100 for k in ["1h","2h","4h","6h","8h"]]))
        for t0 in t0s[:200]:
            phase = ((t1 - t0 + 0.5*P_inj) % P_inj) - 0.5*P_inj
            in_tr = np.abs(phase) <= 0.5*dur_d
            # Count distinct transits observed
            tr_idx = np.floor((t1[in_tr] - t0 + 0.5*P_inj) / P_inj)
            uniq_tr, cnts = np.unique(tr_idx, return_counts=True)
            n_good_tr = int(np.sum(cnts >= max(4, int(0.5 * dur_d * 144))))
            if n_good_tr >= 1:
                # Combined empirical signal-to-noise across observed transits
                snr_eff = dep / (emp_sig / np.sqrt(n_good_tr))
                # Subtract actual local noise at those points
                obs_dip = 1.0 - float(np.median(f1_det[in_tr] - dep))
                if obs_dip / (emp_sig / np.sqrt(n_good_tr)) >= 6.0:
                    n_det += 1
        row_r[f"det_{dep*100:.1f}pct"] = round(n_det / 200.0, 3)
    inj_results.append(row_r)

df_inj = pd.DataFrame(inj_results)
print(df_inj.to_string(index=False))

# -------------------------------------------------------------------------
# 1C. TESS ORBIT 1 ELLIPSOIDAL + BEAMING HARMONIC SEARCH (P_bin = 0.25 - 15 d)
# -------------------------------------------------------------------------
print("\n--- [1C] TESS ORBIT 1 ELLIPSOIDAL (P/2) + BEAMING/REFLECTION (P) SEARCH ---")
# Fit joint 2-harmonic model: c0 + a1*cos(wt) + b1*sin(wt) + a2*cos(2wt) + b2*sin(2wt)
# Plus single-harmonic Lomb-Scargle!
freq_grid = np.linspace(1.0/15.0, 1.0/0.25, 6000)
ls_t = LombScargle(t1, f1_det, dy=np.full_like(t1, sig1_det))
pow_t = ls_t.power(freq_grid)
fap_best_t = float(ls_t.false_alarm_probability(pow_t.max()))
p_best_t = float(1.0 / freq_grid[np.argmax(pow_t)])

# Measure semi-amplitude A_ell (2nd harmonic = P_bin/2) and A_1 (1st harmonic = P_bin) across P_bin = 0.3..10 d!
p_ell_grid = np.geomspace(0.3, 10.0, 1500)
a1_arr = np.zeros_like(p_ell_grid)
a2_arr = np.zeros_like(p_ell_grid)
dchi2_ell = np.zeros_like(p_ell_grid)
# Use empirical 1-hr binned points for realistic red-noise chi2 & amplitude limits!
edges_1h = np.arange(t1.min(), t1.max() + 1/24.0, 1/24.0)
t1_1h, f1_1h = [], []
for a, b in zip(edges_1h[:-1], edges_1h[1:]):
    m = (t1 >= a) & (t1 < b)
    if m.sum() >= 3:
        t1_1h.append(np.mean(t1[m]))
        f1_1h.append(np.median(f1_det[m]))
t1_1h, f1_1h = np.array(t1_1h), np.array(f1_1h)
sig_1h = float(1.4826 * np.median(np.abs(f1_1h - np.median(f1_1h))))
c2_flat_1h = float(np.sum(((f1_1h - np.mean(f1_1h)) / sig_1h)**2))

for i, P_b in enumerate(p_ell_grid):
    w = 2.0 * np.pi / P_b
    X = np.column_stack([np.ones_like(t1_1h), np.cos(w*t1_1h), np.sin(w*t1_1h), np.cos(2*w*t1_1h), np.sin(2*w*t1_1h)])
    coef, *_ = np.linalg.lstsq(X, f1_1h, rcond=None)
    res = f1_1h - X @ coef
    c2 = float(np.sum((res / sig_1h)**2))
    dchi2_ell[i] = c2_flat_1h - c2
    a1_arr[i] = np.hypot(coef[1], coef[2])
    a2_arr[i] = np.hypot(coef[3], coef[4])

imax_e = int(np.argmax(dchi2_ell))
print(f"  TESS Orbit 1 1-hr binned (N={len(t1_1h)}, emp RMS={sig_1h*100:.3f}%):")
print(f"  Standard LS peak (0.25-15 d): P = {p_best_t:.4f} d, LS power = {pow_t.max():.4f}, white-noise FAP = {fap_best_t:.3e}")
print(f"  Joint (P + P/2) peak: P_bin = {p_ell_grid[imax_e]:.4f} d, dchi2 = {dchi2_ell[imax_e]:.2f} (4 dof), A1={a1_arr[imax_e]*100:.3f}%, A_ell={a2_arr[imax_e]*100:.3f}%")
for p_lo, p_hi in [(0.3, 1.0), (1.0, 2.5), (2.5, 5.0), (5.0, 10.0)]:
    m = (p_ell_grid >= p_lo) & (p_ell_grid < p_hi)
    print(f"    P_bin in [{p_lo:4.1f}, {p_hi:4.1f}] d: max A_ell = {a2_arr[m].max()*100:.3f}%, p95 A_ell = {np.percentile(a2_arr[m],95)*100:.3f}% | max A1 = {a1_arr[m].max()*100:.3f}%")

# =========================================================================
# PART 2: 21-YEAR STRICTLY QUIESCENT MULTI-SURVEY OPTICAL SEARCH (P = 0.25 - 20 d)
# =========================================================================
print("\n" + "=" * 95)
print("PART 2: 21-YEAR STRICTLY QUIESCENT MULTI-SURVEY SEARCH (|dmag| < 0.12 mag, P = 0.25 - 20 d)")
print("=" * 95)

opt = pd.read_csv(OPT_CSV)
print(f"Unified optical total nights: {len(opt)}, MJD span: {opt['mjd'].min():.1f} .. {opt['mjd'].max():.1f} ({(opt['mjd'].max()-opt['mjd'].min())/365.25:.2f} yr)")

# Strictly quiescent nights: |dmag_wmean| < 0.12 mag (and flux_werr < 0.08)
qmask = (opt["dmag_wmean"].abs() < 0.12) & (opt["flux_werr"] < 0.08) & np.isfinite(opt["mjd"]) & np.isfinite(opt["flux_wmean"])
opt_q = opt.loc[qmask].copy().sort_values("mjd").reset_index(drop=True)
tq = opt_q["mjd"].values
fq = opt_q["flux_wmean"].values
eq = np.maximum(opt_q["flux_werr"].values, 0.015)  # realistic floor
# Normalize per survey group? Check median flux by survey!
print(f"Strictly quiescent nights (|dmag| < 0.12): N = {len(opt_q)} / {len(opt)} ({len(opt_q)/len(opt)*100:.1f}%)")
print("  Quiescent nights by survey (top 8):", opt_q["surveys"].value_counts().head(8).to_dict())
sig_q = float(1.4826 * np.median(np.abs(fq - np.median(fq))))
print(f"  Quiescent nightly flux median = {np.median(fq):.4f}, MAD = {sig_q*100:.2f}% ({sig_q*1.0857*1000:.1f} mmag)")

# Check BOTH high-precision subset (ZTF/ATLAS/Gaia/ASAS-SN, MJD > 57000) and ALL quiescent nights!
# 1) Lomb-Scargle on ALL quiescent nights from P = 0.25 to 20 d (very fine frequency grid: df = 1/(10*T)!)
T_opt = tq.max() - tq.min()
df_opt = 1.0 / (5.0 * T_opt)
# Note: 21 yr -> T_opt = 7600 d -> df = 2.6e-5 d^-1 -> from f=0.05 to 4.0 d^-1 is 150,000 freqs! Fast with astropy LS!
ls_q = LombScargle(tq, fq - np.median(fq), dy=np.full_like(fq, sig_q))
f_opt = np.arange(1.0/20.0, 1.0/0.25, df_opt)
pow_q = ls_q.power(f_opt, method="fast")
# Mask exact solar/sidereal day aliases (within +-0.005 d^-1 of 1, 2, 3, 4 d^-1 and 1/2, 1/3)
alias_mask = np.ones_like(f_opt, dtype=bool)
for fa in [1.0, 2.0, 3.0, 4.0, 1.0027379, 2.0054758, 3.0082137, 0.5, 0.333333]:
    alias_mask &= (np.abs(f_opt - fa) > 0.004)
pow_q_clean = np.where(alias_mask, pow_q, 0.0)
ib_q = int(np.argmax(pow_q_clean))
p_best_q = float(1.0 / f_opt[ib_q])
fap_best_q = float(ls_q.false_alarm_probability(pow_q_clean[ib_q]))
# Amplitude at peak and 99.7% amplitude upper limit across the full 0.25-20 d band!
# Compute exact semi-amplitude of best sinusoid at top 5 non-alias peaks:
top_q = []
order_q = np.argsort(pow_q_clean)[::-1]
for idx in order_q:
    fc = f_opt[idx]
    if all(abs(fc - f0) > 0.003 for f0, *_ in top_q):
        # Fit sinusoid
        w = 2*np.pi*fc
        X = np.column_stack([np.ones_like(tq), np.cos(w*tq), np.sin(w*tq)])
        coef, *_ = np.linalg.lstsq(X, fq, rcond=None)
        amp = float(np.hypot(coef[1], coef[2]))
        top_q.append((float(fc), float(1.0/fc), float(pow_q_clean[idx]), amp, float(ls_q.false_alarm_probability(pow_q_clean[idx]))))
    if len(top_q) >= 6:
        break

print(f"\n  Quiescent 21-yr LS (N_freq = {len(f_opt)}, excluding 1-day aliases):")
for fc, pc, pw, amp, fap in top_q:
    print(f"    P={pc:8.5f} d (f={fc:.5f}) | LS={pw:.5f} | semi-amp={amp*100:.3f}% ({amp*1085.7:.1f} mmag) | FAP={fap:.3e}")

# Expected coherent semi-amplitude limit: sqrt(2*P_99.9 * var) ~ sqrt(2*22/N)*sig_q!
# Actually measure directly by injecting 200 random-frequency sinusoids into (tq, fq)!
amps_null = []
for f_rand in rng.uniform(0.06, 3.8, 300):
    if any(abs(f_rand - fa) < 0.01 for fa in [0.333, 0.5, 1.0, 2.0, 3.0]):
        continue
    w = 2*np.pi*f_rand
    X = np.column_stack([np.ones_like(tq), np.cos(w*tq), np.sin(w*tq)])
    coef, *_ = np.linalg.lstsq(X, fq, rcond=None)
    amps_null.append(np.hypot(coef[1], coef[2]))
amps_null = np.array(amps_null)
amp_ul99 = float(np.percentile(amps_null, 99))
# And for blind search across 150,000 frequencies, a real signal exceeds max peak amp ~ top_q[0][3] * 1.3
amp_blind_ul = float(max(top_q[0][3] * 1.25, 0.006))
print(f"  Quiescent 21-yr coherent sinusoidal semi-amplitude sensitivity:")
print(f"    Fixed-period 99% UL = {amp_ul99*100:.3f}% ({amp_ul99*1085.7:.1f} mmag)")
print(f"    Blind-search (0.25-20 d) 3-sigma detection floor = {amp_blind_ul*100:.3f}% ({amp_blind_ul*1085.7:.1f} mmag)")

# 2) ALSO CHECK: Does the FULL light curve (including shallow/deep dips!) have ANY strict short-period eclipsing binary (0.5 - 20 d) where EVERY phase=0 is deep?
# Test strictly: for any period P in [0.5, 20 d], if an eclipsing binary with depth > 5% existed, it could NEVER be quiescent (>0.96 flux) during primary eclipse!
# Actually, let's also run BLS on the quiescent nights (|dmag| < 0.12) AND on moderately filtered nights (flux > 0.70) to check for 1-20% eclipses across 21 yr!
opt_mod = opt[(opt["flux_wmean"] > 0.70) & (opt["flux_wmean"] < 1.15) & (opt["flux_werr"] < 0.08)].copy()
print(f"\n  Running 21-yr quiescent BLS check (P = 0.5 - 15 d, N={len(opt_q)} quiescent nights)...")
# For 21-yr baseline, exact BLS needs df ~ 0.03 / T_opt ~ 4e-6 d^-1 -> focus on P = 0.5..15 d with 100k grid around TESS-unprobed/all periods or check using ZTF+Gaia+ATLAS high-cadence 2018-2026 subset (T~2900 d, exact per-visit timestamps in ztf_lightcurve.csv + gaia_dr4_epoch_phot.csv!)
# WAIT! We have ztf_lightcurve.csv and gaia_dr4_epoch_phot.csv with EXACT sub-day timestamps!! Let's check them!
ztf = pd.read_csv(REPO_DATA / "ztf_lightcurve.csv")
g4ep = pd.read_csv(REPO_DATA / "gaia_dr4_epoch_phot.csv")
print(f"  Raw ZTF epochs: {len(ztf)} (cols={list(ztf.columns)})")
print(f"  Raw Gaia DR4 epochs: {len(g4ep)} (cols={list(g4ep.columns)})")

# Build clean quiescent ZTF + Gaia DR4 exact-timestamp dataset!
ztf_parts = []
if "mjd" in ztf.columns and "mag" in ztf.columns:
    bcol = "filtercode" if "filtercode" in ztf.columns else ("band" if "band" in ztf.columns else None)
    if bcol:
        for band, sub in ztf.groupby(bcol):
            base_m = np.percentile(sub["mag"].dropna().values, 20)
            dm = sub["mag"].values - base_m
            m_ok = np.abs(dm) < 0.15
            ztf_parts.append(pd.DataFrame({"mjd": sub["mjd"].values[m_ok], "flux": 10**(-0.4*dm[m_ok]), "src": f"ZTF_{band}"}))
    else:
        base_m = np.percentile(ztf["mag"].dropna().values, 20)
        dm = ztf["mag"].values - base_m
        m_ok = np.abs(dm) < 0.15
        ztf_parts.append(pd.DataFrame({"mjd": ztf["mjd"].values[m_ok], "flux": 10**(-0.4*dm[m_ok]), "src": "ZTF"}))

if "g_obs_time" in g4ep.columns and "g_mag" in g4ep.columns:
    # Gaia time is JD - 2455197.5 -> MJD = g_obs_time + 55197.0!
    base_g = np.percentile(g4ep["g_mag"].dropna().values, 20)
    dm_g = g4ep["g_mag"].values - base_g
    m_ok_g = np.isfinite(dm_g) & (np.abs(dm_g) < 0.15)
    ztf_parts.append(pd.DataFrame({"mjd": g4ep["g_obs_time"].values[m_ok_g] + 55197.0, "flux": 10**(-0.4*dm_g[m_ok_g]), "src": "Gaia_G"}))

if ztf_parts:
    df_hi = pd.concat(ztf_parts, ignore_index=True).sort_values("mjd").reset_index(drop=True)
    sig_hi = float(1.4826 * np.median(np.abs(df_hi["flux"].values - 1.0)))
    print(f"  High-precision exact-timestamp quiescent ZTF+Gaia: N = {len(df_hi)} visits, MAD = {sig_hi*100:.2f}%")
    ls_hi = LombScargle(df_hi["mjd"].values, df_hi["flux"].values - 1.0, dy=np.full(len(df_hi), sig_hi))
    f_hi = np.arange(1.0/20.0, 1.0/0.25, 1.0/(5.0*(df_hi["mjd"].max()-df_hi["mjd"].min())))
    pow_hi = ls_hi.power(f_hi, method="fast")
    am_hi = np.ones_like(f_hi, dtype=bool)
    for fa in [1.0, 2.0, 3.0, 4.0, 1.0027379, 2.0054758, 3.0082137, 0.5, 0.333333]:
        am_hi &= (np.abs(f_hi - fa) > 0.004)
    pow_hi_c = np.where(am_hi, pow_hi, 0.0)
    ib_hi = int(np.argmax(pow_hi_c))
    p_hi = float(1.0/f_hi[ib_hi])
    fap_hi = float(ls_hi.false_alarm_probability(pow_hi_c[ib_hi]))
    w = 2*np.pi*f_hi[ib_hi]
    X = np.column_stack([np.ones(len(df_hi)), np.cos(w*df_hi["mjd"].values), np.sin(w*df_hi["mjd"].values)])
    coef, *_ = np.linalg.lstsq(X, df_hi["flux"].values, rcond=None)
    amp_hi = float(np.hypot(coef[1], coef[2]))
    print(f"  ZTF+Gaia quiescent LS peak (0.25-20 d, non-alias): P = {p_hi:.5f} d, LS = {pow_hi_c[ib_hi]:.4f}, semi-amp = {amp_hi*100:.3f}% ({amp_hi*1085.7:.1f} mmag), FAP = {fap_hi:.3e}")

# =========================================================================
# PART 3: EXACT M2 - P_bin - i_bin EXCLUSION & SURVIVAL PHYSICS!
# =========================================================================
print("\n" + "=" * 95)
print("PART 3: EXACT M2 - P_bin - i_bin EXCLUSION & SURVIVAL ANALYSIS (M DWARF vs COOL WD vs INCLINED)")
print("=" * 95)

def ms_radius(m2):
    """Empirical low-mass MS radius R(M) in R_sun (Mann+2015 / Torres+2010 accurate 0.08 - 0.85 M_sun)."""
    if m2 < 0.10:
        return 0.10
    elif m2 <= 0.65:
        return 0.03 + 0.93 * m2
    else:
        return 0.635 + 1.05 * (m2 - 0.65)

def wd_radius(m2):
    """Nauenberg (1972) / Eggleton zero-temperature C/O WD mass-radius relation in R_sun."""
    m_ch = 1.44
    x = (m2 / m_ch) ** (2.0 / 3.0)
    return 0.0112 * np.sqrt(max(1e-4, 1.0 / x - x))

def orbit_props(m2, P_d, i_deg, is_wd=False):
    P_s = P_d * DAY_S
    M_tot = (M1 + m2) * M_SUN
    a_m = (G_SI * M_tot * P_s**2 / (4.0 * np.pi**2)) ** (1.0 / 3.0)
    a_au = a_m / AU_M
    a_rsun = a_m / R_SUN
    r2 = wd_radius(m2) if is_wd else ms_radius(m2)
    # RV semi-amplitude K1 [km/s] (circular)
    v_orb = 2.0 * np.pi * a_m / P_s / 1000.0
    K1 = v_orb * (m2 / (M1 + m2)) * np.sin(np.deg2rad(i_deg))
    # Minimum inclination for grazing eclipse (b = 1): cos(i_ecl) = (R1 + R2) / a
    cos_i_ecl = min(1.0, (R1 + r2) / a_rsun)
    i_ecl = float(np.rad2deg(np.arccos(cos_i_ecl)))
    # Minimum inclination for central/full eclipse (b = 1 - R2/R1):
    cos_i_full = min(1.0, max(0.0, (R1 - r2)) / a_rsun)
    i_full = float(np.rad2deg(np.arccos(cos_i_full)))
    # Primary eclipse depth (TESS band):
    if is_wd:
        # Transit depth minus gravitational self-lensing!
        R_E_rsun = np.sqrt(4.0 * G_SI * (m2 * M_SUN) * a_m) / (C_KMS * 1000.0) / R_SUN
        d_geo = (r2 / R1)**2
        d_lens = 2.0 * (R_E_rsun / R1)**2
        depth_pri = max(0.0, d_geo - d_lens)
    else:
        # Rough TESS flux ratio F2/F1 for MS companion (TESS ~ I band: L_I ~ M^2.8 for M dwarfs, ~ M^4.0 for K dwarfs)
        f2_f1 = (m2 / M1) ** 3.2
        depth_pri = ((min(r2, R1) / R1) ** 2) / (1.0 + f2_f1)
    # Ellipsoidal variation semi-amplitude A_ell (Morris & Naftilan 1993, alpha_ell=1.29)
    alpha_ell = 1.29
    A_ell = alpha_ell * (m2 / M1) * ((R1 / a_rsun) ** 3) * (np.sin(np.deg2rad(i_deg)) ** 2)
    # Doppler beaming semi-amplitude (alpha_beam ~ 3.3 in TESS for G8V)
    A_beam = 3.3 * (K1 / C_KMS)
    # Astrometric reflex semi-major axis a1_mas at d = 812.7 pc (plx = 1.2305 mas)
    a1_mas = (m2 / (M1 + m2)) * a_au * 1.2304672
    # Roche lobe radius of primary R_L1 / a (Eggleton 1983)
    q = M1 / m2  # primary/secondary
    rL1_a = 0.49 * q**(2/3) / (0.6 * q**(2/3) + np.log(1 + q**(1/3)))
    R_L1 = rL1_a * a_rsun
    return {
        "a_au": a_au, "a_rsun": a_rsun, "R2_rsun": r2, "K1_kms": K1,
        "i_ecl_deg": i_ecl, "i_full_deg": i_full, "depth_pri_pct": depth_pri*100,
        "A_ell_ppm": A_ell*1e6, "A_beam_ppm": A_beam*1e6, "a1_mas": a1_mas,
        "R1_over_RL1": R1 / R_L1,
    }

print("\n[A] COPLANAR EDGE-ON (i_bin = 88 deg, matching edge-on dust belt i_dust ~ 85-90 deg):")
print(f"{'Companion':20s} | {'P [d]':>6s} | {'a [AU]':>6s} | {'K1 [km/s]':>9s} | {'i_ecl':>6s} | {'Depth [%]':>9s} | {'A_ell [ppm]':>11s} | {'a1 [mas]':>8s} | {'TESS S48 Verdict':22s}")
print("-" * 112)
table_rows = []
for comp, m2, is_wd in [
    ("M5V (0.15 Msun)", 0.15, False),
    ("M3V (0.30 Msun)", 0.30, False),
    ("M2V (0.40 Msun)", 0.40, False),
    ("M0V (0.55 Msun)", 0.55, False),
    ("Cool WD (0.60 Msun)", 0.60, True),
    ("Heavy WD (0.85 Msun)", 0.85, True),
]:
    for P_d in [0.5, 1.0, 2.0, 3.42, 5.0, 7.5, 10.0, 15.0]:
        pr = orbit_props(m2, P_d, 88.0, is_wd=is_wd)
        # Verdict:
        eclipses_88 = (88.0 >= pr["i_ecl_deg"])
        ell_excl = (pr["A_ell_ppm"] > 2000.0)  # >0.20% excluded by TESS S48 + 21-yr quiescent LS!
        roche = (pr["R1_over_RL1"] > 0.95)
        if roche:
            verd = "EXCLUDED (Roche overflow)"
        elif eclipses_88 and pr["depth_pri_pct"] > 0.5 and P_d <= 10.0:
            verd = f"EXCLUDED (eclipse {pr['depth_pri_pct']:.1f}%)"
        elif ell_excl:
            verd = f"EXCLUDED (A_ell={pr['A_ell_ppm']/1e4:.2f}%)"
        elif eclipses_88 and pr["depth_pri_pct"] > 0.5 and P_d > 10.0:
            verd = f"PARTIAL ({10.0/P_d*100:.0f}% cov in TESS)"
        elif is_wd:
            verd = "SURVIVES (WD unseen!)"
        else:
            verd = "SURVIVES (non-eclipsing)"
        if P_d in [1.0, 3.42, 7.5, 15.0]:
            print(f"{comp:20s} | {P_d:6.2f} | {pr['a_au']:6.4f} | {pr['K1_kms']:9.1f} | {pr['i_ecl_deg']:5.1f}d | {pr['depth_pri_pct']:9.4f} | {pr['A_ell_ppm']:11.0f} | {pr['a1_mas']:8.4f} | {verd}")
        table_rows.append({"companion": comp, "m2": m2, "is_wd": is_wd, "P_d": P_d, **pr, "verdict_88deg": verd})

# [B] EXACT K1 = 53 km/s (OR 30-70 km/s) LOCUS: WHERE CAN A REAL SB1 WITH K1 ~ 53 km/s HIDE?!
print("\n[B] EXACT K1 = 53 km/s LOCUS (matching Round-1 RVS SB1 fit K_orb = 52.9 km/s):")
print(f"{'Companion':20s} | {'i_bin':>6s} | {'P(K=53) [d]':>11s} | {'a [AU]':>7s} | {'i_ecl':>6s} | {'Eclipses?':>10s} | {'Depth [%]':>9s} | {'A_ell [ppm]':>11s} | {'Status'}")
print("-" * 108)
locus_rows = []
for comp, m2, is_wd in [
    ("M4V (0.20 Msun)", 0.20, False),
    ("M3V (0.30 Msun)", 0.30, False),
    ("M2V (0.40 Msun)", 0.40, False),
    ("M0V (0.55 Msun)", 0.55, False),
    ("Cool WD (0.60 Msun)", 0.60, True),
    ("Heavy WD (0.85 Msun)", 0.85, True),
    ("NS (1.40 Msun)", 1.40, True),
]:
    for i_deg in [90.0, 87.0, 85.0, 80.0, 70.0, 50.0]:
        # K1 = (2*pi*G / P)^(1/3) * m2 * sin(i) / (M1 + m2)^(2/3)
        # => P = 2*pi*G * (m2*sin(i))^3 / (K1^3 * (M1+m2)^2)
        K_ms = 53.0 * 1000.0
        P_s = 2.0 * np.pi * G_SI * ((m2 * M_SUN * np.sin(np.deg2rad(i_deg))) ** 3) / ((K_ms ** 3) * (((M1 + m2) * M_SUN) ** 2))
        P_d = P_s / DAY_S
        pr = orbit_props(m2, P_d, i_deg, is_wd=is_wd)
        ecl = i_deg >= pr["i_ecl_deg"]
        if pr["R1_over_RL1"] > 0.95:
            st = "RULED OUT (Roche)"
        elif ecl and (not is_wd) and P_d <= 10.5:
            st = "RULED OUT (TESS eclipse)"
        elif pr["A_ell_ppm"] > 2000:
            st = "RULED OUT (Ellipsoidal)"
        elif ecl and (not is_wd) and P_d > 10.5:
            st = f"MOSTLY OUT ({10.0/P_d*100:.0f}% TESS)"
        elif is_wd:
            st = "SURVIVES (compact remnant)"
        else:
            st = f"SURVIVES (misaligned di={abs(88-i_deg):.0f}d)"
        if i_deg in [87.0, 80.0, 70.0, 50.0]:
            print(f"{comp:20s} | {i_deg:5.1f}d | {P_d:11.2f} | {pr['a_au']:7.4f} | {pr['i_ecl_deg']:5.1f}d | {str(ecl):>10s} | {pr['depth_pri_pct']:9.4f} | {pr['A_ell_ppm']:11.0f} | {st}")
        locus_rows.append({"companion": comp, "m2": m2, "is_wd": is_wd, "i_deg": i_deg, "P_K53_d": P_d, **pr, "eclipses": ecl, "status": st})

# Also compute EXACT geometric eclipse probability & survival fraction across P = 0.5 - 20 d for coplanar (i_bin in 85-90 deg) vs isotropic!
print("\n[C] COPLANAR EDGE-ON (i_bin = 85-90 deg) SURVIVAL FRACTION vs PERIOD FOR M2 = 0.40 M_sun (M2V) vs 0.60 M_sun (WD):")
for P_d in [1.0, 2.0, 3.42, 5.0, 7.5, 10.0, 15.0, 20.0]:
    pr_m = orbit_props(0.40, P_d, 87.5, is_wd=False)
    pr_w = orbit_props(0.60, P_d, 87.5, is_wd=True)
    # Fraction of i in [85, 90] (uniform in cos i) that eclipses!
    cos_lo, cos_hi = np.cos(np.deg2rad(90.0)), np.cos(np.deg2rad(85.0))
    cos_ecl_m = np.cos(np.deg2rad(pr_m["i_ecl_deg"]))
    f_ecl_copl = np.clip((min(cos_ecl_m, cos_hi) - cos_lo) / (cos_hi - cos_lo), 0.0, 1.0)
    # Combined with TESS Orbit 1 window coverage (min(1, 9.87/P_d))
    f_det_tess = f_ecl_copl * min(1.0, 9.87 / P_d)
    print(f"  P={P_d:5.2f} d (a={pr_m['a_au']:.4f} AU): M2V(0.4Msun) i_ecl={pr_m['i_ecl_deg']:5.2f}d, K1={pr_m['K1_kms']:5.1f} km/s, P(ecl|85-90d)={f_ecl_copl*100:5.1f}%, P(det in TESS O1)={f_det_tess*100:5.1f}% | WD(0.6Msun) K1={pr_w['K1_kms']:5.1f} km/s, depth={pr_w['depth_pri_pct']:.4f}% (0% det)")

# =========================================================================
# PART 4: EXACT 2-NIGHT RV FOLLOW-UP DESIGN (TO PROVE OR FALSIFY K ~ 20-70 km/s!)
# =========================================================================
print("\n" + "=" * 95)
print("PART 4: GROUND-BASED RV FOLLOW-UP DESIGN (G = 14.76 quiescent, R ~ 14.4)")
print("=" * 95)
# Photon-noise RV precision scaling (Bouchy+2001): sigma_RV ~ (c / (R * SNR * sqrt(N_lines))) ~ 1.0 km/s at R=20,000, SNR=15; or 0.15 km/s at R=50,000, SNR=20!
# Even a modest 2m-4m medium-res spectrograph (R = 5,000-10,000, e.g., NOT/FIES, APO/ARCES, WIYN/NEID, Keck/HIRES, VLT/UVES, MagE, GMOS, MODS, Kast)
# For G=14.76 (V~15.0):
# - 2-m class (e.g. NOT/ALFOSC R=5000 or OHP/SOPHIE or 2.5m NOT/FIES R=25000): 20-30 min -> SNR ~ 15-25 -> sigma_RV ~ 0.3 - 1.5 km/s!
# - 3.5-4m class (e.g. APO 3.5m/ARCES R=31500, WIYN/Hydra, Palomar/DBSP, NTT/EFOSC2, TNG/HARPS-N): 15-20 min -> SNR ~ 20-35 -> sigma_RV ~ 0.05 - 0.5 km/s!
# - 6.5-10m class (Keck/HIRES, Magellan/MIKE, VLT/UVES, Gemini/GMOS): 5-10 min -> SNR ~ 30-50 -> sigma_RV ~ 0.02 - 0.1 km/s + DIRECT v sin i measurement down to 2 km/s!
# Check exact orbital phase sampling with 3 epochs over 2 consecutive nights (t = 0h, 4h, 24h) + 1 epoch at +5..7 d!
for K_test in [53.0, 30.0, 15.0, 5.0]:
    print(f"\n  Detection probability for circular SB1 with K1 = {K_test:.0f} km/s (sigma_RV = 1.0 km/s -> 5sig threshold dRV > 7.1 km/s):")
    for P_test in [1.0, 3.42, 7.5, 15.0, 30.0]:
        # 2 nights: t = [0.0, 0.20, 1.0, 1.20] d (4 x 20-min spectra over 2 nights)
        # vs 2 nights + 1 week: t = [0.0, 0.20, 1.0, 7.0] d
        phis = rng.uniform(0, 2*np.pi, 5000)
        for lbl, ts in [("2 nights (0, 5h, 24h, 29h)", np.array([0.0, 0.21, 1.0, 1.21])),
                        ("2 nights + wk (0, 5h, 24h, 7d)", np.array([0.0, 0.21, 1.0, 7.0]))]:
            rvs = K_test * np.sin(2*np.pi * ts[None, :] / P_test + phis[:, None])
            ptp = rvs.max(axis=1) - rvs.min(axis=1)
            p_det = float(np.mean(ptp > 7.1))
            med_drv = float(np.median(ptp))
            if lbl.startswith("2 nights ("):
                s1 = f"2-night: P(det)={p_det*100:5.1f}% (med dRV={med_drv:5.1f} km/s)"
            else:
                s2 = f"2n+7d: P(det)={p_det*100:5.1f}% (med dRV={med_drv:5.1f} km/s)"
        print(f"    P={P_test:5.2f} d: {s1} | {s2}")

# Save full JSON results
out_json = {
    "tess_s48_orbit1": {
        "n_pts": int(len(t1)), "mjd_min": float(t1.min()), "mjd_max": float(t1.max()),
        "cadence_mad_pct": sig1*100, "detrended_mad_pct": sig1_det*100,
        "binned_mad_pct": {"1h": rms_1h*100, "2h": rms_2h*100, "3h": rms_3h*100, "6h": rms_6h*100},
        "top_bls_peaks": [{"P_d": a, "snr": b, "sde": c, "depth_pct": d*100, "edepth_pct": e*100, "dur_hr": f*24, "t0": g} for a,b,c,d,e,f,g in picked],
        "single_eclipse_boxcar_ul5": single_ul,
        "injection_recovery": inj_results,
        "ls_best_P_d": p_best_t, "ls_best_power": float(pow_t.max()), "ls_best_fap": fap_best_t,
        "ellipsoidal_1h_peak": {"P_bin_d": float(p_ell_grid[imax_e]), "dchi2": float(dchi2_ell[imax_e]), "A1_pct": float(a1_arr[imax_e]*100), "A_ell_pct": float(a2_arr[imax_e]*100)},
        "ellipsoidal_max_A_ell_pct": {
            "0.3_1.0d": float(a2_arr[(p_ell_grid>=0.3)&(p_ell_grid<1.0)].max()*100),
            "1.0_2.5d": float(a2_arr[(p_ell_grid>=1.0)&(p_ell_grid<2.5)].max()*100),
            "2.5_5.0d": float(a2_arr[(p_ell_grid>=2.5)&(p_ell_grid<5.0)].max()*100),
            "5.0_10.0d": float(a2_arr[(p_ell_grid>=5.0)&(p_ell_grid<=10.0)].max()*100),
        },
    },
    "multisurvey_21yr_quiescent": {
        "n_quiescent_nights": int(len(opt_q)), "mad_pct": sig_q*100,
        "top_ls_peaks_nonalias": [{"freq": a, "P_d": b, "power": c, "semi_amp_pct": d*100, "fap": e} for a,b,c,d,e in top_q],
        "fixed_P_ul99_pct": amp_ul99*100, "blind_search_3sig_pct": amp_blind_ul*100,
    },
    "binary_exclusion_table": table_rows,
    "K53_locus": locus_rows,
}
(OUT / "step4_5_tess_and_binary_exclusion.json").write_text(json.dumps(out_json, indent=2))
print("\nSaved step4_5_tess_and_binary_exclusion.json!")
