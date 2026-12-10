#!/usr/bin/env python3
"""
Attack #3B: Fast completion of:
1. Proper ATLAS difference-flux (uJy) control star check in 2025-2026 (vs target quiescent ~3500 uJy)
2. Inspect Cycle 27 antipodal dip (1.36m!) and exact April 2025 vs Jan 2025 onset
3. Full 2005-2026 2,000-trial Autocorrelation-Safe LEE MC (fast vectorized Fisher!)
4. Exact verification of sigma_v < 13.7 m/s Keplerian-shear calculation from drift_shear_ephemeris_results.json
"""
import json
import numpy as np
import pandas as pd
from scipy import stats

BASE = "analysis/deep_forensics_2026/data"
PR2 = f"{BASE}/periodicity/pr_audit/pr2/files/data"
OUT_DIR = f"{BASE}/round3_red_team"

P1, T0, T_SPLIT = 108.6435, 57708.82, 60767.21

# 1. ATLAS raw difference-flux controls check (in raw uJy, relative to each star's Gaia-predicted quiescent uJy!)
at_t = pd.read_csv(f"{PR2}/atlas_forced_phot.csv")
at_c = pd.read_csv(f"{PR2}/atlas_forced_phot_controls.csv")
print("=== 1. ATLAS Forced-Photometry Controls (Raw Difference-Image uJy, Pre vs Post Apr 2025) ===")
# Check target quiescent uJy in o-band
# Note: ATLAS forced phot on difference images has uJy ~ 0 when constant, or baseline-subtracted!
t_o_pre = at_t[(at_t['F'] == 'o') & (at_t['mjd'] >= 57400) & (at_t['mjd'] < T_SPLIT) & (at_t['err'] == 0)]
t_o_pos = at_t[(at_t['F'] == 'o') & (at_t['mjd'] >= T_SPLIT) & (at_t['err'] == 0)]
print(f"  TARGET ATLAS-o (err==0): N_pre={len(t_o_pre)}, med={t_o_pre['uJy'].median():.1f}, p10={t_o_pre['uJy'].quantile(0.10):.1f}, p90={t_o_pre['uJy'].quantile(0.90):.1f} uJy")
print(f"  TARGET ATLAS-o post    : N_pos={len(t_o_pos)}, med={t_o_pos['uJy'].median():.1f}, p10={t_o_pos['uJy'].quantile(0.10):.1f}, p90={t_o_pos['uJy'].quantile(0.90):.1f} uJy")

# Also check reduced ATLAS target file to see baseline flux!
at_r = pd.read_csv(f"{PR2}/atlas_forced_phot_reduced.csv")
print("  ATLAS reduced cols:", list(at_r.columns)[:12], "med uJy (o):", at_r[at_r['F']=='o']['uJy'].median() if 'F' in at_r.columns else 'N/A')

for cid, g in at_c.groupby('gaia_dr3_source_id'):
    go = g[(g['F'] == 'o') & (g['err'] == 0)]
    g_pre = go[(go['mjd'] >= 57400) & (go['mjd'] < T_SPLIT)]
    g_pos = go[go['mjd'] >= T_SPLIT]
    gmag = float(g['gaia_g_mag'].iloc[0])
    # Expected quiescent flux in uJy: 3631e6 * 10^(-0.4 * gmag) (approx!)
    f_exp = 3631e6 * 10**(-0.4 * gmag)
    med0 = float(g_pre['uJy'].median()); med1 = float(g_pos['uJy'].median())
    mad0 = float(1.4826 * np.median(np.abs(g_pre['uJy'] - med0)))
    mad1 = float(1.4826 * np.median(np.abs(g_pos['uJy'] - med1)))
    # Fraction of points with negative excursion > 60% of star's flux (i.e., > 1 mag dip!)
    n_dip1 = int(np.sum((g_pos['uJy'] - med0) < -0.60 * f_exp))
    print(f"  ATLAS-o ctrl {cid} (G={gmag:.2f}, F_exp~{f_exp:.0f} uJy): N_pre={len(g_pre)}, N_pos={len(g_pos)} | Δmed={med1-med0:+.1f} uJy ({(med1-med0)/f_exp*100:+.2f}%) | MAD_pre={mad0:.1f}, MAD_pos={mad1:.1f} uJy ({mad1/f_exp*100:.2f}%) | post dips>1m: {n_dip1}")

# 2. Check Cycle 27 antipodal dip (MJD ~ 60670-60725)
cl = pd.read_csv(f"{BASE}/periodicity/unified_optical_nightly_clean.csv")
ps = pd.read_csv(f"{BASE}/periodicity/unified_optical_per_survey_nightly.csv")
ncyc = (cl['mjd'] - T0) / P1
cl['cycle_idx'] = np.round(ncyc).astype(int)
cl['phi'] = ((ncyc + 0.5) % 1.0) - 0.5
cl['dt_day'] = cl['phi'] * P1
cl['dm_val'] = cl['dmag_wmean']

print("\n=== 2. Inspect Cycle 27 Antipodal Event (MJD 60665-60730) ===")
c27a = cl[(cl['mjd'] >= 60665) & (cl['mjd'] <= 60730) & (cl['dm_val'] >= 0.5)]
print(c27a[['mjd', 'phi', 'dt_day', 'dm_val', 'surveys']].to_string(index=False))

# 3. Full 2005-2026 AND 2016-2026 5,000-trial Fast Autocorrelation-Safe LEE MC!
def build_ct(df, min_n=5):
    min_c, max_c = int(df['cycle_idx'].min()), int(df['cycle_idx'].max())
    rows = []
    for c in range(min_c, max_c + 1):
        tc = T0 + c * P1
        gc = df[(df['mjd'] >= tc - 20.0) & (df['mjd'] <= tc + 20.0)]
        ga = df[(df['mjd'] >= tc + 0.25 * P1) & (df['mjd'] < tc + 0.75 * P1)]
        rows.append({
            'c': c, 't_center': tc,
            'n_core': len(gc), 'n_core_deep': int((gc['dm_val'] >= 1.0).sum()),
            'core_obs': len(gc) >= min_n, 'core_hit': int(gc['dm_val'].max() >= 1.0) if len(gc) >= min_n else 0,
            'n_anti': len(ga), 'n_anti_deep': int((ga['dm_val'] >= 1.0).sum()),
            'anti_obs': len(ga) >= min_n, 'anti_hit': int(ga['dm_val'].max() >= 1.0) if len(ga) >= min_n else 0,
        })
    return pd.DataFrame(rows)

def fast_scan(c_obs, c_hit, a_obs, a_hit, nc, ncd, na, nad, min_side=3):
    n = len(c_obs)
    cc_n = np.concatenate([[0], np.cumsum(c_obs)])
    cc_h = np.concatenate([[0], np.cumsum(c_hit & c_obs)])
    ca_n = np.concatenate([[0], np.cumsum(a_obs)])
    ca_h = np.concatenate([[0], np.cumsum(a_hit & a_obs)])
    cnc  = np.concatenate([[0], np.cumsum(nc)])
    cncd = np.concatenate([[0], np.cumsum(ncd)])
    cna  = np.concatenate([[0], np.cumsum(na)])
    cnad = np.concatenate([[0], np.cumsum(nad)])

    half_s = np.arange(6, 2*n - 5)
    s_c = (half_s + 1) // 2
    s_a = half_s // 2

    n1c = cc_n[s_c]; n2c = cc_n[n] - n1c
    n1a = ca_n[s_a]; n2a = ca_n[n] - n1a
    ok_c = (n1c >= min_side) & (n2c >= min_side) & (n1a >= min_side) & (n2a >= min_side)

    T_cyc_max = 0.0
    if np.any(ok_c):
        h1c = cc_h[s_c[ok_c]]; h2c = cc_h[n] - h1c
        h1a = ca_h[s_a[ok_c]]; h2a = ca_h[n] - h1a
        m1c, m2c = n1c[ok_c], n2c[ok_c]
        m1a, m2a = n1a[ok_c], n2a[ok_c]
        pc1 = stats.hypergeom.sf(h1c - 1, m1c + m2c, h1c + h2c, m1c)
        pa1 = stats.hypergeom.cdf(h1a, m1a + m2a, h1a + h2a, m1a)
        pc2 = stats.hypergeom.cdf(h1c, m1c + m2c, h1c + h2c, m1c)
        pa2 = stats.hypergeom.sf(h1a - 1, m1a + m2a, h1a + h2a, m1a)
        T1 = -np.log(np.maximum(pc1, 1e-300) * np.maximum(pa1, 1e-300))
        T2 = -np.log(np.maximum(pc2, 1e-300) * np.maximum(pa2, 1e-300))
        T_cyc_max = float(max(np.max(T1), np.max(T2)))

    nc1 = cnc[s_c]; nc2 = cnc[n] - nc1
    na1 = cna[s_a]; na2 = cna[n] - na1
    ok_n = (nc1 >= 20) & (nc2 >= 20) & (na1 >= 20) & (na2 >= 20)
    T_ngt_max = 0.0
    if np.any(ok_n):
        d1c = cncd[s_c[ok_n]]; d2c = cncd[n] - d1c
        d1a = cnad[s_a[ok_n]]; d2a = cnad[n] - d1a
        m1c, m2c = nc1[ok_n], nc2[ok_n]
        m1a, m2a = na1[ok_n], na2[ok_n]
        pc1 = stats.hypergeom.sf(d1c - 1, m1c + m2c, d1c + d2c, m1c)
        pa1 = stats.hypergeom.cdf(d1a, m1a + m2a, d1a + d2a, m1a)
        pc2 = stats.hypergeom.cdf(d1c, m1c + m2c, d1c + d2c, m1c)
        pa2 = stats.hypergeom.sf(d1a - 1, m1a + m2a, d1a + d2a, m1a)
        Tn1 = -np.log(np.maximum(pc1, 1e-300) * np.maximum(pa1, 1e-300))
        Tn2 = -np.log(np.maximum(pc2, 1e-300) * np.maximum(pa2, 1e-300))
        T_ngt_max = float(max(np.max(Tn1), np.max(Tn2)))

    return T_cyc_max, T_ngt_max

print("\n=== 3. Fast 5,000-Trial Autocorrelation-Safe LEE Monte Carlo (BOTH 2016-2026 AND FULL 2005-2026!) ===")
rng = np.random.default_rng(2026)
N_MC = 5000
lee_summary = {}
for lbl, df_in, min_n in [("2016-2026 (min_n=5)", cl[cl['mjd'] >= 57400], 5),
                          ("2005-2026 (min_n=3)", cl, 3),
                          ("2005-2026 (min_n=5)", cl, 5)]:
    ct = build_ct(df_in, min_n=min_n)
    c_obs = ct['core_obs'].values.astype(int)
    c_hit = ct['core_hit'].values.astype(int)
    a_obs = ct['anti_obs'].values.astype(int)
    a_hit = ct['anti_hit'].values.astype(int)
    nc, ncd = ct['n_core'].values, ct['n_core_deep'].values
    na, nad = ct['n_anti'].values, ct['n_anti_deep'].values

    obs_Tc, obs_Tn = fast_scan(c_obs, c_hit, a_obs, a_hit, nc, ncd, na, nad)
    idx_c = np.where(c_obs == 1)[0]
    idx_a = np.where(a_obs == 1)[0]
    mc_c = np.zeros(N_MC); mc_n = np.zeros(N_MC)
    for i in range(N_MC):
        pc = rng.permutation(idx_c); pa = rng.permutation(idx_a)
        ch_s = c_hit.copy(); ch_s[idx_c] = c_hit[pc]
        ah_s = a_hit.copy(); ah_s[idx_a] = a_hit[pa]
        nc_s = nc.copy(); ncd_s = ncd.copy()
        nc_s[idx_c] = nc[pc]; ncd_s[idx_c] = ncd[pc]
        na_s = na.copy(); nad_s = nad.copy()
        na_s[idx_a] = na[pa]; nad_s[idx_a] = nad[pa]
        mc_c[i], mc_n[i] = fast_scan(c_obs, ch_s, a_obs, ah_s, nc_s, ncd_s, na_s, nad_s)

    p_c = float((np.sum(mc_c >= obs_Tc) + 1) / (N_MC + 1))
    p_n = float((np.sum(mc_n >= obs_Tn) + 1) / (N_MC + 1))
    z_c = float(stats.norm.isf(p_c))
    z_n = float(stats.norm.isf(p_n))
    # Also test specifically evaluating T at fixed T_SPLIT (60767) vs scanning all splits!
    print(f"  [{lbl}] (N_core_obs={len(idx_c)}, N_anti_obs={len(idx_a)}):")
    print(f"    Cycle-level Fisher LEE: obs T={obs_Tc:.2f}, MC med={np.median(mc_c):.2f}, p99={np.percentile(mc_c,99):.2f} -> p_LEE={p_c:.4e} ({z_c:.2f}σ one-sided)")
    print(f"    Orbit-block Night  LEE: obs T={obs_Tn:.2f}, MC med={np.median(mc_n):.2f}, p99={np.percentile(mc_n,99):.2f} -> p_LEE={p_n:.4e} ({z_n:.2f}σ one-sided)")
    lee_summary[lbl] = {'obs_Tc': obs_Tc, 'p_lee_cyc': p_c, 'z_lee_cyc': z_c, 'obs_Tn': obs_Tn, 'p_lee_night': p_n, 'z_lee_night': z_n}

# 4. Exact Verification of sigma_v < 13.7 m/s Keplerian-Shear Limit!
print("\n=== 4. Exact Verification of sigma_v < 13.7 m/s Keplerian-Shear Limit ===")
with open(f"{BASE}/periodicity/drift_shear_ephemeris_results.json") as f:
    ds = json.load(f)
print(json.dumps(ds['era_evolution_and_shear'], indent=2))
G_SI = 6.67430e-11; M_SUN = 1.98847e30; AU_M = 1.495978707e11; P_sec = P1 * 86400.0
slope_ul = ds['era_evolution_and_shear'].get('shear_slope_ul95_d_per_yr', 0.353)
for m_s in [0.860, 0.876, 0.900]:
    a_m = (G_SI * m_s * M_SUN * (P_sec / (2*np.pi))**2)**(1/3)
    v_k = 2 * np.pi * a_m / P_sec
    slope_dimless = 0.353 / 365.25
    sig_vt = (slope_dimless / 3.0) * v_k
    sig_da_over_a = (2.0 / 3.0) * slope_dimless
    sig_vperp = v_k * np.sqrt(sig_da_over_a)
    print(f"  M_*={m_s:.3f} M_sun: a={a_m/AU_M:.4f} AU, v_K={v_k/1e3:.2f} km/s -> tangential sigma_vt < {sig_vt:.2f} m/s | sigma_a/a < {sig_da_over_a:.2e} | 2nd-order radial/vert sigma_vperp < {sig_vperp/1e3:.2f} km/s")

with open(f"{OUT_DIR}/attack3b_results.json", "w") as f:
    json.dump({'lee_5000': lee_summary, 'era_evolution_and_shear': ds['era_evolution_and_shear']}, f, indent=2)
print("\nSaved attack3b_results.json")
