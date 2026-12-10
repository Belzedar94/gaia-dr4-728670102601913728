#!/usr/bin/env python3
"""
Attacks #5 & #6: Independent Red-Team Audit of:
- Attack #5: Gaia DR4 Companion Exclusion Map, Edge-On 1D-AL Projection Factor,
  Luminous-Companion Photocenter Cancellation Loophole (M2 ~ 0.5-0.85 M_sun),
  ipd_gof_harmonic_amplitude, and Round 2B TESS Binary Exclusion Math.
- Attack #6: 3D Galactic Kinematic Age (6-8 Gyr, P(<100 Myr)), Sensitivity to
  Priors / Outer-Disk Flaring / +14 km/s RV Shift / Bar-Spiral Scattering,
  and Runaway Stripping Radius (a_strip = 0.14 AU) Math.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats

BASE = "analysis/deep_forensics_2026/data"
OUT_DIR = f"{BASE}/round3_red_team"

# =====================================================================
# ATTACK #5: COMPANION EXCLUSION MAP & LOOPHOLES
# =====================================================================
print("=" * 80)
print("ATTACK #5: GAIA DR4 COMPANION EXCLUSION MAP & LOOPHOLE AUDIT")
print("=" * 80)

with open(f"{BASE}/gaia_dr4/step2_epoch_astrometry_results.json") as f:
    s2 = json.load(f)
with open(f"{BASE}/gaia_dr4/step3_4_ipd_and_comoving.json") as f:
    s34 = json.load(f)
with open(f"{BASE}/gaia_dr4/step6_pma_and_rvs_discriminator.json") as f:
    s6 = json.load(f)
with open(f"{BASE}/round2_binary_rvs/step4_5_tess_and_binary_exclusion.json") as f:
    r2b = json.load(f)

print("\n--- Step 2 Epoch Astrometry summary ---")
print(json.dumps({k: v for k, v in s2.items() if k != 'ccd_4s_photometry'}, indent=2)[:2200])

print("\n--- Step 3/4 IPD & Comoving summary ---")
print(json.dumps(s34, indent=2)[:2200])

print("\n--- Step 6 PMA & Long-Period Limits summary ---")
print(json.dumps({k: v for k, v in s6.items() if k != 'rvs_broadening_discriminator'}, indent=2)[:2200])

# Independent first-principles check of:
# (1) Luminous-companion photocenter cancellation factor |q/(1+q) - f_L|
#     and CMD luminosity excess ΔM_G = -2.5 log10(1 + L2/L1)
#     Use Pecaut & Mamajek (2013) main-sequence G-band M_G(M) relation for M1 = 0.86 M_sun (G8V, M_G ~ 5.45)
#     Wait: check target's ACTUAL absolute M_G at d=774.7 pc (ZP-corr) and d=812.7 pc (raw)!
G_quiesc = 14.760
A_G = 0.05  # high latitude b=+57.7 deg, E(B-V) ~ 0.02 -> A_G ~ 0.05
for lbl, d_pc in [("ZP-corr d=774.7 pc", 774.7), ("Raw DR4 d=812.7 pc", 812.7)]:
    M_G = G_quiesc - 5*np.log10(d_pc/10.0) - A_G
    print(f"\nTarget quiescent absolute M_G ({lbl}, A_G={A_G}): M_G = {M_G:.3f}")

# Compare against Pecaut & Mamajek (2013) ZAMS/MS M_G for T_eff = 5350-5450 K (G8V/G9V):
# G8V (5490 K, 0.94 M_sun): M_G = 5.31; G9V (5380 K, 0.90 M_sun): M_G = 5.51; K0V (5270 K, 0.88 M_sun): M_G = 5.71
# WAIT A SECOND! For [Fe/H] = -0.13 and age = 7-8 Gyr (old thick-disk G8V), main-sequence turnoff evolution brightens a 0.86 M_sun star by ~0.2-0.4 mag (from ZAMS M_G ~ 5.65 to M_G ~ 5.25)!
# Let's compute exact photocenter cancellation factor |q/(1+q) - beta_L| for M1 = 0.86 M_sun across M2 = 0.05..0.85 M_sun!
# Main-sequence mass-luminosity in Gaia G-band (approximate Pecaut & Mamajek 2013 M_G(M)):
ms_M  = np.array([0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.86])
ms_MG = np.array([13.4, 11.7, 10.6,  9.5,  8.6,  7.7,  7.0,  6.3,  5.95, 5.65, 5.25])  # M1=0.86 at target M_G=5.25

print("\n=== Independent Photocenter Cancellation & Edge-On 1D-AL Sensitivity Audit (M1 = 0.86 M_sun, d = 775 pc) ===")
print(f"{'M2(Msun)':>8s} | {'q':>5s} | {'f_M=q/(1+q)':>11s} | {'f_L(G)':>7s} | {'|f_M-f_L|':>9s} | {'Cancel%':>8s} | {'ΔM_G(CMD)':>9s} | {'α_phot(1AU)':>11s} | {'α_phot(0.43AU)':>14s} | {'Edge-on 1D RMS(0.43AU)':>22s}")
d_pc = 774.7
M1 = 0.86
for m2, mg2 in zip(ms_M, ms_MG):
    q = m2 / M1
    f_M = q / (1.0 + q)
    Lrat = 10.0**(-0.4 * (mg2 - 5.25))
    f_L = Lrat / (1.0 + Lrat)
    eff = abs(f_M - f_L)
    cancel_pct = (1.0 - eff / f_M) * 100.0
    dMG_cmd = -2.5 * np.log10(1.0 + Lrat)
    # At a_tot = 1.0 AU and a_tot = 0.43 AU (in microarcsec!)
    a_1au_uas = eff * (1.0 / d_pc) * 1e6
    a_043_uas = eff * (0.43 / d_pc) * 1e6
    # Edge-on 1D along-scan (AL) RMS = alpha_phot / 2 (vs face-on alpha_phot / sqrt(2))!
    rms_edge_043 = a_043_uas / 2.0
    print(f"{m2:8.2f} | {q:5.2f} | {f_M:11.3f} | {f_L:7.3f} | {eff:9.3f} | {cancel_pct:7.1f}% | {dMG_cmd:+9.3f} | {a_1au_uas:8.1f} uas | {a_043_uas:11.1f} uas | {rms_edge_043:18.1f} uas")

# Check step2's exact 95% UL on astrometric semi-amplitude (alpha_UL) from epoch astrometry!
# And check edge-on vs face-on factor of sqrt(2) on minimum detectable M2 at P = 108.64 d, 1 yr, 3 yr, 5 yr!
print("\n=== Checking Step 2 Astrometric Amplitude Limit vs Edge-On & Luminous Cancellation ===")
# Extract epoch astrometry residuals directly to verify!
ast_df = pd.read_csv(f"{BASE}/gaia_dr4/epoch_astrometry_transit_residuals.csv")
print("epoch_astrometry_transit_residuals cols:", list(ast_df.columns), "rows:", len(ast_df))
if 'resid_al_mas' in ast_df.columns:
    rms_al = np.std(ast_df['resid_al_mas'])
    med_err = np.median(ast_df['err_al_mas']) if 'err_al_mas' in ast_df.columns else np.nan
    print(f"  Empirical transit AL residual RMS = {rms_al*1000:.1f} uas (median err = {med_err*1000:.1f} uas, N={len(ast_df)})")
else:
    print("  First 2 rows:", ast_df.head(2).to_dict(orient='records'))

# Check Round 2B TESS binary exclusion equations (verify a, K1, i_ecl, delta, A_ell for M1=0.86, R1=0.85-0.885!)
print("\n=== Spot-Check of Round 2B TESS Binary Exclusion Formulas (M1=0.86, R1=0.885 R_sun) ===")
G_SI = 6.67430e-11; MS = 1.98847e30; RS = 6.957e8; AU = 1.495978707e11
M1_s = 0.86 * MS; R1_m = 0.885 * RS
# Morris & Naftilan (1993) ellipsoidal semi-amplitude:
# A_ell = alpha_2 * (M2/M1) * (R1/a)^3 * sin^2(i), where alpha_2 = 0.15 * (15 + u) * (1 + g) / (3 - u)
# For G8V in TESS band: u ~ 0.38, gravity darkening g ~ 0.38 -> alpha_2 = 0.15 * 15.38 * 1.38 / 2.62 = 1.215!
alpha2 = 0.15 * (15 + 0.38) * (1 + 0.38) / (3 - 0.38)
for name, m2_ms, r2_rs, P_d in [
    ("M5V 0.15 @ 1.0d", 0.15, 0.17, 1.0),
    ("M3V 0.30 @ 1.0d", 0.30, 0.31, 1.0),
    ("M3V 0.30 @ 3.42d", 0.30, 0.31, 3.42),
    ("M0V 0.55 @ 3.42d", 0.55, 0.54, 3.42),
    ("WD  0.60 @ 1.0d", 0.60, 0.012, 1.0),
    ("WD  0.60 @ 3.42d", 0.60, 0.012, 3.42),
    ("WD  0.60 @ 7.5d", 0.60, 0.012, 7.5),
]:
    P_s = P_d * 86400.0
    a_m = (G_SI * (0.86 + m2_ms) * MS * (P_s / (2*np.pi))**2)**(1/3)
    K1 = (2*np.pi*a_m / P_s) * (m2_ms / (0.86 + m2_ms)) / 1000.0  # km/s (sin i = 1)
    i_ecl = np.rad2deg(np.arccos(min(1.0, (R1_m + r2_rs*RS) / a_m)))
    # Geometric eclipse depth (ignoring secondary light for M/WD): (R2/R1)^2
    depth_geo = (r2_rs / 0.885)**2
    # Einstein self-lensing for WD: delta_SL = 2 * R_E^2 / R1^2 = 2 * (4 G M2 a / c^2) / R1^2
    c_si = 2.99792458e8
    R_E2 = 4.0 * G_SI * (m2_ms * MS) * a_m / (c_si**2)
    depth_SL = 2.0 * R_E2 / (R1_m**2)
    A_ell = alpha2 * (m2_ms / 0.86) * (R1_m / a_m)**3  # sin i = 1
    print(f"  {name:18s}: a={a_m/AU:.4f} AU, K1={K1:5.1f} km/s, i_ecl={i_ecl:4.1f}°, geo={depth_geo*100:5.2f}%, SL={depth_SL*1e6:5.1f} ppm, A_ell={A_ell*1e6:6.0f} ppm")


# =====================================================================
# ATTACK #6: 3D GALACTIC KINEMATIC AGE & RUNAWAY STRIPPING
# =====================================================================
print("\n" + "=" * 80)
print("ATTACK #6: 3D GALACTIC KINEMATIC AGE & RUNAWAY STRIPPING AUDIT")
print("=" * 80)

with open(f"{BASE}/archives_uv_orbit/galactic_orbit_results.json") as f:
    gorb = json.load(f)
print("galactic_orbit_results.json keys:", list(gorb.keys()))
for k in gorb:
    if k in ('zp_gala', 'raw_gala', 'kinematic_age', 'age_posteriors', 'summary', 'DR4_ZP_Gala') or 'age' in k.lower() or 'gala' in k.lower():
        print(f"  [{k}]:", json.dumps(gorb[k], indent=2)[:1200])

# Independently verify Galactic (U, V, W) velocity transformation for BOTH:
#   (a) Gaia DR4 catalog RV = +40.68 ± 4.89 km/s
#   (b) Round 2B template-shifted RV = +54.7 ± 4.9 km/s (what if RV is +14 km/s higher?!)
from astropy.coordinates import SkyCoord, Galactocentric
import astropy.units as u

print("\n=== Independent 3D Galactic Velocity (U,V,W) Check: Catalog RV=+40.7 vs Shifted RV=+54.7 km/s ===")
# Solar motion Schoenrich+2010: (U_sun, V_sun, W_sun) = (11.1, 12.24, 7.25) km/s
U_sun, V_sun, W_sun = 11.1, 12.24, 7.25
for rv_lbl, rv_val in [("Catalog DR4 RV = +40.68 km/s (ZP d=774.7 pc)", 40.68),
                       ("Catalog DR4 RV = +40.68 km/s (raw d=812.7 pc)", 40.68),
                       ("Round 2B +14 km/s Shift RV = +54.7 km/s (d=774.7 pc)", 54.70),
                       ("Extreme -2sig RV = +30.9 km/s (d=774.7 pc)", 30.90)]:
    d_use = 812.7 if 'raw' in rv_lbl else 774.7
    sc = SkyCoord(
        ra=156.44496175*u.deg, dec=27.05452722*u.deg,
        distance=d_use*u.pc,
        pm_ra_cosdec=-12.6572*u.mas/u.yr, pm_dec=+8.0154*u.mas/u.yr,
        radial_velocity=rv_val*u.km/u.s
    )
    gal = sc.galactic
    # Cartesian UVW (U toward Galactic center!)
    U_h = gal.velocity.d_x.to(u.km/u.s).value
    V_h = gal.velocity.d_y.to(u.km/u.s).value
    W_h = gal.velocity.d_z.to(u.km/u.s).value
    U_lsr, V_lsr, W_lsr = U_h + U_sun, V_h + V_sun, W_h + W_sun
    z_pc = d_use * np.sin(np.deg2rad(gal.b.deg)) + 20.8  # Sun z_0 = 20.8 pc (Bennett & Bovy 2019)
    # Approximate midplane vertical speed W0 via simple harmonic/disk potential: W0^2 ~ W^2 + nu^2 * z^2
    # Wait: use exact local vertical frequency nu ~ 70 km/s/kpc (or better, local MW potential Phi(z) -> ~1500 (km/s)^2 at z=0.677 kpc)
    # Check: from Round 1 Gala integration, at z=0.677 kpc, W_LSR=19.5 -> W0=43.5 => 2*DeltaPhi = 43.5^2 - 19.5^2 = 1512 (km/s)^2!
    W0_est = np.sqrt(W_lsr**2 + 1512.0 * (z_pc / 677.0)**1.6)
    v_pec_mid = np.sqrt(U_lsr**2 + V_lsr**2 + W0_est**2)
    # Approximate Z_max scaling and J_z ~ 0.5 * W0^2 / nu_eff (calibrated to Gala: W0=43.5 -> Jz=14.77, Zmax=0.994 kpc)
    Jz_est = 14.77 * (W0_est / 43.5)**2.1
    Zmax_est = 0.994 * (W0_est / 43.5)**1.15
    print(f"  {rv_lbl}:")
    print(f"    (U,V,W)_LSR = ({U_lsr:+.1f}, {V_lsr:+.1f}, {W_lsr:+.1f}) km/s | z={z_pc:.0f} pc | W0≈{W0_est:.1f} km/s | v_pec(mid)={v_pec_mid:.1f} km/s | Jz≈{Jz_est:.1f}, Zmax≈{Zmax_est:.2f} kpc")

# Independent Check of Runaway Dynamical Stripping Radius:
# a_strip = G M_* / v_kick^2  (exact numerical check + geometry sensitivity!)
print("\n=== Independent Runaway Dynamical Stripping Radius Audit ===")
v_kick_kms = 73.8  # midplane v_pec
a_strip_perp = (G_SI * 0.86 * MS / (v_kick_kms * 1e3)**2) / AU
# Exact 2-body unbinding condition for impulsive kick v_kick at angle theta to circular velocity v_K:
# Final speed v_f^2 = v_K^2 + v_kick^2 + 2 v_K v_kick cos(theta) >= 2 v_K^2 (escape)
# => v_K^2 - 2 v_kick cos(theta) v_K - v_kick^2 <= 0
# => v_K <= v_kick * (cos(theta) + sqrt(cos^2(theta) + 1))
# Wait: for circular orbit v_K = sqrt(GM/a), so a_unbind = GM / v_K^2 = a_strip_perp / (cos(theta) + sqrt(cos^2(theta) + 1))^2!
# Wait: check prograde (theta=0): v_K <= (1 + sqrt(2)) v_kick = 2.414 v_kick => a_unbind = a_strip_perp / 5.828 = 0.024 AU (MUCH STRONGER stripping!)
# Check perpendicular (theta=90°): v_K <= v_kick => a_unbind = a_strip_perp = 0.140 AU!
# Check retrograde (theta=180°): v_K <= (sqrt(2) - 1) v_kick = 0.414 v_kick => a_unbind = a_strip_perp / 0.1716 = 0.816 AU! (Wait: retrograde kick SLOWS the disk down so it plunges INTO the star on e -> 1!)
print(f"  For v_kick = {v_kick_kms:.1f} km/s, M_* = 0.86 M_sun:")
print(f"    Perpendicular kick (exact a_strip = GM/v^2): a_strip = {a_strip_perp:.4f} AU (matches 0.14 AU!)")
print(f"    Prograde kick (theta=0°):                    a_strip = {a_strip_perp/(1+np.sqrt(2))**2:.4f} AU (unbound beyond 0.024 AU!)")
print(f"    Wait - what if v_kick is ONLY the vertical kick W0 = 43.5 km/s (e.g., kicked from already-eccentric disk)?:")
a_strip_43 = (G_SI * 0.86 * MS / (43.5e3)**2) / AU
print(f"    At v_kick = 43.5 km/s:                       a_strip = {a_strip_43:.4f} AU (0.40 AU — right at 0.43 AU!!)")
print(f"    AND what if the dust was created AFTER ejection (by a surviving bound inner planet/binary at 0.43 AU, OR a 1–3 Gyr disk star heated by bar/GMC scattering, NOT a single-kick runaway)?!")

# Independent Bayesian Kinematic Age Sensitivity Audit (Checking Age 1-3 Gyr vs 6-8 Gyr & P(<100 Myr)!)
print("\n=== Independent Kinematic Age Posterior Sensitivity (Ting & Rix 2019 J_z + Holmberg+2009 3D UVW) ===")
# Ting & Rix (2019) Eq. 7: <J_z>(tau, R_g) = J_{z,0} + gamma(R_g) * tau^1.0  (exponential distribution p(J_z | tau) = (1/<Jz>) exp(-Jz/<Jz>)!)
# At R_g = 9.43 kpc: Ting & Rix (2019) Fig 3/Table 1 gives J_{z,0} ~ 1.0 kpc km/s, gamma ~ 1.6-2.0 kpc km/s / Gyr (actually ~1.8 at R=8-9.5 kpc)
# Check sensitivity to gamma = 1.8 (fiducial), 3.6 (2x outer-disk flare), and 5.0 (extreme heating) + SFH prior!
Jz_obs = 14.77
tau_grid = np.linspace(0.01, 13.0, 13000)
dtau = tau_grid[1] - tau_grid[0]

for lbl, jz0, gamma, prior_type in [
    ("Ting&Rix Fiducial (Jz0=1.0, gam=1.8, flat)", 1.0, 1.8, "flat"),
    ("Ting&Rix 2x Flare (Jz0=1.0, gam=3.6, flat)", 1.0, 3.6, "flat"),
    ("Ting&Rix 3x Extreme (Jz0=1.5, gam=5.4, flat)", 1.5, 5.4, "flat"),
    ("Ting&Rix Fiducial + Declining SFH exp(-t/8Gyr)", 1.0, 1.8, "sfh"),
]:
    mean_jz = jz0 + gamma * tau_grid
    like = (1.0 / mean_jz) * np.exp(-Jz_obs / mean_jz)
    prior = np.ones_like(tau_grid) if prior_type == "flat" else np.exp(-(13.0 - tau_grid)/8.0)  # wait: older = earlier = higher SFR!
    post = like * prior
    post /= np.sum(post) * dtau
    cdf = np.cumsum(post) * dtau
    med = float(tau_grid[np.searchsorted(cdf, 0.50)])
    p16 = float(tau_grid[np.searchsorted(cdf, 0.16)])
    p84 = float(tau_grid[np.searchsorted(cdf, 0.84)])
    p_100m = float(cdf[np.searchsorted(tau_grid, 0.10)])
    p_1g = float(cdf[np.searchsorted(tau_grid, 1.0)])
    p_2g = float(cdf[np.searchsorted(tau_grid, 2.0)])
    p_3g = float(cdf[np.searchsorted(tau_grid, 3.0)])
    print(f"  {lbl:46s}: med={med:.2f} Gyr [{p16:.2f}, {p84:.2f}] | P(<0.1G)={p_100m:.2e} | P(<1G)={p_1g:.4f} | P(<2G)={p_2g:.4f} | P(<3G)={p_3g:.4f}")

# Holmberg et al. (2009) 3D (U, V, W) velocity dispersion age-velocity relation:
# sigma_U = 39 * (t/10)^0.39, sigma_V = 25 * (t/10)^0.40, sigma_W = 20 * (t/10)^0.53 (in km/s, t in Gyr; floor at birth ~ 8, 6, 5 km/s)
# Using midplane (U, V, W0) = (-49, -32, 43.5) km/s (let's use exact values computed above!)
sc0 = SkyCoord(ra=156.44496175*u.deg, dec=27.05452722*u.deg, distance=774.7*u.pc,
               pm_ra_cosdec=-12.6572*u.mas/u.yr, pm_dec=+8.0154*u.mas/u.yr, radial_velocity=40.68*u.km/u.s)
U0 = sc0.galactic.velocity.d_x.to(u.km/u.s).value + U_sun
V0 = sc0.galactic.velocity.d_y.to(u.km/u.s).value + V_sun
W0 = 43.5
# Also check Holmberg WITH and WITHOUT birth dispersion floor!
for lbl, fl in [("Holmberg+09 3D UVW (pure power law, NO birth floor)", (0,0,0)),
                ("Holmberg+09 3D UVW (realistic birth floor 10,8,6 km/s)", (10,8,6))]:
    sU = np.hypot(fl[0], 39.0 * (tau_grid / 10.0)**0.39)
    sV = np.hypot(fl[1], 25.0 * (tau_grid / 10.0)**0.40)
    sW = np.hypot(fl[2], 20.0 * (tau_grid / 10.0)**0.53)
    # 3D Gaussian likelihood p(U,V,W | tau)
    like = (1.0 / (sU * sV * sW)) * np.exp(-0.5 * ((U0/sU)**2 + (V0/sV)**2 + (W0/sW)**2))
    post = like / (np.sum(like) * dtau)
    cdf = np.cumsum(post) * dtau
    med = float(tau_grid[np.searchsorted(cdf, 0.50)])
    p16 = float(tau_grid[np.searchsorted(cdf, 0.16)])
    p84 = float(tau_grid[np.searchsorted(cdf, 0.84)])
    p_100m = float(cdf[np.searchsorted(tau_grid, 0.10)])
    p_1g = float(cdf[np.searchsorted(tau_grid, 1.0)])
    p_2g = float(cdf[np.searchsorted(cdf, 0.02)])  # placeholder
    p_lt2 = float(cdf[np.searchsorted(tau_grid, 2.0)])
    p_lt3 = float(cdf[np.searchsorted(tau_grid, 3.0)])
    print(f"  {lbl:54s}: med={med:.2f} Gyr [{p16:.2f}, {p84:.2f}] | P(<0.1G)={p_100m:.2e} | P(<1G)={p_1g:.4e} | P(<2G)={p_lt2:.4f} | P(<3G)={p_lt3:.4f}")
