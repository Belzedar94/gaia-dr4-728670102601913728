#!/usr/bin/env python3
"""
Attack #7: Trojan Dust Fountain Physical Consistency Audit (H/R=0.275, i=16 deg Trojan Stability,
Collisional Cascade Timescale & Mass Budget, Simultaneous Core-Collapse Paradox)
AND Single Canonical Parameter Reconciliation Audit across ALL Raw Source Files!
"""
import json, os
import numpy as np
from scipy.integrate import solve_ivp

BASE = "analysis/deep_forensics_2026/data"
OUT_DIR = f"{BASE}/round3_red_team"

# =====================================================================
# PART 1: EXACT H/R, ALBEDO, AND HIGH-INCLINATION TROJAN STABILITY CHECK
# =====================================================================
print("=" * 80)
print("ATTACK #7A: H/R = 0.275 (i ~ 16 deg) & HIGH-INCLINATION TROJAN STABILITY AUDIT")
print("=" * 80)

with open(f"{BASE}/round2_unified_physics/round2c_rt_summary.json") as f:
    r2c_rt = json.load(f)
with open(f"{BASE}/round2_unified_physics/round2c_dynamics_summary.json") as f:
    r2c_dyn = json.load(f)
with open(f"{BASE}/physics_theory/coupled_rt_breakthrough.json") as f:
    r1_rt = json.load(f)

print("round2c_rt_summary keys:", list(r2c_rt.keys()))
# Print albedo, L_IR/L_*, H/R for top fluffy models in r1_rt and r2c_rt!
for src_name, d in [("Round 1 coupled_rt_breakthrough", r1_rt), ("Round 2C round2c_rt_summary", r2c_rt)]:
    print(f"\n--- {src_name} ---")
    if isinstance(d, dict):
        for k, v in d.items():
            if any(w in k.lower() for w in ['por75_sil', 'por85_sil', 'best', 'fits', 'models']):
                if isinstance(v, dict):
                    for kk in list(v.keys())[:15]:
                        if 'por75' in kk or 'por85' in kk or 'sil_carb' in kk:
                            item = v[kk]
                            if isinstance(item, dict):
                                sub = {ik: item[ik] for ik in ['a_min', 'q', 'r_au', 'L_ir_Lstar', 'f_ir', 'omega_eff', 'H_over_R', 'chi2_tot', 'M_dust_Mmoon', 'beta_max', 'f_scat_550'] if ik in item}
                                print(f"  {k}[{kk}]: {sub}")
                elif isinstance(v, list) and len(v) > 0 and isinstance(v[0], dict):
                    for item in v:
                        nm = item.get('species', item.get('model', item.get('name', '')))
                        if 'por75_sil' in str(nm) or 'por85_sil' in str(nm) or nm == 'sil_carb_85_15':
                            sub = {ik: item[ik] for ik in ['species', 'model', 'a_min', 'q', 'r_best', 'L_ir_Lstar', 'f_ir', 'omega_eff', 'H_over_R', 'chi2_tot', 'chi2_tot_cov', 'beta_max', 'f_scat_550'] if ik in item}
                            print(f"  {k}: {sub}")

# Exact energy-conservation check for H/R:
# If star is surrounded by dust belt of vertical half-opening angle theta_H = arctan(H/R) ~ H/R (so solid angle fraction = sin(theta_H) ~ H/R for +-H),
# then fraction of starlight intercepted is f_int = (H/R) * <1 - exp(-tau_los)>,
# and fraction ABSORBED (re-radiated in IR) is L_IR / L_* = f_int * (1 - omega_eff)!
# WAIT A SECOND! CHECK THE FACTOR OF 2 IN THAT EQUATION!!
# Solid angle of equatorial belt from latitude -theta to +theta is:
#   Omega = int_0^{2pi} dphi int_{-theta}^{+theta} cos(b) db = 4*pi * sin(theta)!!
#   Fraction of 4*pi sky covered = Omega / (4*pi) = sin(theta) = H / sqrt(R^2 + H^2) ~ H/R!
#   Wait: IF H is the Gaussian scale height (half-thickness) and dust extends +-H, then full thickness is 2H, so solid angle = 4*pi * (H/R), fraction = H/R!
#   Let's check: for blackbody (omega_eff = 0), L_IR/L_* = 0.0184, <1-e^-tau> = 0.2358 -> H/R = 0.0184 / 0.2358 = 0.0780 (theta = 4.5 deg)!
#   For fluffy porous silicate+15%C (omega_eff = 0.716), (1 - omega_eff) = 0.284 -> H/R = 0.0780 / 0.284 = 0.275 (theta = 15.9 deg)!
#   WAIT A SECOND!! CHECK WHAT HAPPENS FOR FORWARD-SCATTERING GRAINS (g = 0.95–0.98)!!
#   STOP EVERYTHING!! READ THIS PHYSICS EQUATION TWICE!!
#   When a photon hits a grain with g = <cos(theta_scat)> = 0.98 (angle ~ 11 deg!),
#   the SCATTERED photon continues FORWARD INTO THE SAME DUST BELT (or is only deflected by ~11 deg, NOT removed from the line of sight or the belt!!)!
#   Even MORE crucially: in an extinction measurement of a POINT-LIKE STAR (angular radius R_*/r = 0.0097 rad = 0.56 deg << scattering angle 11 deg!),
#   ALL forward-scattered photons at theta > 0.56 deg DO leave the stellar beam, so tau_ext = tau_abs + tau_sca IS the true extinction optical depth!
#   HOWEVER, a photon scattered by 11 deg stays INSIDE an equatorial belt of half-opening angle 16 deg and has a HIGH probability of being ABSORBED on a SECOND scattering inside an optically thick (tau ~ 1-2) clump (multiple scattering reduces effective albedo omega_eff -> omega_eff_mult!!)!
#   Let's compute the exact reduction in H/R from:
#     (a) Darker 20% carbon (por85_sil_carb20 -> lower single-scattering albedo!)
#     (b) Multiple-scattering / forward-scattering trapping inside tau ~ 1-2 clumps!
print("\n=== Exact H/R and Albedo Energy-Conservation Audit ===")
f_ir_nom = 0.0184
mean_block = 0.2358
for lbl, om in [
    ("Blackbody (omega=0.00)", 0.00),
    ("por85_sil_carb20 (20% C, est omega~0.60)", 0.60),
    ("por75_sil_carb15 (15% C, single-scat omega=0.716)", 0.716),
    ("Effective multiple-scat (g=0.96, tau_clump=1.5 -> om_eff~0.45)", 0.45),
]:
    hr = f_ir_nom / (mean_block * (1.0 - om))
    inc_deg = np.rad2deg(np.arcsin(min(hr, 1.0)))
    vz_kms = 42.43 * hr
    vrel_kms = np.sqrt(2.0) * vz_kms
    print(f"  {lbl:62s}: H/R = {hr:.3f} -> i_rms = {inc_deg:4.1f} deg, v_z = {vz_kms:4.1f} km/s, v_rel = {vrel_kms:4.1f} km/s")

# NOW RUN AN INDEPENDENT 3D SYMPLECTIC / RK45 CIRCULAR RESTRICTED 3-BODY INTEGRATION
# TO TEST WHETHER A 0.165 M_J SATURN-MASS PLANET STABLY HOLDS i = 5, 12, 16, 20, 25, 30 DEG TROJANS AT L4!!
print("\n=== Independent 3D Restricted 3-Body Test: Can M_p = 0.165 M_J Hold i = 16–30 deg Trojans? ===")
# Normalized units: G(M_*+M_p) = 1, a_p = 1, n = 1, period = 2*pi.
# Mass ratio mu = M_p / (M_* + M_p) = (0.165 * 0.000954588) / 0.860 = 1.831e-4
mu = (0.165 * 0.000954588) / (0.860 + 0.165 * 0.000954588)
print(f"Mass ratio mu = {mu:.6e} (M_p = 0.165 M_J, M_* = 0.860 M_sun)")

# Rotating frame equations of motion (Star at (-mu, 0, 0), Planet at (1-mu, 0, 0)):
# x'' - 2 y' = x - (1-mu)*(x+mu)/r1^3 - mu*(x-(1-mu))/r2^3
# y'' + 2 x' = y - (1-mu)*y/r1^3       - mu*y/r2^3
# z''        =   - (1-mu)*z/r1^3       - mu*z/r2^3
def cr3bp_rhs(t, s):
    x, y, z, vx, vy, vz = s
    r1 = np.sqrt((x + mu)**2 + y**2 + z**2)
    r2 = np.sqrt((x - (1.0 - mu))**2 + y**2 + z**2)
    ax = 2.0*vy + x - (1.0 - mu)*(x + mu)/(r1**3) - mu*(x - (1.0 - mu))/(r2**3)
    ay = -2.0*vx + y - (1.0 - mu)*y/(r1**3) - mu*y/(r2**3)
    az = -(1.0 - mu)*z/(r1**3) - mu*z/(r2**3)
    return [vx, vy, vz, ax, ay, az]

# Integrate for 500 orbits (~150 years, >15 libration periods!) at inclinations i = 5, 12, 16, 20, 25, 30, 35 deg
# Initial condition: circular inclined orbit with a = 1, ascending node at L4 (theta = 60 deg + dtheta_0 = 75 deg so finite libration!)
t_end = 500.0 * 2.0 * np.pi  # 500 orbits = 149 years!
for inc_deg in [5.0, 12.0, 16.0, 20.0, 25.0, 30.0, 35.0, 40.0]:
    inc = np.deg2rad(inc_deg)
    # Place particle at node at azimuthal angle theta0 = 70 deg (10 deg offset from L4 -> realistic tadpole!)
    th0 = np.deg2rad(70.0)
    # Inertial pos at t=0: (cos th0, sin th0, 0), inertial vel: (-sin th0 * cos inc, cos th0 * cos inc, sin inc)
    # Rotating frame pos = inertial pos - (mu, 0, 0) [barycentric! star at -mu, planet at 1-mu]
    # Wait: centered on star at -mu: r_from_star = (cos th0, sin th0, 0) -> x = cos(th0) - mu, y = sin(th0), z = 0
    # Inertial v relative to star = (-sin th0 cos inc, cos th0 cos inc, sin inc)
    # Rotating frame v = v_inert - omega x r = (vx_in + y, vy_in - x, vz_in) [note omega=(0,0,1), omega x r = (-y, x, 0)]
    x0 = np.cos(th0) - mu
    y0 = np.sin(th0)
    z0 = 0.0
    vx_in = -np.sin(th0) * np.cos(inc)
    vy_in =  np.cos(th0) * np.cos(inc)
    vz_in =  np.sin(inc)
    vx0 = vx_in + y0
    vy0 = vy_in - x0
    vz0 = vz_in

    sol = solve_ivp(cr3bp_rhs, [0, t_end], [x0, y0, z0, vx0, vy0, vz0],
                    method='DOP853', rtol=1e-10, atol=1e-12, max_step=0.25)
    xs, ys, zs = sol.y[0], sol.y[1], sol.y[2]
    # Synodic longitude relative to star:
    thetas = np.rad2deg(np.arctan2(ys, xs + mu)) % 360.0
    z_max = float(np.max(np.abs(zs)))
    th_min, th_max = float(np.min(thetas)), float(np.max(thetas))
    # Check if trapped in L4 tadpole (0 < theta < 180)
    trapped_l4 = bool((th_min > 5.0) and (th_max < 175.0))
    # Check Jacobi constant conservation
    r1 = np.sqrt((xs + mu)**2 + ys**2 + zs**2)
    r2 = np.sqrt((xs - (1.0 - mu))**2 + ys**2 + zs**2)
    CJ = (xs**2 + ys**2) + 2*(1-mu)/r1 + 2*mu/r2 - (sol.y[3]**2 + sol.y[4]**2 + sol.y[5]**2)
    dCJ = float(np.max(np.abs(CJ - CJ[0])))
    print(f"  i = {inc_deg:4.1f}° (H/R={np.sin(inc):.3f}): L4_trapped={str(trapped_l4):5s} | θ ∈ [{th_min:5.1f}°, {th_max:5.1f}°] | z_max={z_max:.3f} | ΔC_J={dCJ:.1e}")

# =====================================================================
# PART 2: CANONICAL PARAMETER RECONCILIATION ACROSS ALL RAW FILES
# =====================================================================
print("\n" + "=" * 80)
print("ATTACK #7B: SINGLE CANONICAL PARAMETER RECONCILIATION AUDIT")
print("=" * 80)

# Read ALL primary raw metadata JSONs on disk!
with open(f"{BASE}/gaia_dr4/archive_verification.json") as f:
    av = json.load(f)
with open(f"{BASE}/round2_binary_rvs/target_dr4_rvs_metadata.json") as f:
    rm = json.load(f)
with open(f"{BASE}/physics_theory/audit_observables.json") as f:
    ao = json.load(f)
with open(f"{BASE}/archives_uv_orbit/galactic_orbit_results.json") as f:
    go = json.load(f)
with open(f"{BASE}/archives_uv_orbit/quantitative_astrophysics_bounds.json") as f:
    qb = json.load(f)
with open(f"{BASE}/round2_longterm_clock/task1_91yr_phase_lock.json") as f:
    t1 = json.load(f)

print("\n--- Raw Gaia DR4 Archive Verification ---")
print(json.dumps(av, indent=2)[:2500])

print("\n--- Raw Target DR4 RVS Metadata ---")
print(json.dumps(rm, indent=2)[:1500])

print("\n--- Physics Theory audit_observables.json (stellar / SED) ---")
print(json.dumps(ao, indent=2)[:2000])

print("\n--- Quantitative Astrophysics Bounds ---")
print(json.dumps(qb, indent=2)[:1500])

# Exact arithmetic consistency check on Stellar Parameters!
# Using canonical Gaia DR4 ZP-corrected parallax: plx_ZP = 1.2908 ± 0.0212 mas -> d = 1000 / 1.2908 = 774.71 ± 12.72 pc!
# (Check why Physics Theory / Round 2C wrote "777 pc"!)
# Check L_* = 4*pi*R_*^2 * sigma_SB * T_eff^4:
SIGMA_SB = 5.670374419e-8; RSUN = 6.957e8; LSUN = 3.828e26
print("\n=== Stefan-Boltzmann & Keplerian Exact Self-Consistency Check ===")
for lbl, teff, r_rsun, m_msun, p_d in [
    ("Forensic R1 (T=5348, R=0.87, d=775)", 5348, 0.870, 0.860, 108.6435),
    ("Physics R1/R2C (T=5450, R=0.885, M=0.86)", 5450, 0.885, 0.860, 108.6435),
    ("Physics R1 (P=109.15, M=0.86)", 5450, 0.885, 0.860, 109.15),
    ("Round2B (T=5450, R=0.85, M=0.86)", 5450, 0.850, 0.860, 108.6435),
    ("Canonical M=0.876 (G8V/K0V), T=5450, R=0.885", 5450, 0.885, 0.876, 108.6435),
]:
    L_lsun = 4*np.pi*(r_rsun*RSUN)**2 * SIGMA_SB * (teff**4) / LSUN
    G_SI = 6.67430e-11; MSUN = 1.98847e30; AU = 1.495978707e11
    Ps = p_d * 86400.0
    a_au = (G_SI * m_msun * MSUN * (Ps / (2*np.pi))**2)**(1/3) / AU
    v_k = (2*np.pi * a_au * AU / Ps) / 1000.0
    T_bb = teff * np.sqrt(r_rsun * RSUN / (2.0 * a_au * AU))
    print(f"  {lbl:45s}: L={L_lsun:.4f} L_sun | a={a_au:.4f} AU | v_K={v_k:.2f} km/s | T_BB(a)={T_bb:.1f} K")
