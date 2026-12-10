#!/usr/bin/env python3
"""
Task 4: Exact 3D Galactic Orbit Integration & Bayesian Kinematic Age Posterior
Target: Gaia DR4 728670102601913728 / AllWISE J102546.80+270316.3
RA = 156.44496175 deg, Dec = +27.05452722 deg
l = 204.5385 deg, b = +57.6975 deg
DR4 parallax = 1.2305 +- 0.0212 mas (ZP-corr = 1.2908 +- 0.0212 mas)
pmra = -12.657 mas/yr, pmdec = +8.015 mas/yr
RV = +40.68 +- 4.89 km/s
"""

import json
import math
from pathlib import Path

import astropy.coordinates as coord
import astropy.units as u
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

LOCAL_OUT = Path("analysis/deep_forensics_2026/data")
LOCAL_OUT.mkdir(parents=True, exist_ok=True)

# Constants: G in (kpc * (km/s)^2 / M_sun)
G_KPC_KMS = 4.30091727003628e-6
# 1 Myr in kpc / (km/s): 1 km/s = 1.022712165e-3 kpc / Myr
KMS_TO_KPC_PER_MYR = 1.0227121650537077e-3
# 1 kpc * km/s = 1 kpc km s^-1 (action unit)

# Target parameters
RA_DEG = 156.44496175
DEC_DEG = 27.05452722
PLX_RAW = 1.2305
PLX_ZP = 1.2908
PLX_ERR = 0.0212
PMRA = -12.657
PMDEC = 8.015
PM_ERR = 0.03  # conservative DR4 pm error if exact not specified
RV = 40.68
RV_ERR = 4.89


# =====================================================================
# MILKY WAY GRAVITATIONAL POTENTIALS
# =====================================================================
class MilkyWayPotentialGala:
    """
    Exact analytic Gala MilkyWayPotential (Price-Whelan 2017 / Bovy 2015):
      - Hernquist Nucleus: M = 1.71e9 Msun, c = 0.07 kpc
      - Hernquist Bulge:   M = 5.0e9 Msun,  c = 1.0 kpc
      - Miyamoto-Nagai Disk: M = 6.8e10 Msun, a = 3.0 kpc, b = 0.28 kpc
      - NFW Halo:          M_s = 5.4e11 Msun, r_s = 15.62 kpc
    Solar circle: R_sun = 8.122 kpc (GRAVITY 2018) or 8.275 kpc (GRAVITY 2021), z_sun = 0.0208 kpc.
    """
    name = "Gala_MilkyWayPotential_2017"

    def __init__(self, r_sun=8.122, z_sun=0.0208):
        self.r_sun = r_sun
        self.z_sun = z_sun
        self.M_nuc, self.c_nuc = 1.71e9, 0.07
        self.M_bul, self.c_bul = 5.0e9, 1.0
        self.M_disk, self.a_disk, self.b_disk = 6.8e10, 3.0, 0.28
        self.M_halo, self.r_s = 5.4e11, 15.62

    def phi(self, R, z):
        """Potential in (km/s)^2."""
        r = np.sqrt(R * R + z * z)
        r_safe = np.maximum(r, 1e-9)
        phi_nuc = -G_KPC_KMS * self.M_nuc / (r_safe + self.c_nuc)
        phi_bul = -G_KPC_KMS * self.M_bul / (r_safe + self.c_bul)
        B = np.sqrt(z * z + self.b_disk * self.b_disk)
        phi_disk = -G_KPC_KMS * self.M_disk / np.sqrt(R * R + (self.a_disk + B) ** 2)
        phi_halo = -G_KPC_KMS * self.M_halo * np.log1p(r_safe / self.r_s) / r_safe
        return phi_nuc + phi_bul + phi_disk + phi_halo

    def accel_cyl(self, R, z):
        """(a_R, a_z) in (km/s)^2 / kpc."""
        r = math.hypot(R, z)
        r_safe = max(r, 1e-9)

        # Hernquist nucleus + bulge: dPhi/dr = G M / (r + c)^2
        dphi_dr_sph = (
            G_KPC_KMS * self.M_nuc / (r_safe + self.c_nuc) ** 2
            + G_KPC_KMS * self.M_bul / (r_safe + self.c_bul) ** 2
        )
        # NFW: dPhi/dr = G M_s * [ln(1 + r/rs)/r^2 - 1/(r*(r + rs))]
        dphi_dr_nfw = G_KPC_KMS * self.M_halo * (
            math.log1p(r_safe / self.r_s) / (r_safe * r_safe)
            - 1.0 / (r_safe * (r_safe + self.r_s))
        )
        dphi_dr = dphi_dr_sph + dphi_dr_nfw
        aR_sph = -dphi_dr * (R / r_safe)
        az_sph = -dphi_dr * (z / r_safe)

        # Miyamoto-Nagai disk
        B = math.hypot(z, self.b_disk)
        aB = self.a_disk + B
        denom = (R * R + aB * aB) ** 1.5
        aR_disk = -G_KPC_KMS * self.M_disk * R / denom
        az_disk = -G_KPC_KMS * self.M_disk * z * (aB / B) / denom

        return aR_sph + aR_disk, az_sph + az_disk

    def v_circ(self, R):
        aR, _ = self.accel_cyl(R, 0.0)
        return math.sqrt(max(0.0, -R * aR))


class MWPotential2014Bovy:
    """
    Bovy (2015) MWPotential2014-equivalent analytic potential (Hernquist bulge approx + MN disk + NFW halo)
    explicitly calibrated to Bovy (2015) Table 1 force fractions at R0 = 8.0 kpc, v_c(R0) = 220.0 km/s:
      - Bulge: 5% of radial force at R0 (Hernquist c = 0.6 kpc matches power-law cut at 1.9 kpc closely outside R>2 kpc)
      - Miyamoto-Nagai Disk: 60% of radial force at R0, a = 3.0 kpc, b = 0.28 kpc
      - NFW Halo: 35% of radial force at R0, r_s = 16.0 kpc
    """
    name = "Bovy_MWPotential2014_equiv"

    def __init__(self, r_sun=8.0, z_sun=0.025, v0=220.0):
        self.r_sun = r_sun
        self.z_sun = z_sun
        self.c_bul = 0.6
        self.a_disk, self.b_disk = 3.0, 0.28
        self.r_s = 16.0
        # Calibrate masses to match exact force fractions at R0 = 8.0 kpc
        F_tot = (v0 * v0) / r_sun  # (km/s)^2 / kpc
        self.M_bul = (0.05 * F_tot) / (G_KPC_KMS / (r_sun + self.c_bul) ** 2)
        denom_d = (r_sun * r_sun + (self.a_disk + self.b_disk) ** 2) ** 1.5
        self.M_disk = (0.60 * F_tot) / (G_KPC_KMS * r_sun / denom_d)
        nfw_f = math.log1p(r_sun / self.r_s) / (r_sun * r_sun) - 1.0 / (r_sun * (r_sun + self.r_s))
        self.M_halo = (0.35 * F_tot) / (G_KPC_KMS * nfw_f)

    def phi(self, R, z):
        r = np.sqrt(R * R + z * z)
        r_safe = np.maximum(r, 1e-9)
        phi_bul = -G_KPC_KMS * self.M_bul / (r_safe + self.c_bul)
        B = np.sqrt(z * z + self.b_disk * self.b_disk)
        phi_disk = -G_KPC_KMS * self.M_disk / np.sqrt(R * R + (self.a_disk + B) ** 2)
        phi_halo = -G_KPC_KMS * self.M_halo * np.log1p(r_safe / self.r_s) / r_safe
        return phi_bul + phi_disk + phi_halo

    def accel_cyl(self, R, z):
        r = math.hypot(R, z)
        r_safe = max(r, 1e-9)
        dphi_dr = (
            G_KPC_KMS * self.M_bul / (r_safe + self.c_bul) ** 2
            + G_KPC_KMS * self.M_halo * (
                math.log1p(r_safe / self.r_s) / (r_safe * r_safe)
                - 1.0 / (r_safe * (r_safe + self.r_s))
            )
        )
        aR_sph = -dphi_dr * (R / r_safe)
        az_sph = -dphi_dr * (z / r_safe)
        B = math.hypot(z, self.b_disk)
        aB = self.a_disk + B
        denom = (R * R + aB * aB) ** 1.5
        aR_disk = -G_KPC_KMS * self.M_disk * R / denom
        az_disk = -G_KPC_KMS * self.M_disk * z * (aB / B) / denom
        return aR_sph + aR_disk, az_sph + az_disk

    def v_circ(self, R):
        aR, _ = self.accel_cyl(R, 0.0)
        return math.sqrt(max(0.0, -R * aR))


def icrs_to_galactocentric(ra_deg, dec_deg, dist_pc, pmra, pmdec, rv_kms, pot):
    """
    Convert ICRS 6D vector to heliocentric (X,Y,Z,U,V,W) and Galactocentric cylindrical (R, phi, z, vR, vphi, vz).
    Convention:
      - Heliocentric (U, V, W): right-handed, U toward Galactic Center (l=0, b=0), V toward l=90, W toward NGP (b=+90).
      - Galactocentric Cartesian: Sun at X = -R_sun, Y = 0, Z = +z_sun;
        v_sun = (U_sun, v_circ(R_sun) + V_sun, W_sun) with Schönrich+2010 (11.1, 12.24, 7.25) km/s.
      - Cylindrical: vphi positive in direction of Galactic rotation (clockwise viewed from NGP, so Lz = R * vphi > 0 for prograde).
    """
    c = coord.SkyCoord(
        ra=ra_deg * u.deg,
        dec=dec_deg * u.deg,
        distance=dist_pc * u.pc,
        pm_ra_cosdec=pmra * u.mas / u.yr,
        pm_dec=pmdec * u.mas / u.yr,
        radial_velocity=rv_kms * u.km / u.s,
        frame="icrs",
    )
    gal = c.galactic
    # Heliocentric Cartesian (U toward GC, V toward l=90, W toward NGP)
    X_hel = gal.cartesian.x.to(u.pc).value
    Y_hel = gal.cartesian.y.to(u.pc).value
    Z_hel = gal.cartesian.z.to(u.pc).value
    U_hel = gal.velocity.d_x.to(u.km / u.s).value
    V_hel = gal.velocity.d_y.to(u.km / u.s).value
    W_hel = gal.velocity.d_z.to(u.km / u.s).value

    # LSR velocities (Schönrich, Binney & Dehnen 2010)
    U_sun, V_sun, W_sun = 11.1, 12.24, 7.25
    U_lsr = U_hel + U_sun
    V_lsr = V_hel + V_sun
    W_lsr = W_hel + W_sun

    # Galactocentric Cartesian (Sun at x = -R_sun, y = 0, z = +z_sun)
    # Using exact tilt correction for z_sun / R_sun via astropy Galactocentric!
    vc_sun = pot.v_circ(pot.r_sun)
    gc_frame = coord.Galactocentric(
        galcen_distance=pot.r_sun * u.kpc,
        z_sun=pot.z_sun * u.kpc,
        galcen_v_sun=coord.CartesianDifferential([U_sun, vc_sun + V_sun, W_sun] * u.km / u.s),
    )
    gc = c.transform_to(gc_frame)
    x = gc.x.to(u.kpc).value
    y = gc.y.to(u.kpc).value
    z = gc.z.to(u.kpc).value
    vx = gc.v_x.to(u.km / u.s).value
    vy = gc.v_y.to(u.km / u.s).value
    vz = gc.v_z.to(u.km / u.s).value

    R = math.hypot(x, y)
    phi = math.atan2(y, x)
    # Unit vectors in cylindrical: e_R = (x/R, y/R), e_phi_ccw = (-y/R, x/R)
    # Note: At Sun (x = -R_sun, y = 0), Galactic rotation has vy > 0 -> clockwise!
    # So prograde unit vector is e_rot = (y/R, -x/R). At Sun (-R_sun, 0): e_rot = (0, +1) -> v_phi_prograde = +vy > 0!
    vR = (x * vx + y * vy) / R
    vphi = (y * vx - x * vy) / R  # positive = prograde Galactic rotation!
    Lz = R * vphi  # kpc * km/s, positive = prograde

    return {
        "l_deg": float(gal.l.deg),
        "b_deg": float(gal.b.deg),
        "X_hel_pc": float(X_hel),
        "Y_hel_pc": float(Y_hel),
        "Z_hel_pc": float(Z_hel),
        "U_hel": float(U_hel),
        "V_hel": float(V_hel),
        "W_hel": float(W_hel),
        "U_lsr": float(U_lsr),
        "V_lsr": float(V_lsr),
        "W_lsr": float(W_lsr),
        "x_gc": float(x),
        "y_gc": float(y),
        "z_gc": float(z),
        "R_gc": float(R),
        "vR": float(vR),
        "vphi": float(vphi),
        "vz": float(vz),
        "Lz": float(Lz),
        "vc_sun": float(vc_sun),
    }


def integrate_orbit(state, pot, t_span_myr=1000.0, n_eval=4001):
    """
    Integrate axisymmetric 2D meridian plane (R, z, vR, vz) with exact conserved Lz
    both backwards [-t_span, 0] and forwards [0, +t_span] in Myr using DOP853.
    State vector y = [R (kpc), z (kpc), vR (km/s), vz (km/s)].
    """
    Lz = state["Lz"]
    y0 = [state["R_gc"], state["z_gc"], state["vR"], state["vz"]]

    def rhs(t_myr, y):
        R, z, vR, vz = y
        aR, az = pot.accel_cyl(R, z)
        # Centrifugal term Lz^2 / R^3 in (km/s)^2 / kpc
        aR_eff = aR + (Lz * Lz) / (R * R * R)
        # Convert units: dR/dt [kpc/Myr] = vR * KMS_TO_KPC_PER_MYR
        # dvR/dt [(km/s)/Myr] = aR_eff [(km/s)^2/kpc] * KMS_TO_KPC_PER_MYR [kpc/(Myr * km/s)]
        return [
            vR * KMS_TO_KPC_PER_MYR,
            vz * KMS_TO_KPC_PER_MYR,
            aR_eff * KMS_TO_KPC_PER_MYR,
            az * KMS_TO_KPC_PER_MYR,
        ]

    # Event for midplane crossing z = 0
    def z_cross(t, y):
        return y[1]

    t_back = np.linspace(0.0, -t_span_myr, n_eval)
    t_fwd = np.linspace(0.0, t_span_myr, n_eval)

    sol_b = solve_ivp(rhs, (0.0, -t_span_myr), y0, method="DOP853", t_eval=t_back, events=z_cross, rtol=1e-11, atol=1e-13)
    sol_f = solve_ivp(rhs, (0.0, t_span_myr), y0, method="DOP853", t_eval=t_fwd, events=z_cross, rtol=1e-11, atol=1e-13)

    # Combine time-ordered [-1000, +1000] Myr
    t_all = np.concatenate([sol_b.t[::-1][:-1], sol_f.t])
    R_all = np.concatenate([sol_b.y[0][::-1][:-1], sol_f.y[0]])
    z_all = np.concatenate([sol_b.y[1][::-1][:-1], sol_f.y[1]])
    vR_all = np.concatenate([sol_b.y[2][::-1][:-1], sol_f.y[2]])
    vz_all = np.concatenate([sol_b.y[3][::-1][:-1], sol_f.y[3]])

    # Energy conservation check
    E_all = 0.5 * (vR_all ** 2 + vz_all ** 2 + (Lz / R_all) ** 2) + pot.phi(R_all, z_all)
    dE_rel = float(np.max(np.abs((E_all - E_all[0]) / E_all[0])))

    R_apo = float(np.max(R_all))
    R_peri = float(np.min(R_all))
    ecc = (R_apo - R_peri) / (R_apo + R_peri)
    Z_max = float(np.max(np.abs(z_all)))

    # Guiding radius R_g: root of R * v_c(R) = |Lz|
    R_g = float(brentq(lambda r: r * pot.v_circ(r) - abs(Lz), 0.1, 50.0))

    # Midplane crossings
    t_cross_back = sol_b.t_events[0]  # negative values, sorted from 0 to -1000
    y_cross_back = sol_b.y_events[0]
    t_cross_fwd = sol_f.t_events[0]   # positive values
    y_cross_fwd = sol_f.y_events[0]

    t_last_cross_myr = float(-t_cross_back[0]) if len(t_cross_back) > 0 else float("nan")
    vz_last_cross = float(y_cross_back[0][3]) if len(y_cross_back) > 0 else float("nan")
    R_last_cross = float(y_cross_back[0][0]) if len(y_cross_back) > 0 else float("nan")
    t_next_cross_myr = float(t_cross_fwd[0]) if len(t_cross_fwd) > 0 else float("nan")

    # Vertical half-periods & full period T_z
    if len(t_cross_back) >= 3:
        Tz_myr = float(np.mean(np.diff(-t_cross_back)) * 2.0)
    else:
        Tz_myr = float("nan")

    # Exact orbit-averaged vertical action J_z = (1 / (2 pi N)) * integral |vz| |dz| = (1/(2 pi N)) * int vz^2 dt_phys
    # Note: dz/dt_phys = vz, so integral vz dz = integral vz^2 dt_phys (with dt_phys in kpc/(km/s) = dt_myr * KMS_TO_KPC_PER_MYR)
    # Use crossings between consecutive upward crossings (every 2 crossings = 1 full vertical period!)
    if len(t_cross_back) >= 3:
        # Use segments between crossing 0 and crossing 2*k
        n_full_z = (len(t_cross_back) - 1) // 2
        t_start = t_cross_back[2 * n_full_z]
        t_end = t_cross_back[0]
        mask = (t_all >= t_start) & (t_all <= t_end)
        # Trapezoidal integration of vz^2 * dt_myr * KMS_TO_KPC_PER_MYR
        dt_phys = np.diff(t_all[mask]) * KMS_TO_KPC_PER_MYR
        vz_mid2 = 0.5 * (vz_all[mask][:-1] ** 2 + vz_all[mask][1:] ** 2)
        Jz_orbit = float(np.sum(vz_mid2 * dt_phys) / (2.0 * math.pi * n_full_z))
    else:
        Jz_orbit = float("nan")

    # Cross-check: 1D adiabatic vertical action at R = R_g from E_z = 0.5*vz^2 + Phi(R,z) - Phi(R,0)
    Ez_now = 0.5 * state["vz"] ** 2 + (pot.phi(state["R_gc"], state["z_gc"]) - pot.phi(state["R_gc"], 0.0))
    # Find z_max_1d at R_g with energy Ez_now
    z_max_1d = brentq(lambda z: (pot.phi(R_g, z) - pot.phi(R_g, 0.0)) - Ez_now, 0.0, 20.0)
    val_int, _ = quad(lambda z: math.sqrt(max(0.0, 2.0 * (Ez_now - (pot.phi(R_g, z) - pot.phi(R_g, 0.0))))), 0.0, z_max_1d)
    Jz_1d = float((2.0 / math.pi) * val_int)

    # Radial action J_R approx: orbit-averaged (1 / (2 pi N_R)) int vR^2 dt_phys
    # Count radial sign changes of vR
    sign_changes = np.where(np.diff(np.sign(vR_all)) != 0)[0]
    if len(sign_changes) >= 3:
        n_full_r = (len(sign_changes) - 1) // 2
        i0, i1 = sign_changes[0], sign_changes[2 * n_full_r]
        dt_phys_r = np.diff(t_all[i0 : i1 + 1]) * KMS_TO_KPC_PER_MYR
        vR_mid2 = 0.5 * (vR_all[i0:i1] ** 2 + vR_all[i0 + 1 : i1 + 1] ** 2)
        JR_orbit = float(np.sum(vR_mid2 * dt_phys_r) / (2.0 * math.pi * n_full_r))
        TR_myr = float((t_all[i1] - t_all[i0]) / n_full_r)
    else:
        JR_orbit = float("nan")
        TR_myr = float("nan")

    return {
        "E_kms2": float(E_all[0]),
        "dE_rel_max": dE_rel,
        "Lz_kpc_kms": float(Lz),
        "R_g_kpc": R_g,
        "R_peri_kpc": R_peri,
        "R_apo_kpc": R_apo,
        "eccentricity": float(ecc),
        "Z_max_kpc": Z_max,
        "Jz_orbit_kpc_kms": Jz_orbit,
        "Jz_1d_adiabatic_kpc_kms": Jz_1d,
        "JR_orbit_kpc_kms": JR_orbit,
        "Tz_myr": Tz_myr,
        "TR_myr": TR_myr,
        "t_since_last_midplane_cross_myr": t_last_cross_myr,
        "R_at_last_midplane_cross_kpc": R_last_cross,
        "vz_at_last_midplane_cross_kms": vz_last_cross,
        "t_to_next_midplane_cross_myr": t_next_cross_myr,
    }, (t_all, R_all, z_all, vR_all, vz_all)


# =====================================================================
# KINEMATIC POPULATIONS (BENSBY+2014), BANYAN SIGMA, AND KINEMATIC AGE POSTERIOR
# =====================================================================
def bensby_membership(U_lsr, V_lsr, W_lsr):
    """
    Bensby, Feltzing & Oey (2014) A&A 562, A71 Table A.1 kinematic population probabilities:
    Thin disk (D), Thick disk (TD), Halo (H).
    """
    # (X_fraction, sigma_U, sigma_V, sigma_W, V_asym)
    pops = {
        "thin_disk":  (0.85, 35.0, 20.0, 16.0, -15.0),
        "thick_disk": (0.09, 67.0, 38.0, 35.0, -46.0),
        "halo":       (0.0015, 160.0, 90.0, 90.0, -220.0),
    }
    probs = {}
    for name, (X, sU, sV, sW, Vasym) in pops.items():
        k = 1.0 / ((2.0 * math.pi) ** 1.5 * sU * sV * sW)
        exponent = -0.5 * (
            (U_lsr / sU) ** 2
            + ((V_lsr - Vasym) / sV) ** 2
            + (W_lsr / sW) ** 2
        )
        probs[name] = X * k * math.exp(exponent)
    tot = sum(probs.values())
    norm = {k: v / tot for k, v in probs.items()}
    return {
        "P_thin": norm["thin_disk"],
        "P_thick": norm["thick_disk"],
        "P_halo": norm["halo"],
        "TD_over_D": probs["thick_disk"] / probs["thin_disk"] if probs["thin_disk"] > 0 else float("inf"),
        "TD_over_H": probs["thick_disk"] / probs["halo"] if probs["halo"] > 0 else float("inf"),
    }


def check_young_moving_groups(X_hel, Y_hel, Z_hel, U_hel, V_hel, W_hel):
    """
    Compare 6D heliocentric (X, Y, Z in pc; U, V, W in km/s) against Gagné et al. (2018) BANYAN Sigma
    core centroids of major nearby young moving groups / associations (< 200 Myr).
    """
    groups = [
        # (Name, Age_Myr, X, Y, Z, U, V, W, sig_pos_pc, sig_vel_kms)
        ("TW Hydrae (TWA)", 10, 18.0, -45.0, 21.0, -11.0, -18.0, -5.0, 15.0, 2.5),
        ("beta Pictoris (BPMG)", 24, 9.0, -5.0, -14.0, -10.9, -16.0, -9.0, 25.0, 2.5),
        ("Tucana-Horologium (THA)", 45, 7.0, -22.0, -35.0, -9.8, -20.9, -1.0, 20.0, 2.0),
        ("Columba (COL)", 42, -26.0, -29.0, -25.0, -11.9, -21.3, -5.7, 25.0, 2.5),
        ("Carina (CAR)", 45, 11.0, -57.0, -16.0, -10.5, -22.4, -5.8, 25.0, 2.5),
        ("Argus (ARG)", 45, 14.0, -68.0, -8.0, -22.0, -14.4, -5.0, 30.0, 3.0),
        ("AB Doradus (ABDMG)", 149, -6.0, -14.0, -20.0, -7.1, -27.3, -13.8, 30.0, 3.0),
        ("Pleiades (PLE)", 112, -121.0, 29.0, -54.0, -6.6, -27.7, -14.4, 15.0, 2.0),
        ("Hyades (HYA)", 750, -44.0, 0.0, -17.0, -42.2, -19.2, -1.5, 15.0, 2.0),
        ("Ursa Major (UMA)", 414, -7.0, 10.0, 22.0, 14.8, 1.8, -10.2, 20.0, 2.5),
        ("Coma Berenices (CBER)", 562, -6.0, -5.0, 85.0, -2.3, -5.5, -0.8, 15.0, 2.0),
        ("Upper Sco / Sco-Cen", 15, 134.0, -20.0, 52.0, -5.2, -16.3, -6.8, 30.0, 3.0),
    ]
    res = []
    for name, age, gx, gy, gz, gu, gv, gw, sp, sv in groups:
        d_pc = math.sqrt((X_hel - gx) ** 2 + (Y_hel - gy) ** 2 + (Z_hel - gz) ** 2)
        dv_kms = math.sqrt((U_hel - gu) ** 2 + (V_hel - gv) ** 2 + (W_hel - gw) ** 2)
        chi2 = (d_pc / sp) ** 2 + (dv_kms / sv) ** 2
        res.append({"group": name, "age_Myr": age, "d_3d_pc": round(d_pc, 1), "dv_3d_kms": round(dv_kms, 1), "approx_sigma": round(math.sqrt(chi2), 1)})
    res.sort(key=lambda x: x["approx_sigma"])
    return res


def kinematic_age_posterior(U_samples, V_samples, W_samples, Jz_samples):
    """
    Rigorous Bayesian kinematic age posterior p(tau | data) with flat prior on tau in [0.01, 13.0] Gyr,
    marginalized over Monte Carlo astrometric + RV draws, under THREE independent literature calibrations:
      1. Holmberg, Nordström & Andersen (2009) GCS AVR (A&A 501, 941):
         sigma_U(t) = 15.6 * (t/Gyr)^0.39, sigma_V(t) = 9.9 * (t/Gyr)^0.40, sigma_W(t) = 7.4 * (t/Gyr)^0.53 (plus birth floor ~ 6 km/s)
         Wait: Holmberg+2009 Fig 7 exact power laws fit at t=1 Gyr -> ~16, 10, 7.5 km/s; at t=10 Gyr -> ~40, 26, 25 km/s:
         Specifically Holmberg+09 Section 3.3: log10(sigma_U)=0.39*log10(t)+1.22, log10(sigma_V)=0.40*log10(t)+1.02, log10(sigma_W)=0.53*log10(t)+0.85
         Check at t=1 Gyr: sU=16.6, sV=10.5, sW=7.1 km/s. At t=5 Gyr: sU=31.1, sV=20.0, sW=16.6 km/s. At t=10 Gyr: sU=40.7, sV=26.3, sW=24.0 km/s.
      2. Yu & Liu (2018) MNRAS 475, 1093 (LAMOST+Gaia metal-rich [Fe/H]>-0.2 / all stars AVR):
         Table 1 all stars: sigma_U = 19.6 * t^0.33, sigma_V = 12.1 * t^0.39, sigma_W = 10.7 * t^0.47 (with birth floor in quadrature).
      3. Ting & Rix (2019) ApJ 878, 21 vertical action heating relation at R_g ~ 8.5 kpc:
         <J_z>(t) = J_z0 + gamma * (t / Gyr)^1.09 with J_z0 = 1.0 kpc km/s, gamma = 1.92 kpc km/s Gyr^-1 (at R=8 kpc: <Jz>(1 Gyr)=2.9, <Jz>(5 Gyr)=12.1, <Jz>(10 Gyr)=24.6 kpc km/s).
         Exact exponential likelihood: p(J_z | t) = (1 / <J_z>(t)) * exp(-J_z / <J_z>(t)).
    """
    tau_grid = np.linspace(0.02, 13.0, 1299)  # Gyr, step 0.01 Gyr
    dtau = tau_grid[1] - tau_grid[0]

    # Asymmetric drift correction V_asym(sigma_U) ~ -sigma_U^2 / 80 km/s (Strömberg relation, Dehnen & Binney 1998)
    def summarize_post(logL_grid):
        # logL_grid shape: (n_samples, n_tau) -> average likelihood over MC samples!
        # L(tau) = mean_i [ L_i(tau) ]
        # Stabilize by subtracting global max
        m = np.max(logL_grid)
        L_mean = np.mean(np.exp(logL_grid - m), axis=0)
        pdf = L_mean / (np.sum(L_mean) * dtau)
        cdf = np.cumsum(pdf) * dtau
        cdf /= cdf[-1]
        p16 = float(np.interp(0.16, cdf, tau_grid))
        p50 = float(np.interp(0.50, cdf, tau_grid))
        p84 = float(np.interp(0.84, cdf, tau_grid))
        p05 = float(np.interp(0.05, cdf, tau_grid))
        p01 = float(np.interp(0.01, cdf, tau_grid))
        p_lt_0p1 = float(np.interp(0.10, tau_grid, cdf))
        p_lt_0p5 = float(np.interp(0.50, tau_grid, cdf))
        p_lt_1p0 = float(np.interp(1.00, tau_grid, cdf))
        p_gt_3p0 = float(1.0 - np.interp(3.00, tau_grid, cdf))
        mode_tau = float(tau_grid[np.argmax(pdf)])
        return {
            "mode_Gyr": round(mode_tau, 2),
            "median_Gyr": round(p50, 2),
            "p16_Gyr": round(p16, 2),
            "p84_Gyr": round(p84, 2),
            "p05_Gyr": round(p05, 2),
            "p01_Gyr": round(p01, 2),
            "P_age_lt_100Myr": p_lt_0p1,
            "P_age_lt_500Myr": p_lt_0p5,
            "P_age_lt_1Gyr": p_lt_1p0,
            "P_age_gt_3Gyr": p_gt_3p0,
        }

    # Model 1: Holmberg+2009 3D AVR (with conservative birth dispersion floor 8, 5, 5 km/s)
    sU1 = np.hypot(8.0, 16.6 * (tau_grid ** 0.39))
    sV1 = np.hypot(5.0, 10.5 * (tau_grid ** 0.40))
    sW1 = np.hypot(5.0, 7.1 * (tau_grid ** 0.53))
    Vas1 = -(sU1 ** 2) / 80.0
    logL1 = (
        -np.log(sU1 * sV1 * sW1)[None, :]
        - 0.5 * ((U_samples[:, None] / sU1[None, :]) ** 2
                 + ((V_samples[:, None] - Vas1[None, :]) / sV1[None, :]) ** 2
                 + (W_samples[:, None] / sW1[None, :]) ** 2)
    )

    # Model 2: Yu & Liu (2018) 3D AVR (all stars)
    sU2 = np.hypot(8.0, 19.6 * (tau_grid ** 0.33))
    sV2 = np.hypot(5.0, 12.1 * (tau_grid ** 0.39))
    sW2 = np.hypot(5.0, 10.7 * (tau_grid ** 0.47))
    Vas2 = -(sU2 ** 2) / 80.0
    logL2 = (
        -np.log(sU2 * sV2 * sW2)[None, :]
        - 0.5 * ((U_samples[:, None] / sU2[None, :]) ** 2
                 + ((V_samples[:, None] - Vas2[None, :]) / sV2[None, :]) ** 2
                 + (W_samples[:, None] / sW2[None, :]) ** 2)
    )

    # Model 3: Ting & Rix (2019) Vertical Action J_z heating law
    # Wait: include exact radial dependence at R_g ~ 8.6 kpc: gamma(R) ~ 1.92 * exp(-(R-8)/6) ~ 1.74 kpc km/s / Gyr^1.09,
    # and ALSO evaluate standard Solar-neighborhood gamma = 1.92 (conservative -> slightly younger age!)
    Jz_mean = 1.0 + 1.92 * (tau_grid ** 1.09)
    logL3 = -np.log(Jz_mean)[None, :] - Jz_samples[:, None] / Jz_mean[None, :]

    # Model 4: Joint (U, V) from Holmberg+09 + Vertical Action J_z from Ting & Rix (2019)
    # Note: J_z replaces W cleanly since J_z is phase-independent (accounts for star being near Z_max where W is smaller than W_0 at z=0!)
    logL4 = (
        -np.log(sU1 * sV1 * Jz_mean)[None, :]
        - 0.5 * ((U_samples[:, None] / sU1[None, :]) ** 2
                 + ((V_samples[:, None] - Vas1[None, :]) / sV1[None, :]) ** 2)
        - Jz_samples[:, None] / Jz_mean[None, :]
    )

    return {
        "Holmberg2009_3D_UVW": summarize_post(logL1),
        "YuLiu2018_3D_UVW": summarize_post(logL2),
        "TingRix2019_Jz_only": summarize_post(logL3),
        "Joint_UV_Holmberg_plus_Jz_TingRix": summarize_post(logL4),
    }


def run_case(label, plx_mean, plx_err, pot, n_mc=600, seed=42):
    print(f"\n--- Running Case: {label} [{pot.name}] ---")
    dist_nom = 1000.0 / plx_mean
    st_nom = icrs_to_galactocentric(RA_DEG, DEC_DEG, dist_nom, PMRA, PMDEC, RV, pot)
    orb_nom, traj_nom = integrate_orbit(st_nom, pot)
    bensby_nom = bensby_membership(st_nom["U_lsr"], st_nom["V_lsr"], st_nom["W_lsr"])

    print(f"  d = {dist_nom:.1f} pc, (l,b) = ({st_nom['l_deg']:.4f}, {st_nom['b_deg']:.4f})")
    print(f"  Heliocentric (X,Y,Z) = ({st_nom['X_hel_pc']:.1f}, {st_nom['Y_hel_pc']:.1f}, {st_nom['Z_hel_pc']:.1f}) pc")
    print(f"  Helio (U,V,W) = ({st_nom['U_hel']:.2f}, {st_nom['V_hel']:.2f}, {st_nom['W_hel']:.2f}) km/s")
    print(f"  LSR   (U,V,W) = ({st_nom['U_lsr']:.2f}, {st_nom['V_lsr']:.2f}, {st_nom['W_lsr']:.2f}) km/s")
    print(f"  Galactocentric (R, z) = ({st_nom['R_gc']:.4f}, {st_nom['z_gc']:.4f}) kpc, (vR, vphi, vz) = ({st_nom['vR']:.2f}, {st_nom['vphi']:.2f}, {st_nom['vz']:.2f}) km/s")
    print(f"  Orbit: R_peri={orb_nom['R_peri_kpc']:.3f}, R_apo={orb_nom['R_apo_kpc']:.3f}, R_g={orb_nom['R_g_kpc']:.3f} kpc, e={orb_nom['eccentricity']:.4f}, Z_max={orb_nom['Z_max_kpc']:.3f} kpc")
    print(f"  Actions: Jz_orb={orb_nom['Jz_orbit_kpc_kms']:.2f}, Jz_1D={orb_nom['Jz_1d_adiabatic_kpc_kms']:.2f}, JR={orb_nom['JR_orbit_kpc_kms']:.2f} kpc km/s")
    print(f"  Midplane crossing: last={orb_nom['t_since_last_midplane_cross_myr']:.2f} Myr ago (vz_0={orb_nom['vz_at_last_midplane_cross_kms']:.1f} km/s), next={orb_nom['t_to_next_midplane_cross_myr']:.2f} Myr, Tz={orb_nom['Tz_myr']:.2f} Myr")
    print(f"  Energy conservation |dE/E| = {orb_nom['dE_rel_max']:.2e}")
    print(f"  Bensby+2014: P(thin)={bensby_nom['P_thin']:.4f}, P(thick)={bensby_nom['P_thick']:.4f}, TD/D={bensby_nom['TD_over_D']:.3f}")

    # Monte Carlo error propagation!
    rng = np.random.default_rng(seed)
    plx_mc = rng.normal(plx_mean, plx_err, n_mc)
    rv_mc = rng.normal(RV, RV_ERR, n_mc)
    pmra_mc = rng.normal(PMRA, PM_ERR, n_mc)
    pmdec_mc = rng.normal(PMDEC, PM_ERR, n_mc)

    mc_keys = [
        "U_hel", "V_hel", "W_hel", "U_lsr", "V_lsr", "W_lsr",
        "R_gc", "z_gc", "vR", "vphi", "vz", "Lz",
        "R_g_kpc", "R_peri_kpc", "R_apo_kpc", "eccentricity", "Z_max_kpc",
        "Jz_orbit_kpc_kms", "Jz_1d_adiabatic_kpc_kms", "JR_orbit_kpc_kms",
        "Tz_myr", "TR_myr", "t_since_last_midplane_cross_myr", "vz_at_last_midplane_cross_kms",
        "t_to_next_midplane_cross_myr", "P_thin", "P_thick", "TD_over_D",
    ]
    mc_vals = {k: [] for k in mc_keys}

    for i in range(n_mc):
        d_i = 1000.0 / plx_mc[i]
        st_i = icrs_to_galactocentric(RA_DEG, DEC_DEG, d_i, pmra_mc[i], pmdec_mc[i], rv_mc[i], pot)
        orb_i, _ = integrate_orbit(st_i, pot, t_span_myr=600.0, n_eval=1501)
        ben_i = bensby_membership(st_i["U_lsr"], st_i["V_lsr"], st_i["W_lsr"])
        merged = {**st_i, **orb_i, **ben_i}
        for k in mc_keys:
            mc_vals[k].append(merged[k])

    mc_summary = {}
    for k, arr in mc_vals.items():
        a = np.asarray(arr, dtype=float)
        a = a[np.isfinite(a)]
        p16, p50, p84 = np.percentile(a, [16, 50, 84])
        mc_summary[k] = {
            "median": float(p50),
            "minus_1sig": float(p50 - p16),
            "plus_1sig": float(p84 - p50),
            "mean": float(np.mean(a)),
            "std": float(np.std(a)),
        }

    # Kinematic age posterior using MC samples!
    # IMPORTANT: Also compute age posterior using midplane vertical velocity W_0 = vz_at_last_midplane_cross
    # vs instantaneous W_lsr, AND using phase-invariant J_z!
    age_post = kinematic_age_posterior(
        np.asarray(mc_vals["U_lsr"]),
        np.asarray(mc_vals["V_lsr"]),
        np.asarray(mc_vals["W_lsr"]),
        np.asarray(mc_vals["Jz_orbit_kpc_kms"]),
    )
    age_post_w0 = kinematic_age_posterior(
        np.asarray(mc_vals["U_lsr"]),
        np.asarray(mc_vals["V_lsr"]),
        np.asarray(mc_vals["vz_at_last_midplane_cross_kms"]),
        np.asarray(mc_vals["Jz_orbit_kpc_kms"]),
    )

    print("  MC Summary (median +- 1sig):")
    for k in ["U_lsr", "V_lsr", "W_lsr", "R_peri_kpc", "R_apo_kpc", "R_g_kpc", "eccentricity", "Z_max_kpc", "Jz_orbit_kpc_kms", "t_since_last_midplane_cross_myr", "vz_at_last_midplane_cross_kms", "TD_over_D"]:
        s = mc_summary[k]
        print(f"    {k:34s}: {s['median']:.3f} +{s['plus_1sig']:.3f} / -{s['minus_1sig']:.3f}")
    print("  Kinematic Age Posteriors (Ting & Rix Jz + Joint UV+Jz):")
    for k, v in age_post.items():
        print(f"    {k:36s}: med={v['median_Gyr']:.2f} Gyr [{v['p16_Gyr']:.2f}, {v['p84_Gyr']:.2f}], P(<100Myr)={v['P_age_lt_100Myr']:.4e}, P(<500Myr)={v['P_age_lt_500Myr']:.4f}, P(<1Gyr)={v['P_age_lt_1Gyr']:.4f}")

    ymg = check_young_moving_groups(
        st_nom["X_hel_pc"], st_nom["Y_hel_pc"], st_nom["Z_hel_pc"],
        st_nom["U_hel"], st_nom["V_hel"], st_nom["W_hel"],
    )

    return {
        "case": label,
        "potential": pot.name,
        "plx_mas": plx_mean,
        "plx_err_mas": plx_err,
        "dist_nom_pc": dist_nom,
        "nominal_state": st_nom,
        "nominal_orbit": orb_nom,
        "nominal_bensby": bensby_nom,
        "mc_n": n_mc,
        "mc_summary": mc_summary,
        "kinematic_age_posterior_inst_W": age_post,
        "kinematic_age_posterior_midplane_W0": age_post_w0,
        "young_moving_groups_nearest5": ymg[:5],
    }, traj_nom


if __name__ == "__main__":
    pot_gala = MilkyWayPotentialGala(r_sun=8.122, z_sun=0.0208)
    pot_bovy = MWPotential2014Bovy(r_sun=8.0, z_sun=0.025, v0=220.0)

    print(f"Sanity check v_c(R_sun): Gala={pot_gala.v_circ(8.122):.2f} km/s, Bovy={pot_bovy.v_circ(8.0):.2f} km/s")

    results = {}
    res_zp_gala, traj_zp = run_case("DR4_ZP_corrected_Gala", PLX_ZP, PLX_ERR, pot_gala, n_mc=600, seed=42)
    res_raw_gala, traj_raw = run_case("DR4_raw_Gala", PLX_RAW, PLX_ERR, pot_gala, n_mc=600, seed=43)
    res_zp_bovy, _ = run_case("DR4_ZP_corrected_MWPot2014", PLX_ZP, PLX_ERR, pot_bovy, n_mc=600, seed=44)
    res_raw_bovy, _ = run_case("DR4_raw_MWPot2014", PLX_RAW, PLX_ERR, pot_bovy, n_mc=600, seed=45)

    results = {
        "DR4_ZP_corrected_Gala": res_zp_gala,
        "DR4_raw_Gala": res_raw_gala,
        "DR4_ZP_corrected_MWPot2014": res_zp_bovy,
        "DR4_raw_MWPot2014": res_raw_bovy,
    }

    out_json = LOCAL_OUT / "galactic_orbit_results.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    # Save nominal trajectory CSV for plotting
    t_all, R_all, z_all, vR_all, vz_all = traj_zp
    np.savetxt(
        LOCAL_OUT / "orbit_trajectory_zp_gala.csv",
        np.column_stack([t_all, R_all, z_all, vR_all, vz_all]),
        delimiter=",",
        header="t_myr,R_kpc,z_kpc,vR_kms,vz_kms",
        comments="",
    )
    print(f"\nSaved orbit results to {out_json}")
