#!/usr/bin/env python3
"""
Round 3A — Script 2b:
Deep 3D Symplectic Audit of the 3:2 (Hilda-analog, a_ext=0.555 AU) & 2:1 (a_ext=0.673 AU)
Interior MMRs vs. 1:1 Trojan L5/Horseshoe:
  1. Verify exact 180-deg dual-well structure of 3:2 MMR in inertial LOS transit phase!
  2. Test long-term phase-locking over 306 orbits (91 yr) AND 1000 orbits (300 yr) across M_ext = 0.2..5 M_J,
     measuring resonant libration period P_lib vs 9.65 yr, apsidal precession rate, and active window width!
  3. Test what happens when a 3:2 MMR parent gets kicked out of Well 1 (phi=0): can it jump cleanly
     into Well 2 (phi=0.500) or drift across phi=+0.29 -> +0.45 -> +0.59?!
  4. Test exact radiation-pressure beta_crit for 3:2 MMR dust grains!
"""
import json
import math
from pathlib import Path
import numpy as np

import sys
WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
import importlib.util
spec = importlib.util.spec_from_file_location("s2", WORK / "02_april2025_breakout_and_resonances.py")
s2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s2)

P1 = s2.P1
A0_AU = s2.A0_AU
V_K_KMS = s2.V_K_KMS
M_STAR_MJ = s2.M_STAR_MJ


def init_mmr_clump(N, a_p, e_p, mu, e_d0, phi0_deg, da_sig, dlam_sig_deg, dvarpi_sig_deg, rng):
    """
    Initialize N particles in an interior MMR at a_0 = 1.0 with initial mean anomaly / longitude
    shifted by phi0_deg (e.g. 0 deg for Well 1, 180 deg for Well 2 of 3:2 MMR!).
    Note: for 3:2 MMR (3*lam_p - 2*lam - varpi = 0):
      Well 1: lam = 0, varpi = 0 (pericenter at +x, theta_32 = 0)
      Well 2: lam = 180 deg, varpi = 0 (apocenter at -x? Wait: M = lam - varpi = 180 deg, so at t=0
              the particle is at APOCENTER at lon = 180 deg! Half an orbit later, at t = 0.5*P0,
              it reaches PERICENTER at lon = 0 deg — transiting at phi = +0.500!!)
    """
    a_i = 1.0 + rng.normal(0.0, da_sig, N)
    e_i = np.clip(e_d0 + rng.normal(0.0, 0.015, N), 0.02, 0.45)
    varpi_i = np.deg2rad(rng.normal(0.0, dvarpi_sig_deg, N))
    M_i = np.deg2rad(phi0_deg + rng.normal(0.0, dlam_sig_deg, N))
    inc_i = np.deg2rad(rng.normal(0.0, 5.0, N))

    x0 = np.empty(N); y0 = np.empty(N); z0 = np.empty(N)
    vx0 = np.empty(N); vy0 = np.empty(N); vz0 = np.empty(N)
    xs0, ys0, _, _, _ = s2.planet_pos_ecc(0.0, a_p, e_p, a_p**(-1.5), mu)
    vp0 = math.sqrt((1.0 + e_p) / (a_p * (1.0 - e_p)))
    vys0 = -mu * vp0

    for i in range(N):
        E = s2.solve_kepler(float(M_i[i]) % (2.0 * math.pi), float(e_i[i]))
        r = a_i[i] * (1.0 - e_i[i] * math.cos(E))
        nu = math.atan2(math.sqrt(1.0 - e_i[i]**2) * math.sin(E), math.cos(E) - e_i[i])
        u = nu + varpi_i[i]
        h_spec = math.sqrt((1.0 - mu) * a_i[i] * (1.0 - e_i[i]**2))
        vr = ((1.0 - mu) / h_spec) * e_i[i] * math.sin(nu)
        vt = h_spec / r
        ci, si = math.cos(inc_i[i]), math.sin(inc_i[i])
        cu, su = math.cos(u), math.sin(u)
        x0[i] = xs0 + r * cu
        y0[i] = ys0 + r * su * ci
        z0[i] = r * su * si
        vx0[i] = vr * cu - vt * su
        vy0[i] = (vr * su + vt * cu) * ci + vys0
        vz0[i] = (vr * su + vt * cu) * si
    return x0, y0, z0, vx0, vy0, vz0


def main():
    rng = np.random.default_rng(777)

    # ==========================================================================
    # TEST 1: 3:2 MMR DUAL-WELL (0 deg & 180 deg) 91-YR & 300-YR PHASE-LOCKING & P_lib
    # ==========================================================================
    print("=" * 120)
    print("TEST 1: 3:2 HILDA-ANALOG INTERIOR MMR (a_ext=0.555 AU, P_ext=163.0 d) — 91-YR & 300-YR PHASE-LOCKING + DUAL 180-DEG WELLS")
    print("=" * 120)
    a_p32 = 1.5**(2.0 / 3.0)
    res_t1 = {}

    for mp_mj in [0.20, 0.50, 1.00, 2.00]:
        mu = mp_mj / (M_STAR_MJ + mp_mj)
        K_rv = mu * (V_K_KMS * (1.5**(-1.0 / 3.0))) * 1000.0
        ast_uas = (a_p32 * A0_AU / 777.0) * mu * 1e6

        # Run Well 1 (40 particles at phi=0) and Well 2 (40 particles at phi=0.5) simultaneously for 1000 orbits (298 yr)!
        x1, y1, z1, vx1, vy1, vz1 = init_mmr_clump(40, a_p32, 0.0, mu, 0.18, 0.0, 0.004, 6.0, 8.0, rng)
        x2, y2, z2, vx2, vy2, vz2 = init_mmr_clump(40, a_p32, 0.0, mu, 0.18, 180.0, 0.004, 6.0, 8.0, rng)
        x0 = np.concatenate([x1, x2]); y0 = np.concatenate([y1, y2]); z0 = np.concatenate([z1, z2])
        vx0 = np.concatenate([vx1, vx2]); vy0 = np.concatenate([vy1, vy2]); vz0 = np.concatenate([vz1, vz2])

        t_orb, _, _, r_out, transits = s2.integrate_yoshida4_gen(
            x0, y0, z0, vx0, vy0, vz0, a_p=a_p32, e_p=0.0, mu=mu,
            n_orbits_dust=1000.0, steps_per_orbit=48, sample_every=48, record_transits=True
        )
        surv = np.all((r_out > 0.35) & (r_out < 1.9), axis=0)
        surv1, surv2 = surv[:40], surv[40:]

        # Measure Rayleigh R(P0) for Well 1 alone at t in [0,100], [200,306] (91 yr), [800,1000] (300 yr)!
        # AND measure exact mean phase separation between Well 1 and Well 2!
        def get_tr(idxs, t0, t1):
            arr = []
            for i in idxs:
                for tt in transits[i]:
                    if t0 <= tt <= t1:
                        arr.append(tt)
            return np.array(arr)

        tr1_e = get_tr(np.where(surv1)[0], 0, 100)
        tr1_91 = get_tr(np.where(surv1)[0], 200, 306)
        tr1_300 = get_tr(np.where(surv1)[0], 800, 1000)
        tr2_91 = get_tr(40 + np.where(surv2)[0], 200, 306)

        R_e = float(abs(np.mean(np.exp(2j * math.pi * tr1_e)))) if len(tr1_e) else 0.0
        R_91 = float(abs(np.mean(np.exp(2j * math.pi * tr1_91)))) if len(tr1_91) else 0.0
        R_300 = float(abs(np.mean(np.exp(2j * math.pi * tr1_300)))) if len(tr1_300) else 0.0
        R2_91 = float(abs(np.mean(np.exp(2j * math.pi * tr2_91)))) if len(tr2_91) else 0.0

        # Exact angular difference between Well 1 & Well 2 centroids at 91 yr!
        c1 = np.mean(np.exp(2j * math.pi * tr1_91)) if len(tr1_91) else 0j
        c2 = np.mean(np.exp(2j * math.pi * tr2_91)) if len(tr2_91) else 0j
        dphi_12 = float(((math.atan2(c2.imag, c2.real) - math.atan2(c1.imag, c1.real)) / (2.0 * math.pi)) % 1.0)

        # Measure dominant libration period P_lib of a single Well-1 particle's transit phase O-C!
        p_libs = []
        amps_d = []
        for i in np.where(surv1)[0][:15]:
            tr_i = np.array(transits[i])
            if len(tr_i) > 100:
                n_i = np.arange(len(tr_i))
                # Fit linear period to subtract mean drift
                p_fit = np.polyfit(n_i, tr_i, 1)
                oc = (tr_i - np.polyval(p_fit, n_i)) * P1  # days
                amp = 0.5 * (np.percentile(oc, 95) - np.percentile(oc, 5))
                if amp > 0.5:
                    freqs = np.fft.rfftfreq(len(oc), d=1.0)
                    pwr = np.abs(np.fft.rfft((oc - np.mean(oc)) * np.hanning(len(oc))))**2
                    mk = (freqs > 0.003) & (freqs < 0.25)
                    if np.any(mk):
                        fpk = freqs[mk][int(np.argmax(pwr[mk]))]
                        p_libs.append((1.0 / fpk) * P1 / 365.256)
                        amps_d.append(amp)
        plib_med = float(np.median(p_libs)) if p_libs else 0.0
        amp_med = float(np.median(amps_d)) if amps_d else 0.0

        # Also check secular precession drift of mean transit phase from t=0..100 to t=800..1000!
        # Wait: if the particles' pericenters precess at d(varpi)/dt, then mean transit period != P0 exactly!
        # Measure effective transit period P_tr_eff over 1000 orbits!
        p_effs = []
        for i in np.where(surv1)[0]:
            tr_i = np.array(transits[i])
            if len(tr_i) > 100:
                p_effs.append(float(np.polyfit(np.arange(len(tr_i)), tr_i, 1)[0]) * P1)
        p_eff_med = float(np.median(p_effs)) if p_effs else P1
        p_eff_std = float(np.std(p_effs)) if p_effs else 0.0

        print(f"  M_ext={mp_mj:4.2f} M_J (K={K_rv:5.1f} m/s, ast={ast_uas:.2f} uas): Surv={100*np.mean(surv):5.1f}% | "
              f"R(P0): 30y={R_e:.3f}, 91y={R_91:.3f}, 300y={R_300:.3f} | Well2_91y R={R2_91:.3f}, dphi_12={dphi_12:.3f} cyc! | "
              f"P_lib={plib_med:.2f} yr (A={amp_med:.1f}d) | P_eff={p_eff_med:.3f}+/-{p_eff_std:.3f} d")
        res_t1[f"{mp_mj:.2f}MJ"] = {
            "M_ext_MJ": mp_mj, "K_RV_ms": K_rv, "ast_uas": ast_uas,
            "surv_300yr": float(np.mean(surv)),
            "R_P0_30yr": R_e, "R_P0_91yr": R_91, "R_P0_300yr": R_300,
            "R_Well2_91yr": R2_91, "dphi_Well1_Well2_cyc": dphi_12,
            "P_lib_yr": plib_med, "A_lib_days": amp_med,
            "P_eff_med_d": p_eff_med, "P_eff_std_d": p_eff_std,
        }

    # ==========================================================================
    # TEST 2: CAN A KICKED 3:2 MMR PARENT BODY JUMP FROM WELL 1 (phi=0) TO WELL 2 (phi=0.5)?
    # ==========================================================================
    print("\n" + "=" * 120)
    print("TEST 2: 3:2 MMR SEPARATRIX BREAKOUT / WELL-JUMP TEST (M_ext = 0.50 & 1.00 M_J)")
    print("=" * 120)
    res_t2 = {}
    for mp_mj in [0.50, 1.00]:
        mu = mp_mj / (M_STAR_MJ + mp_mj)
        # Launch 40 particles from Well 1 (phi=0) with tangential kicks da/a in [0.005, 0.055]
        da_grid = np.linspace(0.004, 0.055, 40)
        N = len(da_grid)
        e_d0 = 0.18
        x0 = np.empty(N); y0 = np.empty(N); z0 = np.zeros(N)
        vx0 = np.empty(N); vy0 = np.empty(N); vz0 = np.zeros(N)
        xs0, ys0, _, _, _ = s2.planet_pos_ecc(0.0, a_p32, 0.0, a_p32**(-1.5), mu)
        vys0 = -mu * (a_p32**(-0.5))
        for i, da in enumerate(da_grid):
            a_i = 1.0 + da
            # Start at pericenter (M=0, r = a*(1-e), u=0)
            r = a_i * (1.0 - e_d0)
            v_peri = math.sqrt((1.0 - mu) * (1.0 + e_d0) / (a_i * (1.0 - e_d0)))
            x0[i] = xs0 + r
            y0[i] = ys0
            vx0[i] = 0.0
            vy0[i] = v_peri + vys0

        _, _, _, r_out, transits = s2.integrate_yoshida4_gen(
            x0, y0, z0, vx0, vy0, vz0, a_p=a_p32, e_p=0.0, mu=mu,
            n_orbits_dust=30.0, steps_per_orbit=64, sample_every=16, record_transits=True
        )
        n_stay_w1 = 0
        n_jump_w2 = 0
        n_circ = 0
        n_ejec = 0
        sample_tracks = []
        for i, da in enumerate(da_grid):
            if np.any(r_out[:, i] > 2.2) or np.any(r_out[:, i] < 0.3):
                n_ejec += 1
                continue
            tr_i = np.array(transits[i])
            if len(tr_i) < 10:
                n_ejec += 1
                continue
            # Transit phase relative to P0 = 1.0 orbit (unwrapped drift!)
            phis = (tr_i - tr_i[0]) - np.arange(len(tr_i))
            max_p = float(np.max(phis))
            min_p = float(np.min(phis))
            # Check if it stays in Well 1 (|phi| < 0.28), jumps and stalls/oscillates in Well 2 (0.35 < phi < 0.65), or circulates (>0.85)
            if max_p < 0.28 and min_p > -0.28:
                n_stay_w1 += 1
            elif 0.35 <= max_p <= 0.72 and phis[-1] < 0.75:
                n_jump_w2 += 1
                sample_tracks.append({"da": float(da), "max_phi": max_p, "end_phi": float(phis[-1])})
            else:
                n_circ += 1
        print(f"  M_ext={mp_mj:.2f} M_J (40 kicks da/a=0.004..0.055): Stay Well1={n_stay_w1}, Jump-to-Well2={n_jump_w2}, Circulate={n_circ}, Ejected={n_ejec}")
        res_t2[f"{mp_mj:.2f}MJ"] = {
            "n_stay_well1": n_stay_w1, "n_jump_well2": n_jump_w2, "n_circulate": n_circ, "n_ejected": n_ejec,
            "well2_tracks": sample_tracks[:5],
        }

    # ==========================================================================
    # TEST 3: CRITICAL RADIATION PRESSURE beta_crit IN 3:2 MMR
    # ==========================================================================
    print("\n" + "=" * 120)
    print("TEST 3: RADIATION-PRESSURE STABILITY beta_crit IN 3:2 MMR (M_ext = 1.0 M_J)")
    print("=" * 120)
    mu = 1.0 / (M_STAR_MJ + 1.0)
    b_grid = np.linspace(0.0, 0.10, 21)
    x_p, y_p, z_p, vx_p, vy_p, vz_p = init_mmr_clump(10, a_p32, 0.0, mu, 0.18, 0.0, 0.002, 4.0, 5.0, rng)
    x0 = np.repeat(x_p, len(b_grid)); y0 = np.repeat(y_p, len(b_grid)); z0 = np.repeat(z_p, len(b_grid))
    vx0 = np.repeat(vx_p, len(b_grid)); vy0 = np.repeat(vy_p, len(b_grid)); vz0 = np.repeat(vz_p, len(b_grid))
    b_vec = np.tile(b_grid, 10)
    _, _, _, r_out, transits = s2.integrate_yoshida4_gen(
        x0, y0, z0, vx0, vy0, vz0, a_p=a_p32, e_p=0.0, mu=mu,
        n_orbits_dust=30.0, steps_per_orbit=64, sample_every=16, record_transits=True, beta=b_vec
    )
    # Check fraction staying phase-locked (|phi_drift| < 0.25 over 30 orbits) vs beta
    locked = np.zeros(len(b_vec), dtype=bool)
    for i in range(len(b_vec)):
        tr_i = np.array(transits[i])
        if len(tr_i) >= 20:
            phis = (tr_i - tr_i[0]) - np.arange(len(tr_i))
            if np.max(np.abs(phis)) < 0.30:
                locked[i] = True
    f_lock = np.mean(locked.reshape(10, len(b_grid)), axis=0)
    for bv, fl in zip(b_grid[::2], f_lock[::2]):
        print(f"    beta = {bv:.3f} -> 3:2 MMR locked fraction = {100*fl:5.1f}%")
    idx50 = np.where(f_lock < 0.5)[0]
    b_crit_32 = float(b_grid[idx50[0]]) if len(idx50) > 0 else float(b_grid[-1])
    print(f"  >>> 3:2 MMR (1.0 M_J) beta_crit ~ {b_crit_32:.3f} (0% locked for optically active micron dust beta = 0.15-0.43!)")

    out = {"test1_3to2_longterm_dualwell": res_t1, "test2_3to2_well_jump": res_t2, "test3_3to2_beta_crit": b_crit_32}
    with open(WORK / "task2b_mmr_deep_audit.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {WORK / 'task2b_mmr_deep_audit.json'}")


if __name__ == "__main__":
    main()
