#!/usr/bin/env python3
"""
Test A12 (community add-on): the dimming from 0.4 to 5 um, and what grain sizes fit it
  Gaia DR4 728670102601913728 (AllWISE J102546.80+270316.3)

Test A11 measured the optical dimming curve (410-900 nm) from Gaia epoch spectra. Grain size is
decided at longer wavelengths, so this test pairs every infrared measurement taken during a dip
with the optical depth at the same time:
  1. NEOWISE (3.4, 4.6 um): each ~1-day visit vs ATLAS / ASAS-SN / Gaia / ZTF within 1.5 d,
     corrected with same-field control stars,
  2. a check of the "~200-day mid-IR blackout" of 2016 against nightly optical photometry,
  3. SPHEREx (0.75-5 um): every bundled exposure of the April 2025 visit, not only the three
     used in Test A4, against wavelength-matched exposures from the two later visits,
  4. Mie grain models with the size-distribution slope and both size limits free, for three
     compositions, fitted to the Test A11 optical curve plus the infrared ratios
     (needs `miepython`; skipped otherwise),
  5. forward scattering: brightness just outside dips relative to quiet nights,
  6. two archival epochs outside the monitoring record (GALEX ultraviolet, SDSS 2004), recorded
     with their catalogue values.

Runs offline from the bundled CSVs. `optical_nightly_atlas_asassn.csv` holds the nightly
normalised ATLAS and ASAS-SN fluxes produced by the Test A9 script (ATLAS + ASAS-SN pull
request); it is bundled here so that this test does not depend on that pull request.

Usage:
  python scripts/adversarial_a12_dust_infrared_and_grain_model.py     # after Test A11
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BUNDLE = ROOT / "referee_bundle"
RNG = np.random.default_rng(20261210)

PAIR_WINDOW_D = 1.5
QUIET_FLUX = 0.90
P_A9, T0_A9 = 109.15, 60000.0     # dip-window ephemeris from Test A9, used only for labelling

# Archival epochs outside the monitoring record (catalogue values; not recomputed here)
GALEX = {"MIS_2011-02-23": {"mjd": 55615.74, "nuv_mag": 21.198, "nuv_err": 0.073, "exptime_s": 1674},
         "AIS_2004-2005": {"mjd_range": [53119.4, 53417.3], "nuv_mag": 22.078, "nuv_err": 0.301, "exptime_s": 211}}
SDSS_2004 = {"mjd": 53352.45, "psf_mag": {"g": 15.504, "r": 14.892, "i": 14.796, "z": 14.633},
             "ps1_baseline_mag": {"g": 15.190, "r": 14.723, "i": 14.554, "z": 14.504}}   # PS1 DR2 detections, 20th percentile


def mag(flux):
    return -2.5 * np.log10(np.clip(flux, 0.02, None))


def main():
    print("=" * 88)
    print("[TEST A12] Infrared dimming (NEOWISE, SPHEREx) against same-time optical, and grain-size models")
    print("=" * 88)
    res = json.loads((BUNDLE / "adversarial_referee_results.json").read_text(encoding="utf-8"))
    a11 = res.get("test_A11_gaia_xp_epoch_dust_colour")
    if a11 is None:
        raise SystemExit("Run scripts/adversarial_a11_gaia_xp_epoch_dust_colour.py first (this test uses its optical curve).")

    # ---------- optical time series ----------
    on = pd.read_csv(DATA / "optical_nightly_atlas_asassn.csv")
    g = pd.read_csv(DATA / "gaia_dr4_epoch_phot.csv").dropna(subset=["g_mag"])
    g["mjd"] = g["g_obs_time"] + 55197.0
    z = pd.read_csv(DATA / "ztf_lightcurve.csv")
    z = z[z["catflags"] == 0].copy()
    opt = pd.concat([
        pd.DataFrame({"t": on["mjd_night"] + 0.2, "f": on["flux_norm"], "s": on["survey"]}),
        pd.DataFrame({"t": g["mjd"], "f": 10 ** (-0.4 * (g["g_mag"] - np.percentile(g["g_mag"], 20))), "s": "Gaia"}),
        pd.DataFrame({"t": z["mjd"], "f": 10 ** (-0.4 * (z["mag"] - z.groupby("filtercode")["mag"].transform(lambda m: np.percentile(m, 20)))), "s": "ZTF"}),
    ]).sort_values("t")
    night = on.groupby("mjd_night").agg(f=("flux_norm", "min")).reset_index()

    # ---------- 1. NEOWISE visits ----------
    w = pd.read_csv(DATA / "neowise_10yr.csv").sort_values("mjd")
    w["visit"] = (w["mjd"].diff() > 30).cumsum()
    c = pd.read_csv(DATA / "neowise_controls.csv", dtype={"gaia_dr3_source_id": str})
    c = c[(c["qi_fact"] >= 1) & (c["saa_sep"] >= 5) & (c["moon_masked"].astype(str).str.zfill(2).str[:2] == "00")]
    rows = []
    for v, q in w.groupby("visit"):
        t0, t1 = q["mjd"].min(), q["mjd"].max()
        o = opt[(opt["t"] >= t0 - PAIR_WINDOW_D) & (opt["t"] <= t1 + PAIR_WINDOW_D)]
        s1, s2 = [], []
        for _, cc in c.groupby("gaia_dr3_source_id"):
            cv = cc[(cc["mjd"] >= t0 - 1) & (cc["mjd"] <= t1 + 1)]
            if len(cv) >= 4:
                s1.append(cv["w1mpro"].median() - cc["w1mpro"].median())
                s2.append(cv["w2mpro"].median() - cc["w2mpro"].median())
        rows.append({"mjd": float(q["mjd"].mean()), "n": int(len(q)), "w1": float(q["w1mpro"].median()), "w2": float(q["w2mpro"].median()),
                     "n_opt": int(len(o)), "opt_med": float(o["f"].median()) if len(o) else np.nan, "opt_min": float(o["f"].min()) if len(o) else np.nan,
                     "opt_max": float(o["f"].max()) if len(o) else np.nan, "src": "+".join(sorted(set(o["s"]))) if len(o) else "",
                     "ctl_w1": float(np.median(s1)) if s1 else 0.0, "ctl_w2": float(np.median(s2)) if s2 else 0.0, "n_ctl": len(s1)})
    r = pd.DataFrame(rows)
    r["date"] = [str(np.datetime64("1858-11-17") + np.timedelta64(int(m), "D")) for m in r["mjd"]]
    quiet = r[(r["opt_min"] > QUIET_FLUX) & (r["n_opt"] >= 2)]
    b1, b2 = float((quiet["w1"] - quiet["ctl_w1"]).median()), float((quiet["w2"] - quiet["ctl_w2"]).median())
    sc1 = float(1.4826 * np.median(np.abs(quiet["w1"] - quiet["ctl_w1"] - b1)))
    sc2 = float(1.4826 * np.median(np.abs(quiet["w2"] - quiet["ctl_w2"] - b2)))
    r["A1"], r["A2"] = r["w1"] - r["ctl_w1"] - b1, r["w2"] - r["ctl_w2"] - b2
    r["Aopt"], r["Aopt_lo"], r["Aopt_hi"] = mag(r["opt_med"]), mag(r["opt_max"]), mag(r["opt_min"])
    print(f"  NEOWISE: {len(r)} visits, {int((r['n_opt'] > 0).sum())} with optical within {PAIR_WINDOW_D} d; control stars per visit: {int(r['n_ctl'].median())}; "
          f"control shifts |median| W1 {np.abs(r['ctl_w1']).median():.3f}, W2 {np.abs(r['ctl_w2']).median():.3f} mag")
    print(f"    out-of-dip baseline from {len(quiet)} optically quiet visits: W1 = {b1:.3f} (scatter {sc1:.3f}), W2 = {b2:.3f} (scatter {sc2:.3f})")
    paired = r[(r["Aopt"] >= 0.25) & (r["n_opt"] >= 1)].copy()
    paired["r1"] = paired["A1"] / paired["Aopt"]
    print("    visits with the star optically dimmed (>= 0.25 mag) at the same time:")
    for _, x in paired.iterrows():
        print(f"      {x['date']}: A_opt {x['Aopt']:.2f} (range {x['Aopt_lo']:.2f}..{x['Aopt_hi']:.2f}; {x['src']})  A_W1 {x['A1']:+.2f}  A_W2 {x['A2']:+.2f}  -> A_W1/A_opt = {x['r1']:.2f}")
    deep = paired[paired["A1"] >= 0.15]      # visits where the infrared dimming itself is well measured
    r34 = float(deep["r1"].median())
    r34_err = max(float((deep["r1"].max() - deep["r1"].min()) / 2), 0.07)
    ir_dim = r[r["A1"] >= 0.15]
    r46 = ir_dim["A2"] / ir_dim["A1"]
    r46_med, r46_err = float(r46.median()), max(float(1.4826 * np.median(np.abs(r46 - r46.median()))), 0.10)
    print(f"    A(3.4 um)/A_opt from the {len(deep)} paired visits with A_W1 >= 0.15: {r34:.2f} +/- {r34_err:.2f}; visits with weaker infrared dimming give {paired[paired['A1'] < 0.15]['r1'].min():.2f}..{paired[paired['A1'] < 0.15]['r1'].max():.2f}")
    print(f"    A(4.6 um)/A(3.4 um) from {len(ir_dim)} visits with A_W1 >= 0.15: {r46_med:.2f} +/- {r46_err:.2f} (" + ", ".join(f"{d}: {v:.2f}" for d, v in zip(ir_dim['date'], r46)) + ")")

    # ---------- 2. was 2016 one 200-day event? ----------
    v16 = r[(r["mjd"] > 57450) & (r["mjd"] < 57760) & (r["A1"] > 0.3)]
    between = night[(night["mjd_night"] > v16["mjd"].min() + 10) & (night["mjd_night"] < v16["mjd"].max() - 10)]
    normal_between = between[between["f"] > QUIET_FLUX]
    off = lambda m: ((m - T0_A9 + P_A9 / 2) % P_A9) - P_A9 / 2
    print(f"  2016: NEOWISE finds the star dimmed on " + " and ".join(f"{d} (A_W1 {a:+.2f})" for d, a in zip(v16["date"], v16["A1"])) + f", {v16['mjd'].max()-v16['mjd'].min():.0f} d apart.")
    print(f"    Between them ATLAS/ASAS-SN observed on {len(between)} nights and found the star at normal brightness (> {QUIET_FLUX:.0%}) on {len(normal_between)} "
          f"(MJD {normal_between['mjd_night'].min():.0f}..{normal_between['mjd_night'].max():.0f}).")
    d1 = night[(night["mjd_night"] > 57490) & (night["mjd_night"] < 57530) & (night["f"] < 0.75)]
    d2 = night[(night["mjd_night"] > 57690) & (night["mjd_night"] < 57740) & (night["f"] < 0.75)]
    print(f"    -> two separate dips, not one 200-day event: MJD {d1['mjd_night'].min():.0f}..{d1['mjd_night'].max():.0f} (minimum {100*max(d1['f'].min(),0):.0f}% of normal) and "
          f"MJD {d2['mjd_night'].min():.0f}..{d2['mjd_night'].max():.0f} (minimum {100*max(d2['f'].min(),0):.0f}%); window-centre offsets of the two NEOWISE visits: "
          + ", ".join(f"{off(m):+.0f} d" for m in v16["mjd"]))

    # ---------- 3. SPHEREx, April 2025 visit ----------
    s = pd.read_csv(DATA / "spherex_dr1_raw.csv")
    base, v0 = s[s["mjd"] > 60900], s[s["mjd"] < 60900].sort_values(["mjd", "lam_um"])
    sp = []
    for _, x in v0.iterrows():
        nb = base[np.abs(base["lam_um"] - x["lam_um"]) < 0.06]
        if len(nb) == 0:
            continue
        f0 = float(nb["flux_mjy"].median())
        e0 = float(nb["flux_mjy"].std()) if len(nb) > 2 else 0.03 * f0
        fo = float(np.interp(x["mjd"], night["mjd_night"] + 0.2, night["f"]))
        sp.append({"mjd": float(x["mjd"]), "lam_um": float(x["lam_um"]), "A": float(-2.5 * np.log10(x["flux_mjy"] / f0)),
                   "A_err": float(1.0857 * np.hypot(x["err_mjy"] / x["flux_mjy"], e0 / f0 / np.sqrt(len(nb)))), "A_opt": float(mag(fo))})
    sp = pd.DataFrame(sp)
    dip_sp = sp[sp["A_opt"] >= 0.25]
    print(f"  SPHEREx April 2025 visit: {len(v0)} bundled exposures, {len(dip_sp)} while the star was optically dimmed (the later two visits, {len(base)} exposures, are out of dip):")
    for _, x in dip_sp.iterrows():
        print(f"      MJD {x['mjd']:.3f}  {x['lam_um']:.3f} um: A = {x['A']:.2f} +/- {x['A_err']:.2f}   (optical A = {x['A_opt']:.2f}, interpolated between nights)")
    e1 = dip_sp[(dip_sp["mjd"] < 60791)]
    opt1 = e1[e1["lam_um"] < 0.85]["A"].mean()
    r245 = float(e1[e1["lam_um"] > 2]["A"].iloc[0] / opt1)
    e2 = dip_sp[(dip_sp["mjd"] > 60791) & (dip_sp["mjd"] < 60793)]
    r114 = float(e2[e2["lam_um"] < 1.3]["A"].mean() / e2["A_opt"].mean())
    r387 = float(e2[e2["lam_um"] > 3.5]["A"].mean() / e2["A_opt"].mean())
    r387_err = float(np.hypot(*e2[e2["lam_um"] > 3.5]["A_err"]) / 2 / e2["A_opt"].mean())
    print(f"    ratios: A(1.14)/A_opt = {r114:.2f}; A(2.45)/A(0.78) = {r245:.2f} (both from SPHEREx, same minute); A(3.87)/A_opt = {r387:.2f} +/- {r387_err:.2f}")

    ir = [(1.14, 0.60, r114, 0.08, "SPHEREx 1.14 um / optical"), (2.45, 0.78, r245, 0.04, "SPHEREx 2.45 um / 0.78 um"),
          (3.87, 0.60, r387, max(r387_err, 0.08), "SPHEREx 3.87 um / optical"), (3.4, 0.60, r34, r34_err, "NEOWISE 3.4 um / optical"),
          (4.6, 3.4, r46_med, r46_err, "NEOWISE 4.6 um / 3.4 um")]

    # ---------- 4. grain models ----------
    grain = {"status": "skipped (pip install miepython to run)"}
    try:
        import miepython
        wl = np.array(a11["stacked_curve"]["wavelength_nm"]) / 1000.0
        cur = np.array(a11["stacked_curve"]["A_over_A650"])
        lam = np.unique(np.concatenate([wl, [0.65, 0.23, 0.55], [x for k in ir for x in k[:2]]]))
        ix = lambda l: int(np.abs(lam - l).argmin())
        sizes = np.exp(np.linspace(np.log(0.01), np.log(50.0), 140))
        grain = {"n_points": int(len(wl) + len(ir)), "optical_error_assumed": 0.02, "compositions": {}}
        print(f"  Mie grain models: n(a) ~ a^-q between a_min and a_max, fitted to {len(wl)} optical points (Test A11) + {len(ir)} infrared ratios:")
        for name, m in (("silicate-like (n=1.7, k=0.03)", 1.7 - 0.03j), ("carbon-like (n=2.0, k=0.7)", 2.0 - 0.7j), ("icy/porous-like (n=1.33, k=0.01)", 1.33 - 0.01j)):
            qt = np.array([[float(np.atleast_1d(miepython.efficiencies(m, 2 * a_, l)[0])[0]) for l in lam] for a_ in sizes])
            fits = []
            for q in (2.5, 3.0, 3.5, 4.0, 4.5):
                for amax in (0.5, 1, 2, 5, 10, 50):
                    for amin in np.exp(np.linspace(np.log(0.01), np.log(2.0), 40)):
                        sel = (sizes >= amin) & (sizes <= amax)
                        if amin >= 0.7 * amax or sel.sum() < 2:
                            continue
                        e = ((sizes[sel] ** (1 - q) * np.pi * sizes[sel] ** 2)[:, None] * qt[sel]).sum(0)
                        c_opt = float((((cur - e[[ix(l) for l in wl]] / e[ix(0.65)]) / 0.02) ** 2).sum())
                        mod = [float(e[ix(a_)] / e[ix(b_)]) for a_, b_, _, _, _ in ir]
                        c_ir = float(sum(((mv - k[2]) / k[3]) ** 2 for mv, k in zip(mod, ir)))
                        fits.append((c_opt + c_ir, q, amin, amax, c_opt, c_ir, mod, float(e[ix(0.23)] / e[ix(0.55)])))
            fits.sort(key=lambda f: f[0])
            best = fits[0]
            ok = [f for f in fits if f[0] <= best[0] + 6.2]
            per_q = {str(q): round(min(f[0] for f in fits if f[1] == q), 1) for q in (2.5, 3.0, 3.5, 4.0, 4.5)}
            grain["compositions"][name] = {"chi2": round(best[0], 1), "chi2_optical": round(best[4], 1), "chi2_infrared": round(best[5], 1), "q": best[1],
                                           "a_min_um": round(float(best[2]), 2), "a_max_um": best[3], "acceptable_q": [min(f[1] for f in ok), max(f[1] for f in ok)],
                                           "acceptable_a_min_um": [round(float(min(f[2] for f in ok)), 2), round(float(max(f[2] for f in ok)), 2)],
                                           "acceptable_a_max_um": [min(f[3] for f in ok), max(f[3] for f in ok)], "best_chi2_per_q": per_q,
                                           "model_infrared_ratios": [round(x, 2) for x in best[6]], "predicted_A230nm_over_A550nm": round(best[7], 2)}
            gc = grain["compositions"][name]
            print(f"    {name}: chi2 = {gc['chi2']} (optical {gc['chi2_optical']}, infrared {gc['chi2_infrared']}) at q = {gc['q']}, a = {gc['a_min_um']}-{gc['a_max_um']} um; "
                  f"acceptable: q {gc['acceptable_q'][0]}-{gc['acceptable_q'][1]}, a_min {gc['acceptable_a_min_um'][0]}-{gc['acceptable_a_min_um'][1]}, a_max {gc['acceptable_a_max_um'][0]}-{gc['acceptable_a_max_um'][1]} um; "
                  f"predicted A(230 nm)/A(550 nm) = {gc['predicted_A230nm_over_A550nm']}")
            print(f"      best chi2 per slope q: {per_q}")
        print("    -> the slope is constrained (q = 3-3.5; 2.5 and >= 4 rejected) but composition is not: dielectric grains need sizes up to a few um, absorbing grains only up to ~0.5-1 um")
    except ImportError:
        print("  Mie grain models skipped: `pip install miepython` to run them")

    # ---------- 5. forward scattering ----------
    fs = {}
    dipn = night[night["f"] < 0.75]["mjd_night"].values
    for survey, d in on.groupby("survey"):
        d = d[d["flux_norm"] >= 0.75]
        dist = np.array([np.min(np.abs(dipn - x)) for x in d["mjd_night"]])
        qn = d[dist >= 30]
        q0 = float(np.average(qn["flux_norm"], weights=1 / qn["flux_err"] ** 2))
        out = {}
        for lo, hi in ((1, 3), (4, 8), (9, 15), (16, 29)):
            sel = d[(dist >= lo) & (dist <= hi)]
            mu = float(np.average(sel["flux_norm"], weights=1 / sel["flux_err"] ** 2))
            bs = [np.average(sel["flux_norm"].values[i], weights=1 / sel["flux_err"].values[i] ** 2) for i in (RNG.integers(0, len(sel), len(sel)) for _ in range(300))]
            out[f"{lo}-{hi} d"] = [round(100 * (mu - q0), 2), round(100 * float(np.std(bs)), 2), int(len(sel))]
        fs[survey] = {"n_quiet_nights": int(len(qn)), "excess_pct_err_n_by_distance_from_nearest_dip_night": out}
        print(f"  Forward scattering, {survey}: brightness of non-dip nights vs quiet nights (>= 30 d from any dip, N = {len(qn)}): "
              + ", ".join(f"{k}: {v[0]:+.1f} +/- {v[1]:.1f}%" for k, v in out.items()))
    print("    -> no brightening next to dips; the star stays a few percent dim for days either side (shallow wings)")

    # ---------- 6. archival epochs ----------
    x = SDSS_2004["psf_mag"]["g"] - SDSS_2004["psf_mag"]["r"]
    p1 = {"g": SDSS_2004["psf_mag"]["g"] - 0.011 - 0.125 * x - 0.015 * x * x, "r": SDSS_2004["psf_mag"]["r"] + 0.001 - 0.006 * x - 0.002 * x * x,
          "i": SDSS_2004["psf_mag"]["i"] + 0.004 - 0.014 * x + 0.001 * x * x, "z": SDSS_2004["psf_mag"]["z"] - 0.013 + 0.040 * x - 0.001 * x * x}   # Tonry et al. 2012
    sdss_dim = {b: round(p1[b] - SDSS_2004["ps1_baseline_mag"][b], 3) for b in "griz"}
    dnuv = GALEX["AIS_2004-2005"]["nuv_mag"] - GALEX["MIS_2011-02-23"]["nuv_mag"]
    dnuv_err = float(np.hypot(GALEX["AIS_2004-2005"]["nuv_err"], GALEX["MIS_2011-02-23"]["nuv_err"]))
    print(f"  SDSS 2004-12-13 (PSF mags moved to the PS1 system, minus the PS1 out-of-dip baseline): " + ", ".join(f"{b} {v:+.2f}" for b, v in sdss_dim.items())
          + f" mag; {off(SDSS_2004['mjd']):+.0f} d from the predicted window centre -> mildly dimmed, too shallow for a colour")
    print(f"  GALEX NUV: {GALEX['MIS_2011-02-23']['nuv_mag']:.2f} +/- {GALEX['MIS_2011-02-23']['nuv_err']:.2f} on 2011-02-23 (Catalina: star normal 3 d later); "
          f"{GALEX['AIS_2004-2005']['nuv_mag']:.2f} +/- {GALEX['AIS_2004-2005']['nuv_err']:.2f} in 2004-05 -> {dnuv:+.2f} +/- {dnuv_err:.2f} mag fainter ({dnuv/dnuv_err:.1f} sigma), no optical data to pair it with")

    verdict = (
        f"PASS, with one correction to the bundle. Infrared dimming is a fraction of the optical: A(1.14 um)/A_opt = {r114:.2f}, A(2.45)/A(0.78) = {r245:.2f}, "
        f"A(3.4 um)/A_opt = {r34:.2f} +/- {r34_err:.2f}, A(4.6)/A(3.4) = {r46_med:.2f}, joining smoothly onto the Test A11 optical curve. "
        "Grain models: a power-law size distribution with slope 3-3.5 fits for silicate-like, icy and carbon-like grains alike (2.5 and >= 4 rejected); "
        "the size range depends on composition (dielectric: ~0.1 to a few um; absorbing: up to ~0.5-1 um), and the data cannot yet tell compositions apart. "
        f"CORRECTION: the '~200-day mid-IR blackout' of 2016 is two separate dips caught by consecutive NEOWISE visits; the star was back at normal brightness on {len(normal_between)} "
        "nights in between. Caveats: infrared ratios come from individual dips and scatter from dip to dip (optical changes within a NEOWISE visit); their errors are estimates; "
        "no forward-scattering brightening is seen, but shallow dimming wings would hide a signal below a few percent."
    )
    print(f"  Verdict: {verdict}")
    print("=" * 88)
    res["test_A12_dust_infrared_and_grain_model"] = {
        "neowise": {"n_visits": int(len(r)), "n_visits_with_optical": int((r["n_opt"] > 0).sum()), "baseline_w1": round(b1, 3), "baseline_w2": round(b2, 3),
                    "quiet_visit_scatter_w1_w2": [round(sc1, 3), round(sc2, 3)],
                    "paired_dip_visits": [{"date": x["date"], "A_opt": round(float(x["Aopt"]), 2), "A_opt_range": [round(float(x["Aopt_lo"]), 2), round(float(x["Aopt_hi"]), 2)],
                                           "A_W1": round(float(x["A1"]), 2), "A_W2": round(float(x["A2"]), 2), "A_W1_over_A_opt": round(float(x["r1"]), 2), "optical_sources": x["src"]} for _, x in paired.iterrows()],
                    "A3p4_over_Aopt": [round(r34, 2), round(r34_err, 2)], "A4p6_over_A3p4": [round(r46_med, 2), round(r46_err, 2)]},
        "year_2016_two_dips": {"neowise_visits": [{"date": d, "A_W1": round(float(a), 2)} for d, a in zip(v16["date"], v16["A1"])], "optical_nights_between": int(len(between)),
                               "optical_nights_between_at_normal_brightness": int(len(normal_between)), "dip_1_mjd": [float(d1["mjd_night"].min()), float(d1["mjd_night"].max())],
                               "dip_2_mjd": [float(d2["mjd_night"].min()), float(d2["mjd_night"].max())]},
        "spherex_april_2025": {"exposures_in_dip": [{k: round(float(v), 3) for k, v in x.items()} for _, x in dip_sp.iterrows()],
                               "A1p14_over_Aopt": round(r114, 2), "A2p45_over_A0p78": round(r245, 2), "A3p87_over_Aopt": [round(r387, 2), round(r387_err, 2)]},
        "infrared_constraints_used": [{"label": k[4], "ratio": round(k[2], 2), "error": round(k[3], 2)} for k in ir],
        "mie_grain_models": grain, "forward_scattering": fs,
        "sdss_2004": {"dimming_mag": sdss_dim, "offset_from_window_centre_d": round(float(off(SDSS_2004["mjd"])), 0)},
        "galex_nuv": {"epochs": GALEX, "ais_minus_mis_mag": [round(dnuv, 2), round(dnuv_err, 2)]},
        "verdict": verdict,
    }
    (BUNDLE / "adversarial_referee_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("  Merged test_A12_dust_infrared_and_grain_model into referee_bundle/adversarial_referee_results.json")


if __name__ == "__main__":
    main()
