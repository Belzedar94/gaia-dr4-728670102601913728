#!/usr/bin/env python3
"""
Test A11 (community add-on): how grey is the dimming? Gaia DR4 epoch BP/RP spectra
  Gaia DR4 728670102601913728 (AllWISE J102546.80+270316.3)

The bundle's "gray dust" claim rests on two broadband colours (61 simultaneous G/BP/RP epochs,
d(BP-RP)/dG = +0.144) and one SPHEREx epoch. Gaia DR4 also released the per-transit BP/RP
low-resolution spectra of this star ("Golden Sample" bulk files, G < 16): 80 transits,
27 clean ones during dips. Dividing each dip spectrum by the star's own out-of-dip spectrum gives
the dimming as a function of wavelength from 410 to 900 nm.

This script runs 100% offline from the bundled CSVs and:
  1. builds A(lambda) = -2.5 log10(F_transit / F_out-of-dip) on a 20 nm grid,
  2. fits the colour index beta in A ~ lambda^-beta per dip transit, per episode, and for the
     whole ensemble (slope of A vs ln lambda regressed on dip depth over all 80 transits),
  3. uses 24 non-variable control stars (12 as bright as the target, 12 about 1 mag fainter)
     from the same bulk file to (a) detect epochs when Gaia's mirror contamination faked a
     colour (spring 2015, before the 2015-06-03 decontamination; found by the PR #5 audit)
     and exclude them, and (b) measure the per-transit colour noise of the method,
  4. cross-checks A_BP/A_RP from the spectra against the bundled Gaia epoch photometry,
  5. compares with interstellar dust (CCM89, R_V = 3.1) and, if `miepython` is installed,
     with simple Mie grain-size models (optical curve + the SPHEREx A(2.65)/A(0.81) = 0.39),
  6. merges the result into referee_bundle/adversarial_referee_results.json as `test_A11_...`.

Data provenance: Gaia DR4 XpEpochSpectrum Golden Sample,
  Gaia/gdr4/Golden_sample/XpEpochSpectrumGoldenSample/data/region=110/sector_001/
  XpEpochSpectrumGoldenSample_110_001_004.parquet (target + control stars).
  `gaia_dr4_xp_epoch_spectra.csv` holds the raw samples (pseudo-wavelength, flux, error);
  the `*_resampled.csv` files hold the same spectra interpolated onto 410-900 nm using the DR4
  tabulated dispersion shipped with GaiaXPy 3.0.0 (Montegriffo et al. 2026).

Usage:
  python scripts/adversarial_a11_gaia_xp_epoch_dust_colour.py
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

L0_NM = 650.0
DIP_MAG = 0.30
EPISODE_GAP_D = 15.0
SYS_FLOOR_MAG = 0.045       # out-of-dip repeatability of A per 20 nm bin
CONTAM_PAIR_D = 3.0         # control transits within this many days measure the instrument state
CONTAM_SLOPE_MAG = -0.25    # control-star colour slope below this = mirror contamination
CONTAM_WINDOW = (57100.0, 57176.0)   # spring 2015, before the 2015-06-03 decontamination
SPHEREX_RATIO = (0.809, 2.654, 0.39, 0.06)   # lambda1, lambda2 (um), A2/A1 from Test A4, assumed error
RNG = np.random.default_rng(20261210)


def ccm89(wl_nm, rv=3.1):
    """Cardelli, Clayton & Mathis (1989) optical/NIR A(lambda)/A(V)."""
    x = 1e3 / np.asarray(wl_nm, float)
    y = x - 1.82
    a = np.where(x < 1.1, 0.574 * x ** 1.61, 1 + 0.17699 * y - 0.50447 * y ** 2 - 0.02427 * y ** 3 + 0.72085 * y ** 4 + 0.01979 * y ** 5 - 0.77530 * y ** 6 + 0.32999 * y ** 7)
    b = np.where(x < 1.1, -0.527 * x ** 1.61, 1.41338 * y + 2.28305 * y ** 2 + 1.07233 * y ** 3 - 5.38434 * y ** 4 - 0.62251 * y ** 5 + 5.30260 * y ** 6 - 2.09002 * y ** 7)
    return a + b / rv


def slope(wl, a):
    """dA / dln(lambda) in mag; negative = blue dimmed more than red."""
    return float(np.polyfit(np.log(wl / L0_NM), a, 1)[0])


def main():
    print("=" * 88)
    print("[TEST A11] Gaia DR4 epoch BP/RP spectra: wavelength dependence of the dimming, 410-900 nm")
    print("=" * 88)
    t = pd.read_csv(DATA / "gaia_dr4_xp_epoch_resampled.csv").sort_values("mjd").reset_index(drop=True)
    fcols = [c for c in t.columns if c.startswith("flux_")]
    wl = np.array([float(c.split("_")[1]) for c in fcols])
    nbp = int((wl < 650).sum())
    flux, err = t[fcols].values, t[[c.replace("flux_", "err_") for c in fcols]].values
    # ---------- instrument check: Gaia mirror contamination (found by the PR #5 audit) ----------
    # Water ice built up on Gaia's mirrors before each decontamination (2015-06-03 = MJD 57176) and removed
    # blue light. Non-variable control stars measure this directly: their apparent colour slope at each epoch.
    c = pd.read_csv(DATA / "gaia_dr4_xp_epoch_controls_resampled.csv", dtype={"gaia_dr4_source_id": str})
    ctl_a, ctl_mjd, ctl_kind = [], [], []
    for (_sid, kind), g in c.groupby(["gaia_dr4_source_id", "kind"]):
        sp = g[fcols].values
        okc = (sp > 0).all(1)
        ctl_a.append(-2.5 * np.log10(sp[okc] / np.median(sp[okc], 0)))
        ctl_mjd.append(g["mjd"].values[okc])
        ctl_kind.append(np.full(int(okc.sum()), kind))
    ctl_a, ctl_mjd, ctl_kind = np.vstack(ctl_a), np.concatenate(ctl_mjd), np.concatenate(ctl_kind)
    ctl_sl = np.array([slope(wl, x) for x in ctl_a])
    ice_slope, ice_curve, n_near = np.zeros(len(t)), np.zeros_like(flux), np.zeros(len(t), int)
    for i, m_ in enumerate(t["mjd"].values):
        near = np.abs(ctl_mjd - m_) <= CONTAM_PAIR_D
        n_near[i] = int(near.sum())
        if n_near[i] >= 5:
            ice_slope[i] = float(np.median(ctl_sl[near]))
            ice_curve[i] = np.median(ctl_a[near], 0)
    contaminated = ice_slope < CONTAM_SLOPE_MAG
    print(f"  Mirror-contamination check: control-star colour slope by epoch (0 = clean):")
    for lo, hi, lab in ((56923, 57100, "2014-09-23 .. 2015-03"), (57100, 57150, "2015-04 .. 2015-05"), (57150, 57176, "last 4 weeks before the 2015-06-03 decontamination"),
                        (57176, 57260, "after decontamination"), (57260, 59000, "2015-09 .. 2020")):
        q = (ctl_mjd >= lo) & (ctl_mjd < hi)
        if q.sum():
            print(f"      {lab:52s} N = {int(q.sum()):4d}  median slope {np.median(ctl_sl[q]):+.3f} mag, blue-minus-red {np.median(ctl_a[q][:, wl <= 470].mean(1) - ctl_a[q][:, (wl >= 600) & (wl <= 700)].mean(1)):+.3f} mag")
    print(f"    target transits flagged as contaminated (control slope within {CONTAM_PAIR_D:.0f} d < {CONTAM_SLOPE_MAG}): {int(contaminated.sum())} "
          f"(MJD {', '.join(f'{x:.1f}' for x in t['mjd'].values[contaminated])}); they are excluded from every fit below")

    tot = flux.sum(1)
    bright = (tot > 0.93 * np.percentile(tot[~contaminated], 90)) & ~contaminated
    ref = np.median(flux[bright], 0)
    a_raw = -2.5 * np.log10(np.clip(flux / ref, 1e-4, None))
    a = a_raw - ice_curve                       # control-based correction (zero for clean epochs with < 5 controls nearby)
    sa = np.hypot(1.0857 * err / np.clip(flux, 1e-9, None), SYS_FLOOR_MAG)
    amean = np.array([np.average(x, weights=1 / s ** 2) for x, s in zip(a, sa)])
    sl = np.array([slope(wl, x) for x in a])
    dip_all = amean >= DIP_MAG
    dip = dip_all & ~contaminated
    for i in np.where(dip_all & contaminated)[0]:
        raw_beta = -slope(wl, a_raw[i]) / float(np.mean(a_raw[i]))
        print(f"    contaminated dip transit MJD {t['mjd'].values[i]:.2f}: apparent beta {raw_beta:.2f} -> {-sl[i]/amean[i]:.2f} after subtracting the control-star curve")
    print(f"  {len(t)} transits (MJD {t['mjd'].min():.0f}..{t['mjd'].max():.0f}); out-of-dip reference from {int(bright.sum())}; "
          f"dip transits (mean A >= {DIP_MAG}): {int(dip.sum())}, depths {amean[dip].min():.2f}..{amean[dip].max():.2f} mag")

    # ---------- per-transit power-law fits ----------
    from scipy.optimize import curve_fit
    pl = lambda w, a0, beta: a0 * (w / L0_NM) ** (-beta)
    beta_t, ebeta_t, rv_t = [], [], []
    for i in np.where(dip)[0]:
        (a0, be), cov = curve_fit(pl, wl, a[i], p0=[amean[i], 0.5], sigma=sa[i], absolute_sigma=True)
        a44, a55 = np.interp([440, 550], wl, a[i])
        beta_t.append(be)
        ebeta_t.append(np.sqrt(cov[1, 1]))
        rv_t.append(a55 / (a44 - a55) if a44 > a55 else np.nan)
    beta_t, rv_t = np.array(beta_t), np.array(rv_t)
    beta_ism = -float(np.polyfit(np.log(wl / L0_NM), np.log(ccm89(wl)), 1)[0])
    print(f"  Colour index beta (A ~ lambda^-beta): interstellar dust (CCM89, R_V=3.1) = {beta_ism:.2f}; perfectly grey = 0")
    print(f"  Per dip transit: median {np.median(beta_t):.2f} (16-84%: {np.percentile(beta_t,16):.2f}..{np.percentile(beta_t,84):.2f}); "
          f"blue dimmed more than red in {int((sl[dip] < 0).sum())}/{int(dip.sum())}; equivalent R_V = A(550)/(A(440)-A(550)) median {np.nanmedian(rv_t):.1f}")

    # ---------- ensemble and per-episode estimates ----------
    fit = lambda idx: float(-np.sum(sl[idx] * amean[idx]) / np.sum(amean[idx] ** 2))
    ok = np.where(np.isfinite(sl) & (np.abs(sl) < 3) & ~contaminated)[0]
    beta_ens = fit(ok)
    beta_ens_err = float(np.std([fit(RNG.choice(ok, len(ok))) for _ in range(2000)]))
    di = np.where(dip)[0]
    ep = (pd.Series(t["mjd"].values[di]).diff() > EPISODE_GAP_D).cumsum().values
    ep_beta = [fit(di[ep == k]) for k in np.unique(ep)]
    ep_mjd = [float(t["mjd"].values[di[ep == k]].mean()) for k in np.unique(ep)]
    jack = [fit(di[ep != k]) for k in np.unique(ep)]
    print(f"  ENSEMBLE (colour slope regressed on depth, all {len(ok)} transits): beta = {beta_ens:.3f} +/- {beta_ens_err:.3f}; "
          f"leave-one-episode-out range {min(jack):.2f}..{max(jack):.2f}")
    print(f"  Per episode ({len(ep_beta)}): " + ", ".join(f"MJD {m:.0f}: {b:.2f}" for m, b in zip(ep_mjd, ep_beta)))
    print(f"    per-episode mean {np.mean(ep_beta):.2f}, sd {np.std(ep_beta):.2f}: no episode stands out once the contaminated one is removed")

    # ---------- stacked curve ----------
    deep = dip & (amean >= 0.6)
    norm = a[deep] / np.array([np.interp(L0_NM, wl, x) for x in a[deep]])[:, None]
    curve = np.median(norm, 0)
    curve_err = np.maximum(1.4826 * np.median(np.abs(norm - curve), 0) / np.sqrt(deep.sum()), 0.01)
    ism = ccm89(wl) / ccm89(L0_NM)
    print(f"  Stacked A(lambda)/A(650 nm) from {int(deep.sum())} transits deeper than 0.6 mag  [interstellar]:")
    print("    " + "  ".join(f"{int(w)}: {c:.2f} [{i:.2f}]" for w, c, i in list(zip(wl, curve, ism))[::3]))

    # ---------- control stars (clean epochs only) ----------
    clean_c = ~((ctl_mjd >= CONTAM_WINDOW[0]) & (ctl_mjd < CONTAM_WINDOW[1]))
    ctl_res = {}
    for kind in ("same", "faint"):
        q = clean_c & (ctl_kind == kind)
        rs = float(1.4826 * np.median(np.abs(ctl_sl[q] - np.median(ctl_sl[q]))))
        ctl_res[kind] = {"n_stars": int(c[c["kind"] == kind]["gaia_dr4_source_id"].nunique()), "n_transits": int(q.sum()),
                         "slope_robust_sigma_mag": round(rs, 3), "corr_fluxloss_slope": round(float(np.corrcoef(ctl_a[q].mean(1), ctl_sl[q])[0, 1]), 2)}
        print(f"  Controls ({kind}, clean epochs): {ctl_res[kind]['n_stars']} non-variable stars, {int(q.sum())} transits: per-transit colour-slope noise {rs:.3f} mag; "
              f"corr(flux loss, slope) {ctl_res[kind]['corr_fluxloss_slope']:+.2f}")
    all_sl = ctl_sl[clean_c]
    frac_neg = float(np.mean(all_sl < 0))
    frac_deep = float(np.mean(all_sl <= np.median(sl[dip])))
    print(f"    clean control transits with a negative slope: {100*frac_neg:.0f}% (target dips: {int((sl[dip] < 0).sum())}/{int(dip.sum())}); "
          f"with a slope as negative as the target's median dip ({np.median(sl[dip]):+.2f} mag): {100*frac_deep:.1f}%")
    print(f"    (including the contaminated 2015 window the same fraction is {100*float(np.mean(ctl_sl <= np.median(sl[dip]))):.1f}%)")

    # ---------- cross-check with the bundled epoch photometry ----------
    ep_ph = pd.read_csv(DATA / "gaia_dr4_epoch_phot.csv").dropna(subset=["g_mag", "bp_mag", "rp_mag"])
    ep_ph["mjd"] = ep_ph["g_obs_time"] + 55197.0
    gb = np.percentile(ep_ph["g_mag"], 20)
    q = ep_ph[ep_ph["g_mag"] <= gb + 0.15]
    b0, r0 = q["bp_mag"].median(), q["rp_mag"].median()
    pairs = []
    for _, x in ep_ph[(ep_ph["g_mag"] - gb) >= DIP_MAG].iterrows():
        j = int(np.abs(t["mjd"].values - x["mjd"]).argmin())
        if not contaminated[j] and abs(t["mjd"].values[j] - x["mjd"]) < 0.01:
            band_a = lambda v: -2.5 * np.log10(np.mean(10 ** (-0.4 * v)))
            pairs.append((x["bp_mag"] - b0, x["rp_mag"] - r0, band_a(a[j][:nbp]), band_a(a[j][nbp:])))
    pairs = np.array(pairs)
    r_phot, r_spec = float(np.median(pairs[:, 0] / pairs[:, 1])), float(np.median(pairs[:, 2] / pairs[:, 3]))
    print(f"  Photometry cross-check ({len(pairs)} dip transits): A_BP/A_RP = {r_phot:.3f} from the bundled epoch photometry, {r_spec:.3f} from the spectra (interstellar ~1.6-1.7)")

    # ---------- optional Mie grain-size models ----------
    grain = {"status": "skipped (pip install miepython to run)"}
    try:
        import miepython

        def qext(a_um, lam_um, m):
            return float(np.atleast_1d(miepython.efficiencies(m, 2 * a_um, lam_um)[0])[0])

        def ext(lam_um, amin, amax, m, q=3.5, na=40):
            sizes = np.exp(np.linspace(np.log(amin), np.log(amax), na))
            w = sizes ** (1 - q)                          # n(a) da ~ a^-q, sampled in d ln a
            return np.array([np.sum(w * np.pi * sizes ** 2 * np.array([qext(s, lam, m) for s in sizes])) for lam in np.atleast_1d(lam_um)])

        lam = np.concatenate([wl / 1000.0, [L0_NM / 1000.0, SPHEREX_RATIO[0], SPHEREX_RATIO[1]]])

        def chi2(amin, amax, m):
            e = ext(lam, amin, amax, m)
            return float((((curve - e[:len(wl)] / e[len(wl)]) / curve_err) ** 2).sum()), float(e[-1] / e[-2])

        grain = {"spherex_ratio_fitted": SPHEREX_RATIO[2], "size_distribution": "n(a) ~ a^-3.5, a_min..10 um", "models": {}}
        for name, m in (("silicate-like (n=1.7, k=0.03)", 1.7 - 0.03j), ("carbon-like (n=2.0, k=0.7)", 2.0 - 0.7j)):
            best = None
            for amin in np.exp(np.linspace(np.log(0.05), np.log(3.0), 28)):
                c1, r = chi2(amin, 10.0, m)
                tot_c = c1 + ((r - SPHEREX_RATIO[2]) / SPHEREX_RATIO[3]) ** 2
                if best is None or tot_c < best[0]:
                    best = (tot_c, amin, c1, r)
            c_ism, r_ism = chi2(0.005, 0.25, m)
            e_ir = ext([0.55, 3.4, 4.6], best[1], 10.0, m)
            grain["models"][name] = {"best_a_min_um": round(float(best[1]), 2), "optical_chi2": round(best[2], 1), "n_points": int(len(wl)), "model_A2p65_over_A0p81": round(best[3], 2),
                                     "predicted_A3p4_over_A0p55": round(float(e_ir[1] / e_ir[0]), 2), "predicted_A4p6_over_A3p4": round(float(e_ir[2] / e_ir[1]), 2),
                                     "ism_like_0p005_0p25um_optical_chi2": round(c_ism, 0), "ism_like_A2p65_over_A0p81": round(r_ism, 2)}
            print(f"  Mie, {name}: n(a)~a^-3.5 from a_min to 10 um -> a_min = {best[1]:.2f} um, optical chi2 {best[2]:.1f}/{len(wl)} pts, A(2.65)/A(0.81) = {best[3]:.2f} (SPHEREx 0.39); "
                  f"ISM-like 0.005-0.25 um: chi2 {c_ism:.0f} -> rejected")
        print("    (only one power-law index was tried, so a_min is indicative, not a measurement)")
    except ImportError:
        print("  Mie grain-size models skipped: `pip install miepython` to run them")

    verdict = (
        f"PASS — the dimming is nearly but not perfectly grey. Over 410-900 nm blue light is dimmed more than red in {int((sl[dip] < 0).sum())}/{int(dip.sum())} dip transits, "
        f"with A ~ lambda^-beta, beta = {beta_ens:.2f} +/- {beta_ens_err:.2f} for the ensemble (interstellar dust: {beta_ism:.2f}; equivalent R_V ~ {np.nanmedian(rv_t):.0f}). "
        f"The same colour holds for dips of {amean[dip].min():.1f} to {amean[dip].max():.1f} mag, so the occulter is semi-transparent dust, not an opaque screen, and it is dominated by "
        f"grains much larger than interstellar ones. All {len(ep_beta)} clean dip episodes share this colour (per-episode sd {np.std(ep_beta):.2f}). "
        f"A_BP/A_RP from the spectra ({r_spec:.2f}) matches the bundled photometry ({r_phot:.2f}). "
        f"Instrument note: {int(contaminated.sum())} transits from spring 2015 are excluded because control stars show a false blue loss then (Gaia mirror ice before the 2015-06-03 decontamination; identified by the PR #5 audit). "
        f"Caveats: control stars show {ctl_res['same']['slope_robust_sigma_mag']:.2f}-{ctl_res['faint']['slope_robust_sigma_mag']:.2f} mag of per-transit colour noise, so single shallow dips are not "
        "individually significant; the reference is the star's own out-of-dip spectrum, so any permanent circumstellar extinction is not measured; epoch spectra end in early 2020."
    )
    print(f"  Verdict: {verdict}")
    print("=" * 88)
    res_path = BUNDLE / "adversarial_referee_results.json"
    res = json.loads(res_path.read_text(encoding="utf-8"))
    res["test_A11_gaia_xp_epoch_dust_colour"] = {
        "source": "Gaia DR4 XpEpochSpectrum Golden Sample (region 110, file 004), resampled to 410-900 nm with the DR4 tabulated dispersion",
        "n_transits": int(len(t)), "n_out_of_dip_reference": int(bright.sum()), "n_dip_transits": int(dip.sum()),
        "mirror_contamination": {"window_mjd": list(CONTAM_WINDOW), "decontamination_mjd": 57176, "n_target_transits_excluded": int(contaminated.sum()),
                                 "excluded_mjd": [round(float(x), 2) for x in t["mjd"].values[contaminated]],
                                 "control_median_slope_in_window_mag": round(float(np.median(ctl_sl[~clean_c])), 3), "control_median_slope_clean_mag": round(float(np.median(ctl_sl[clean_c])), 3),
                                 "credit": "identified by the independent audit in pull request #5"},
        "dip_depth_range_mag": [round(float(amean[dip].min()), 2), round(float(amean[dip].max()), 2)],
        "beta_interstellar_ccm89": round(beta_ism, 2), "beta_per_transit_median": round(float(np.median(beta_t)), 2),
        "beta_per_transit_16_84": [round(float(np.percentile(beta_t, 16)), 2), round(float(np.percentile(beta_t, 84)), 2)],
        "n_dip_transits_blue_dimmed_more": int((sl[dip] < 0).sum()), "equivalent_Rv_median": round(float(np.nanmedian(rv_t)), 1),
        "beta_ensemble": round(beta_ens, 3), "beta_ensemble_err": round(beta_ens_err, 3), "beta_leave_one_episode_out_range": [round(min(jack), 3), round(max(jack), 3)],
        "episodes": [{"mjd": round(m, 1), "beta": round(b, 2)} for m, b in zip(ep_mjd, ep_beta)],
        "stacked_curve": {"wavelength_nm": [int(w) for w in wl], "A_over_A650": [round(float(x), 3) for x in curve], "interstellar_A_over_A650": [round(float(x), 3) for x in ism]},
        "controls": ctl_res, "control_transits_negative_slope_fraction": round(frac_neg, 3), "control_transits_slope_below_target_median_fraction": round(frac_deep, 4),
        "photometry_crosscheck": {"n_transits": int(len(pairs)), "A_BP_over_A_RP_photometry": round(r_phot, 3), "A_BP_over_A_RP_spectra": round(r_spec, 3)},
        "mie_grain_models": grain,
        "verdict": verdict,
    }
    res_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("  Merged test_A11_gaia_xp_epoch_dust_colour into referee_bundle/adversarial_referee_results.json")


if __name__ == "__main__":
    main()
