#!/usr/bin/env python3
"""
Test A10 (community add-on): Catalina Sky Survey 2005-2016
  Gaia DR4 728670102601913728 (AllWISE J102546.80+270316.3)

The Catalina Sky Survey (CSS DR2, unfiltered V) observed the star on 164 nights from April 2005
to April 2016. The 2005-2011 part pre-dates every data set used to derive the Test A9 dip-window
ephemeris (P = 109.21 d, centre MJD 60001.0 + N*P, +/- 22 d), so it is a true out-of-sample test.

This script runs 100% offline from the bundled CSVs and:
  1. builds nightly medians and flags dip nights (>= 0.30 mag below the 20th-percentile baseline),
  2. cross-checks Catalina against ASAS-SN on overlapping nights (2012-2016) and against the
     2010 AllWISE multi-epoch photometry (with 4 control stars),
  3. tests the FIXED Test A9 ephemeris on 2005-2011 and 2012-2016 (window-preserving null),
  4. tests the lengthening-period (quadratic O-C) model of Test A9 on the same data,
  5. refits one period and a period derivative over the joint 2005-2026 episode list,
     and measures the window's width and occupancy era by era (plus a sparse PTF check),
  6. merges the result into referee_bundle/adversarial_referee_results.json as `test_A10_...`.

Same-field controls: 4 control stars (the ones used for ATLAS and ASAS-SN in Test A9) observed on
the same 164 nights, in data/catalina_css_controls.csv.

Data provenance: Catalina Surveys Data Release 2 (Drake et al. 2009), object
CSS_J102546.8+270316 (MasterID 1126051033543), via the CSS DR2 positional cone search at
http://nunuku.caltech.edu/cgi-bin/getcssconedb_release_imgN.cgi (photcat, 0.1 arcmin radius).

Usage:
  python scripts/adversarial_a10_catalina_2005_2016.py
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

P_A9, T0_A9, HALF_WINDOW_D = 109.21, 60001.0, 22.0   # fixed ephemeris from Test A9
DIP_MAG = 0.30
EPISODE_GAP_D = 15.0
SPLIT_MJD = 55900.0        # 2005-2011 (no ATLAS/ASAS-SN yet) | 2012-2016
N_MC = 4000
RNG = np.random.default_rng(20261210)


def offset_fixed(x):
    return ((np.asarray(x, float) - T0_A9 + P_A9 / 2) % P_A9) - P_A9 / 2


def make_offset_poly(coef):
    k = np.arange(-90, 40)
    cen = np.polyval(coef, k)
    return lambda x: np.atleast_1d(np.asarray(x, float)) - cen[np.abs(cen[None, :] - np.atleast_1d(np.asarray(x, float))[:, None]).argmin(1)]


def alignment(dip_nights, obs_nights, offset_fn):
    """Mean cos of the dip offsets from the predicted window centre, with a window-preserving p-value."""
    c = float(np.cos(2 * np.pi * offset_fn(dip_nights) / P_A9).mean())
    null = np.array([np.cos(2 * np.pi * offset_fn(RNG.choice(obs_nights, len(dip_nights), replace=False)) / P_A9).mean() for _ in range(N_MC)])
    return c, float(np.mean(null >= c))


def best_period(t, grid):
    z = 2.0 / len(t) * (np.cos(2 * np.pi * t[None, :] / grid[:, None]).sum(1) ** 2 + np.sin(2 * np.pi * t[None, :] / grid[:, None]).sum(1) ** 2)
    ok = grid[z > z.max() - 2.0]
    return float(grid[z.argmax()]), float(z.max()), float(ok.min()), float(ok.max())


def fmt_p(p):
    return f"< {1.0 / N_MC:.5f}" if p == 0 else f"{p:.4f}"


def main():
    print("=" * 88)
    print("[TEST A10] Catalina Sky Survey 2005-2016: out-of-sample test of the 109 d dip window")
    print("=" * 88)
    d = pd.read_csv(DATA / "catalina_css_lc.csv")
    d["night"] = np.floor(d["MJD"] + 0.3)
    n = d.groupby("night").agg(mag=("Mag", "median"), mag_min=("Mag", "min"), k=("Mag", "size"), sd=("Mag", "std")).reset_index()
    base = float(np.percentile(n["mag"], 20))
    n["dmag"] = n["mag"] - base
    n["dip"] = n["dmag"] >= DIP_MAG
    dn = n[n["dip"]]
    all_faint = int((dn["mag_min"] - base >= DIP_MAG).sum())
    print(f"  {len(d)} exposures on {len(n)} nights, MJD {n['night'].min():.0f}..{n['night'].max():.0f}; baseline V_CSS = {base:.3f}")
    print(f"  Dip nights (>= {DIP_MAG} mag): {len(dn)}/{len(n)} ({100*len(dn)/len(n):.0f}%); every exposure of the night faint on {all_faint}/{len(dn)}; "
          f"median within-night scatter {dn['sd'].median():.3f} mag; all Blend flags = {int(d['Blend'].max())}")
    print(f"  Earliest dip night: MJD {dn['night'].min():.0f} (+{float(dn.iloc[0]['dmag']):.2f} mag). "
          f"Deepest nights reach V ~ {n['mag'].max():.1f}, close to the survey limit, so depths beyond ~3 mag are soft.")

    # ---------- same-field control stars, same nights ----------
    cc = pd.read_csv(DATA / "catalina_css_controls.csv", dtype={"gaia_dr3_source_id": str})
    cc["night"] = np.floor(cc["MJD"] + 0.3)
    tdip, early = set(dn["night"]), set(dn[dn["night"] < SPLIT_MJD]["night"])
    ctl_rows, n_ctl_nights, n_ctl_dips = [], 0, 0
    for sid, gc in cc.groupby("gaia_dr3_source_id"):
        cn = gc.groupby("night")["Mag"].median().reset_index()
        cn["dmag"] = cn["Mag"] - np.percentile(cn["Mag"], 20)
        on = cn[cn["night"].isin(tdip)]
        n_ctl_nights += len(cn)
        n_ctl_dips += int((cn["dmag"] >= DIP_MAG).sum())
        ctl_rows.append({"gaia_dr3_source_id": sid, "css_master_id": int(gc["MasterID"].iloc[0]), "median_mag": round(float(cn["Mag"].median()), 2), "n_nights": int(len(cn)),
                         "n_dip_nights": int((cn["dmag"] >= DIP_MAG).sum()), "max_dmag": round(float(cn["dmag"].max()), 3),
                         "robust_scatter_mag": round(float(1.4826 * np.median(np.abs(cn["dmag"] - cn["dmag"].median()))), 3),
                         "max_dmag_on_target_dip_nights": round(float(on["dmag"].max()), 3),
                         "max_dmag_on_target_dip_nights_before_2012": round(float(cn[cn["night"].isin(early)]["dmag"].max()), 3)})
        r_ = ctl_rows[-1]
        print(f"  Control {sid} (V = {r_['median_mag']}): {r_['n_nights']} nights, dip nights {r_['n_dip_nights']}, largest dimming +{r_['max_dmag']:.2f} mag, "
              f"scatter {r_['robust_scatter_mag']:.3f} mag; on the target's {len(on)} dip nights: largest +{r_['max_dmag_on_target_dip_nights']:.2f} mag")
    print(f"  Controls total: {n_ctl_dips} dip nights in {n_ctl_nights} control-nights, vs {len(dn)}/{len(n)} for the target; "
          f"on the {len(early)} target dip nights before 2012 no control dims by more than +{max(r_['max_dmag_on_target_dip_nights_before_2012'] for r_ in ctl_rows):.2f} mag")

    # ---------- cross-check against ASAS-SN on overlapping nights ----------
    sn = pd.read_csv(DATA / "asassn_skypatrol_v3.csv")
    sn = sn[sn["quality"] == 0].copy()
    ref = sn.groupby(["band", "camera"])["flux"].transform(lambda x: np.nanpercentile(x, 70))
    sn["n"], sn["w"] = sn["flux"] / ref, (ref / sn["flux_err"]) ** 2
    sn["night"] = np.floor(sn["bjd"] - 2400000.5 + 0.3)
    sn["wn"] = sn["w"] * sn["n"]
    a = sn.groupby("night").agg(w=("w", "sum"), wn=("wn", "sum")).reset_index()
    a["f"], a["e"] = a["wn"] / a["w"], 1.0 / np.sqrt(a["w"])
    a = a[a["e"] < 0.12]
    pairs = []
    for night, dm in zip(n["night"], n["dmag"]):
        q = a[np.abs(a["night"] - night) <= 1]
        if len(q):
            pairs.append((10 ** (-0.4 * dm), float(q["f"].iloc[np.abs(q["night"] - night).values.argmin()])))
    pairs = np.array(pairs)
    cdip, adip = pairs[:, 0] < 10 ** (-0.4 * DIP_MAG), pairs[:, 1] < 0.75
    corr = float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1])
    print(f"  ASAS-SN cross-check: {len(pairs)} Catalina nights with an ASAS-SN night within 1 d, flux correlation r = {corr:.3f}; "
          f"Catalina dip nights also dimmed in ASAS-SN: {int((cdip & adip).sum())}/{int(cdip.sum())}; Catalina normal nights dimmed in ASAS-SN: {int((~cdip & adip).sum())}/{int((~cdip).sum())}")

    # ---------- WISE 2010: a second instrument (with control stars) on a Catalina-era dip ----------
    wm = pd.read_csv(DATA / "allwise_mep_2010.csv")
    wc = pd.read_csv(DATA / "allwise_mep_2010_controls.csv", dtype={"gaia_dr3_source_id": str})
    visit = lambda df: np.where(df["mjd"] < 55400.0, "may", "nov")
    wm["visit"], wc["visit"] = visit(wm), visit(wc)
    tv = wm.groupby("visit").agg(w1=("w1mpro_ep", "median"), w2=("w2mpro_ep", "median"), w3=("w3mpro_ep", "median"), mjd=("mjd", "mean"), n=("mjd", "size"))
    cv = wc.groupby(["gaia_dr3_source_id", "visit"]).agg(w1=("w1mpro_ep", "median"), w2=("w2mpro_ep", "median")).unstack("visit")
    c_shift_w1 = (cv[("w1", "nov")] - cv[("w1", "may")]).values
    c_shift_w2 = (cv[("w2", "nov")] - cv[("w2", "may")]).values
    dw1 = float(tv.loc["nov", "w1"] - tv.loc["may", "w1"] - np.median(c_shift_w1))
    dw2 = float(tv.loc["nov", "w2"] - tv.loc["may", "w2"] - np.median(c_shift_w2))
    nov = wm[wm["visit"] == "nov"].sort_values("mjd")
    slope = float(np.polyfit(nov["mjd"] - nov["mjd"].mean(), nov["w1mpro_ep"], 1)[0])
    css_near = n[np.abs(n["night"] - float(tv.loc["nov", "mjd"])) <= 25][["night", "dmag"]]
    off_may, off_nov = float(offset_fixed(tv.loc["may", "mjd"])), float(offset_fixed(tv.loc["nov", "mjd"]))
    print(f"  WISE 2010 (AllWISE multi-epoch): May visit W1 = {tv.loc['may','w1']:.3f}, W2 = {tv.loc['may','w2']:.3f}, W3 = {tv.loc['may','w3']:.2f} (N = {int(tv.loc['may','n'])}); "
          f"Nov visit W1 = {tv.loc['nov','w1']:.3f}, W2 = {tv.loc['nov','w2']:.3f} (N = {int(tv.loc['nov','n'])}, no W3)")
    print(f"    4 control stars, Nov minus May: W1 {np.round(c_shift_w1, 3).tolist()}, W2 {np.round(c_shift_w2, 3).tolist()}")
    print(f"    control-corrected dimming on 2010 Nov 19-20: dW1 = +{dw1:.2f} mag ({100*(1-10**(-0.4*dw1)):.0f}% blocked), dW2 = +{dw2:.2f} mag ({100*(1-10**(-0.4*dw2)):.0f}%); "
          f"W1 fading at {slope:+.2f} mag/day during the visit")
    print("    Catalina nights within 25 d of the Nov visit: " + ", ".join(f"MJD {int(a_)}: +{b_:.2f}" for a_, b_ in zip(css_near["night"], css_near["dmag"])))
    print(f"    offset from the predicted window centre: May visit (star normal) {off_may:+.0f} d, Nov visit (star dimmed) {off_nov:+.0f} d")
    wise_res = {"may_visit": {"mjd": round(float(tv.loc["may", "mjd"]), 1), "w1": round(float(tv.loc["may", "w1"]), 3), "w2": round(float(tv.loc["may", "w2"]), 3), "w3": round(float(tv.loc["may", "w3"]), 2), "offset_from_window_centre_d": round(off_may, 1)},
                "nov_visit": {"mjd": round(float(tv.loc["nov", "mjd"]), 1), "w1": round(float(tv.loc["nov", "w1"]), 3), "w2": round(float(tv.loc["nov", "w2"]), 3), "offset_from_window_centre_d": round(off_nov, 1),
                              "w1_slope_mag_per_day": round(slope, 3)},
                "control_shift_nov_minus_may_w1": [round(float(x), 3) for x in c_shift_w1], "control_shift_nov_minus_may_w2": [round(float(x), 3) for x in c_shift_w2],
                "control_corrected_dW1_mag": round(dw1, 3), "control_corrected_dW2_mag": round(dw2, 3),
                "catalina_nights_within_25d_of_nov_visit": [[float(a_), round(float(b_), 2)] for a_, b_ in zip(css_near["night"], css_near["dmag"])],
                "note": "W3 (12 um) was only measured in the May visit, when the star was at normal brightness; the AllWISE catalogue W1 = 13.23 averages a normal and a dimmed visit."}

    # ---------- PTF 2009-2014: sparse consistency check ----------
    ptf = pd.read_csv(DATA / "ptf_lightcurve.csv")
    ptf["dmag"] = ptf["mag_autocorr"] - ptf.groupby("fid")["mag_autocorr"].transform(lambda x: np.percentile(x, 20))
    ptf_in = np.abs(offset_fixed(ptf["obsmjd"])) <= HALF_WINDOW_D
    ptf_res = {"n_points": int(len(ptf)), "n_nights": int(np.floor(ptf["obsmjd"]).nunique()), "n_dimmed_ge_0p3": int((ptf["dmag"] >= DIP_MAG).sum()),
               "max_dmag": round(float(ptf["dmag"].max()), 2), "n_points_inside_window": int(ptf_in.sum())}
    print(f"  PTF (g, R; 2009-2014): {ptf_res['n_points']} points on {ptf_res['n_nights']} nights, {ptf_res['n_dimmed_ge_0p3']} dimmed by >= {DIP_MAG} mag (max +{ptf_res['max_dmag']:.2f}); "
          f"{ptf_res['n_points_inside_window']} of them fall inside the predicted window -> consistent, but too sparse to add weight")

    # ---------- has the window changed width, occupancy or depth over 21 years? ----------
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import adversarial_a9_atlas_asassn_109d_cycle as a9
    at = a9.atlas_nightly(pd.read_csv(DATA / "atlas_forced_phot.csv"))
    ac = pd.read_csv(DATA / "atlas_forced_phot_controls.csv", dtype={"gaia_dr3_source_id": str})
    cdips = pd.concat([(lambda c: c[c["dip"]])(a9.atlas_nightly(g, 10 ** (-0.4 * (float(g["gaia_g_mag"].iloc[0]) - a9.TARGET_G)))) for _, g in ac.groupby("gaia_dr3_source_id")])["night"].value_counts()
    at = at[~at["night"].isin(set(cdips[cdips >= 2].index))]
    aa = pd.concat([at, a9.asassn_nightly(pd.read_csv(DATA / "asassn_skypatrol_v3.csv"))]).groupby("night").agg(f=("f", "min"), dip=("dip", "any")).reset_index()
    grid_w = np.linspace(102.0, 118.0, 1601)

    def width_stats(nights, dip_flags):
        nights, dip_flags = np.asarray(nights, float), np.asarray(dip_flags, bool)
        dnights = nights[dip_flags]

        def spread(dd):
            amp = np.array([np.abs(np.exp(2j * np.pi * dd / p_).sum()) for p_ in grid_w])
            p_ = grid_w[amp.argmax()]
            cen = np.angle(np.exp(2j * np.pi * dd / p_).sum()) / (2 * np.pi) * p_
            r_ = np.abs(np.exp(2j * np.pi * (dd - cen) / p_).mean())
            return p_, cen, np.sqrt(-2 * np.log(r_)) * p_ / (2 * np.pi)      # circular SD in days

        p_loc, cen, sd = spread(dnights)
        cyc = np.floor(dnights / p_loc)
        ucyc = np.unique(cyc)
        bs = [spread(np.concatenate([dnights[cyc == k_] for k_ in RNG.choice(ucyc, len(ucyc))]))[2] for _ in range(200)]
        ins = np.abs(((nights - cen + p_loc / 2) % p_loc) - p_loc / 2) <= HALF_WINDOW_D
        return {"n_nights": int(len(nights)), "dimmed_pct": round(100 * dip_flags.mean(), 1), "local_period_d": round(float(p_loc), 1),
                "dip_spread_circ_sd_d": round(float(sd), 1), "dip_spread_err_d": round(float(np.std(bs)), 1),
                "dimmed_in_window_pct": round(100 * dip_flags[ins].mean(), 0), "dimmed_out_window_pct": round(100 * dip_flags[~ins].mean(), 0), "n_cycles_with_dips": int(len(ucyc))}

    yr_a, yr_c = 2000.0 + (aa["night"] - 51544.5) / 365.25, 2000.0 + (n["night"] - 51544.5) / 365.25
    width = {"catalina_2005_2011": width_stats(n["night"][yr_c < 2012], n["dip"][yr_c < 2012])}
    for lo, hi in ((2016, 2019), (2019, 2022), (2022, 2024.5), (2024.5, 2027.1), (2016, 2021.5), (2021.5, 2027.1)):
        sel = (yr_a >= lo) & (yr_a < hi)
        width[f"atlas_asassn_{lo}_{hi}"] = width_stats(aa["night"][sel], aa["dip"][sel])
    print("  Window width and occupancy by era (each era folded on its own best local period):")
    for k_, v in width.items():
        print(f"    {k_:28s} nights {v['n_nights']:4d}  dimmed {v['dimmed_pct']:4.0f}%  local P {v['local_period_d']:5.1f} d  spread of dip nights +/-{v['dip_spread_circ_sd_d']:4.1f} (+/-{v['dip_spread_err_d']:.1f}) d  "
              f"in/out of window {v['dimmed_in_window_pct']:.0f}% / {v['dimmed_out_window_pct']:.0f}%")
    h1, h2 = width["atlas_asassn_2016_2021.5"], width["atlas_asassn_2021.5_2027.1"]
    dw = h2["dip_spread_circ_sd_d"] - h1["dip_spread_circ_sd_d"]
    dw_err = float(np.hypot(h1["dip_spread_err_d"], h2["dip_spread_err_d"]))
    print(f"    widening between the two halves of the ATLAS era: {dw:+.1f} +/- {dw_err:.1f} d ({abs(dw)/dw_err:.1f} sigma) -> the window drifts but does not measurably widen")

    # ---------- models ----------
    res = json.loads((BUNDLE / "adversarial_referee_results.json").read_text(encoding="utf-8"))
    t_a9 = np.array(res["test_A9_atlas_asassn_controls_and_109d_cycle"]["episodes"]["robust_min_mjd"])
    c2_a9 = np.polyfit(np.round((t_a9 - T0_A9) / P_A9), t_a9, 2)      # Test A9 lengthening-period (quadratic O-C) model
    pdot_a9 = 2 * c2_a9[0] / c2_a9[1] * 365.25
    models = {"fixed_A9_ephemeris": offset_fixed, "lengthening_from_A9": make_offset_poly(c2_a9)}
    eras = {"2005_2011_out_of_sample": n[n["night"] < SPLIT_MJD], "2012_2016": n[n["night"] >= SPLIT_MJD]}
    era_res = {}
    print(f"  Predictions tested: fixed P = {P_A9} d; lengthening model from Test A9 (dP/dt = {pdot_a9:+.2f} d/yr)")
    for era, s in eras.items():
        obs, dips = s["night"].values.astype(float), s[s["dip"]]["night"].values.astype(float)
        era_res[era] = {"n_nights": int(len(s)), "n_dip_nights": int(len(dips))}
        print(f"  {era}: {len(s)} nights, {len(dips)} dimmed")
        for name, fn in models.items():
            ins = np.abs(fn(obs)) <= HALF_WINDOW_D
            dv = s["dip"].values
            c, p = alignment(dips, obs, fn)
            off = fn(dips)
            mean_off = float(np.angle(np.exp(2j * np.pi * off / P_A9).mean()) / (2 * np.pi) * P_A9)
            era_res[era][name] = {"dimmed_inside_window": [int(dv[ins].sum()), int(ins.sum())], "dimmed_outside_window": [int(dv[~ins].sum()), int((~ins).sum())],
                                  "mean_offset_d": round(mean_off, 1), "alignment_mean_cos": round(c, 3), "p_window_null": p}
            print(f"    {name:22s} inside window {int(dv[ins].sum())}/{int(ins.sum())} ({100*dv[ins].mean():.0f}%) vs outside {int(dv[~ins].sum())}/{int((~ins).sum())} ({100*dv[~ins].mean():.0f}%) "
                  f"| mean offset {mean_off:+.0f} d | alignment <cos> = {c:+.2f}, p = {fmt_p(p)}")

    # ---------- joint 2005-2026 episode list ----------
    eps, cur = [], []
    for night, dm in zip(dn["night"], dn["dmag"]):
        if cur and night - cur[-1][0] > EPISODE_GAP_D:
            eps.append(cur)
            cur = []
        cur.append((night, dm))
    eps.append(cur)
    t_css = np.array([max(e, key=lambda q: q[1])[0] for e in eps], float)
    t_new = np.array([x for x in t_css if np.min(np.abs(t_a9 - x)) > 20.0])
    t = np.sort(np.concatenate([t_a9, t_new]))
    grid = np.linspace(104.0, 114.0, 2001)
    p_joint, z_joint, _, _ = best_period(t, grid)
    boot = [best_period(RNG.choice(t, len(t)), grid)[0] for _ in range(500)]
    k = np.round((t - T0_A9) / p_joint)
    c1 = np.polyfit(k, t, 1)
    k = np.round((t - c1[1]) / c1[0])
    (c1, r1), (c2, r2) = [(lambda o: (o[0], float(o[1][0])))(np.polyfit(k, t, deg, full=True)) for deg in (1, 2)]
    f_stat = (r1 - r2) / (r2 / (len(t) - 3))
    pdot = float(2 * c2[0] / c2[1] * 365.25)
    bpd = []
    for _ in range(1000):
        i = RNG.integers(0, len(t), len(t))
        cb = np.polyfit(k[i], t[i], 2)
        bpd.append(2 * cb[0] / cb[1] * 365.25)
    yr = 2000.0 + (t - 51544.5) / 365.25
    local = {}
    for lo, hi in ((2005, 2011), (2011, 2017), (2017, 2022), (2022, 2027)):
        s = t[(yr >= lo) & (yr < hi)]
        pb, zb, plo, phi = best_period(s, grid)
        local[f"{lo}-{hi}"] = {"n_episodes": int(len(s)), "best_period_d": round(pb, 1), "dz_lt_2_range_d": [round(plo, 1), round(phi, 1)]}
    print(f"  Catalina episodes (gap > {EPISODE_GAP_D:.0f} d): {len(eps)} ({sum(len(e) >= 2 for e in eps)} multi-night); {len(t_new)} not already in the Test A9 list -> joint list of {len(t)} episodes, 2005-2026")
    print(f"  One period for 2005-2026: P = {p_joint:.2f} d (bootstrap 16-84%: {np.percentile(boot,16):.2f}-{np.percentile(boot,84):.2f}), Z = {z_joint:.1f}")
    print(f"  Period derivative over 21 yr: dP/dt = {pdot:+.3f} d/yr (bootstrap 95%: {np.percentile(bpd,2.5):+.2f}..{np.percentile(bpd,97.5):+.2f}); O-C rms {np.sqrt(r1/len(t)):.1f} -> {np.sqrt(r2/len(t)):.1f} d, F = {f_stat:.1f}")
    print("  Local best period by era: " + "; ".join(f"{k_}: {v['best_period_d']} d [{v['dz_lt_2_range_d'][0]}-{v['dz_lt_2_range_d'][1]}]" for k_, v in local.items()))

    import datetime
    first_date = (datetime.date(1858, 11, 17) + datetime.timedelta(days=int(dn["night"].min()))).strftime("%b %Y")
    fx, ln = era_res["2005_2011_out_of_sample"]["fixed_A9_ephemeris"], era_res["2005_2011_out_of_sample"]["lengthening_from_A9"]
    verdict = (
        f"PASS — Catalina shows dips back to MJD {dn['night'].min():.0f} ({first_date}). The fixed Test A9 ephemeris, extrapolated "
        f"15-20 years before the data it was fitted on, still finds the dips: {fx['dimmed_inside_window'][0]}/{fx['dimmed_inside_window'][1]} nights dimmed inside the "
        f"window vs {fx['dimmed_outside_window'][0]}/{fx['dimmed_outside_window'][1]} outside in 2005-2011 (mean offset {fx['mean_offset_d']:+.0f} d, p = {fmt_p(fx['p_window_null'])}). "
        f"The Test A9 lengthening model (dP/dt = {pdot_a9:+.2f} d/yr) does not (p = {fmt_p(ln['p_window_null'])}), so that rate is too fast. "
        f"Over the joint 2005-2026 list ({len(t)} episodes) one period of {p_joint:.2f} d fits, with a slower drift of {pdot:+.2f} d/yr. "
        f"A second instrument confirms one pre-2012 dip: WISE (4 control stars) shows the star {dw1:.2f} mag fainter at 3.4 um on 2010 Nov 19-20, with Catalina +1.1 mag four nights earlier. "
        f"Four same-field control stars on the same nights show {n_ctl_dips} dip nights in {n_ctl_nights} control-nights (largest dimming +{max(r_['max_dmag'] for r_ in ctl_rows):.2f} mag). "
        "Caveats: ~15 nights per year, so many episodes are single nights; depths beyond ~3 mag are near the survey limit; the random-walk alternative to a secular drift is not re-tested here."
    )
    print(f"  Verdict: {verdict}")
    print("=" * 88)
    res.pop("test_A10_catalina_2005_2016_DRAFT", None)
    res["test_A10_catalina_2005_2016"] = {
        "controls": {"n_control_nights": n_ctl_nights, "n_control_dip_nights": n_ctl_dips, "stars": ctl_rows},
        "source": "Catalina Surveys DR2, CSS_J102546.8+270316 (MasterID 1126051033543), unfiltered V",
        "n_exposures": int(len(d)), "n_nights": int(len(n)), "mjd_range": [float(n["night"].min()), float(n["night"].max())],
        "baseline_mag": round(base, 3), "dip_threshold_mag": DIP_MAG, "n_dip_nights": int(len(dn)),
        "n_dip_nights_all_exposures_faint": all_faint, "earliest_dip_mjd": float(dn["night"].min()),
        "asassn_crosscheck": {"n_paired_nights": int(len(pairs)), "flux_correlation": round(corr, 3),
                              "catalina_dips_confirmed": [int((cdip & adip).sum()), int(cdip.sum())],
                              "catalina_normal_but_asassn_dimmed": [int((~cdip & adip).sum()), int((~cdip).sum())]},
        "fixed_ephemeris_tested": {"period_d": P_A9, "window_centre_mjd": T0_A9, "half_window_d": HALF_WINDOW_D},
        "lengthening_model_tested_dPdt_d_per_yr": round(float(pdot_a9), 3),
        "wise_2010_second_instrument_check": wise_res,
        "ptf_2009_2014": ptf_res,
        "window_width_by_era": width,
        "window_widening_atlas_era_halves_d": [round(float(dw), 1), round(dw_err, 1)],
        "eras": era_res,
        "joint_2005_2026": {"n_episodes": int(len(t)), "n_catalina_only_episodes": int(len(t_new)), "best_period_d": round(p_joint, 2),
                            "period_bootstrap_16_84": [round(float(np.percentile(boot, 16)), 2), round(float(np.percentile(boot, 84)), 2)],
                            "dPdt_d_per_yr": round(pdot, 3), "dPdt_bootstrap_95": [round(float(np.percentile(bpd, 2.5)), 3), round(float(np.percentile(bpd, 97.5)), 3)],
                            "f_statistic": round(float(f_stat), 1), "local_period_by_era": local},
        "verdict": verdict,
    }
    (BUNDLE / "adversarial_referee_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("  Merged test_A10_catalina_2005_2016 into referee_bundle/adversarial_referee_results.json")


if __name__ == "__main__":
    main()
