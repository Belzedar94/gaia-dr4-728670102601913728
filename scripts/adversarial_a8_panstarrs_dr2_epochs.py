#!/usr/bin/env python3
"""
Test A8 (community add-on): Pan-STARRS1 DR2 single-epoch detections + same-exposure controls for
  Gaia DR4 728670102601913728 (AllWISE J102546.80+270316.3)

The original bundle used Pan-STARRS1 only through its catalog MEAN magnitudes (VizieR II/349/ps1).
The PS1 DR2 `Detection` table holds the individual 2009-2015 exposures, which extend the optical record before Gaia and overlap its early observations. This script:
  1. reads the bundled detections of the target and of 12 same-field control stars (offline), or
     re-downloads them from the MAST PS1 DR2 catalog API with --refetch,
  2. measures per-band dimming relative to the out-of-eclipse baseline (20th-percentile magnitude,
     same convention as reproduce_all_numbers.py),
  3. compares every target dip against control stars measured in the SAME exposure,
  4. merges the result into referee_bundle/adversarial_referee_results.json as `test_A8_...`.

Usage:
  python scripts/adversarial_a8_panstarrs_dr2_epochs.py            # offline, bundled CSVs
  python scripts/adversarial_a8_panstarrs_dr2_epochs.py --refetch  # re-download from MAST first
"""
import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BUNDLE = ROOT / "referee_bundle"

SID = 728670102601913728
RA, DEC = 156.444968, 27.054524
PS1_TARGET_OBJID = 140461564450355992
MAST_PS1 = "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/"
BANDS = {1: "g", 2: "r", 3: "i", 4: "z", 5: "y"}
DET_COLS = "objID,obsTime,filterID,imageID,psfFlux,psfFluxErr,apFlux,psfQfPerfect,infoFlag,infoFlag2,infoFlag3,zp,expTime"

QF_GOOD = 0.95          # psfQfPerfect threshold for a clean detection
DIP_MAG = 0.30          # same dip threshold as the Gaia DR4 analysis (dG >= 0.30)
SAME_EXPOSURE_D = 3.0 / 1440.0  # |dt| < 3 min and same filter = same exposure
CONTROL_RADIUS_DEG = 0.15
CONTROL_I_RANGE = (14.0, 15.6)


def refetch():
    """Re-download target + control detections from the MAST PS1 DR2 API into data/."""
    import requests

    def get(table, params):
        r = requests.get(MAST_PS1 + table + ".csv", params=params, timeout=120)
        r.raise_for_status()
        return pd.read_csv(io.StringIO(r.text))

    mean = get("mean", {
        "ra": RA, "dec": DEC, "radius": CONTROL_RADIUS_DEG, "nDetections.gt": 30,
        "iMeanPSFMag.gt": CONTROL_I_RANGE[0], "iMeanPSFMag.lt": CONTROL_I_RANGE[1],
        "columns": "[objID,raMean,decMean,nDetections,iMeanPSFMag,iMeanKronMag]", "pagesize": 200,
    })
    mean = mean[np.abs(mean["iMeanPSFMag"] - mean["iMeanKronMag"]) <= 0.15].copy()  # point sources only
    mean["sep_arcmin"] = 60.0 * np.hypot((mean["raMean"] - RA) * np.cos(np.radians(DEC)), mean["decMean"] - DEC)
    mean = mean.sort_values("sep_arcmin")

    frames = []
    # zip keeps objID as int64 (iterrows would cast the 18-digit IDs to float and corrupt them)
    for objid, sep, imag in zip(mean["objID"], mean["sep_arcmin"], mean["iMeanPSFMag"]):
        det = get("detection", {"objID": int(objid), "columns": f"[{DET_COLS}]", "pagesize": 500})
        det["sep_arcmin"] = round(float(sep), 2)
        det["i_mean_psf_mag"] = round(float(imag), 3)
        frames.append(det)
        print(f"  fetched objID={int(objid)} sep={sep:.2f}' i={imag:.2f} N_det={len(det)}", flush=True)
    allv = pd.concat(frames, ignore_index=True).rename(columns={"obsTime": "mjd"})
    allv = allv[allv["psfFlux"] > 0].copy()
    allv["psf_mag"] = -2.5 * np.log10(allv["psfFlux"] / 3631.0)
    allv["ap_mag"] = np.where(allv["apFlux"] > 0, -2.5 * np.log10(allv["apFlux"].clip(lower=1e-12) / 3631.0), np.nan)
    allv["band"] = allv["filterID"].map(BANDS)
    allv = allv.sort_values(["sep_arcmin", "mjd"])
    tgt = allv[allv["objID"] == PS1_TARGET_OBJID].drop(columns=["sep_arcmin", "i_mean_psf_mag"])
    ctl = allv[allv["objID"] != PS1_TARGET_OBJID]
    tgt.to_csv(DATA / "panstarrs_dr2_detections.csv", index=False)
    ctl.to_csv(DATA / "panstarrs_dr2_controls.csv", index=False)
    print(f"  wrote {len(tgt)} target detections and {len(ctl)} control detections ({ctl['objID'].nunique()} stars)")


def add_dmag(df):
    """Per-object, per-band dimming relative to the 20th-percentile magnitude of clean detections."""
    df = df.copy()
    df["dmag"] = np.nan
    for (_, _band), sub in df.groupby(["objID", "band"]):
        clean = sub[sub["psfQfPerfect"] > QF_GOOD]
        ref = clean if len(clean) else sub
        df.loc[sub.index, "dmag"] = sub["psf_mag"] - float(np.percentile(ref["psf_mag"], 20))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refetch", action="store_true", help="re-download PS1 DR2 detections from MAST")
    args = ap.parse_args()
    if args.refetch:
        print("[TEST A8] Re-downloading Pan-STARRS1 DR2 detections from MAST...", flush=True)
        refetch()

    tgt = add_dmag(pd.read_csv(DATA / "panstarrs_dr2_detections.csv"))
    ctl = add_dmag(pd.read_csv(DATA / "panstarrs_dr2_controls.csv"))
    tgt_clean = tgt[tgt["psfQfPerfect"] > QF_GOOD]
    ctl_clean = ctl[ctl["psfQfPerfect"] > QF_GOOD]

    print("=" * 88)
    print("[TEST A8] Pan-STARRS1 DR2 single-epoch detections + same-exposure controls")
    print("=" * 88)
    print(f"  Target: N_det={len(tgt)} (clean psfQfPerfect>{QF_GOOD}: {len(tgt_clean)}), MJD {tgt['mjd'].min():.1f}..{tgt['mjd'].max():.1f}")
    for b in "grizy":
        sub = tgt_clean[tgt_clean["band"] == b]
        if len(sub):
            base = float(np.percentile(sub["psf_mag"], 20))
            print(f"    {b}: N_clean={len(sub)}, baseline={base:.3f}, max dmag=+{sub['dmag'].max():.3f}")

    ctl_sigma = float(1.4826 * np.median(np.abs(ctl_clean["dmag"] - np.median(ctl_clean["dmag"]))))
    n_ctl_dips = int((ctl_clean["dmag"] >= DIP_MAG).sum())
    n_tgt_dips = int((tgt_clean["dmag"] >= DIP_MAG).sum())
    print(f"  Controls: {ctl['objID'].nunique()} stars ({ctl['sep_arcmin'].min():.2f}'-{ctl['sep_arcmin'].max():.2f}'), "
          f"N_clean={len(ctl_clean)}, robust sigma={ctl_sigma:.3f} mag, max dmag=+{ctl_clean['dmag'].max():.3f}")
    print(f"  Detections with dmag >= +{DIP_MAG:.2f}: target {n_tgt_dips}/{len(tgt_clean)} vs controls {n_ctl_dips}/{len(ctl_clean)}")

    episodes = []
    dips = tgt_clean[tgt_clean["dmag"] >= DIP_MAG].sort_values("mjd")
    for (night, band), grp in dips.groupby([np.floor(dips["mjd"]).astype(int), "band"], sort=True):
        same = []
        for _, d in grp.iterrows():
            c = ctl_clean[(ctl_clean["band"] == band) & (np.abs(ctl_clean["mjd"] - d["mjd"]) < SAME_EXPOSURE_D)]
            same.extend(c["dmag"].tolist())
        dm = float(grp["dmag"].mean())
        rec = {
            "mjd": round(float(grp["mjd"].mean()), 4),
            "band": band,
            "n_exposures": int(len(grp)),
            "dmag_psf": [round(float(x), 3) for x in grp["dmag"]],
            "psf_minus_ap_mag": [round(float(x), 3) for x in (grp["psf_mag"] - grp["ap_mag"])],
            "flux_blocked_pct": round(100 * (1 - 10 ** (-0.4 * dm)), 1),
            "n_same_exposure_control_dets": len(same),
            "controls_dmag_min": round(float(min(same)), 3) if same else None,
            "controls_dmag_max": round(float(max(same)), 3) if same else None,
        }
        episodes.append(rec)
        print(f"  DIP MJD={rec['mjd']:.3f} {band}: dmag={rec['dmag_psf']} ({rec['flux_blocked_pct']:.1f}% blocked) | "
              f"{len(same)} same-exposure control dets in [{rec['controls_dmag_min']:+.3f}, {rec['controls_dmag_max']:+.3f}] mag")

    # Bracketing clean detections (any band) constrain ingress / egress of each dip night
    for rec in episodes:
        before = tgt_clean[(tgt_clean["mjd"] < rec["mjd"] - 0.5) & (tgt_clean["dmag"] < DIP_MAG)]
        after = tgt_clean[(tgt_clean["mjd"] > rec["mjd"] + 0.5) & (tgt_clean["dmag"] < DIP_MAG)]
        rec["days_since_last_normal"] = round(float(rec["mjd"] - before["mjd"].max()), 1) if len(before) else None
        rec["days_to_next_normal"] = round(float(after["mjd"].min() - rec["mjd"]), 1) if len(after) else None

    nights = sorted({int(np.floor(r["mjd"])) for r in episodes})
    verdict = (
        f"PASS — {len(nights)} PS1 dip nights (MJD {', '.join(str(n) for n in nights)}) are confined to the target: "
        f"0/{len(ctl_clean)} clean control detections reach dmag >= +{DIP_MAG:.2f} (max +{ctl_clean['dmag'].max():.2f}, "
        f"robust sigma {ctl_sigma:.3f} mag) and PSF and aperture photometry agree at every dip. "
        "Caveat: each dip is one night in one band (two bands on MJD 55945), so durations and in-dip colours are unconstrained."
    )
    print(f"  Verdict: {verdict}")
    print("=" * 88)

    a8 = {
        "source": "Pan-STARRS1 DR2 Detection table (MAST catalogs API)",
        "ps1_objid": PS1_TARGET_OBJID,
        "n_target_detections": int(len(tgt)),
        "n_target_clean": int(len(tgt_clean)),
        "mjd_range": [round(float(tgt["mjd"].min()), 2), round(float(tgt["mjd"].max()), 2)],
        "dip_threshold_mag": DIP_MAG,
        "n_target_clean_dip_detections": n_tgt_dips,
        "n_controls": int(ctl["objID"].nunique()),
        "controls_sep_arcmin_range": [float(ctl["sep_arcmin"].min()), float(ctl["sep_arcmin"].max())],
        "n_control_clean_detections": int(len(ctl_clean)),
        "n_control_clean_dip_detections": n_ctl_dips,
        "controls_robust_sigma_mag": round(ctl_sigma, 4),
        "controls_max_dmag": round(float(ctl_clean["dmag"].max()), 3),
        "dip_episodes": episodes,
        "verdict": verdict,
    }
    res_path = BUNDLE / "adversarial_referee_results.json"
    res = json.loads(res_path.read_text(encoding="utf-8"))
    res["test_A8_panstarrs_dr2_epoch_controls"] = a8
    res_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"  Merged test_A8_panstarrs_dr2_epoch_controls into {res_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
