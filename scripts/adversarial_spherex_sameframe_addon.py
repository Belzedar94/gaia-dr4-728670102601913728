#!/usr/bin/env python3
"""
Add-on Same-Frame Control-Star Verification on the LIVE 2025 Apr 25 SPHEREx DR1 Occultation
+ Clean Sequential NEOWISE-R Same-Field Control Check (avoiding IRSA concurrency timeout).
"""
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from astropy.wcs import WCS

OUT = Path(__file__).resolve().parents[1] / "results" / "adversarial_referee_728670102601913728"
RA, DEC = 156.444968, 27.054524
IRSA_TAP = "https://irsa.ipac.caltech.edu/TAP/sync"

CTRLS = [
    (728669896443484544, 156.4203432, 27.0508917, 15.13, 1.33),
    (728672954460199680, 156.3597968, 27.0690103, 14.73, 4.63),
    (728671030314846592, 156.5215897, 27.0927064, 15.07, 4.69),
    (728575956918831360, 156.3670315, 27.0170812, 11.59, 4.73),
]


def main():
    print("[ADDON-1] SPHEREx Same-Frame Controls on 2025 Apr 25 (dip) vs 2025 May 9 (baseline)...", flush=True)
    r = requests.post(
        IRSA_TAP,
        data={
            "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv",
            "QUERY": f"SELECT obs_id, t_min, access_url FROM spherex.obscore WHERE CONTAINS(POINT('ICRS', {RA:.6f}, {DEC:.6f}), s_region) = 1 AND ((t_min BETWEEN 60790.3 AND 60790.5) OR (t_min BETWEEN 60804.2 AND 60804.5))",
        },
        timeout=30,
    )
    obs = pd.read_csv(io.StringIO(r.text))
    obs["det"] = obs["access_url"].str.extract(r"/(D\d)$")

    sp_res = {}
    for det in ("D1", "D4"):
        sub = obs[obs["det"] == det].sort_values("t_min")
        rdip = sub[sub["t_min"] < 60795].iloc[0]
        rbas = sub[sub["t_min"] > 60800].iloc[0]
        vals = {}
        for tag, ro in [("dip", rdip), ("base", rbas)]:
            rdl = requests.get(str(ro["access_url"]).strip(), timeout=25)
            m = re.search(r"(spherex/dr1/level2/[^<\"']+\.fits)", rdl.text)
            rf = requests.get(
                "https://irsa.ipac.caltech.edu/ibe/cutout",
                params={"ra": RA, "dec": DEC, "size": 0.20, "path": m.group(1)},
                timeout=60,
            )
            with fits.open(io.BytesIO(rf.content)) as hdul:
                net = hdul["IMAGE"].data.astype(float) - hdul["ZODI"].data.astype(float)
                flg = hdul["FLAGS"].data.astype(np.int64)
                wcs = WCS(hdul["IMAGE"].header)
                ny, nx = net.shape

                def meas(r0, d0):
                    x, y = wcs.all_world2pix(r0, d0, 0)
                    x, y = float(x), float(y)
                    if not (5 <= x < nx - 5 and 5 <= y < ny - 5):
                        return None
                    yy, xx = np.mgrid[:ny, :nx]
                    rr = np.hypot(xx - x, yy - y)
                    bg = float(np.nanmedian(net[(rr >= 4.0) & (rr <= 7.0)]))
                    fl = float(np.nansum(net[rr <= 1.8] - bg))
                    fbit = int(np.bitwise_or.reduce(flg[rr <= 1.2]))
                    return {"flux": round(fl, 3), "flags": fbit}

                rec = {"target": meas(RA, DEC), "ctrls": {}}
                for sid, cr, cd, cg, sep in CTRLS:
                    cm = meas(cr, cd)
                    if cm:
                        cm["G"] = cg
                        cm["sep_am"] = sep
                        rec["ctrls"][str(sid)] = cm
                vals[tag] = rec

        t_rat = vals["dip"]["target"]["flux"] / vals["base"]["target"]["flux"]
        c_rats = []
        for k, cdip in vals["dip"]["ctrls"].items():
            if k in vals["base"]["ctrls"] and vals["base"]["ctrls"][k]["flux"] > 0.3:
                c_rats.append({
                    "source_id": int(k),
                    "G": cdip["G"],
                    "sep_am": cdip["sep_am"],
                    "flux_dip": cdip["flux"],
                    "flux_base": vals["base"]["ctrls"][k]["flux"],
                    "dip_over_base": round(cdip["flux"] / vals["base"]["ctrls"][k]["flux"], 3),
                })
        sp_res[det] = {
            "target_dip_over_base": round(t_rat, 3),
            "target_flags_dip": vals["dip"]["target"]["flags"],
            "target_flags_base": vals["base"]["target"]["flags"],
            "same_frame_controls": c_rats,
        }
        print(f"  SPHEREx {det}: TARGET Apr25/May09 = {t_rat:.3f} | SAME-FRAME CONTROLS = {c_rats}", flush=True)

    print("\n[ADDON-2] Sequential NEOWISE-R Same-Field Control Check (2016 200-day dip MJD 57490..57730)...", flush=True)
    nw_ctrls = []
    for sid, cr, cd, cg, sep in CTRLS:
        try:
            rq = requests.post(
                IRSA_TAP,
                data={
                    "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv",
                    "QUERY": f"SELECT mjd, w1mpro, w2mpro FROM neowiser_p1bs_psd WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {cr:.6f}, {cd:.6f}, 0.0008))=1 AND qi_fact>0 AND saa_sep>5 AND moon_masked='00' AND w1mpro IS NOT NULL",
                },
                timeout=45,
            )
            ndf = pd.read_csv(io.StringIO(rq.text))
            if len(ndf) >= 20:
                in16 = ndf[(ndf["mjd"] >= 57490) & (ndf["mjd"] <= 57730)]
                out16 = ndf[(ndf["mjd"] < 57490) | (ndf["mjd"] > 57730)]
                dw1 = float(in16["w1mpro"].median() - out16["w1mpro"].median())
                dw2 = float(in16["w2mpro"].median() - out16["w2mpro"].median())
                ndf["v"] = (ndf["mjd"] / 150.0).round().astype(int)
                vb = ndf.groupby("v")[["w1mpro", "w2mpro"]].median()
                rec = {
                    "source_id": sid, "G": cg, "sep_am": sep, "n_exp": int(len(ndf)),
                    "w1_med": round(float(out16["w1mpro"].median()), 3),
                    "visit_sigma_w1": round(float(vb["w1mpro"].std()), 4),
                    "visit_sigma_w2": round(float(vb["w2mpro"].std()), 4),
                    "dip2016_delta_w1": round(dw1, 4),
                    "dip2016_delta_w2": round(dw2, 4),
                }
                nw_ctrls.append(rec)
                print(f"  NEOWISE ctrl {sid} (G={cg}, {sep}'): N={len(ndf)} | W1={rec['w1_med']} | 2016 dW1={dw1:+.4f}, dW2={dw2:+.4f} (sigma_v={rec['visit_sigma_w1']:.4f})", flush=True)
            time.sleep(0.5)
        except Exception as e:
            print(f"  [WARN] NEOWISE ctrl {sid}: {e}", flush=True)

    (OUT / "adversarial_addon_spherex_neowise_controls.json").write_text(
        json.dumps({"spherex_same_frame": sp_res, "neowise_controls_seq": nw_ctrls}, indent=2),
        encoding="utf-8",
    )
    print("\n>>> ADDON COMPLETE! <<<", flush=True)


if __name__ == "__main__":
    main()
