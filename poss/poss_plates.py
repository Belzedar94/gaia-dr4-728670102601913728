"""Brightness and position of Gaia DR4 728670102601913728 on the POSS-I and POSS-II plates.

Adapted from the POSS-plate check written for Gaia DR4 420785642573832576.

Fetches 20 arcmin cutouts of every Digitized Sky Survey plate that covers the star from the STScI DSS
server (POSS-I O and E, POSS-II J, F and N, and the Quick-V survey) into poss/dss/ (not committed: the
DSS images are licensed CC BY-NC-SA 4.0), and reads each plate's date from its header.

Photometry. The star (G = 15.0) is near saturation on every plate: its peak is 85-97 per cent of the
plate maximum. A small aperture then measures only the flat-topped core and returns magnitudes that
depend on the aperture (the 3 arcsec cubic calibration of the reference script put the star 0.4-1.1 mag
too faint on the 1955 plates). So the adopted photometry uses an 8 arcsec radius aperture that holds
the whole profile (background: median in an annulus at 20-30 arcsec) and a local calibration: isolated
PS1 point sources (no PS1 source within 15 arcsec brighter than 4 mag fainter than itself; PSF minus
Kron i < 0.05) within 1.5 mag of the star in the plate's PS1 band (O, J and Quick V to g, E and F to
r, N to i), fitted with a line in instrumental magnitude plus a linear color term, clipped at 3 sigma.
The error is the scatter of the comparison stars' leave-one-out residuals. Results at 6 arcsec and
with the 3 arcsec cubic method are stored as checks.
The comparison stars use PS1 mean magnitudes. The star dims on about a third of nights, so its PS1
mean is biased faint; its normal magnitude in each band is instead the median of the brighter half of
its PS1 DR2 single-epoch detections (data/panstarrs_dr2_detections.csv). dmag = normal minus
plate-calibrated magnitude; negative means fainter than normal.

Dip ephemerides. Each plate date is placed on the two ephemerides in this repository: the Test A9
window (P = 109.21 d, centre MJD 60001.0, +/- 22 d) and the deep-forensics clock
(P = 108.64 +/- 0.15 d, T0 = MJD 57708.82 +/- 2.47). The period error is propagated over the number of
cycles back to the plate.

Astrometry. Gaussian centroids of the star and of isolated Gaia DR4 stars (12.5 < G < 19, no source
within 12 arcsec brighter than 3 mag fainter than itself). Gaia positions are moved from the DR4
reference epoch to the plate date with their proper motions, and a cubic plate model maps the
centroids onto them (3-sigma clipped). A straight line through the offsets (constant offset plus a
proper-motion difference, weighted by the scatter of comparison stars within 1 mag of the star) gives
the mean motion over the plate epochs relative to DR4.

Writes poss/poss_plates.json. Run from the repository root:
    uv run --no-project -q --with astroquery,astropy,photutils,numpy,requests,scipy python poss/poss_plates.py
"""

import io
import json
from pathlib import Path

import astropy.units as u
import numpy as np
import requests
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS
from astroquery.gaia import Gaia
from photutils.aperture import CircularAnnulus, CircularAperture, aperture_photometry
from photutils.centroids import centroid_2dg

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DSS = HERE / "dss"
SOURCE_ID = 728670102601913728
RA, DEC = 156.444968, 27.054524
SIZE_ARCMIN = 20
# DSS survey name -> (plate series, PS1 band, PS1 color)
SURVEYS = {
    "poss1_blue": ("POSS-I O", "g", ("g", "r")),
    "poss1_red": ("POSS-I E", "r", ("r", "i")),
    "quickv": ("Quick V", "g", ("g", "r")),
    "poss2ukstu_blue": ("POSS-II J", "g", ("g", "r")),
    "poss2ukstu_red": ("POSS-II F", "r", ("r", "i")),
    "poss2ukstu_ir": ("POSS-II N", "i", ("i", "z")),
    "phase2_gsc1": (None, None, None),  # duplicates of the above, kept only if the plate is new
    "phase2_gsc2": (None, None, None),
}
EPHEM = {
    "A9": dict(P=109.21, sP=0.0, T0=60001.0, sT0=0.0, half=22.0),
    "deep_forensics": dict(P=108.64, sP=0.15, T0=57708.82, sT0=2.47, half=22.0),
}


def fetch():
    DSS.mkdir(exist_ok=True)
    for name in SURVEYS:
        out = DSS / f"{name}.fits"
        if out.exists():
            continue
        r = requests.get("https://archive.stsci.edu/cgi-bin/dss_search", timeout=300, params=dict(
            v=name, r=f"{RA}", d=f"{DEC}", e="J2000", h=SIZE_ARCMIN, w=SIZE_ARCMIN, f="fits"))
        r.raise_for_status()
        if r.content[:6] != b"SIMPLE":
            print(f"{name}: no FITS returned")
            continue
        out.write_bytes(r.content)


def header_info(name):
    h = fits.open(DSS / f"{name}.fits")[0].header
    return h["DATE-OBS"][:10], str(h.get("PLATEID", "")).strip(), str(h.get("SURVEY", "")).strip(), \
        str(h.get("EMULSION", "")).strip(), str(h.get("FILTER", "")).strip()


def plates():
    """The distinct plates: one per (PLATEID, DATE-OBS), in date order."""
    seen, out = set(), {}
    for name, (series, band, col) in SURVEYS.items():
        if not (DSS / f"{name}.fits").exists():
            continue
        date, pid, survey, emul, filt = header_info(name)
        print(f"{name:16s} {date} plate {pid:6s} survey {survey} emulsion {emul} filter {filt}")
        if (pid, date) in seen or series is None:
            continue
        seen.add((pid, date))
        out[name] = (series, band, col)
    return dict(sorted(out.items(), key=lambda kv: header_info(kv[0])[0]))


def plate(name):
    h = fits.open(DSS / f"{name}.fits")[0]
    date, pid, *_ = header_info(name)
    return h.data.astype(float), WCS(h.header), date, pid


def background(img, annulus):
    out = []
    for mk in annulus.to_mask():
        v = mk.multiply(img)
        out.append(np.nan if v is None else np.median(v[mk.data > 0]))
    return np.array(out)


def ps1_field():
    p = dict(ra=RA, dec=DEC, radius=0.17, nDetections_gt=4, pagesize=50000,
             columns="objID,raMean,decMean,gMeanPSFMag,rMeanPSFMag,iMeanPSFMag,zMeanPSFMag,iMeanKronMag")
    cache = DSS / "ps1_mean.csv"
    if not cache.exists():
        for attempt in range(4):
            try:
                r = requests.get("https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv",
                                 params=p, timeout=90)
                r.raise_for_status()
                break
            except requests.RequestException as err:
                print(f"PS1 query failed ({err}), retry {attempt + 1}")
        cache.write_bytes(r.content)
    cat = Table.read(io.BytesIO(cache.read_bytes()), format="csv")
    mags = {b: np.asarray(cat[f"{b}MeanPSFMag"], float) for b in "griz"}
    for b in mags:
        mags[b][mags[b] < -900] = np.nan
    kron = np.asarray(cat["iMeanKronMag"], float)
    kron[kron < -900] = np.nan
    return SkyCoord(cat["raMean"], cat["decMean"], unit="deg"), mags, (mags["i"] - kron) < 0.05


def normal_mags():
    """Median of the brighter half of the star's PS1 DR2 single-epoch PSF magnitudes, per band."""
    t = Table.read(ROOT / "data" / "panstarrs_dr2_detections.csv")
    out = {}
    for b in "griz":
        m = np.sort(np.asarray(t["psf_mag"][t["band"] == b], float))
        out[b] = float(np.median(m[: max(1, (len(m) + 1) // 2)]))
    return out


def ephemeris(mjd):
    out = {}
    for k, e in EPHEM.items():
        n = np.round((mjd - e["T0"]) / e["P"])
        off = mjd - (e["T0"] + n * e["P"])
        err = float(np.hypot(abs(n) * e["sP"], e["sT0"]))
        out[k] = dict(cycles=int(n), offset_d=round(float(off), 1), offset_err_d=round(err, 1),
                      inside_window=bool(abs(off) <= e["half"]) if err < e["P"] / 4 else None)
    return out


def phot_plate(img, w, c, mags, it, norm, band, c1, c2, iso, star, rarc, ann, local):
    """Calibrated dmag of the star on one plate for one aperture and method."""
    x, y = w.world_to_pixel(c)
    pix = abs(w.proj_plane_pixel_scales()[0].to(u.arcsec).value)
    edge = ann[1] / pix + 2
    inside = (x > edge) & (y > edge) & (x < img.shape[1] - edge) & (y < img.shape[0] - edge)
    pos = np.c_[x, y]
    ap, an = CircularAperture(pos, rarc / pix), CircularAnnulus(pos, ann[0] / pix, ann[1] / pix)
    flux = np.asarray(aperture_photometry(img, ap)["aperture_sum"]) - background(img, an) * ap.area
    m = -2.5 * np.log10(np.clip(flux, 1e-3, None))
    mag, col = mags[band], mags[c1] - mags[c2]
    good = inside & iso & star & np.isfinite(mag) & np.isfinite(col) & (flux > 0)
    good[it] = False
    col_t = norm[c1] - norm[c2]
    if local:
        design = lambda mm, cc: np.c_[np.ones(np.size(mm)), mm, cc]
        sel = good & (np.abs(mag - norm[band]) < 1.5)
    else:
        design = lambda mm, cc: np.c_[np.ones(np.size(mm)), mm, mm**2, mm**3, cc]
        sel = good & (mag > 13) & (mag < 20.5)
    for _ in range(6):
        coef, *_ = np.linalg.lstsq(design(m[sel], col[sel]), mag[sel], rcond=None)
        res = mag - design(m, col) @ coef
        sel &= np.abs(res) < 3 * max(1.4826 * np.median(np.abs(res[sel])), 0.03)
    dmag = float(norm[band] - (design(np.array([m[it]]), np.array([col_t])) @ coef)[0])
    if local:  # leave-one-out residuals of the comparison stars
        loo = []
        for k in np.where(sel)[0]:
            s2 = sel.copy()
            s2[k] = False
            cf, *_ = np.linalg.lstsq(design(m[s2], col[s2]), mag[s2], rcond=None)
            loo.append(mag[k] - (design(np.array([m[k]]), np.array([col[k]])) @ cf)[0])
        loo = np.array(loo)
        return dict(dmag=round(dmag, 3), dmag_err=round(float(np.std(loo)), 3), n_comp=int(sel.sum()),
                    n_comp_fainter=int((loo < dmag).sum()), slope=round(float(coef[1]), 2),
                    plate_mag=round(float(norm[band] - dmag), 3), pix=pix)
    near = good & sel & (np.abs(mag - norm[band]) < 0.6)
    return dict(dmag=round(dmag, 3), dmag_err=round(float(np.std(res[near])), 3), n_comp=int(near.sum()))


def photometry(use):
    c, mags, star = ps1_field()
    it = int(np.argmin(c.separation(SkyCoord(RA, DEC, unit="deg"))))
    norm = normal_mags()
    r = mags["r"]
    iso_loc = np.ones(len(r), bool)  # adopted: no source within 15" brighter than 4 mag fainter
    iso_ref = np.ones(len(r), bool)  # reference script: 10", 2.5 mag
    for rad, dm, iso in ((15, 4.0, iso_loc), (10, 2.5, iso_ref)):
        a1, a2, _, _ = c.search_around_sky(c, rad * u.arcsec)
        for a, b in zip(a1, a2):
            if a != b and np.isfinite(r[a]) and np.isfinite(r[b]) and r[b] < r[a] + dm:
                iso[a] = False
    out = {"ps1_target_mean": {b: round(float(mags[b][it]), 3) for b in "griz"},
           "ps1_target_normal": {b: round(v, 3) for b, v in norm.items()},
           "ps1_target_sep_arcsec": round(float(c[it].separation(SkyCoord(RA, DEC, unit="deg")).arcsec), 2)}
    print("PS1 target mean", out["ps1_target_mean"], "normal", out["ps1_target_normal"])
    for name, (series, band, (c1, c2)) in use.items():
        img, w, date, pid = plate(name)
        x, y = w.world_to_pixel(c[it])
        yi, xi = int(round(float(y))), int(round(float(x)))
        peak = float(img[yi - 2:yi + 3, xi - 2:xi + 3].max())
        a8 = phot_plate(img, w, c, mags, it, norm, band, c1, c2, iso_loc, star, 8.0, (20, 30), True)
        a6 = phot_plate(img, w, c, mags, it, norm, band, c1, c2, iso_loc, star, 6.0, (20, 30), True)
        a3 = phot_plate(img, w, c, mags, it, norm, band, c1, c2, iso_ref, star, 3.0, (9, 15), False)
        mjd = float(Time(date).mjd)
        out[name] = dict(series=series, plate=pid, date=date, mjd=mjd, ps1_band=band,
                         pixel_arcsec=round(a8.pop("pix"), 3), peak_over_plate_max=round(peak / float(img.max()), 3),
                         **a8, check_6arcsec=dict(dmag=a6["dmag"], dmag_err=a6["dmag_err"]),
                         check_3arcsec_cubic=a3, ephemeris=ephemeris(mjd))
        e = out[name]["ephemeris"]
        print(f"{series:10s} {date} plate {pid}: {band} = {a8['plate_mag']:.2f}, star {a8['dmag']:+.2f} +/- "
              f"{a8['dmag_err']:.2f} mag vs normal (6\": {a6['dmag']:+.2f}, 3\" cubic: {a3['dmag']:+.2f}); "
              f"{a8['n_comp']} comparison stars, {a8['n_comp_fainter']} fainter; peak/max {peak / img.max():.2f}; "
              f"A9 offset {e['A9']['offset_d']:+.0f} d, DF offset {e['deep_forensics']['offset_d']:+.0f} "
              f"+/- {e['deep_forensics']['offset_err_d']:.0f} d")
    return out


def astrometry(use):
    Gaia.ROW_LIMIT = -1
    cat = Gaia.launch_job(f"""SELECT source_id, ra, dec, pmra, pmdec, ref_epoch, phot_g_mean_mag AS g
        FROM gaiadr4.gaia_source WHERE 1=CONTAINS(POINT(ra,dec), CIRCLE({RA},{DEC},0.17))
        AND phot_g_mean_mag < 21""").get_results()
    ra0, de0 = np.asarray(cat["ra"], float), np.asarray(cat["dec"], float)
    pmra, pmde = np.asarray(cat["pmra"], float), np.asarray(cat["pmdec"], float)
    g = np.asarray(cat["g"], float)
    sid = np.asarray(cat["source_id"])
    c0 = SkyCoord(ra0, de0, unit="deg")
    if SOURCE_ID in sid:
        it = int(np.where(sid == SOURCE_ID)[0][0])
    else:
        it = int(np.argmin(c0.separation(SkyCoord(RA, DEC, unit="deg"))))
    ref = float(np.asarray(cat["ref_epoch"], float)[it])
    sep = c0.separation(c0[it]).arcsec
    neigh = [dict(source_id=int(sid[k]), sep_arcsec=round(float(sep[k]), 2), g=round(float(g[k]), 2),
                  pa_deg=round(float(c0[it].position_angle(c0[k]).deg), 0))
             for k in np.argsort(sep) if 0 < sep[k] < 20]
    print(f"target {sid[it]} G = {g[it]:.2f}, ref_epoch {ref}, pm ({pmra[it]:.2f}, {pmde[it]:.2f}) mas/yr; "
          f"Gaia DR4 neighbours within 20 arcsec: {neigh}")
    iso = np.ones(len(cat), bool)
    a1, a2, _, _ = c0.search_around_sky(c0, 12 * u.arcsec)
    for a, b in zip(a1, a2):
        if a != b and g[b] < g[a] + 3:
            iso[a] = False
    frame = SkyCoord(RA, DEC, unit="deg").skyoffset_frame()
    rows = {}
    for name, (series, *_) in use.items():
        img, w, date, _ = plate(name)
        ep = Time(date).decimalyear
        dt = ep - ref
        ra = ra0 + np.nan_to_num(pmra) * dt / 3.6e6 / np.cos(np.radians(de0))
        de = de0 + np.nan_to_num(pmde) * dt / 3.6e6
        x, y = w.world_to_pixel(SkyCoord(ra, de, unit="deg"))
        pix = abs(w.proj_plane_pixel_scales()[0].to(u.arcsec).value)
        hb = max(3, int(round(2.5 / pix)))
        cx, cy = np.full(len(cat), np.nan), np.full(len(cat), np.nan)
        ok = (iso | (np.arange(len(cat)) == it)) & np.isfinite(pmra) & (g > 12.5) & (g < 19)
        ok &= (x > 4 * hb + 2) & (y > 4 * hb + 2) & (x < img.shape[1] - 4 * hb - 2) & (y < img.shape[0] - 4 * hb - 2)
        for k in np.where(ok)[0]:
            xi, yi = int(round(x[k])), int(round(y[k]))
            sub = img[yi - hb:yi + hb + 1, xi - hb:xi + hb + 1]
            sub = sub - np.median(img[yi - 4 * hb:yi + 4 * hb, xi - 4 * hb:xi + 4 * hb])
            try:
                dx, dy = centroid_2dg(sub)
            except Exception:
                continue
            if abs(dx - hb) < hb and abs(dy - hb) < hb:
                cx[k], cy[k] = xi - hb + dx, yi - hb + dy
        off = SkyCoord(ra, de, unit="deg").transform_to(frame)
        xi_, eta = off.lon.to(u.arcsec).value, off.lat.to(u.arcsec).value
        X, Y = cx - x[it], cy - y[it]
        A = np.c_[np.ones(len(X)), X, Y, X * X, X * Y, Y * Y, X**3, Y**3, X * X * Y, X * Y * Y]
        fit = np.isfinite(cx) & (np.arange(len(cat)) != it) & (np.hypot(cx - x, cy - y) * pix < 3)
        for _ in range(5):
            cxi, *_ = np.linalg.lstsq(A[fit], xi_[fit], rcond=None)
            cet, *_ = np.linalg.lstsq(A[fit], eta[fit], rcond=None)
            rr = np.hypot(A @ cxi - xi_, A @ cet - eta)
            fit &= rr < 3 * max(1.4826 * np.median(rr[fit]) / 1.18, 0.05)
        rxi, reta = (A @ cxi - xi_) * 1e3, (A @ cet - eta) * 1e3  # measured - predicted, mas
        for win in (1.0, 1.5, 2.0, 3.0):
            near = fit & (np.abs(g - g[it]) < win)
            if near.sum() >= 8:
                break
        rows[name] = dict(series=series, epoch=round(ep, 3), n_ref=int(fit.sum()), n_near=int(near.sum()),
                          dra_mas=round(float(rxi[it]), 1), ddec_mas=round(float(reta[it]), 1),
                          sd_ra_mas=round(float(np.std(rxi[near])), 1),
                          sd_dec_mas=round(float(np.std(reta[near])), 1), near_window_mag=win)
        print(f"{series:10s} {ep:.2f}: offset ({rxi[it]:+.0f}, {reta[it]:+.0f}) mas, comparison scatter "
              f"({np.std(rxi[near]):.0f}, {np.std(reta[near]):.0f}) mas, {fit.sum()} reference stars, {near.sum()} near")
    out = dict(dr4_source_id=int(sid[it]), dr4_g=round(float(g[it]), 3), dr4_ref_epoch=ref,
               dr4_pmra=round(float(pmra[it]), 3), dr4_pmdec=round(float(pmde[it]), 3),
               neighbours_within_20arcsec=neigh, plates=rows)
    t = np.array([r["epoch"] for r in rows.values()]) - ref
    dof = len(t) - 2
    for key, sd, lab in [("dra_mas", "sd_ra_mas", "pmra"), ("ddec_mas", "sd_dec_mas", "pmdec")]:
        yv = np.array([r[key] for r in rows.values()])
        W = np.diag(1 / np.array([r[sd] for r in rows.values()]) ** 2)
        A = np.c_[np.ones(t.size), t]
        cov = np.linalg.inv(A.T @ W @ A)
        sol = cov @ A.T @ W @ yv
        chi2 = float((yv - A @ sol) @ W @ (yv - A @ sol))
        scale = max(1.0, np.sqrt(chi2 / dof)) if dof > 0 else 1.0
        out[f"d{lab}_mas_yr"] = round(float(sol[1]), 2)
        out[f"d{lab}_err_mas_yr"] = round(float(np.sqrt(cov[1, 1])), 2)
        out[f"d{lab}_err_scaled_mas_yr"] = round(float(np.sqrt(cov[1, 1]) * scale), 2)
        out[f"{lab}_offset_mas"] = round(float(sol[0]), 1)
        out[f"{lab}_chi2"] = round(chi2, 2)
        out["dof"] = dof
        print(f"{lab}: plates minus DR4 = {sol[1]:+.2f} +/- {np.sqrt(cov[1, 1]):.2f} mas/yr "
              f"(x{scale:.2f} for chi2: {np.sqrt(cov[1, 1]) * scale:.2f}), constant offset {sol[0]:+.0f} mas, "
              f"chi2 {chi2:.1f} for {dof} dof")
    return out


def main():
    fetch()
    use = plates()
    out = dict(photometry=photometry(use), astrometry=astrometry(use), ephemerides=EPHEM)
    (HERE / "poss_plates.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
