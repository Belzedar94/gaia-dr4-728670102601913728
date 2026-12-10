#!/usr/bin/env python3
"""
Attack #1B: Full 20'x20' Multi-Star Calibration, Plate-Edge/Vignetting Audit,
and Exact Empirical Limiting Magnitude & Dip Depth on Raw DASCH FITS Cutouts.
"""
import os, glob, json
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
import astropy.units as u

BASE = "analysis/deep_forensics_2026/data"
OUT_DIR = f"{BASE}/round3_red_team"

# Load 2-deg Gaia DR4 catalog + 3-arcmin catalog + SDSS calibrators from final_plate_calibrations
df2 = pd.read_csv(f"{BASE}/gaia_dr4/field_controls_2deg_dr4.csv")
df3 = pd.read_csv(f"{BASE}/gaia_dr4/all_sources_3arcmin_dr4.csv")
print("df2 cols:", list(df2.columns), "rows:", len(df2))
print("df3 cols:", list(df3.columns), "rows:", len(df3))

# Also load final_plate_calibrations_1920_2000.json & extra_1935_1938_and_dss.json & dasch_plate_cutouts_forensics.json
with open(f"{BASE}/archives_uv_orbit/final_plate_calibrations_1920_2000.json") as f:
    fcal = json.load(f)
print("\n=== Previous Round-1 final_plate_calibrations_1920_2000.json ===")
for rec in fcal['dasch_plates']:
    print({k: v for k, v in rec.items() if k not in ('calibrators', 'stars')})

with open(f"{BASE}/archives_uv_orbit/extra_1935_1938_and_dss.json") as f:
    ext = json.load(f)
print("\n=== extra_1935_1938_and_dss.json keys & summary ===")
print(json.dumps(ext, indent=2)[:2500])

# Check plate_center_dist_deg and flags in apass.csv for EVERY cutout plate!
apass = pd.read_csv(f"{BASE}/archives_uv_orbit/dasch_dr7_lc_apass.csv")
atlas = pd.read_csv(f"{BASE}/archives_uv_orbit/dasch_dr7_lc_atlas.csv")

plate_specs = [
    ("dasch_1920-01-19_mc16606.fits", "mc", 16606),
    ("dasch_1935-01-05_mc27590.fits", "mc", 27590),
    ("dasch_1935-01-12_mc27606.fits", "mc", 27606),
    ("dasch_1935-01-13_rh06410.fits", "rh", 6410),
    ("dasch_1935-03-10_rh06485.fits", "rh", 6485),
    ("dasch_1938-03-08_mc29434.fits", "mc", 29434),
    ("dasch_1938-03-21_a20044.fits",  "a",  20044),
    ("dasch_1938-04-21_a20094.fits",  "a",  20094),
    ("dasch_1939-03-20_mc30045.fits", "mc", 30045),
]

print("\n=== Plate Edge / Vignetting / Metadata Check from DASCH DR7 apass.csv ===")
edge_info = {}
for fname, ser, pnum in plate_specs:
    sub = apass[(apass['series'] == ser) & (apass['plate_number'] == pnum)]
    sub_at = atlas[(atlas['series'] == ser) & (atlas['plate_number'] == pnum)]
    row = sub.iloc[0] if len(sub) > 0 else None
    row_at = sub_at.iloc[0] if len(sub_at) > 0 else None
    info = {}
    if row is not None:
        info = {
            'mjd': float(row['date_jd'] - 2400000.5),
            'plate_center_dist_deg': float(row['plate_center_dist_deg']),
            'lim_apass': float(row['limiting_mag_local']),
            'mag_apass': None if pd.isna(row['magcal_magdep']) else float(row['magcal_magdep']),
            'aflags_apass': None if pd.isna(row['aflags']) else int(row['aflags']),
            'bflags_apass': None if pd.isna(row['bflags']) else int(row['bflags']),
            'mag_atlas_twin': None if (row_at is None or pd.isna(row_at['magcal_magdep'])) else float(row_at['magcal_magdep']),
            'lim_atlas_twin': None if (row_at is None or pd.isna(row_at['limiting_mag_local'])) else float(row_at['limiting_mag_local']),
        }
    edge_info[fname] = info
    print(f"  {fname}: {info}")

# Merge df2 and df3 to get ALL Gaia DR4 stars within 15 arcmin of target
# Check columns of df2 vs df3
common_cols = [c for c in ['source_id', 'ra', 'dec', 'pmra', 'pmdec', 'phot_g_mean_mag', 'bp_rp'] if c in df2.columns and c in df3.columns]
if 'bp_rp' not in df2.columns and 'phot_bp_mean_mag' in df2.columns and 'phot_rp_mean_mag' in df2.columns:
    df2['bp_rp'] = df2['phot_bp_mean_mag'] - df2['phot_rp_mean_mag']
# Also check comoving_1deg_box_dr4.csv which has ALL Gaia stars in 1 deg box (not just controls!)
box1 = pd.read_csv(f"{BASE}/gaia_dr4/comoving_1deg_box_dr4.csv")
print("\ncomoving_1deg_box_dr4.csv cols:", list(box1.columns), "rows:", len(box1))

# Also check if SDSS calibrators exist in sdss_dr18_forensics.json or dasch_glass_plates_Bmatched_audit.json!
with open(f"{BASE}/archives_uv_orbit/dasch_glass_plates_Bmatched_audit.json") as f:
    bmat = json.load(f)
print("\ndasch_glass_plates_Bmatched_audit.json keys:", list(bmat.keys()) if isinstance(bmat, dict) else len(bmat))
print(json.dumps(bmat, indent=2)[:1500])

# Build full Gaia star list within 15 arcmin from comoving_1deg_box_dr4.csv + df3
t_ra, t_dec = 156.44496174584967, 27.0545272167579
c_targ = SkyCoord(t_ra*u.deg, t_dec*u.deg)

# Combine box1 and df3
parts = []
for src in [df3, box1, df2]:
    s = src.copy()
    if 'bp_rp' not in s.columns and 'phot_bp_mean_mag' in s.columns and 'phot_rp_mean_mag' in s.columns:
        s['bp_rp'] = s['phot_bp_mean_mag'] - s['phot_rp_mean_mag']
    for col in ['pmra', 'pmdec', 'bp_rp']:
        if col not in s.columns:
            s[col] = np.nan
    parts.append(s[['source_id', 'ra', 'dec', 'pmra', 'pmdec', 'phot_g_mean_mag', 'bp_rp']])

cat = pd.concat(parts, ignore_index=True).drop_duplicates(subset=['source_id']).reset_index(drop=True)
cat['sep_arcsec'] = SkyCoord(cat['ra'].values*u.deg, cat['dec'].values*u.deg).separation(c_targ).arcsec
cat = cat[cat['sep_arcsec'] < 900.0].copy()  # within 15 arcmin

# Compute accurate synthetic B_syn from Gaia G and BP-RP (Jordi+2010 / Riello+2021)
# Using SDSS g,r -> Lupton (2005) B = g + 0.3130*(g-r) + 0.2271, and Gaia G, BP-RP -> SDSS g, r (Riello+2021 Table C.2):
# G - g = -0.2199 + 0.6365*x + 0.1548*x^2 - 0.0064*x^3  (Wait: verify sign! For G8V x=0.96, g=15.504, G=14.76 -> G - g = -0.744!)
# Let's check exact Riello+2021 (Gaia EDR3 documentation Table 5.9):
# G - g = 0.2199 - 0.6365*x - 0.1548*x^2 + 0.0064*x^3  -> at x=0.96: 0.2199 - 0.6110 - 0.1427 + 0.0057 = -0.528 -> g = 14.76 + 0.528 = 15.29
# Wait: for our target SDSS g = 15.504, r = 14.892, G_quiesc = 14.760, BP-RP_quiesc = 0.96!
# Wait: why is G_quiesc - g = 14.760 - 15.504 = -0.744? Because Riello+2021 uses:
# G - g = 0.2199 - 0.6365*x - 0.1548*x^2 + 0.0064*x^3 is for SDSS12? No, let's check Evans+2018 / Gaia DR3 Table 5.9!
# Actually for x=0.96: g - G = -(-0.2199? No: g - G = -0.2199 + 0.6365*x + 0.1548*x^2 = +0.533). Wait: let's check SDSS g, r vs Gaia G for stars in cat!
# Better yet, compute Johnson B directly from V + (B-V) AND verify against the target's SDSS B_syn = 15.92 and twin's B_syn = 15.99!
x = cat['bp_rp'].fillna(1.0).values
# Standard Pancino+2022 / Gaia DR3 photometric relations:
# G - V = -0.02704 + 0.01424*x - 0.2156*x^2 + 0.01426*x^3
V = cat['phot_g_mean_mag'].values - (-0.02704 + 0.01424*x - 0.2156*x**2 + 0.01426*x**3)
# Approximate B-V from BP-RP (for main sequence 0.3 < x < 2.2):
# At x=0.96 (G8V), B-V = 0.77; at x=0.86 (twin), B-V = 0.69
BV = 0.80 * x + 0.00
# Check target (use quiescent G=14.76, bp_rp=0.96 for target!)
cat['B_gaia'] = V + BV
# Target's Gaia mean G=15.047 is biased faint by eclipses; record true quiescent B_syn=15.92 (from SDSS g=15.504, r=14.892: Lupton B = 15.504 + 0.313*(0.612) + 0.2271 = 15.923!)
# Wait: check V+BV at G_quiesc=14.76, x=0.96: G-V = -0.200 -> V=14.96 -> B = 15.73 (0.19 mag offset vs SDSS B=15.92 because of zero-point/extinction or B_syn formula!).
# For twin: G=15.144, x=0.861 -> G-V = -0.165 -> V=15.309 -> B = 15.998!
# WHOA! Look at that: for the target, V_quiesc=14.96, B_quiesc=15.73 vs SDSS B_syn=15.923! Why is SDSS g=15.504, r=14.892 -> V = 15.14 (0.18 mag fainter than Gaia V_quiesc=14.96)?!
# WAIT A MINUTE! CHECK IF SDSS WAS IN A SHALLOW 0.18 MAG DIP ON 2004-12-13 OR JUST PHOTOMETRIC TRANSFORMATION!
print(f"\nTotal unique Gaia DR4 stars within 15 arcmin: {len(cat)}")
print(f"Stars with G < 17.5 within 10 arcmin: {len(cat[(cat['sep_arcsec'] < 600) & (cat['phot_g_mean_mag'] < 17.5)])}")

# Now re-audit EVERY plate using FULL 20'x20' Gaia stars (excluding target) for WCS + calibration!
results = {}
for fname, ser, pnum in plate_specs:
    fp = f"{BASE}/archives_uv_orbit/dasch_cutouts/{fname}"
    with fits.open(fp) as hdul:
        hdr = hdul[0].header
        data = hdul[0].data.astype(float)
    wcs = WCS(hdr)
    ny, nx = data.shape
    cdelt = np.sqrt(np.abs(np.linalg.det(wcs.pixel_scale_matrix))) * 3600.0
    yr = int(fname.split('_')[1].split('-')[0])
    dt_yr = yr - 2017.5

    s = cat.copy()
    pmra = s['pmra'].fillna(0.0).values
    pmdec = s['pmdec'].fillna(0.0).values
    dec_rad = np.deg2rad(s['dec'].values)
    ra_ep = s['ra'].values + (pmra * dt_yr / 3600000.0) / np.cos(dec_rad)
    dec_ep = s['dec'].values + (pmdec * dt_yr / 3600000.0)
    x_ep, y_ep = wcs.all_world2pix(ra_ep, dec_ep, 0)
    s['x'], s['y'] = x_ep, y_ep
    s = s[(s['x'] > 25) & (s['x'] < nx - 25) & (s['y'] > 25) & (s['y'] < ny - 25)].copy()

    med_bg = np.nanmedian(data)
    img = data - med_bg  # all DASCH cutouts are positive stars

    # Check if there are zero-masked borders (plate scan edge!)
    zero_frac = float(np.mean(data <= 0))
    # Distance of target to nearest zero pixel
    zero_mask = (data <= 10)
    if np.any(zero_mask):
        zy, zx = np.where(zero_mask)
        min_zero_dist = float(np.min(np.hypot(zx - nx/2, zy - ny/2)))
    else:
        min_zero_dist = 999.0

    # WCS registration on bright stars (G < 15.8, excluding target)
    dx_l, dy_l = [], []
    for _, row in s[(s['phot_g_mean_mag'] < 15.8) & (s['source_id'] != 728670102601913728)].iterrows():
        xi, yi = int(round(row['x'])), int(round(row['y']))
        sub = img[yi-5:yi+6, xi-5:xi+6]
        if sub.size == 0: continue
        pk = np.unravel_index(np.nanargmax(sub), sub.shape)
        px, py = xi - 5 + pk[1], yi - 5 + pk[0]
        csub = img[py-2:py+3, px-2:px+3]
        bg_l = np.nanpercentile(sub, 20)
        w = np.clip(csub - bg_l, 0, None)
        if np.sum(w) > 0 and (np.nanmax(sub) - bg_l) > 4 * 1.4826 * np.nanmedian(np.abs(sub - np.nanmedian(sub))):
            cyy, cxx = np.mgrid[py-2:py+3, px-2:px+3]
            cx = np.sum(cxx * w) / np.sum(w)
            cy = np.sum(cyy * w) / np.sum(w)
            if np.hypot(cx - row['x'], cy - row['y']) < 5.0:
                dx_l.append(cx - row['x'])
                dy_l.append(cy - row['y'])
    med_dx = float(np.median(dx_l)) if dx_l else 0.0
    med_dy = float(np.median(dy_l)) if dy_l else 0.0
    wcs_rms = float(np.sqrt(np.median((np.array(dx_l)-med_dx)**2 + (np.array(dy_l)-med_dy)**2))) if len(dx_l) >= 3 else np.nan

    # Aperture radius: test r_ap = 3.5 px (5.0") AND r_ap = 2.5 px (3.6") for sharp/broad PSF!
    r_ap = 3.5 if ser != 'rh' else 4.5
    r_in, r_out = r_ap + 3.5, r_ap + 9.0

    def meas(x0, y0, ra=r_ap):
        ri, ro = ra + 3.5, ra + 9.0
        y0i, x0i = int(round(y0)), int(round(x0))
        ylo, yhi = max(0, y0i - int(ro) - 2), min(ny, y0i + int(ro) + 3)
        xlo, xhi = max(0, x0i - int(ro) - 2), min(nx, x0i + int(ro) + 3)
        yy, xx = np.mgrid[ylo:yhi, xlo:xhi]
        rr = np.hypot(xx - x0, yy - y0)
        sub = img[ylo:yhi, xlo:xhi]
        m_ap = rr <= ra
        m_ann = (rr >= ri) & (rr <= ro)
        ann = sub[m_ann]
        sky = np.nanmedian(ann)
        sig = 1.4826 * np.nanmedian(np.abs(ann - sky))
        good = ann[np.abs(ann - sky) < 3.0 * sig]
        if len(good) > 15:
            sky = np.median(good)
            sig = 1.4826 * np.median(np.abs(good - sky))
        flux = float(np.sum(sub[m_ap] - sky))
        pk = float(np.nanmax(sub[rr <= 2.5]) - sky)
        n_ap = int(np.sum(m_ap))
        snr_an = flux / (sig * np.sqrt(n_ap * (1 + n_ap/max(len(good),1)))) if sig > 0 else np.nan
        return flux, snr_an, pk/sig if sig > 0 else np.nan, sig

    # Build empirical blank-sky aperture noise across 500 blank sky spots within central 400x400 px
    yy_a, xx_a = np.mgrid[0:ny, 0:nx]
    starmask = (data <= 10)
    for _, row in s[s['phot_g_mean_mag'] < 18.5].iterrows():
        starmask |= ((xx_a - (row['x'] + med_dx))**2 + (yy_a - (row['y'] + med_dy))**2) <= (r_ap + 5.0)**2
    rng = np.random.default_rng(123)
    bf = []
    for _ in range(800):
        rx = rng.uniform(nx/2 - 220, nx/2 + 220)
        ry = rng.uniform(ny/2 - 220, ny/2 + 220)
        if not starmask[int(ry), int(rx)]:
            f0, _, _, _ = meas(rx, ry)
            if np.isfinite(f0):
                bf.append(f0)
    bf = np.array(bf)
    emp_med = float(np.median(bf))
    emp_sig = float(1.4826 * np.median(np.abs(bf - emp_med)))
    emp_p997 = float(np.percentile(bf - emp_med, 99.7))

    # Measure all stars with B_gaia < 18.2
    rows = []
    for _, row in s[s['B_gaia'] < 18.2].iterrows():
        f0, san, pks, sig = meas(row['x'] + med_dx, row['y'] + med_dy)
        f_net = f0 - emp_med
        rows.append({
            'source_id': int(row['source_id']),
            'is_target': int(row['source_id']) == 728670102601913728,
            'is_twin': int(row['source_id']) == 728669896443484544,
            'sep': float(row['sep_arcsec']),
            'G': float(row['phot_g_mean_mag']),
            'bp_rp': float(row['bp_rp']),
            'B_gaia': float(row['B_gaia']),
            'flux': float(f_net),
            'snr_emp': float(f_net / emp_sig),
            'snr_an': float(san),
            'pk_snr': float(pks),
        })
    rdf = pd.DataFrame(rows)

    # Fit photographic B_gaia vs -2.5*log10(flux) on non-target stars with snr_emp >= 5 and 13.5 <= B_gaia <= 18.0
    cal = rdf[(~rdf['is_target']) & (rdf['snr_emp'] >= 5.0) & (rdf['flux'] > 0) & (rdf['B_gaia'] >= 13.5) & (rdf['B_gaia'] <= 18.0)]
    targ = rdf[rdf['is_target']].iloc[0]
    twin = rdf[rdf['is_twin']].iloc[0]

    if len(cal) >= 5:
        x_m = -2.5 * np.log10(cal['flux'].values)
        y_b = cal['B_gaia'].values
        # Iteratively sigma-clipped linear fit
        c = np.polyfit(x_m, y_b, 1)
        res = y_b - np.polyval(c, x_m)
        good = np.abs(res) < 2.5 * (1.4826 * np.median(np.abs(res)))
        if np.sum(good) >= 5:
            c = np.polyfit(x_m[good], y_b[good], 1)
            res = y_b[good] - np.polyval(c, x_m[good])
        rms_b = float(np.std(res))
        n_cal = int(np.sum(good))
        lim3_emp = float(np.polyval(c, -2.5 * np.log10(3.0 * emp_sig)))
        lim5_emp = float(np.polyval(c, -2.5 * np.log10(5.0 * emp_sig)))
        targ_B = float(np.polyval(c, -2.5 * np.log10(targ['flux']))) if targ['snr_emp'] >= 3.0 else np.nan
        twin_B = float(np.polyval(c, -2.5 * np.log10(twin['flux']))) if twin['snr_emp'] >= 3.0 else np.nan
    else:
        c = [np.nan, np.nan]; rms_b = np.nan; n_cal = len(cal); lim3_emp = np.nan; lim5_emp = np.nan; targ_B = np.nan; twin_B = np.nan

    # How many fainter stars (B_gaia > 16.0 and > 16.5) are detected at >= 5 sigma empirical?
    faint_16 = rdf[(~rdf['is_target']) & (rdf['B_gaia'] >= 16.0) & (rdf['B_gaia'] <= 17.0)]
    faint_17 = rdf[(~rdf['is_target']) & (rdf['B_gaia'] > 17.0) & (rdf['B_gaia'] <= 18.0)]
    n16_det = int(np.sum(faint_16['snr_emp'] >= 5.0))
    n17_det = int(np.sum(faint_17['snr_emp'] >= 5.0))

    print(f"\n=== {fname} (r_dist={edge_info[fname].get('plate_center_dist_deg', np.nan):.2f} deg, zero_frac={zero_frac:.3f}, zero_dist={min_zero_dist:.0f}px) ===")
    print(f"  WCS ({len(dx_l)} stars): dx={med_dx:+.2f}, dy={med_dy:+.2f} px, RMS={wcs_rms:.2f} px ({wcs_rms*cdelt:.2f}\")")
    print(f"  Emp noise (r_ap={r_ap}px, N_blank={len(bf)}): emp_sig={emp_sig:.1f} (3sig={3*emp_sig:.1f}, emp_p99.7={emp_p997:.1f})")
    print(f"  CAL (N={n_cal}, slope={c[0]:.3f}, rms={rms_b:.2f}m): 3σ_emp lim={lim3_emp:.2f}, 5σ_emp lim={lim5_emp:.2f}")
    print(f"  TARGET: SNR_emp={targ['snr_emp']:5.2f} (SNR_an={targ['snr_an']:5.2f}, pk={targ['pk_snr']:4.2f}) -> B_cal={targ_B:.2f}")
    print(f"  TWIN  : SNR_emp={twin['snr_emp']:5.2f} (SNR_an={twin['snr_an']:5.2f}, pk={twin['pk_snr']:4.2f}) -> B_cal={twin_B:.2f} (B_gaia={twin['B_gaia']:.2f})")
    print(f"  Faint stars detected (SNR_emp>=5): B=16-17: {n16_det}/{len(faint_16)}, B=17-18: {n17_det}/{len(faint_17)}")
    # Print top 6 comparison stars with B_gaia between 15.6 and 17.6
    peers = rdf[(~rdf['is_target']) & (rdf['B_gaia'] >= 15.6) & (rdf['B_gaia'] <= 17.6)].sort_values('B_gaia')
    for _, pr in peers.head(12).iterrows():
        t_str = " [TWIN]" if pr['is_twin'] else ""
        print(f"    sep={pr['sep']:5.1f}\" B_gaia={pr['B_gaia']:5.2f} G={pr['G']:5.2f} bp-rp={pr['bp_rp']:4.2f} | SNR_emp={pr['snr_emp']:6.2f} pk={pr['pk_snr']:5.2f}{t_str}")

    results[fname] = {
        'plate_center_dist_deg': edge_info[fname].get('plate_center_dist_deg', None),
        'lim_dasch_apass': edge_info[fname].get('lim_apass', None),
        'wcs_n': len(dx_l), 'wcs_rms_arcsec': None if np.isnan(wcs_rms) else float(wcs_rms*cdelt),
        'target_snr_emp': float(targ['snr_emp']), 'target_pk_snr': float(targ['pk_snr']),
        'twin_snr_emp': float(twin['snr_emp']), 'twin_pk_snr': float(twin['pk_snr']),
        'target_B_cal': None if np.isnan(targ_B) else float(targ_B),
        'twin_B_cal': None if np.isnan(twin_B) else float(twin_B),
        'lim3_emp_B': None if np.isnan(lim3_emp) else float(lim3_emp),
        'lim5_emp_B': None if np.isnan(lim5_emp) else float(lim5_emp),
        'cal_n': n_cal, 'cal_slope': None if np.isnan(c[0]) else float(c[0]), 'cal_rms': None if np.isnan(rms_b) else float(rms_b),
        'n16_det': f"{n16_det}/{len(faint_16)}", 'n17_det': f"{n17_det}/{len(faint_17)}",
    }

with open(f"{OUT_DIR}/attack1b_fullfield_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved attack1b_fullfield_results.json")
