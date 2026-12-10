#!/usr/bin/env python3
"""
Attack #2: Independent Red-Team Audit of the 2005 Feb 16 GALEX Near-UV Eclipse
Directly reads raw GALEX FITS files (cnt, rrhr, skybg, flags) for AIS V1, AIS V2, AIS coadd, and MIS.
Checks:
1. EXACT radial distance from GALEX MCP detector center (r_det vs 0.625 deg FOV edge!)
2. Exact headers (EXPTIME, EXPSTART, EXPEND, MJD, RA_CENT, DEC_CENT, ECLIPSE, NHV, etc.)
3. Raw pixel counts, rrhr, skybg, flags at target position across radii 4.5", 6.0", 7.5", 9.0"
4. Astrometric offset / PSF shift search around target (±15") in V2
5. Independent photometry of ALL field sources in V1, V2, and MIS + r_det dependence of V2/MIS!
6. Exact Poisson & V1-vs-V2 binomial p-values (raw + scaled by field-star V2/MIS ratio)
7. Independent verification of orbital phase phi of MJD 53417.258 on 2005-2024 clock
"""
import os, glob, json
import numpy as np
import pandas as pd
from scipy import stats
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy.time import Time
import astropy.units as u

BASE = "analysis/deep_forensics_2026/data"
GDIR = f"{BASE}/archives_uv_orbit/galex_cutouts"
OUT_DIR = f"{BASE}/round3_red_team"

# Target ICRS coordinates (check PM to 2005: dt = -12.5 yr -> 0.19" negligible for 5" GALEX PSF)
t_ra, t_dec = 156.44496175, 27.05452722
c_targ = SkyCoord(t_ra*u.deg, t_dec*u.deg)

print("=== 1. Inventory & Header Forensics of ALL GALEX FITS Cutouts ===")
galex_files = sorted(glob.glob(f"{GDIR}/*.fits"))
for fp in galex_files:
    bn = os.path.basename(fp)
    with fits.open(fp) as hdul:
        hdr = hdul[0].header
        shp = hdul[0].data.shape if hdul[0].data is not None else None
    keys_want = ['EXPTIME', 'N_EXP', 'EXPSTART', 'EXPEND', 'RA_CENT', 'DEC_CENT', 'CRVAL1', 'CRVAL2', 'ECLIPSE', 'TILENUM', 'VISIT', 'ORIGIN', 'OBJECT', 'NAXIS1', 'NAXIS2']
    info = {k: hdr.get(k) for k in keys_want if k in hdr}
    # Check any TIME/MJD/DATE/EXP/CENT/RAD keys
    extra = {k: hdr[k] for k in hdr.keys() if any(w in k.upper() for w in ['EXP', 'MJD', 'DATE', 'CENT', 'RA_', 'DEC_', 'ECLIP', 'ROLL', 'HV', 'DEAD'])}
    if 'nd' in bn and ('cnt' in bn or 'rrhr' in bn):
        print(f"\n--- {bn} shape={shp} ---")
        for k, v in sorted(extra.items()):
            print(f"  {k:16s} = {v}")
        # Compute r_det if RA_CENT & DEC_CENT exist (or CRVAL1/2 if full tile!)
        if 'RA_CENT' in hdr and 'DEC_CENT' in hdr:
            c_cent = SkyCoord(float(hdr['RA_CENT'])*u.deg, float(hdr['DEC_CENT'])*u.deg)
            r_det = c_targ.separation(c_cent).deg
            print(f"  >>> TARGET DETECTOR RADIUS r_det = {r_det:.4f} deg ({r_det/0.625*100:.1f}% of 0.625 deg FOV radius!) <<<")
        elif 'CRVAL1' in hdr and 'CRVAL2' in hdr:
            c_crv = SkyCoord(float(hdr['CRVAL1'])*u.deg, float(hdr['CRVAL2'])*u.deg)
            r_crv = c_targ.separation(c_crv).deg
            print(f"  >>> Target dist from CRVAL = {r_crv:.4f} deg (CRVAL={hdr['CRVAL1']}, {hdr['CRVAL2']}) <<<")

# Also check galex_visits_exact_poisson.json & galex_eclipse_adversarial_audit.json for comparison
for jn in ['galex_visits_exact_poisson.json', 'galex_eclipse_adversarial_audit.json', 'mast_galex_uv.json']:
    jp = f"{BASE}/archives_uv_orbit/{jn}"
    if os.path.exists(jp):
        with open(jp) as f:
            jd = json.load(f)
        print(f"\n=== Existing JSON: {jn} ===")
        print(json.dumps(jd, indent=2)[:1800])

# Now do COMPLETELY INDEPENDENT aperture photometry on ais_v0001_nd, ais_v0002_nd, mis_nd (and check AIS_213_0001/0002 files too!)
def load_visit(prefix):
    cnt_h = fits.open(f"{GDIR}/{prefix}_cnt.fits")
    rrhr_h = fits.open(f"{GDIR}/{prefix}_rrhr.fits")
    sky_h = fits.open(f"{GDIR}/{prefix}_skybg.fits")
    flg_p = f"{GDIR}/{prefix}_flags.fits"
    if os.path.exists(flg_p):
        fh = fits.open(flg_p)
        flg_d = fh[0].data
        flg_wcs = WCS(fh[0].header)
    else:
        flg_d, flg_wcs = None, None
    hdr = cnt_h[0].header
    wcs = WCS(hdr)
    res = {
        'cnt': cnt_h[0].data.astype(float),
        'rrhr': rrhr_h[0].data.astype(float),
        'sky': sky_h[0].data.astype(float),
        'flags': flg_d,
        'flags_wcs': flg_wcs,
        'hdr': hdr,
        'wcs': wcs,
        'scale': np.sqrt(np.abs(np.linalg.det(wcs.pixel_scale_matrix))) * 3600.0
    }
    return res

visits = {
    'AIS_V1': load_visit('ais_v0001_nd'),
    'AIS_V2': load_visit('ais_v0002_nd'),
    'MIS':    load_visit('mis_nd'),
}

# Check if AIS_213_0001_sg85-nd is identical to ais_v0001_nd or larger!
for alt_p, lbl in [('AIS_213_0001_sg85-nd', 'AIS_213_0001'), ('AIS_213_0002_sg85-nd', 'AIS_213_0002')]:
    p_cnt = f"{GDIR}/{alt_p}-cnt.fits"
    if os.path.exists(p_cnt):
        with fits.open(p_cnt) as h:
            print(f"\nAlt file {alt_p}: shape={h[0].data.shape}, EXPTIME={h[0].header.get('EXPTIME')}, RA_CENT={h[0].header.get('RA_CENT')}, DEC_CENT={h[0].header.get('DEC_CENT')}, EXPSTART={h[0].header.get('EXPSTART')}")

# GALEX NUV zero point: Morrissey+2007: m_AB = -2.5*log10(CPS) + 20.08 -> F_uJy = 3631e6 * 10^(-0.4*20.08) * CPS = 33.729 * CPS!
# Wait: check exact Morrissey+2007 NUV flux conversion:
# m_AB = 20.08 - 2.5*log10(cps) => f_nu (Jy) = 3631 * 10^(-0.4 * 20.08) * cps = 3631 * 9.28966e-9 * cps = 33.7308e-6 Jy = 33.7308 uJy per cps!
# Wait: does GALEX NUV have an aperture correction for r=6.0" or r=7.5"?!
# YES!! Morrissey+2007 Table 2 / Fig 4: NUV FWHM = 5.3", 80% encircled energy radius ~ 4.5-6.0", at r=6.0" aperture correction is ~0.10-0.16 mag (~10-15%)!
# Note: aperture correction cancels in V2/MIS ratio ONLY IF PSF is identical at both detector radii!
# THAT IS A HUGE RED-TEAM CHECK: does PSF broaden at large r_det in V2?! Let's measure field star FWHM / encircled energy r=4.5" vs r=7.5" vs r=10.5" in V1, V2, and MIS!
NUV_UJY_PER_CPS = 3631e6 * 10**(-0.4 * 20.08)
print(f"\nExact Morrissey+2007 NUV uJy/cps = {NUV_UJY_PER_CPS:.4f}")

def galex_phot(v, ra, dec, radii_arcsec=(4.5, 6.0, 7.5, 9.0, 12.0)):
    wcs = v['wcs']
    sc = v['scale']
    px, py = wcs.all_world2pix(ra, dec, 0)
    px, py = float(px), float(py)
    ny, nx = v['cnt'].shape
    if not (15 <= px < nx - 15 and 15 <= py < ny - 15):
        return None
    yy, xx = np.mgrid[0:ny, 0:nx]
    rr_arc = np.hypot(xx - px, yy - py) * sc

    # Local annulus sky (15" to 30", sigma-clipped) to compare against pipeline skybg map!
    m_ann = (rr_arc >= 15.0) & (rr_arc <= 30.0)
    valid_ann = m_ann & (v['rrhr'] > 0)
    ann_rate = v['cnt'][valid_ann] / v['rrhr'][valid_ann]  # cps/pix
    # Iterative clip for bright neighbor stars in annulus
    ann_clean = ann_rate[ann_rate < np.percentile(ann_rate, 90)]
    ann_sky_cps_pix = float(np.mean(ann_clean))

    out = {'px': px, 'py': py, 'radii': {}}
    for r in radii_arcsec:
        m = rr_arc <= r
        cnt_tot = float(np.sum(v['cnt'][m]))
        rrhr_vals = v['rrhr'][m]
        rrhr_mean = float(np.mean(rrhr_vals))
        rrhr_min = float(np.min(rrhr_vals))
        rrhr_max = float(np.max(rrhr_vals))
        # Pipeline skybg map is in counts/sec/pixel (intensity) -> sky_cnt = sum(skybg * rrhr)
        sky_pipe_cnt = float(np.sum(v['sky'][m] * rrhr_vals))
        sky_ann_cnt = float(ann_sky_cps_pix * np.sum(rrhr_vals))
        net_cnt_pipe = cnt_tot - sky_pipe_cnt
        net_cnt_ann = cnt_tot - sky_ann_cnt
        cps_pipe = net_cnt_pipe / rrhr_mean if rrhr_mean > 0 else np.nan
        cps_ann = net_cnt_ann / rrhr_mean if rrhr_mean > 0 else np.nan
        f_ujy_pipe = cps_pipe * NUV_UJY_PER_CPS
        err_ujy_pipe = np.sqrt(max(cnt_tot, 1.0)) / rrhr_mean * NUV_UJY_PER_CPS
        # Flags inside aperture (using flags_wcs since flags map has coarser pixel scale!)
        if v['flags'] is not None:
            fpx, fpy = v['flags_wcs'].all_world2pix(ra, dec, 0)
            fny, fnx = v['flags'].shape
            fsc = np.sqrt(np.abs(np.linalg.det(v['flags_wcs'].pixel_scale_matrix))) * 3600.0
            fyy, fxx = np.mgrid[0:fny, 0:fnx]
            fm = np.hypot(fxx - float(fpx), fyy - float(fpy)) * fsc <= max(r, fsc)
            flg_bits = sorted(list(set(int(x) for x in v['flags'][fm].ravel())))
        else:
            flg_bits = []
        out['radii'][str(r)] = {
            'n_pix': int(np.sum(m)),
            'cnt_tot': cnt_tot,
            'sky_pipe_cnt': sky_pipe_cnt,
            'sky_ann_cnt': sky_ann_cnt,
            'net_cnt_pipe': net_cnt_pipe,
            'rrhr_mean': rrhr_mean, 'rrhr_min': rrhr_min, 'rrhr_max': rrhr_max,
            'f_ujy_pipe': float(f_ujy_pipe), 'err_ujy_pipe': float(err_ujy_pipe),
            'f_ujy_ann': float(cps_ann * NUV_UJY_PER_CPS),
            'flag_vals': flg_bits
        }
    return out

print("\n=== 2. Independent Target Photometry Across All 3 GALEX Visits ===")
targ_res = {}
for name, v in visits.items():
    hdr = v['hdr']
    c_cent = SkyCoord(float(hdr['RA_CENT'])*u.deg, float(hdr['DEC_CENT'])*u.deg) if 'RA_CENT' in hdr else None
    r_det = float(c_targ.separation(c_cent).deg) if c_cent else np.nan
    # Convert GALEX GPS time (EXPSTART/EXPEND = Unix/GALEX time? GALEX time = Unix - 315964800!)
    t_start = hdr.get('EXPSTART', hdr.get('EXPST001', np.nan))
    t_end = hdr.get('EXPEND', hdr.get('EXPEN001', np.nan))
    # Note: EXPSTART/EXPEND in GALEX headers are UNIX timestamps (seconds since 1970-01-01, verify against OBS-DATE!)
    if np.isfinite(t_start):
        t_mid_unix = 0.5 * (float(t_start) + float(t_end))
        t_mid = Time(t_mid_unix, format='unix').utc
        mjd_mid = float(t_mid.mjd)
        iso_mid = t_mid.iso
    else:
        mjd_mid, iso_mid = np.nan, "N/A"
    # Also fallback to CRVAL1, CRVAL2 for r_det if RA_CENT not present (GALEX visit cutouts preserve CRVAL = tile center!)
    if c_cent is None and 'CRVAL1' in hdr and 'CRVAL2' in hdr:
        c_cent = SkyCoord(float(hdr['CRVAL1'])*u.deg, float(hdr['CRVAL2'])*u.deg)
        r_det = float(c_targ.separation(c_cent).deg)
    p = galex_phot(v, t_ra, t_dec)
    targ_res[name] = {'r_det_deg': r_det, 'mjd_mid': mjd_mid, 'iso_mid': iso_mid, 'exptime': hdr.get('EXPTIME'), 'phot': p}
    print(f"\n--- {name}: ISO={iso_mid} (MJD={mjd_mid:.5f}) | EXPTIME={hdr.get('EXPTIME')}s | r_det={r_det:.4f} deg ({r_det/0.625*100:.1f}% FOV) ---")
    for rk, rv in p['radii'].items():
        print(f"  r={rk:>4s}\": cnt={rv['cnt_tot']:6.1f} sky_pipe={rv['sky_pipe_cnt']:5.2f} sky_ann={rv['sky_ann_cnt']:5.2f} | rrhr={rv['rrhr_mean']:6.2f} [{rv['rrhr_min']:.2f}-{rv['rrhr_max']:.2f}] | F_pipe={rv['f_ujy_pipe']:+6.2f}±{rv['err_ujy_pipe']:.2f} uJy | F_ann={rv['f_ujy_ann']:+6.2f} uJy | flags={rv['flag_vals']}")

# Exact Poisson tests at every radius!
print("\n=== 3. Exact Poisson & Binomial Tests (Raw AND Aperture-Growth Check) ===")
for rk in ['4.5', '6.0', '7.5', '9.0', '12.0']:
    m_mis = targ_res['MIS']['phot']['radii'][rk]
    m_v1  = targ_res['AIS_V1']['phot']['radii'][rk]
    m_v2  = targ_res['AIS_V2']['phot']['radii'][rk]
    # Expected counts in V2 from MIS source rate + V2 pipe sky
    cps_mis = m_mis['net_cnt_pipe'] / m_mis['rrhr_mean']
    exp_v2_raw = m_v2['sky_pipe_cnt'] + cps_mis * m_v2['rrhr_mean']
    obs_v2 = int(round(m_v2['cnt_tot']))
    p_pois = float(stats.poisson.cdf(obs_v2, exp_v2_raw))
    z_pois = float(stats.norm.isf(p_pois))
    # Also using V1 alone (exact binomial test conditional on total counts in V1+V2, accounting for sky!)
    # Better: exact conditional test for difference of two Poisson rates (or simple binomial on net? No, exact e-test / exact Poisson conditioned on sum with background!)
    # Exact binomial on TOTAL counts with p_v2 = (sky_v2 + s*t2) / (sky_v1 + sky_v2 + s*(t1+t2)) using MLE s under H0!
    obs_v1 = int(round(m_v1['cnt_tot']))
    t1, t2 = m_v1['rrhr_mean'], m_v2['rrhr_mean']
    b1, b2 = m_v1['sky_pipe_cnt'], m_v2['sky_pipe_cnt']
    s_mle = max((obs_v1 + obs_v2 - b1 - b2) / (t1 + t2), 0.0)
    lam1_0 = b1 + s_mle * t1
    lam2_0 = b2 + s_mle * t2
    p_bin_v1v2 = float(stats.binom.cdf(obs_v2, obs_v1 + obs_v2, lam2_0 / (lam1_0 + lam2_0)))
    z_bin = float(stats.norm.isf(p_bin_v1v2))
    print(f"  r={rk:>4s}\": V2 obs={obs_v2:3d} vs MIS-pred={exp_v2_raw:5.2f} (sky={b2:5.2f}) -> Poisson p={p_pois:.3e} ({z_pois:.2f}σ) | V1({obs_v1})-vs-V2({obs_v2}) binom p={p_bin_v1v2:.3e} ({z_bin:.2f}σ)")

# 4. Astrometric offset / shifted source check within ±15" of target in V2!
print("\n=== 4. Searching ±15\" Around Target in AIS_V2 for Shifted/Distorted Source ===")
v2 = visits['AIS_V2']
px0, py0 = targ_res['AIS_V2']['phot']['px'], targ_res['AIS_V2']['phot']['py']
ny, nx = v2['cnt'].shape
yy, xx = np.mgrid[0:ny, 0:nx]
best_cnt = -1
best_pos = None
for dx_arc in np.linspace(-15, 15, 31):
    for dy_arc in np.linspace(-15, 15, 31):
        if np.hypot(dx_arc, dy_arc) > 15.0: continue
        tx = px0 + dx_arc / v2['scale']
        ty = py0 + dy_arc / v2['scale']
        m = ((xx - tx)**2 + (yy - ty)**2) * (v2['scale']**2) <= 6.0**2
        c = float(np.sum(v2['cnt'][m]))
        if c > best_cnt:
            best_cnt = c
            best_pos = (dx_arc, dy_arc, float(np.sum(v2['sky'][m]*v2['rrhr'][m])))
print(f"  Max r=6\" counts anywhere within 15\" of target in V2: {best_cnt:.0f} (sky={best_pos[2]:.2f}) at offset ({best_pos[0]:+.0f}\", {best_pos[1]:+.0f}\")")

# 5. Independent Field-Star Audit across the ENTIRE MIS cutout!
# Detect bright NUV sources directly on MIS (cnt - sky*rrhr) so we don't rely on any prior list!
print("\n=== 5. Independent Field-Star Control & PSF/Vignetting Audit (MIS vs V1 vs V2) ===")
vm = visits['MIS']
ny_m, nx_m = vm['cnt'].shape
# Smooth MIS net rate with a 3x3 boxcar to find local peaks
from scipy.ndimage import uniform_filter, maximum_filter
net_m = vm['cnt'] - vm['sky'] * vm['rrhr']
sm = uniform_filter(net_m, size=5)
loc_max = (sm == maximum_filter(sm, size=13)) & (sm > 3.0)  # strong peaks in MIS
py_m, px_m = np.where(loc_max)
# Filter away from edges (margin 25 px)
good_pk = (px_m > 25) & (px_m < nx_m - 25) & (py_m > 25) & (py_m < ny_m - 25)
px_m, py_m = px_m[good_pk], py_m[good_pk]
ra_m, dec_m = vm['wcs'].all_pix2world(px_m, py_m, 0)

ctrl_rows = []
c_cent_v1 = SkyCoord(float(visits['AIS_V1']['hdr'].get('RA_CENT', visits['AIS_V1']['hdr']['CRVAL1']))*u.deg, float(visits['AIS_V1']['hdr'].get('DEC_CENT', visits['AIS_V1']['hdr']['CRVAL2']))*u.deg)
c_cent_v2 = SkyCoord(float(visits['AIS_V2']['hdr'].get('RA_CENT', visits['AIS_V2']['hdr']['CRVAL1']))*u.deg, float(visits['AIS_V2']['hdr'].get('DEC_CENT', visits['AIS_V2']['hdr']['CRVAL2']))*u.deg)
c_cent_mis = SkyCoord(float(visits['MIS']['hdr'].get('RA_CENT', visits['MIS']['hdr']['CRVAL1']))*u.deg, float(visits['MIS']['hdr'].get('DEC_CENT', visits['MIS']['hdr']['CRVAL2']))*u.deg)

for sra, sdec in zip(ra_m, dec_m):
    sc_s = SkyCoord(sra*u.deg, sdec*u.deg)
    sep_t = float(sc_s.separation(c_targ).arcsec)
    pm = galex_phot(visits['MIS'], sra, sdec, radii_arcsec=(4.5, 6.0, 7.5, 10.5))
    p1 = galex_phot(visits['AIS_V1'], sra, sdec, radii_arcsec=(4.5, 6.0, 7.5, 10.5))
    p2 = galex_phot(visits['AIS_V2'], sra, sdec, radii_arcsec=(4.5, 6.0, 7.5, 10.5))
    if not (pm and p1 and p2): continue
    f_mis_75 = pm['radii']['7.5']['f_ujy_pipe']
    if f_mis_75 < 5.0: continue
    f_v1_75 = p1['radii']['7.5']['f_ujy_pipe']
    f_v2_75 = p2['radii']['7.5']['f_ujy_pipe']
    # PSF concentration ratio F(4.5")/F(10.5") in MIS vs V1 vs V2 (tests edge PSF distortion!)
    c_mis = pm['radii']['4.5']['f_ujy_pipe'] / max(pm['radii']['10.5']['f_ujy_pipe'], 1e-3)
    c_v1  = p1['radii']['4.5']['f_ujy_pipe'] / max(p1['radii']['10.5']['f_ujy_pipe'], 1e-3)
    c_v2  = p2['radii']['4.5']['f_ujy_pipe'] / max(p2['radii']['10.5']['f_ujy_pipe'], 1e-3)
    # Poisson p-value in V2 vs MIS at r=7.5"
    m75 = pm['radii']['7.5']
    v75 = p2['radii']['7.5']
    exp2 = v75['sky_pipe_cnt'] + (m75['net_cnt_pipe']/m75['rrhr_mean']) * v75['rrhr_mean']
    obs2 = int(round(v75['cnt_tot']))
    p_low = float(stats.poisson.cdf(obs2, exp2))
    z_low = float(stats.norm.isf(p_low)) if p_low < 0.5 else -float(stats.norm.isf(1-p_low))
    ctrl_rows.append({
        'sep_arcsec': sep_t, 'is_target': sep_t < 5.0,
        'r_det_v1': float(sc_s.separation(c_cent_v1).deg) if c_cent_v1 else np.nan,
        'r_det_v2': float(sc_s.separation(c_cent_v2).deg) if c_cent_v2 else np.nan,
        'f_mis': f_mis_75, 'f_v1': f_v1_75, 'f_v2': f_v2_75,
        'rat_v1_mis': f_v1_75 / f_mis_75, 'rat_v2_mis': f_v2_75 / f_mis_75,
        'conc_mis': c_mis, 'conc_v1': c_v1, 'conc_v2': c_v2,
        'obs_v2': obs2, 'exp_v2': exp2, 'z_low': z_low,
        'rrhr_v2': v75['rrhr_mean'],
    })

cdf = pd.DataFrame(ctrl_rows).sort_values('f_mis', ascending=False)
ctrls = cdf[~cdf['is_target']]
print(f"Found {len(ctrls)} independent field sources (F_MIS >= 5 uJy) in cutout (+ target):")
print(cdf[['sep_arcsec', 'is_target', 'r_det_v2', 'f_mis', 'f_v1', 'f_v2', 'rat_v1_mis', 'rat_v2_mis', 'conc_mis', 'conc_v2', 'z_low', 'rrhr_v2']].to_string(index=False))

med_v1_mis = float(np.median(ctrls['rat_v1_mis']))
med_v2_mis = float(np.median(ctrls['rat_v2_mis']))
bright_ctrls = ctrls[ctrls['f_mis'] >= 15.0]
print(f"\nField-control medians (N={len(ctrls)}): V1/MIS = {med_v1_mis:.3f}, V2/MIS = {med_v2_mis:.3f}")
if len(bright_ctrls) >= 3:
    print(f"Bright-control (F>=15 uJy, N={len(bright_ctrls)}) PSF conc F(4.5\")/F(10.5\"): MIS={np.median(bright_ctrls['conc_mis']):.3f}, V1={np.median(bright_ctrls['conc_v1']):.3f}, V2={np.median(bright_ctrls['conc_v2']):.3f}")
    print(f"Bright-control V1/MIS={np.median(bright_ctrls['rat_v1_mis']):.3f}, V2/MIS={np.median(bright_ctrls['rat_v2_mis']):.3f}")

# Recompute target Poisson p-value SCALED by med_v2_mis (conservative worst-case vignetting/zero-point correction!)
for rk in ['6.0', '7.5', '9.0']:
    m_mis = targ_res['MIS']['phot']['radii'][rk]
    m_v2 = targ_res['AIS_V2']['phot']['radii'][rk]
    cps_mis = m_mis['net_cnt_pipe'] / m_mis['rrhr_mean']
    exp_scaled = m_v2['sky_pipe_cnt'] + med_v2_mis * cps_mis * m_v2['rrhr_mean']
    obs_v2 = int(round(m_v2['cnt_tot']))
    p_sc = float(stats.poisson.cdf(obs_v2, exp_scaled))
    z_sc = float(stats.norm.isf(p_sc))
    print(f"  Target r={rk}\" SCALED by field V2/MIS={med_v2_mis:.3f}: obs={obs_v2} vs exp={exp_scaled:.2f} -> p={p_sc:.3e} ({z_sc:.2f}σ)")

# 6. Independent Phase Verification of 2005-02-16 GALEX Eclipse on 2005-2024 Clock!
print("\n=== 6. Exact Phase Verification of 2005-02-16 GALEX Eclipse ===")
mjd_v2 = targ_res['AIS_V2']['mjd_mid']
# Check across multiple reported clocks:
clocks = [
    ("Round2A deep >=1.0m (2005-2024)", 108.6435, 0.1462, 57708.82, 2.47),
    ("Round2A GLS nightly (2005-2024)", 108.8305, 0.1209, 58799.08, 1.74),
    ("Round1 wrap-free M0 (2005-2026)", 108.753,  0.15,   57708.82, 2.50),
    ("Round1 P=109.15 (if used)",       109.15,   0.15,   57708.82, 2.50),
]
for label, P, sP, T0, sT0 in clocks:
    dt = mjd_v2 - T0
    ncyc = dt / P
    phi = ((ncyc + 0.5) % 1.0) - 0.5
    # Error propagation: sigma_phi = sqrt((dt * sP / P^2)^2 + (sT0 / P)^2)
    s_phi = np.hypot(dt * sP / (P**2), sT0 / P)
    print(f"  {label:35s}: MJD={mjd_v2:.4f}, N_cyc={ncyc:+.3f}, phi={phi:+.4f} ± {s_phi:.4f} ({phi*P:+.1f} ± {s_phi*P:.1f} d)")

# Save audit output
out_json = {
    'target_visits': {k: {kk: vv for kk, vv in v.items() if kk != 'phot'} for k, v in targ_res.items()},
    'target_phot': {k: v['phot']['radii'] for k, v in targ_res.items()},
    'field_controls_n': int(len(ctrls)),
    'field_med_v1_mis': med_v1_mis,
    'field_med_v2_mis': med_v2_mis,
}
with open(f"{OUT_DIR}/attack2_galex_results.json", "w") as f:
    json.dump(out_json, f, indent=2)
print("\nSaved attack2_galex_results.json")
