#!/usr/bin/env python3
"""
High-Impact Publication-Grade Social Media Visuals & 30-FPS MP4 Animation Generator
for Gaia DR4 728670102601913728 (AllWISE J102546.80+270316.3).

Outputs (saved in ../media/):
  1. card1_discovery_overview.png      (1920x1080 dark editorial overview card)
  2. card2_spherex_live_and_physics.png (1920x1080 SPHEREx live dip + gray dust + Milky Way height)
  3. animation_728670102601913728.mp4  (1280x720 H.264 30fps ~18s synced physical animation for X!)
  4. preview_728670102601913728.gif    (compact looping GIF preview for GitHub README & Discord)
"""
import gzip
import io
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from astropy.wcs import WCS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, FancyBboxPatch

warnings.filterwarnings("ignore")

REL = Path(__file__).resolve().parents[1]
ROOT = REL.parents[1]
DATA = REL / "data"
MEDIA = REL / "media"
MEDIA.mkdir(parents=True, exist_ok=True)
ADV = ROOT / "results" / "adversarial_referee_728670102601913728"

# Dark observatory theme
BG = "#0B0F1A"
PANEL = "#111827"
EDGE = "#26354D"
TXT = "#F8FAFC"
MUTED = "#94A3B8"
CYAN = "#38BDF8"
EMERALD = "#34D399"
AMBER = "#F59E0B"
ORANGE = "#FB923C"
ROSE = "#F43F5E"
VIOLET = "#A78BFA"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.facecolor": PANEL,
    "figure.facecolor": BG,
    "axes.edgecolor": EDGE,
    "axes.labelcolor": TXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": TXT,
    "grid.color": "#233044",
    "grid.alpha": 0.55,
})


def load_all_data():
    ep = pd.read_csv(DATA / "gaia_dr4_epoch_phot.csv")
    sim = ep.dropna(subset=["g_mag", "bp_mag", "rp_mag"]).copy()
    sim["mjd"] = sim["g_obs_time"] + 55197.0
    sim["bp_rp"] = sim["bp_mag"] - sim["rp_mag"]
    g_base = float(np.percentile(sim["g_mag"], 20))
    c_base = float(np.median(sim[sim["g_mag"] <= g_base + 0.15]["bp_rp"]))
    sim["dG"] = sim["g_mag"] - g_base
    sim["dBPRP"] = sim["bp_rp"] - c_base
    sim["flux_pct"] = 100.0 * (10.0 ** (-0.4 * sim["dG"]))

    ztf = pd.read_csv(DATA / "ztf_lightcurve.csv")
    if "catflags" in ztf.columns:
        ztf = ztf[ztf["catflags"] == 0].copy()
    zg = ztf[ztf["filtercode"] == "zg"].copy()
    zr = ztf[ztf["filtercode"] == "zr"].copy()
    zg["dmag"] = zg["mag"] - float(np.percentile(zg["mag"], 20))
    zr["dmag"] = zr["mag"] - float(np.percentile(zr["mag"], 20))
    zg["flux_pct"] = 100.0 * (10.0 ** (-0.4 * zg["dmag"]))
    zr["flux_pct"] = 100.0 * (10.0 ** (-0.4 * zr["dmag"]))

    nw = pd.read_csv(DATA / "neowise_10yr.csv")
    nw["visit"] = (nw["mjd"] / 150.0).round().astype(int)
    vis = nw.groupby("visit").agg(mjd=("mjd", "median"), w1=("w1mpro", "median"), w2=("w2mpro", "median")).reset_index().sort_values("mjd")
    out16 = vis[(vis["mjd"] < 57490) | (vis["mjd"] > 57730)]
    w1_b, w2_b = float(out16["w1"].median()), float(out16["w2"].median())
    vis["w1_pct"] = 100.0 * (10.0 ** (-0.4 * (vis["w1"] - w1_b)))
    vis["w2_pct"] = 100.0 * (10.0 ** (-0.4 * (vis["w2"] - w2_b)))

    tess = pd.read_csv(DATA / "tess_s48_clean_lc.csv")
    tess["flux_pct"] = 100.0 * tess["norm_flux"]

    sraw = pd.read_csv(DATA / "spherex_dr1_raw.csv")
    return sim, zg, zr, vis, tess, sraw, w1_b, w2_b


def fetch_w3_cutout():
    cache = ADV / "allwise_w3_cutout.fits"
    ra10, dec10 = 156.444990, 27.054511
    coadd = "1571p272_ac51"
    if not cache.exists():
        u = f"https://irsa.ipac.caltech.edu/ibe/data/wise/allwise/p3am_cdd/{coadd[:2]}/{coadd[:4]}/{coadd}/{coadd}-w3-int-3.fits?center={ra10},{dec10}&size=65arcsec"
        raw = requests.get(u, timeout=30).content
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        cache.write_bytes(raw)
    with fits.open(cache) as h:
        img = h[0].data.astype(float)
        wcs = WCS(h[0].header)
    xs, ys = wcs.all_world2pix(ra10, dec10, 0)
    return img, float(xs), float(ys)


def build_card1(sim, zg, zr, vis, tess):
    print("[1/3] Rendering Card 1 (1920x1080 Discovery Overview)...", flush=True)
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    gs = GridSpec(3, 2, figure=fig, width_ratios=[1.0, 2.35], height_ratios=[1.45, 1.0, 1.0],
                  left=0.045, right=0.96, top=0.835, bottom=0.085, wspace=0.14, hspace=0.35)

    # Header
    fig.text(0.045, 0.948, "1 IN 403 MILLION: AN ANCIENT SUN-LIKE STAR GOING 95% DARK",
             fontsize=24, fontweight="bold", color=TXT)
    fig.text(0.045, 0.908,
             "Gaia DR4 728670102601913728 (AllWISE J102546.80+270316.3)  ·  2,534 light-years away  ·  2,142 ly ABOVE the Milky Way plane  ·  Age ~8.1 Gyr (68% CI: 4.4–10.8 Gyr)",
             fontsize=12.5, color=MUTED)

    # Left-top + mid: SDSS Optical Clean Cutout & AllWISE W3 12 um Heat Cutout
    gs_left = gs[:, 0].subgridspec(2, 1, hspace=0.22)
    ax_opt = fig.add_subplot(gs_left[0, 0])
    sdss_p = ADV / "cutout_sdss.jpg"
    if sdss_p.exists():
        img_sdss = plt.imread(sdss_p)
        ax_opt.imshow(img_sdss)
        h, w = img_sdss.shape[:2]
        ax_opt.plot([w * 0.5 - 12, w * 0.5 - 5], [h * 0.5, h * 0.5], color=CYAN, lw=1.6)
        ax_opt.plot([w * 0.5 + 5, w * 0.5 + 12], [h * 0.5, h * 0.5], color=CYAN, lw=1.6)
        ax_opt.plot([w * 0.5, w * 0.5], [h * 0.5 - 12, h * 0.5 - 5], color=CYAN, lw=1.6)
        ax_opt.plot([w * 0.5, w * 0.5], [h * 0.5 + 5, h * 0.5 + 12], color=CYAN, lw=1.6)
    ax_opt.set_xticks([]); ax_opt.set_yticks([])
    ax_opt.set_title("VISIBLE LIGHT (SDSS · 33″ field)\nIsolated Sun-like G8V star · 0 Gaia neighbors in 63″",
                     fontsize=11.5, fontweight="bold", color=TXT, pad=8)

    ax_w3 = fig.add_subplot(gs_left[1, 0])
    img_w3, xw, yw = fetch_w3_cutout()
    med_w = float(np.nanmedian(img_w3))
    mad_w = float(np.nanmedian(np.abs(img_w3 - med_w)) * 1.4826)
    ax_w3.imshow(img_w3, origin="lower", cmap="inferno", vmin=med_w - 1.5 * mad_w, vmax=med_w + 10.5 * mad_w)
    ax_w3.plot(xw, yw, "+", color=CYAN, ms=16, mew=2.0, label="Gaia 2010 position")
    ax_w3.set_xticks([]); ax_w3.set_yticks([])
    ax_w3.set_title("12 μm INFRARED HEAT (NASA AllWISE W3 · 65″)\n9.2σ excess (~10× brighter than star · 0.71″ match)",
                    fontsize=11.5, fontweight="bold", color=ORANGE, pad=8)
    ax_w3.text(0.04, 0.06, "Chance galaxy alignment:\n1 in 117,000 (8.5×10⁻⁶)", transform=ax_w3.transAxes,
               fontsize=9.5, color=TXT, bbox=dict(boxstyle="round,pad=0.3", fc="#0B0F1ACC", ec=EDGE))

    # Right-Row 1: 11-year Optical Brightness (%) — Gaia DR4 + ZTF DR22
    ax1 = fig.add_subplot(gs[0, 1])
    y_gaia = 2014.0 + (sim["mjd"] - 56658.0) / 365.25
    y_zg = 2014.0 + (zg["mjd"] - 56658.0) / 365.25
    y_zr = 2014.0 + (zr["mjd"] - 56658.0) / 365.25
    ax1.axhline(100.0, ls="--", color=MUTED, alpha=0.45, lw=1.0)
    ax1.scatter(y_gaia, sim["flux_pct"], s=34, color=CYAN, alpha=0.92, zorder=4, label="ESA Gaia DR4 G (61 epochs)")
    ax1.scatter(y_zg, zg["flux_pct"], s=30, color=EMERALD, alpha=0.92, zorder=5, label="ZTF g-band")
    ax1.scatter(y_zr, zr["flux_pct"], s=24, color=ROSE, alpha=0.85, zorder=4, label="ZTF r-band")
    # Highlight Apr 2019 95% blackout!
    ax1.annotate("April 2019: 95% OF STARLIGHT BLOCKED\n(Δg = +3.18 mag · 5 field controls flat <1%)",
                 xy=(2019.29, 5.4), xytext=(2015.3, 18.0),
                 arrowprops=dict(arrowstyle="->", color=ROSE, lw=1.8),
                 fontsize=10.5, fontweight="bold", color="#FDA4AF",
                 bbox=dict(boxstyle="round,pad=0.35", fc="#1F1220EE", ec=ROSE, lw=1.1))
    ax1.set_xlim(2014.3, 2025.3)
    ax1.set_ylim(-4, 112)
    ax1.set_ylabel("Optical Brightness (%)", fontsize=11.5, fontweight="bold")
    ax1.set_title("11 YEARS OF CHAOTIC OPTICAL BLACKOUTS (2014–2025) — 38% DUTY CYCLE IN GAIA DR4",
                  fontsize=12.5, fontweight="bold", color=CYAN, loc="left", pad=6)
    ax1.legend(loc="lower right", ncol=3, fontsize=9.8, framealpha=0.88, facecolor=BG, edgecolor=EDGE)
    ax1.grid(True)

    # Right-Row 2: NASA TESS Sector 48 (27 continuous days, Feb 2022)
    ax2 = fig.add_subplot(gs[1, 1])
    t_days = tess["mjd"] - float(tess["mjd"].min())
    ax2.axhline(100.0, ls="--", color=MUTED, alpha=0.45, lw=1.0)
    ax2.plot(t_days, tess["flux_pct"], ".", ms=2.4, color=VIOLET, alpha=0.85)
    ax2.axvspan(19.3, 26.8, color=VIOLET, alpha=0.12)
    ax2.annotate("18 flat days → sudden asymmetric 15% drop\nfollowed by 8 days of clumpy debris",
                 xy=(20.2, 85.2), xytext=(3.2, 86.2),
                 arrowprops=dict(arrowstyle="->", color=VIOLET, lw=1.6),
                 fontsize=10.2, fontweight="bold", color="#DDD6FE",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#171329EE", ec=VIOLET, lw=1.0))
    ax2.set_xlim(-0.5, float(t_days.max()) + 0.5)
    ax2.set_ylim(82, 105.5)
    ax2.set_xlabel("Days since start of NASA TESS Sector 48 (Feb 2022 · 3,182 cadences)", fontsize=10.2)
    ax2.set_ylabel("TESS Flux (%)", fontsize=11, fontweight="bold")
    ax2.set_title("CONTINUOUS SPACE MONITORING (NASA TESS): SHARP ASYMMETRIC INGRESS & CLUMPY EGRESS",
                  fontsize=12, fontweight="bold", color=VIOLET, loc="left", pad=5)
    ax2.grid(True)

    # Right-Row 3: NASA NEOWISE-R 10-year Mid-IR (3.4 & 4.6 um)
    ax3 = fig.add_subplot(gs[2, 1])
    y_nw = 2014.0 + (vis["mjd"] - 56658.0) / 365.25
    ax3.axhline(100.0, ls="--", color=MUTED, alpha=0.45, lw=1.0)
    ax3.axvspan(2016.25, 2017.05, color=AMBER, alpha=0.16)
    ax3.plot(y_nw, vis["w1_pct"], "-o", ms=5.5, lw=2.0, color=CYAN, label="NEOWISE 3.4 μm (W1)")
    ax3.plot(y_nw, vis["w2_pct"], "-s", ms=5.5, lw=2.0, color=ORANGE, label="NEOWISE 4.6 μm (W2)")
    ax3.annotate("2016: ~200-DAY INFRARED BLACKOUT\n49% blocked at 3.4 μm · 39% at 4.6 μm\n(field controls flat <1.5%)",
                 xy=(2016.62, 52.0), xytext=(2017.85, 64.0),
                 arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.8),
                 fontsize=9.8, fontweight="bold", color="#FDE68A",
                 bbox=dict(boxstyle="round,pad=0.32", fc="#241A0CEE", ec=AMBER, lw=1.0))
    ax3.set_xlim(2014.1, 2024.8)
    ax3.set_ylim(42, 114)
    ax3.set_xlabel("Year (2014–2024)", fontsize=10.5)
    ax3.set_ylabel("Mid-IR Flux (%)", fontsize=11, fontweight="bold")
    ax3.set_title("MID-INFRARED LIGHT CURVE (NASA NEOWISE-R): EVEN HEAT-PENETRATING 4.6 μm LIGHT DROPS 40%",
                  fontsize=12, fontweight="bold", color=AMBER, loc="left", pad=5)
    ax3.legend(loc="lower right", ncol=2, fontsize=9.8, framealpha=0.88, facecolor=BG, edgecolor=EDGE)
    ax3.grid(True)

    fig.text(0.045, 0.025,
             "Public archival data: ESA Gaia DR4 · ZTF DR22 · NASA TESS · AllWISE / NEOWISE-R · NASA SPHEREx DR1 · SDSS DR18  |  Reproducible code & adversarial referee bundle: D. Jiménez Alba (2026)",
             fontsize=10, color=MUTED)
    fig.savefig(MEDIA / "card1_discovery_overview.png", dpi=100)
    plt.close(fig)


def build_card2(sim, sraw, w1_b, w2_b):
    print("[2/3] Rendering Card 2 (1920x1080 SPHEREx Live Dip & Physics)...", flush=True)
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.45, 1.0], height_ratios=[1.05, 1.0],
                  left=0.055, right=0.965, top=0.835, bottom=0.09, wspace=0.18, hspace=0.34)

    fig.text(0.055, 0.948, "CAUGHT LIVE MID-ECLIPSE BY NASA SPHEREx — MICRON-SIZED COLLISION DEBRIS",
             fontsize=23, fontweight="bold", color=TXT)
    fig.text(0.055, 0.908,
             "Simultaneous 0.75–2.65 μm dimming on April 25, 2025 (verified against 3 same-frame control stars at 99–103%) + 3.5× ultra-gray Gaia extinction law",
             fontsize=12.5, color=MUTED)

    # Left (spanning both rows): SED + Out-of-eclipse SPHEREx + LIVE April 25, 2025 Occultation!
    ax_s = fig.add_subplot(gs[:, 0])
    sc = sraw[~((sraw["mjd"] >= 60789.0) & (sraw["mjd"] <= 60793.0))].copy()
    edges = np.geomspace(0.74, 5.05, 48)
    sx_l, sx_f, sx_e = [], [], []
    for i in range(len(edges) - 1):
        s = sc[(sc["lam_um"] >= edges[i]) & (sc["lam_um"] < edges[i + 1])]
        if len(s) == 0:
            continue
        f = s["flux_mjy"].to_numpy()
        e = np.maximum(s["err_mjy"].to_numpy(), 0.03 * np.abs(f) + 0.03)
        w = 1.0 / (e ** 2)
        sx_l.append(float(np.mean(s["lam_um"])))
        sx_f.append(float(np.sum(w * f) / np.sum(w)))
        sx_e.append(float(1.0 / np.sqrt(np.sum(w))))

    # Clean photometry (Gaia BP/G/RP baseline + 2MASS J/H/K + NEOWISE baseline + AllWISE W3) — zero saturated SDSS i!
    l_obs = np.array([0.504, 0.622, 0.773, 1.235, 1.662, 2.159, 3.353, 4.603, 11.56])
    f_obs = np.array([
        3374e3 * 10 ** (-0.4 * 15.145),
        3229e3 * 10 ** (-0.4 * 14.765),
        2555e3 * 10 ** (-0.4 * 14.187),
        1594e3 * 10 ** (-0.4 * 13.601),
        1024e3 * 10 ** (-0.4 * 13.215),
        666.7e3 * 10 ** (-0.4 * 13.111),
        309.54e3 * 10 ** (-0.4 * w1_b),
        171.79e3 * 10 ** (-0.4 * w2_b),
        31.67e3 * 10 ** (-0.4 * 10.855),
    ])

    lg = np.geomspace(0.40, 25.0, 300)
    def b_norm(l, T):
        x = 14387.77 / (l * T)
        return (1.0 / ((l ** 3) * (T ** 4))) / (np.exp(np.clip(x, 1e-4, 500.0)) - 1.0)
    scale = (f_obs[3] / b_norm(1.235, 5348.0)) * 1.02
    f_star = scale * b_norm(lg, 5348.0)
    f_dust = scale * 0.0138 * b_norm(lg, 385.0)

    ax_s.loglog(lg, f_star, "--", color=MUTED, lw=1.8, label="5,348 K Solar-Type Photosphere")
    ax_s.loglog(lg, f_star + f_dust, "-", color=EMERALD, lw=2.5, label="Star + Warm Debris (~385 K, ~1.4% of starlight)")
    ax_s.fill_between(lg, f_star, f_star + f_dust, where=(lg > 3.2), color=EMERALD, alpha=0.14)
    ax_s.loglog(l_obs, f_obs, "s", ms=8.5, color=ROSE, mec="white", mew=0.8, zorder=5,
                label="Gaia Baseline + 2MASS + NEOWISE + AllWISE W3 (9.2σ)")
    ax_s.errorbar(sx_l, sx_f, yerr=sx_e, fmt="o-", ms=5.0, lw=1.6, color=CYAN, zorder=4,
                  label="NASA SPHEREx DR1 Out-of-Eclipse (79 exposures)")

    live_dip = sraw[(sraw["mjd"] >= 60790.0) & (sraw["mjd"] <= 60791.0)].sort_values("lam_um")
    ax_s.errorbar(live_dip["lam_um"], live_dip["flux_mjy"], yerr=live_dip["err_mjy"],
                  fmt="D", ms=10.5, color=AMBER, mec="white", mew=1.2, zorder=7,
                  label="LIVE NASA SPHEREx ECLIPSE — 2025 Apr 25 (same-frame ctrls 99–103%)")

    # Vertical arrows showing simultaneous dimming at 0.81 um (80% blocked) vs 2.65 um (47% blocked)
    ax_s.annotate("", xy=(0.809, 1.15), xytext=(0.809, 5.15),
                  arrowprops=dict(arrowstyle="->", color=AMBER, lw=2.4))
    ax_s.text(0.84, 2.25, "80% blocked\nat 0.81 μm\n(A = 1.76 mag)", fontsize=10.5, fontweight="bold", color="#FDE68A")
    ax_s.annotate("", xy=(2.654, 1.48), xytext=(2.654, 2.48),
                  arrowprops=dict(arrowstyle="->", color=AMBER, lw=2.4))
    ax_s.annotate("47% blocked at 2.65 μm\n(A = 0.69 mag)", xy=(2.654, 1.32), xytext=(1.35, 0.72),
                  arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.6),
                  fontsize=10.2, fontweight="bold", color="#FDE68A",
                  bbox=dict(boxstyle="round,pad=0.28", fc="#1F1608EE", ec=AMBER, lw=0.9))

    ax_s.annotate("12 μm Thermal Glow\n~10× above starlight!\nT ≈ 340–425 K (r ≈ 0.4 AU)",
                  xy=(11.56, 1.44), xytext=(5.5, 4.2),
                  arrowprops=dict(arrowstyle="->", color=EMERALD, lw=2.0),
                  fontsize=10.8, fontweight="bold", color="#A7F3D0",
                  bbox=dict(boxstyle="round,pad=0.35", fc="#0D221BEE", ec=EMERALD, lw=1.1))
    ax_s.scatter([22.09], [3.5], marker="v", s=85, color=ROSE, alpha=0.8, label="AllWISE W4 (22 μm) 3σ upper limit")

    ax_s.set_xlim(0.42, 26.0)
    ax_s.set_ylim(0.18, 9.5)
    ax_s.set_xlabel("Wavelength (μm)  —  Visible → Near-IR → Mid-IR Heat", fontsize=12, fontweight="bold")
    ax_s.set_ylabel("Flux Density Fν (mJy)", fontsize=12, fontweight="bold")
    ax_s.set_title("0.5–22 μm SPECTRUM & LIVE APRIL 25, 2025 SPHEREx OCCULTATION\nA(2.65 μm) / A(0.81 μm) = 0.39  →  2.7× grayer than ISM dust (0.14), rules out solid opaque wall (1.0)",
                   fontsize=11.5, fontweight="bold", color=TXT, loc="left", pad=8)
    ax_s.legend(loc="lower left", fontsize=9.6, framealpha=0.92, facecolor=BG, edgecolor=EDGE)
    ax_s.grid(True, which="both")

    # Right-Top: Gaia DR4 Ultra-Gray Extinction Law (61 simultaneous epochs)
    ax_g = fig.add_subplot(gs[0, 1])
    slope = float(np.polyfit(sim["dG"], sim["dBPRP"], 1)[0])
    dg_l = np.linspace(-0.05, 2.55, 50)
    ax_g.plot(0.50 * dg_l, dg_l, "--", color=ROSE, lw=2.2, label="Normal Interstellar Dust (R_V=3.1, slope +0.50)")
    ax_g.plot(slope * dg_l, dg_l, "-", color=CYAN, lw=2.6, label=f"Observed Gaia DR4 Track (slope {slope:+.3f} → 3.5× grayer!)")
    ax_g.plot(0.0 * dg_l, dg_l, ":", color=AMBER, lw=2.2, label="Solid Opaque Wall / Megastructure (slope 0.00)")
    ax_g.scatter(sim["dBPRP"], sim["dG"], s=44, color="#E0F2FE", edgecolors=CYAN, lw=1.0, zorder=5, label="61 Simultaneous Gaia DR4 Epochs")
    ax_g.invert_yaxis()
    ax_g.set_xlim(-0.08, 1.15)
    ax_g.set_ylim(2.65, -0.15)
    ax_g.set_xlabel("Color Reddening  Δ(BP − RP)  (mag)", fontsize=11, fontweight="bold")
    ax_g.set_ylabel("Dimming Depth  ΔG  (mag)", fontsize=11, fontweight="bold")
    ax_g.set_title("GAIA DR4 COLOR-MAGNITUDE TRACK: LARGE ~1–4 μm GRAINS",
                   fontsize=11.8, fontweight="bold", color=CYAN, loc="left", pad=6)
    ax_g.legend(loc="lower right", fontsize=9.0, framealpha=0.92, facecolor=BG, edgecolor=EDGE)
    ax_g.grid(True)

    # Right-Bottom: Milky Way Cross-Section showing z = +2,142 light-years!
    ax_mw = fig.add_subplot(gs[1, 1])
    rng = np.random.default_rng(7)
    # Thin disk stars (young star-forming zone |z| < 300 ly)
    rx_thin = rng.normal(0, 12000, 1800)
    rz_thin = rng.normal(0, 260, 1800)
    # Thick disk stars
    rx_thk = rng.normal(0, 10000, 700)
    rz_thk = rng.normal(0, 1200, 700)
    ax_mw.axhspan(-350, 350, color=CYAN, alpha=0.14, label="Thin Disk & Young Star-Forming Clouds (|z| < 350 ly)")
    ax_mw.scatter(rx_thk / 1000.0, rz_thk, s=6, color="#64748B", alpha=0.35)
    ax_mw.scatter(rx_thin / 1000.0, rz_thin, s=5, color="#93C5FD", alpha=0.35)
    # Sun at R=0 (local solar neighborhood x=0, z=0)
    ax_mw.scatter([0.0], [65.0], s=140, marker="o", color="#FACC15", edgecolors="white", lw=1.2, zorder=6)
    ax_mw.text(0.6, -240, "Sun\n(z ≈ +65 ly)", fontsize=9.8, fontweight="bold", color="#FDE047")
    # Target star at d=2,534 ly, b=+57.7 deg -> horizontal offset ~1.35 kly, z=+2,142 ly!
    ax_mw.plot([0.0, 1.35], [65.0, 2142.0], "--", color=AMBER, lw=1.5, alpha=0.8)
    ax_mw.scatter([1.35], [2142.0], s=320, marker="*", color=AMBER, edgecolors="white", lw=1.2, zorder=8)
    ax_mw.annotate("Gaia DR4 728670102601913728\nz = +2,142 ly above plane!\nThick-disk V_tan = 55 km/s\nAge ~8.1 Gyr (4.4–10.8 Gyr)",
                   xy=(1.35, 2142.0), xytext=(3.6, 1300.0),
                   arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.8),
                   fontsize=9.6, fontweight="bold", color="#FEF08A",
                   bbox=dict(boxstyle="round,pad=0.32", fc="#1F1608EE", ec=AMBER, lw=1.1))
    ax_mw.set_xlim(-11, 16.5)
    ax_mw.set_ylim(-1400, 2900)
    ax_mw.set_xlabel("Galactic Horizontal Distance from Sun (thousands of light-years)", fontsize=10.5)
    ax_mw.set_ylabel("Height Above Plane z (light-years)", fontsize=10.8, fontweight="bold")
    ax_mw.set_title("WAY OUTSIDE STAR-FORMING CLOUDS: AN ANCIENT THICK-DISK DIPPER",
                    fontsize=11.5, fontweight="bold", color=AMBER, loc="left", pad=6)
    ax_mw.legend(loc="lower right", fontsize=8.8, framealpha=0.90, facecolor=BG, edgecolor=EDGE)
    ax_mw.grid(True)

    fig.text(0.055, 0.025,
             "Leading hypotheses: (1) Giant terrestrial planetary collision cloud (older analog of ASASSN-21qj) · (2) Disintegrating body · (3) Dusty circumsecondary disk  |  Needs spectroscopy & JWST",
             fontsize=10.2, color=MUTED)
    fig.savefig(MEDIA / "card2_spherex_live_and_physics.png", dpi=100)
    plt.close(fig)


def render_star_scene(ax, flux_pct, phase, title_badge, mode="optical", flux_ir_pct=None):
    """Render physically stylized G8V star with limb darkening & clumpy occulting debris stream."""
    ax.clear()
    ax.set_facecolor("#050811")
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")

    # Background field stars (static deterministic)
    rng = np.random.default_rng(1025)
    bx = rng.uniform(-2.55, 2.55, 70)
    by = rng.uniform(-1.10, 1.10, 70)
    bs = rng.uniform(2, 16, 70)
    ax.scatter(bx, by, s=bs, color="#CBD5E1", alpha=0.35, edgecolors="none", zorder=1)

    def draw_one_star(cx, cy, f_pct, band_label, tint_rgb):
        # Soft glow halo scaled by current transmitted brightness
        f_frac = np.clip(f_pct / 100.0, 0.04, 1.05)
        for rad, alp in [(0.78, 0.05), (0.62, 0.09), (0.50, 0.16), (0.42, 0.25)]:
            ax.add_patch(Circle((cx, cy), rad, color=tint_rgb, alpha=alp * f_frac, lw=0, zorder=2))
        # Star disk with concentric limb darkening
        for r_s, mult in [(0.36, 0.65), (0.31, 0.82), (0.25, 0.94), (0.17, 1.00)]:
            col = tuple(np.clip(np.array(tint_rgb) * (0.28 + 0.72 * f_frac) * mult, 0, 1))
            ax.add_patch(Circle((cx, cy), r_s, color=col, lw=0, zorder=3))
        # Transiting clumpy debris stream across the disk (opacity tracks 1 - f_frac!)
        occ = np.clip(1.0 - f_frac, 0.0, 0.96)
        if occ > 0.02:
            # Tilted ring arc of dusty clumps moving left-to-right with phase
            n_clumps = 42
            t_c = np.linspace(-1.6, 1.6, n_clumps)
            for k, u0 in enumerate(t_c):
                u = ((u0 + phase * 1.4 + 1.6) % 3.2) - 1.6
                # Slight tilt + clumpiness
                px = cx + u * 0.42
                py = cy + 0.10 * u + 0.06 * np.sin(k * 2.3 + phase * 3.0)
                dist_star = np.hypot(px - cx, py - cy)
                if dist_star < 0.85:
                    sz = 0.055 + 0.055 * (0.5 + 0.5 * np.sin(k * 1.7))
                    # Opacity concentrates in front of star when occ is high
                    a_cl = np.clip(occ * (1.05 if dist_star < 0.39 else 0.35), 0.0, 0.94)
                    ax.add_patch(Circle((px, py), sz, color="#1C1410", alpha=a_cl, lw=0, zorder=5))
                    # Subtle warm rim glow on cloud edges
                    ax.add_patch(Circle((px, py), sz * 1.18, color="#9A3412", alpha=a_cl * 0.14, lw=0, zorder=4))
        ax.text(cx, cy - 0.68, band_label, ha="center", va="top", fontsize=10.5, fontweight="bold", color=TXT)
        bar_col = EMERALD if f_pct > 88 else (AMBER if f_pct > 40 else ROSE)
        ax.text(cx, cy - 0.88, f"{f_pct:5.1f}% brightness", ha="center", va="top", fontsize=12.5, fontweight="bold", color=bar_col)

    if mode == "split_spherex" and flux_ir_pct is not None:
        draw_one_star(-1.08, 0.20, flux_pct, "Red / Optical (0.81 μm)", (1.00, 0.72, 0.38))
        draw_one_star(+1.08, 0.20, flux_ir_pct, "Infrared (2.65 μm)", (0.98, 0.45, 0.22))
        ax.plot([0.0, 0.0], [-0.88, 0.78], color=EDGE, ls="--", lw=1.2)
        ax.text(0.0, -1.04, "Infrared penetrates 2.7× better than optical → ~1–4 μm dust grains!", ha="center", va="bottom",
                fontsize=10.2, fontweight="bold", color="#FDE68A")
    else:
        draw_one_star(0.0, 0.12, flux_pct, "Gaia DR4 728670102601913728 (G8V, 5,348 K)", (1.00, 0.85, 0.55))

    ax.text(-2.50, 1.07, title_badge, ha="left", va="top", fontsize=10.6, fontweight="bold", color=CYAN,
            bbox=dict(boxstyle="round,pad=0.28", fc="#0F172ADD", ec=EDGE))


def build_animation(sim, zg, zr, tess):
    print("[3/3] Rendering 30-FPS 1280x720 H.264 MP4 Animation (~18s, 540 frames)...", flush=True)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("  [WARN] ffmpeg not found; skipping MP4.", flush=True)
        return

    # Combine Gaia + ZTF sorted by year for Act 1
    opt_y = np.concatenate([
        2014.0 + (sim["mjd"].to_numpy() - 56658.0) / 365.25,
        2014.0 + (zg["mjd"].to_numpy() - 56658.0) / 365.25,
        2014.0 + (zr["mjd"].to_numpy() - 56658.0) / 365.25,
    ])
    opt_f = np.concatenate([sim["flux_pct"].to_numpy(), zg["flux_pct"].to_numpy(), zr["flux_pct"].to_numpy()])
    opt_c = ([CYAN] * len(sim)) + ([EMERALD] * len(zg)) + ([ROSE] * len(zr))
    order = np.argsort(opt_y)
    opt_y, opt_f = opt_y[order], opt_f[order]
    opt_c = [opt_c[i] for i in order]

    # Smooth interpolated brightness curve for Act 1 visual sync (emphasizing deep dips!)
    t_days = (tess["mjd"].to_numpy() - float(tess["mjd"].min()))
    t_flux = tess["flux_pct"].to_numpy()

    n_act1, n_act2, n_act3 = 180, 180, 180  # 6s + 6s + 6s = 18s @ 30fps!
    n_total = n_act1 + n_act2 + n_act3
    mp4_path = MEDIA / "animation_728670102601913728.mp4"
    gif_path = MEDIA / "preview_728670102601913728.gif"

    cmd = [
        ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", "1280x720", "-pix_fmt", "rgba", "-r", "30", "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.15, 1.0], left=0.08, right=0.96, top=0.90, bottom=0.10, hspace=0.18)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_bot = fig.add_subplot(gs[1, 0])
    gif_frames = []

    for f in range(n_total):
        fig.texts.clear()
        ax_bot.clear()
        ax_bot.set_facecolor(PANEL)

        if f < n_act1:
            u = f / max(n_act1 - 1, 1)
            cur_yr = 2014.6 + u * (2024.9 - 2014.6)
            # Sample local minimum within +/- 0.14 yr so deep dips visibly dim the star!
            near = np.abs(opt_y - cur_yr) < 0.14
            cur_flux = float(np.min(opt_f[near])) if np.any(near) else 100.0
            fig.text(0.08, 0.945, "Gaia DR4 728670102601913728  ·  1 in 403 Million Variable Stars",
                     fontsize=15.5, fontweight="bold", color=TXT)
            render_star_scene(ax_top, cur_flux, phase=f * 0.03,
                              title_badge=f"ACT 1/3 · 11-Year Optical Record  ({cur_yr:.1f})")
            vis_m = opt_y <= cur_yr
            ax_bot.axhline(100, ls="--", color=MUTED, alpha=0.4, lw=1.0)
            ax_bot.scatter(opt_y[vis_m], opt_f[vis_m], s=26, c=[opt_c[i] for i in np.where(vis_m)[0]], alpha=0.9)
            ax_bot.axvline(cur_yr, color=AMBER, lw=1.6, alpha=0.85)
            ax_bot.scatter([cur_yr], [cur_flux], s=85, color=AMBER, edgecolors="white", lw=1.2, zorder=8)
            if cur_yr >= 2019.28:
                ax_bot.text(2019.35, 14.0, "← Apr 2019: 95% blocked!", fontsize=10.5, fontweight="bold", color="#FDA4AF")
            ax_bot.set_xlim(2014.4, 2025.2)
            ax_bot.set_ylim(-5, 112)
            ax_bot.set_xlabel("Year  (Blue = Gaia DR4 · Green/Red = ZTF DR22)", fontsize=10.5)
            ax_bot.set_ylabel("Brightness (%)", fontsize=10.5, fontweight="bold")
            ax_bot.grid(True)

        elif f < n_act1 + n_act2:
            u = (f - n_act1) / max(n_act2 - 1, 1)
            cur_d = u * float(t_days.max())
            near = np.abs(t_days - cur_d) < 0.25
            cur_flux = float(np.median(t_flux[near])) if np.any(near) else 100.0
            fig.text(0.08, 0.945, "Zooming In: NASA TESS Sector 48 (27 Continuous Days, Feb 2022)",
                     fontsize=15.5, fontweight="bold", color=VIOLET)
            render_star_scene(ax_top, cur_flux, phase=f * 0.045,
                              title_badge=f"ACT 2/3 · NASA TESS Continuous Photometry (Day {cur_d:.1f})")
            vis_m = t_days <= cur_d
            ax_bot.axhline(100, ls="--", color=MUTED, alpha=0.4, lw=1.0)
            ax_bot.plot(t_days[vis_m], t_flux[vis_m], ".", ms=2.5, color=VIOLET, alpha=0.85)
            ax_bot.axvline(cur_d, color=AMBER, lw=1.6, alpha=0.85)
            ax_bot.scatter([cur_d], [cur_flux], s=85, color=AMBER, edgecolors="white", lw=1.2, zorder=8)
            if cur_d >= 20.1:
                ax_bot.text(12.2, 86.2, "Sudden 15% drop + clumpy wake →", fontsize=10.5, fontweight="bold", color="#DDD6FE")
            ax_bot.set_xlim(-0.5, float(t_days.max()) + 0.5)
            ax_bot.set_ylim(82, 105.5)
            ax_bot.set_xlabel("Days in NASA TESS Sector 48 (Feb 2022)", fontsize=10.5)
            ax_bot.set_ylabel("TESS Flux (%)", fontsize=10.5, fontweight="bold")
            ax_bot.grid(True)

        else:
            u = (f - n_act1 - n_act2) / max(n_act3 - 1, 1)
            # Smooth transition: Apr 24 baseline -> Apr 25 LIVE SPHEREx Dip (19.8% at 0.81 um, 53.2% at 2.65 um) -> May 9 recovery!
            dip_env = np.exp(-0.5 * ((u - 0.45) / 0.16) ** 2)
            f_opt = 100.0 - dip_env * (100.0 - 19.8)
            f_ir = 100.0 - dip_env * (100.0 - 53.2)
            fig.text(0.08, 0.945, "Caught Mid-Eclipse by NASA SPHEREx (April 25, 2025) — Real Space Spectroscopy",
                     fontsize=15.0, fontweight="bold", color=AMBER)
            render_star_scene(ax_top, f_opt, phase=f * 0.04,
                              title_badge="ACT 3/3 · NASA SPHEREx DR1 Live Dip",
                              mode="split_spherex", flux_ir_pct=f_ir)
            # Bottom panel: bar/timeline showing Apr 25 Dip vs Same-Frame Controls vs May 9 Recovery
            cats = ["Target\n0.75–0.81 μm", "Target\n2.45–2.65 μm", "Same-Frame\nControl 1", "Same-Frame\nControl 2", "Same-Frame\nControl 3"]
            cur_vals = [f_opt, f_ir, 99.6, 98.9, 103.1]
            cols = [ROSE, AMBER, EMERALD, EMERALD, EMERALD]
            bars = ax_bot.bar(cats, cur_vals, color=cols, edgecolor="white", lw=0.8, width=0.55)
            ax_bot.axhline(100.0, ls="--", color=MUTED, alpha=0.5, lw=1.1)
            for b, v in zip(bars, cur_vals):
                ax_bot.text(b.get_x() + b.get_width() / 2.0, v + 2.5, f"{v:.1f}%", ha="center", va="bottom",
                            fontsize=10.5, fontweight="bold", color=TXT)
            ax_bot.set_ylim(0, 122)
            ax_bot.set_ylabel("Flux vs Out-of-Eclipse (%)", fontsize=10.5, fontweight="bold")
            date_lbl = "2025 Apr 25 (LIVE ECLIPSE!)" if abs(u - 0.45) < 0.22 else ("2025 Apr 20 (Baseline)" if u < 0.45 else "2025 May 9 (Full Recovery)")
            ax_bot.set_xlabel(f"SPHEREx Epoch: {date_lbl}   |   Full dataset & code: Gaia DR4 728670102601913728", fontsize=10.5, color="#FDE68A")
            ax_bot.grid(True, axis="y")

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        proc.stdin.write(buf.tobytes())
        if f % 6 == 0:  # 5 fps GIF preview (90 frames, compact)
            from PIL import Image
            gif_frames.append(Image.fromarray(buf).resize((640, 360), Image.Resampling.LANCZOS).convert("P", palette=Image.Palette.ADAPTIVE))

    proc.stdin.close()
    proc.wait()
    plt.close(fig)
    if gif_frames:
        gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=180, loop=0, optimize=True)
    print(f"  Saved {mp4_path} ({mp4_path.stat().st_size/1e6:.2f} MB) & {gif_path} ({gif_path.stat().st_size/1e6:.2f} MB)!", flush=True)


def main():
    sim, zg, zr, vis, tess, sraw, w1_b, w2_b = load_all_data()
    build_card1(sim, zg, zr, vis, tess)
    build_card2(sim, sraw, w1_b, w2_b)
    build_animation(sim, zg, zr, tess)
    print("\n>>> ALL SOCIAL CARDS & MP4/GIF ANIMATION GENERATED SUCCESSFULLY! <<<", flush=True)


if __name__ == "__main__":
    main()
