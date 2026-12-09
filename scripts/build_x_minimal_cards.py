#!/usr/bin/env python3
"""
Ultra-Minimal, Scroll-Stopping X-Friendly Visual Cards (inspired by @fofrAI)
for Gaia DR4 728670102601913728 (AllWISE J102546.80+270316.3).

Outputs (saved in ../media/):
  - x_card1_minimal.png  (1600x900: Visible vs 12um Heat + Clean 11-yr Brightness Blackouts)
  - x_card2_minimal.png  (1600x900: Clean SED + Live SPHEREx Apr 2025 Eclipse + TESS 15% Drop)
"""
import gzip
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

REL = Path(__file__).resolve().parents[1]
ROOT = REL.parents[1]
DATA = REL / "data"
MEDIA = REL / "media"
ADV = ROOT / "results" / "adversarial_referee_728670102601913728"

BG = "#090D16"
PANEL = "#101726"
EDGE = "#223047"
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
    "grid.color": "#1E2A3F",
    "grid.alpha": 0.55,
})


def load_data():
    ep = pd.read_csv(DATA / "gaia_dr4_epoch_phot.csv").dropna(subset=["g_mag", "bp_mag", "rp_mag"]).copy()
    ep["yr"] = 2014.0 + (ep["g_obs_time"] + 55197.0 - 56658.0) / 365.25
    g_base = float(np.percentile(ep["g_mag"], 20))
    ep["pct"] = 100.0 * 10.0 ** (-0.4 * (ep["g_mag"] - g_base))

    ztf = pd.read_csv(DATA / "ztf_lightcurve.csv")
    if "catflags" in ztf.columns:
        ztf = ztf[ztf["catflags"] == 0].copy()
    ztf["yr"] = 2014.0 + (ztf["mjd"] - 56658.0) / 365.25
    zg = ztf[ztf["filtercode"] == "zg"].copy()
    zr = ztf[ztf["filtercode"] == "zr"].copy()
    zg["pct"] = 100.0 * 10.0 ** (-0.4 * (zg["mag"] - float(np.percentile(zg["mag"], 20))))
    zr["pct"] = 100.0 * 10.0 ** (-0.4 * (zr["mag"] - float(np.percentile(zr["mag"], 20))))

    tess = pd.read_csv(DATA / "tess_s48_clean_lc.csv")
    tess["day"] = tess["mjd"] - float(tess["mjd"].min())
    tess["pct"] = 100.0 * tess["norm_flux"]

    sraw = pd.read_csv(DATA / "spherex_dr1_raw.csv")
    return ep, zg, zr, tess, sraw


def build_x_card1(ep, zg, zr):
    fig = plt.figure(figsize=(16.0, 9.0), dpi=120)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.0, 2.25], height_ratios=[1.0, 1.0],
                  left=0.045, right=0.96, top=0.81, bottom=0.11, wspace=0.16, hspace=0.26)

    fig.text(0.045, 0.925, "Gaia DR4 728670102601913728", fontsize=26, fontweight="bold", color=TXT)
    fig.text(0.045, 0.875, "An old Sun-like star · 2,500 light-years away · 2,100 ly above the Milky Way disk",
             fontsize=14, color=MUTED)

    # Top-left: Visible light
    ax_v = fig.add_subplot(gs[0, 0])
    img_s = plt.imread(ADV / "cutout_sdss.jpg")
    ax_v.imshow(img_s)
    h, w = img_s.shape[:2]
    ax_v.plot([w * 0.5 - 12, w * 0.5 - 5], [h * 0.5, h * 0.5], color=CYAN, lw=1.8)
    ax_v.plot([w * 0.5 + 5, w * 0.5 + 12], [h * 0.5, h * 0.5], color=CYAN, lw=1.8)
    ax_v.plot([w * 0.5, w * 0.5], [h * 0.5 - 12, h * 0.5 - 5], color=CYAN, lw=1.8)
    ax_v.plot([w * 0.5, w * 0.5], [h * 0.5 + 5, h * 0.5 + 12], color=CYAN, lw=1.8)
    ax_v.set_xticks([]); ax_v.set_yticks([])
    ax_v.set_title("Visible light  (normal Sun-like star)", fontsize=13, fontweight="bold", color=TXT, pad=8)

    # Bottom-left: 12 um Heat
    ax_h = fig.add_subplot(gs[1, 0])
    with fits.open(ADV / "allwise_w3_cutout.fits") as hd:
        img_w = hd[0].data.astype(float)
        wcs = WCS(hd[0].header)
    xs, ys = wcs.all_world2pix(156.444990, 27.054511, 0)
    med = float(np.nanmedian(img_w))
    mad = float(np.nanmedian(np.abs(img_w - med)) * 1.4826)
    ax_h.imshow(img_w, origin="lower", cmap="inferno", vmin=med - 1.5 * mad, vmax=med + 10.5 * mad)
    ax_h.plot(xs, ys, "+", color=CYAN, ms=16, mew=2.0)
    ax_h.set_xticks([]); ax_h.set_yticks([])
    ax_h.set_title("12 μm infrared heat  (~10× too bright)", fontsize=13, fontweight="bold", color=ORANGE, pad=8)

    # Right (full height): Ultra-clean 11-year brightness timeline
    ax_lc = fig.add_subplot(gs[:, 1])
    ax_lc.axhline(100.0, ls="--", color=MUTED, alpha=0.45, lw=1.2)
    ax_lc.axvspan(2016.25, 2017.05, color=AMBER, alpha=0.14)
    ax_lc.text(2016.65, 106.5, "2016: 200-day\ninfrared dip (~50% dark)", ha="center", va="bottom",
               fontsize=11.5, fontweight="bold", color="#FDE68A")

    ax_lc.scatter(ep["yr"], ep["pct"], s=58, color=CYAN, alpha=0.92, edgecolors="#0B0F1A", lw=0.4, zorder=4, label="ESA Gaia DR4")
    ax_lc.scatter(zg["yr"], zg["pct"], s=52, color=EMERALD, alpha=0.92, edgecolors="#0B0F1A", lw=0.4, zorder=5, label="ZTF (green)")
    ax_lc.scatter(zr["yr"], zr["pct"], s=44, color=ROSE, alpha=0.88, edgecolors="#0B0F1A", lw=0.4, zorder=4, label="ZTF (red)")

    ax_lc.annotate("95% of the star's light blocked\n(April 2019)",
                   xy=(2019.29, 5.4), xytext=(2015.0, 22.0),
                   arrowprops=dict(arrowstyle="->", color=ROSE, lw=2.2),
                   fontsize=14, fontweight="bold", color="#FDA4AF",
                   bbox=dict(boxstyle="round,pad=0.42", fc="#1E101CE6", ec=ROSE, lw=1.3))

    ax_lc.set_xlim(2014.3, 2025.2)
    ax_lc.set_ylim(-5, 118)
    ax_lc.set_xlabel("Year", fontsize=13, fontweight="bold")
    ax_lc.set_ylabel("Star Brightness (%)", fontsize=13.5, fontweight="bold")
    ax_lc.set_title("11 years of chaotic blackouts", fontsize=16, fontweight="bold", color=TXT, loc="left", pad=10)
    ax_lc.tick_params(labelsize=12)
    ax_lc.legend(loc="lower right", ncol=3, fontsize=11.5, framealpha=0.9, facecolor=BG, edgecolor=EDGE)
    ax_lc.grid(True)

    fig.text(0.045, 0.03, "Data: ESA Gaia DR4 · ZTF · NASA AllWISE / NEOWISE · SDSS   |   Nearby field stars stayed flat (<1%)",
             fontsize=11, color=MUTED)
    fig.savefig(MEDIA / "x_card1_minimal.png", dpi=120)
    plt.close(fig)


def build_x_card2(tess, sraw):
    fig = plt.figure(figsize=(16.0, 9.0), dpi=120)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.35, 1.0],
                  left=0.06, right=0.96, top=0.80, bottom=0.13, wspace=0.18)

    fig.text(0.06, 0.925, "Caught mid-eclipse by NASA’s new SPHEREx telescope", fontsize=25, fontweight="bold", color=TXT)
    fig.text(0.06, 0.875, "April 25, 2025: red light dropped 80% while infrared dropped 47% — dense micron-sized dust, not a solid wall",
             fontsize=13.5, color=MUTED)

    # Left: Super clean SED + Live SPHEREx dip
    ax_s = fig.add_subplot(gs[0, 0])
    sc = sraw[~((sraw["mjd"] >= 60789.0) & (sraw["mjd"] <= 60793.0))].copy()
    edges = np.geomspace(0.74, 5.05, 44)
    sx_l, sx_f = [], []
    for i in range(len(edges) - 1):
        s = sc[(sc["lam_um"] >= edges[i]) & (sc["lam_um"] < edges[i + 1])]
        if len(s) > 0:
            sx_l.append(float(s["lam_um"].mean()))
            sx_f.append(float(s["flux_mjy"].median()))

    l_obs = np.array([0.504, 0.622, 0.773, 1.235, 1.662, 2.159, 3.353, 4.603, 11.56])
    f_obs = np.array([
        3374e3 * 10 ** (-0.4 * 15.145), 3229e3 * 10 ** (-0.4 * 14.765), 2555e3 * 10 ** (-0.4 * 14.187),
        1594e3 * 10 ** (-0.4 * 13.601), 1024e3 * 10 ** (-0.4 * 13.215), 666.7e3 * 10 ** (-0.4 * 13.111),
        309.54e3 * 10 ** (-0.4 * 13.000), 171.79e3 * 10 ** (-0.4 * 12.805), 31.67e3 * 10 ** (-0.4 * 10.855),
    ])

    lg = np.geomspace(0.42, 24.0, 260)
    def b_norm(l, T):
        x = 14387.77 / (l * T)
        return (1.0 / ((l ** 3) * (T ** 4))) / (np.exp(np.clip(x, 1e-4, 500.0)) - 1.0)
    scale = (f_obs[3] / b_norm(1.235, 5348.0)) * 1.02
    f_star = scale * b_norm(lg, 5348.0)
    f_dust = scale * 0.0138 * b_norm(lg, 385.0)

    ax_s.loglog(lg, f_star, "--", color=MUTED, lw=2.0, label="Normal Sun-like star")
    ax_s.loglog(lg, f_star + f_dust, "-", color=EMERALD, lw=2.8, label="Star + warm dust (~110 °C, Mercury-distance)")
    ax_s.fill_between(lg, f_star, f_star + f_dust, where=(lg > 3.2), color=EMERALD, alpha=0.16)
    ax_s.loglog(sx_l, sx_f, "-o", ms=5.0, lw=2.0, color=CYAN, zorder=4, label="NASA SPHEREx (normal)")
    ax_s.loglog([11.56], [f_obs[-1]], "s", ms=11, color=ROSE, mec="white", mew=1.1, zorder=6)

    dip = sraw[(sraw["mjd"] >= 60790.0) & (sraw["mjd"] <= 60791.0)].sort_values("lam_um")
    ax_s.loglog(dip["lam_um"], dip["flux_mjy"], "D", ms=12.5, color=AMBER, mec="white", mew=1.3, zorder=7,
                label="NASA SPHEREx LIVE eclipse (Apr 25, 2025)")

    ax_s.annotate("", xy=(0.809, 1.15), xytext=(0.809, 5.15), arrowprops=dict(arrowstyle="->", color=AMBER, lw=2.8))
    ax_s.text(0.86, 2.25, "−80%\nred light", fontsize=13.5, fontweight="bold", color="#FDE68A")
    ax_s.annotate("", xy=(2.654, 1.48), xytext=(2.654, 2.48), arrowprops=dict(arrowstyle="->", color=AMBER, lw=2.8))
    ax_s.annotate("−47% infrared\n(dust lets IR through)", xy=(2.654, 1.32), xytext=(1.35, 0.68),
                  arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.8),
                  fontsize=12, fontweight="bold", color="#FDE68A",
                  bbox=dict(boxstyle="round,pad=0.32", fc="#1F1608EE", ec=AMBER, lw=1.0))

    ax_s.annotate("~10× brighter\nat 12 μm heat\n(~1.4% of starlight)",
                  xy=(11.56, 1.44), xytext=(5.2, 4.1),
                  arrowprops=dict(arrowstyle="->", color=EMERALD, lw=2.2),
                  fontsize=13, fontweight="bold", color="#A7F3D0",
                  bbox=dict(boxstyle="round,pad=0.38", fc="#0D221BEE", ec=EMERALD, lw=1.2))

    ax_s.set_xlim(0.45, 23.0)
    ax_s.set_ylim(0.22, 9.2)
    ax_s.set_xlabel("Wavelength (μm)  —  Visible → Infrared Heat", fontsize=13, fontweight="bold")
    ax_s.set_ylabel("Brightness  Fν (mJy)", fontsize=13, fontweight="bold")
    ax_s.set_title("Light & Heat Spectrum", fontsize=15.5, fontweight="bold", color=TXT, loc="left", pad=10)
    ax_s.tick_params(labelsize=11.5)
    ax_s.legend(loc="lower left", fontsize=10.8, framealpha=0.92, facecolor=BG, edgecolor=EDGE)
    ax_s.grid(True, which="both")

    # Right: Super clean TESS 27-day continuous zoom
    ax_t = fig.add_subplot(gs[0, 1])
    ax_t.axhline(100.0, ls="--", color=MUTED, alpha=0.45, lw=1.2)
    ax_t.axvspan(19.3, 26.8, color=VIOLET, alpha=0.14)
    ax_t.plot(tess["day"], tess["pct"], ".", ms=3.5, color=VIOLET, alpha=0.88)
    ax_t.annotate("18 flat days...\nthen a sudden\n15% drop +\nclumpy tail",
                  xy=(20.2, 85.2), xytext=(3.0, 86.0),
                  arrowprops=dict(arrowstyle="->", color=VIOLET, lw=2.2),
                  fontsize=13.5, fontweight="bold", color="#DDD6FE",
                  bbox=dict(boxstyle="round,pad=0.4", fc="#171329EE", ec=VIOLET, lw=1.2))
    ax_t.set_xlim(-0.5, float(tess["day"].max()) + 0.5)
    ax_t.set_ylim(82, 105.5)
    ax_t.set_xlabel("Days (NASA TESS continuous view, Feb 2022)", fontsize=12.5, fontweight="bold")
    ax_t.set_ylabel("Star Brightness (%)", fontsize=13, fontweight="bold")
    ax_t.set_title("Close-up of a single transit", fontsize=15.5, fontweight="bold", color=VIOLET, loc="left", pad=10)
    ax_t.tick_params(labelsize=11.5)
    ax_t.grid(True)

    fig.text(0.06, 0.03, "Verified against control stars in the exact same NASA SPHEREx frames (99–103%)  ·  0 neighboring stars within 63″ in Gaia",
             fontsize=11, color=MUTED)
    fig.savefig(MEDIA / "x_card2_minimal.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    ep, zg, zr, tess, sraw = load_data()
    build_x_card1(ep, zg, zr)
    build_x_card2(tess, sraw)
    print("Generated x_card1_minimal.png & x_card2_minimal.png!", flush=True)
