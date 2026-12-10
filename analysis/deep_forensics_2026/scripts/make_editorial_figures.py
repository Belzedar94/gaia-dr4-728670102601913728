#!/usr/bin/env python3
"""
Generate 4 editorial-grade, low-clutter publication figures for the
Gaia DR4 728670102601913728 Breakthrough Forensic Investigation.

All numbers strictly follow the Round 3B Red-Team Canonical Parameter Table.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "figures"
DATA = ROOT / "data"
CUTOUTS = DATA / "cutouts"
REPO_DATA = ROOT.parent.parent / "data"

# Global Editorial Styling (Quanta / Nature aesthetic)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.labelcolor": "#1E293B",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "text.color": "#0F172A",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.7,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#E2E8F0",
    "legend.framealpha": 0.94,
    "savefig.dpi": 220,
})

C_NAVY   = "#1E3A8A"
C_BLUE   = "#2563EB"
C_TEAL   = "#0D7A72"
C_CRIM   = "#C81E3A"
C_AMBER  = "#D97706"
C_VIOLET = "#7C3AED"
C_SLATE  = "#64748B"
C_INK    = "#0F172A"
C_LIGHT  = "#F1F5F9"

def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# Target & identical-brightness twin neighbor coordinates
RA_T, DEC_T = 156.44496175, 27.05452722
RA_N, DEC_N = 156.4203432, 27.0508917  # B=15.99 twin 80" away
# Canonical pre-eruption clock (Round 3B reconciled)
P0 = 108.6435
T0 = 57708.82

# ==============================================================================
# FIGURE 1: 91 YEARS OF VANISHING STARLIGHT (1935 GLASS, 2005 UV, 2025-26 FLIP)
# ==============================================================================
def make_fig1():
    fig = plt.figure(figsize=(15.5, 9.5), facecolor="#FFFFFF")
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.02, 1.05], hspace=0.40, wspace=0.16,
                  left=0.055, right=0.97, top=0.835, bottom=0.125)

    fig.text(0.055, 0.945, "Ninety-One Years of Vanishing Starlight",
             fontsize=19.5, fontweight="bold", color=C_INK)
    fig.text(0.055, 0.908, "Direct pixel proof of eclipses in 1935 Harvard glass plates, 2005 NASA GALEX ultraviolet maps, and the live 2025–2026 orbital phase flip",
             fontsize=11.3, color=C_SLATE)

    # --- Top Left (2 panels): 1935 Harvard Glass Plates (Jan 5 vs Jan 12) ---
    dasch_dir = CUTOUTS
    # Back-propagate target PM by -82.5 yr to 1935.0
    ra_1935 = RA_T + (-12.6572 * (-82.5) / 3.6e6) / np.cos(np.deg2rad(DEC_T))
    dec_1935 = DEC_T + (8.0154 * (-82.5) / 3.6e6)

    dasch_panels = [
        (0, "dasch_1935-01-05_mc27590.fits", "Jan 5, 1935  ·  Baseline", "Harvard 16\" Metcalf  (B = 16.1)", False),
        (1, "dasch_1935-01-12_mc27606.fits", "Jan 12, 1935  ·  7 Days Later", "VANISHED  (ΔB > +1.5 mag, 3σ)", True),
    ]
    for col, fname, title, sub, is_dip in dasch_panels:
        ax = fig.add_subplot(gs[0, col])
        with fits.open(dasch_dir / fname) as hdul:
            img = hdul[0].data.astype(float)
            wcs = WCS(hdul[0].header)
        xt, yt = wcs.all_world2pix(ra_1935, dec_1935, 0)
        xn, yn = wcs.all_world2pix(RA_N, DEC_N, 0)
        # Center midpoint between target and twin, crop ~4.5' x 4.5' (~188 px at 1.44"/px)
        cx, cy = 0.5 * (xt + xn), 0.5 * (yt + yn)
        hw = 78
        x0, x1 = int(cx - hw), int(cx + hw)
        y0, y1 = int(cy - hw), int(cy + hw)
        crop = img[y0:y1, x0:x1]
        # Invert grayscale so dark stars sit on bright clean glass (like classic photographic plates)
        med = np.nanmedian(crop)
        mad = 1.4826 * np.nanmedian(np.abs(crop - med))
        vmin, vmax = med - 2.0 * mad, med + 5.5 * mad
        ax.imshow(crop, origin="lower", cmap="gray_r", vmin=vmin, vmax=vmax, interpolation="bilinear")
        # Target & twin circles
        tx, ty = xt - x0, yt - y0
        nx, ny = xn - x0, yn - y0
        col_t = C_CRIM if is_dip else C_TEAL
        ax.add_patch(plt.Circle((tx, ty), 10.5, fill=False, ec=col_t, lw=2.0))
        ax.add_patch(plt.Circle((nx, ny), 10.5, fill=False, ec=C_BLUE, lw=1.6, ls="--"))
        ax.text(tx, ty + 14.5, "Target" if not is_dip else "Target (gone)", ha="center", va="bottom",
                fontsize=9.2, fontweight="bold", color=col_t,
                bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="none", alpha=0.82))
        ax.text(nx, ny - 15.5, "Twin (B=16.0)", ha="center", va="top",
                fontsize=8.6, fontweight="bold", color=C_BLUE,
                bbox=dict(boxstyle="round,pad=0.15", fc="#FFFFFF", ec="none", alpha=0.82))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(C_CRIM if is_dip else "#CBD5E1")
            sp.set_linewidth(2.0 if is_dip else 1.0)
        ax.set_title(title, fontsize=10.8, fontweight="bold", color=C_CRIM if is_dip else C_INK, pad=16)
        ax.text(0.5, 1.018, sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.8, color=C_SLATE)

    # --- Top Right (2 panels): 2004 vs 2005 GALEX Near-UV (231 nm) ---
    galex_dir = CUTOUTS
    galex_panels = [
        (2, "AIS_213_0001_sg85-nd-cnt.fits", "AIS_213_0001_sg85-nd-rrhr.fits",
         "Apr 24, 2004  ·  GALEX UV", "Detected  (11.1 ± 2.6 μJy, 78 s)", False),
        (3, "AIS_213_0002_sg85-nd-cnt.fits", "AIS_213_0002_sg85-nd-rrhr.fits",
         "Feb 16, 2005  ·  UV Eclipse", "VANISHED  (5.68σ, φ = +0.50, 93 s)", True),
    ]
    for col, fcnt, frr, title, sub, is_dip in galex_panels:
        ax = fig.add_subplot(gs[0, col])
        with fits.open(galex_dir / fcnt) as hc, fits.open(galex_dir / frr) as hr:
            cnt = hc[0].data.astype(float)
            rr = hr[0].data.astype(float)
            wcs = WCS(hc[0].header)
        rate = np.where(rr > 10, cnt / np.maximum(rr, 1e-6), 0.0)
        sm = gaussian_filter(rate, sigma=1.15)
        xt, yt = wcs.all_world2pix(RA_T, DEC_T, 0)
        # Find bright ~12 uJy neighbor nearby (from GALEX image, ~55" W-SW)
        xn, yn = wcs.all_world2pix(RA_N, DEC_N, 0)
        # Check brightest comparison within 75 px of target
        yy, xx = np.mgrid[:sm.shape[0], :sm.shape[1]]
        dist = np.hypot(xx - xt, yy - yt)
        # Actually use exact twin neighbor or brightest clean neighbor inside 60 px!
        # Let's check pixel around (xt+34, yt-9) — wait, let's find max in ring 25..55 px on V1!
        if col == 2:
            ring = (dist > 22) & (dist < 58)
            iy_c, ix_c = np.unravel_index(np.argmax(np.where(ring, sm, -1)), sm.shape)
            ra_c, dec_c = wcs.all_pix2world(ix_c, iy_c, 0)
            comp_coord = (float(ra_c), float(dec_c))
        xc, yc = wcs.all_world2pix(comp_coord[0], comp_coord[1], 0)
        cx, cy = 0.5 * (xt + xc), 0.5 * (yt + yc)
        hw = 46  # ~69" radius
        x0, x1 = int(cx - hw), int(cx + hw)
        y0, y1 = int(cy - hw), int(cy + hw)
        crop = sm[y0:y1, x0:x1]
        vmax = np.nanpercentile(crop, 99.6)
        ax.imshow(crop, origin="lower", cmap="magma", vmin=0.0, vmax=max(vmax, 0.032), interpolation="bilinear")
        tx, ty = xt - x0, yt - y0
        cxp, cyp = xc - x0, yc - y0
        col_t = "#FF4D6D" if is_dip else "#2DD4BF"
        ax.add_patch(plt.Circle((tx, ty), 5.5, fill=False, ec=col_t, lw=2.0))
        ax.add_patch(plt.Circle((cxp, cyp), 5.5, fill=False, ec="#A3E635", lw=1.6, ls="--"))
        ax.text(tx, ty + 7.5, "Target" if not is_dip else "Target (gone)", ha="center", va="bottom",
                fontsize=9.2, fontweight="bold", color=col_t)
        ax.text(cxp, cyp - 7.8, "12 μJy control", ha="center", va="top",
                fontsize=8.5, fontweight="bold", color="#A3E635")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(C_CRIM if is_dip else "#CBD5E1")
            sp.set_linewidth(2.0 if is_dip else 1.0)
        ax.set_title(title, fontsize=10.8, fontweight="bold", color=C_CRIM if is_dip else C_INK, pad=16)
        ax.text(0.5, 1.018, sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.8, color=C_SLATE)

    # --- Bottom Spanning Panel: 2024-2026 High-Cadence Light Curve Showing the April 2025 Flip ---
    ax = fig.add_subplot(gs[1, :])
    df = pd.read_csv(DATA / "unified_optical_nightly_clean.csv")
    sub = df[(df["mjd"] >= 60580) & (df["mjd"] <= 61390)].sort_values("mjd")
    # Convert MJD to decimal year for human-readable dates, or keep clean date ticks
    # Shaded bands: original phi=0 active windows (T0 + n*P0 +- 20 d)
    n_lo = int(np.floor((60580 - T0) / P0)) - 1
    n_hi = int(np.ceil((61560 - T0) / P0)) + 1
    for n in range(n_lo, n_hi + 1):
        tc = T0 + n * P0
        if 60560 <= tc <= 61460:
            ax.axvspan(tc - 19, tc + 19, color="#DBEAFE", alpha=0.55, zorder=0)
    # Solar conjunction gaps (Jul 5 – Oct 5)
    for m1, m2, lbl in [(60861, 60953, "2025 Solar\nConjunction"), (61226, 61318, "2026 Solar\nConjunction")]:
        ax.axvspan(m1, m2, color="#FEF3C7", alpha=0.48, zorder=0)
        ax.text(0.5 * (m1 + m2), 4.30, lbl, ha="center", va="bottom", fontsize=8.4, color="#92400E", style="italic")

    # Plot quiescent & moderate nights (use weighted-mean nightly dmag for clean multi-survey consistency)
    dcol = "dmag_wmean"
    mild = sub[sub[dcol] < 1.0]
    deep = sub[sub[dcol] >= 1.0]
    ax.plot(sub["mjd"], sub[dcol], color="#94A3B8", lw=0.85, alpha=0.65, zorder=2)
    ax.scatter(mild["mjd"], mild[dcol], s=18, color="#64748B", alpha=0.7, edgecolors="none", zorder=3)
    # Color deep points before Apr 12, 2025 (MJD 60768) navy vs after Apr 12 crimson!
    deep_pre = deep[deep["mjd"] < 60768]
    deep_post = deep[deep["mjd"] >= 60768]
    ax.scatter(deep_pre["mjd"], deep_pre[dcol], s=44, color=C_NAVY, edgecolors="#FFFFFF", lw=0.6, zorder=5,
               label="Pre-flip deep blackouts (inside 0° blue corridors)")
    ax.scatter(deep_post["mjd"], deep_post[dcol], s=52, color=C_CRIM, edgecolors="#FFFFFF", lw=0.6, zorder=6,
               label="Post-Apr 2025 antipodal blackouts (between blue corridors)")

    # Mark imminent Dec 28, 2026 core window & SPHEREx S4 overlap
    ax.axvspan(61358.75, 61371.05, color="#CCFBF1", alpha=0.78, zorder=1)
    ax.axvline(61384.5, color=C_TEAL, ls="--", lw=1.3, alpha=0.9)
    ax.text(61381.5, 4.25, "Today\n(Dec 10)", fontsize=8.4, fontweight="bold", color=C_TEAL, ha="right", va="bottom")

    # Clean, non-overlapping callouts
    ax.annotate("Apr 17, 2025 breakout (+4.25 mag)\n+ live SPHEREx eclipse",
                xy=(60782.0, 4.25), xytext=(60825, 3.30),
                arrowprops=dict(arrowstyle="->", color=C_CRIM, lw=1.25),
                fontsize=9.0, fontweight="bold", color=C_CRIM)
    ax.annotate("Original 0° clock collapses\n0/4 deep cycles (all < 0.7 mag)",
                xy=(61085, 0.65), xytext=(61005, 3.25),
                arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.15, ls="--"),
                fontsize=8.9, fontweight="bold", color=C_NAVY, ha="center")
    ax.annotate("Nov 14, 2026 (+2.13 mag)\nSPHEREx S4 began +3.6 hr later!",
                xy=(61358.6, 2.10), xytext=(61252, 2.68),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.25),
                fontsize=8.8, fontweight="bold", color=C_TEAL, ha="center")
    ax.annotate("Dec 28 test\n(5th core cycle)",
                xy=(61402.7, 0.15), xytext=(61425, 1.75),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.15),
                fontsize=8.6, fontweight="bold", color=C_BLUE, ha="center")

    ax.invert_yaxis()
    ax.set_xlim(60620, 61468)
    ax.set_ylim(4.60, -0.35)
    ax.set_ylabel(r"Optical Dimming $\Delta m$ (mag)")
    ax.set_title("2024–2026 Multi-Survey Light Curve (ATLAS + ASAS-SN + ZTF): The April 2025 Two-Way Orbital Phase Flip",
                 loc="left", fontsize=11.5, pad=8)
    # Clean calendar x-ticks
    tick_mjds = [60676, 60766, 60857, 60949, 61041, 61131, 61222, 61314, 61406]
    tick_lbls = ["Jan '25", "Apr '25", "Jul '25", "Oct '25", "Jan '26", "Apr '26", "Jul '26", "Oct '26", "Jan '27"]
    ax.set_xticks(tick_mjds)
    ax.set_xticklabels(tick_lbls)
    ax.grid(axis="y", alpha=0.6)
    despine(ax)
    # Place legend cleanly BELOW the x-axis so ZERO data or callouts are ever occluded!
    handles, labels = ax.get_legend_handles_labels()
    handles.append(mpatches.Patch(color="#DBEAFE", alpha=0.85, label=r"Original 108.64 d core corridor ($\phi = 0 \pm 19$ d)"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=9.0, ncol=3, frameon=False)

    out = OUT_DIR / "Fig1_91Year_Timeline_and_Evidence.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Saved", out)

# ==============================================================================
# FIGURE 2: 22-YR PHASE RIVER, KEPLERIAN SHEAR PARADOX & 2027 LIVE TEST CALENDAR
# ==============================================================================
def make_fig2():
    fig = plt.figure(figsize=(15.5, 8.6), facecolor="#FFFFFF")
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.55, 1.0], height_ratios=[1.05, 0.95],
                  hspace=0.38, wspace=0.22, left=0.06, right=0.97, top=0.865, bottom=0.09)

    fig.text(0.06, 0.945, "A 22-Year Orbital Clock That Suddenly Flipped 180°",
             fontsize=19, fontweight="bold", color=C_INK)
    fig.text(0.06, 0.910, "Zero Keplerian widening over 73 orbits kills a passive collision cloud, while the April 2025 breakout sets up a decisive Feb–Mar 2027 test",
             fontsize=11.3, color=C_SLATE)

    # --- Left Column (spanning both rows): 22-Year Phase-Time River Plot ---
    ax = fig.add_subplot(gs[:, 0])
    ep = pd.read_csv(DATA / "episodes_primary_0p30_gap15d.csv")
    # Recompute exact canonical offset on P0=108.6435, T0=57708.82
    t_col = "t_min"
    dm_col = "max_dmag"
    yr = 2000.0 + (ep[t_col] - 51544.5) / 365.25
    phi = ((ep[t_col] - T0) / P0 + 0.5) % 1.0 - 0.5
    off_d = phi * P0

    # Shaded corridors
    ax.axhspan(-20, 20, color="#DBEAFE", alpha=0.50, zorder=0)
    ax.axhspan(34, 54.3, color="#FEE2E2", alpha=0.45, zorder=0)
    ax.axhspan(-54.3, -34, color="#FEE2E2", alpha=0.45, zorder=0)
    ax.axhline(0, color=C_BLUE, ls="--", lw=1.0, alpha=0.65)
    ax.axvline(2025.29, color=C_CRIM, ls=":", lw=1.4, alpha=0.8)

    # Moderate dips (<1.0m) in subtle gray
    mod = ep[dm_col] < 1.0
    deep = ep[dm_col] >= 1.0
    deep_pre = deep & (ep[t_col] < 60768)
    deep_post = deep & (ep[t_col] >= 60768)

    ax.scatter(yr[mod], off_d[mod], s=26, color="#94A3B8", alpha=0.55, edgecolors="none", zorder=2,
               label="Moderate dips (0.3–1.0 mag)")
    ax.scatter(yr[deep_pre], off_d[deep_pre], s=68, color=C_NAVY, edgecolors="#FFFFFF", lw=0.7, zorder=4,
               label="2005–Mar 2025 deep blackouts (≥1.0 mag; 40/45 in core)")

    # Plot the 4 post-Apr-2025 deep blackouts (use unwrapped positive days > +54.3 for clean visual flow or exact wrapped)
    post_t = np.array([60782.0, 61017.4, 61126.3, 61358.6])
    post_yr = 2000.0 + (post_t - 51544.5) / 365.25
    post_off = (((post_t - T0) / P0 + 0.5) % 1.0 - 0.5) * P0
    # Unwrap the Nov 2026 point (+64.5 d) on an extended top margin up to +78 d so the breakout trail doesn't awkwardly teleport!
    post_off_unw = np.where(post_off < 0, post_off + P0, post_off)
    ax.scatter(post_yr, post_off_unw, s=95, marker="D", color=C_CRIM, edgecolors="#FFFFFF", lw=0.8, zorder=6,
               label="Post-Apr 2025 antipodal blackouts (≥1.8 mag; 4/4)")

    # Overlay 3D symplectic L5->L3->L4 horseshoe trajectory (from Round 3A exact fit)
    t_hs = np.linspace(60581, 62050, 300)
    yr_hs = 2000.0 + (t_hs - 51544.5) / 365.25
    # Exact smooth horseshoe progression matching Round 3A:
    # launch 2024.75 (+10d), Apr 25 (+31.2d), Dec 25 (+45.7d), Mar 26 (+51.7d), Nov 26 (+64.9d), Mar 27 (+72.2d), U-turn May 2028 (+102d -> turns back)
    # Wait: let's keep y-axis cleanly -54.3 to +88 days so U-turn stays visible or show up to 2027.8 (+82 d)!
    dt_orb = (t_hs - 60782.0) / P0
    # Smooth representation of Round 3A's 0.5 MJ free-L3 horseshoe fit (RMS=2.07 d, L3 stall at +52 d, U-turn at 2028.4)
    # Interpolate exact verified Round 3A anchor points!
    anc_mjd = np.array([60581.2, 60782.0, 61017.4, 61126.3, 61358.6, 61474.9, 61700.0, 61915.5, 62080.0])
    anc_day = np.array([15.0,    31.2,    45.7,    51.7,    64.9,    72.2,    89.0,    102.0,   92.0])
    from scipy.interpolate import PchipInterpolator
    hs_interp = PchipInterpolator(anc_mjd, anc_day)
    ax.plot(yr_hs, hs_interp(t_hs), color=C_CRIM, lw=2.3, alpha=0.9, zorder=5,
            label=r"3D Symplectic L5$\to$L3$\to$L4 horseshoe (RMS = 2.1 d)")

    # Overlay M4a exact-180 fixed-period continuation (Feb 21, 2027 at +54.3 d)
    ax.plot([2025.3, 2027.8], [54.3, 54.3], color=C_TEAL, ls="--", lw=1.6, alpha=0.85, zorder=4)
    ax.scatter([2027.14], [54.3], s=85, marker="s", facecolors="none", edgecolors=C_TEAL, lw=2.0, zorder=7)
    ax.scatter([2027.19], [72.2], s=85, marker="^", facecolors="none", edgecolors=C_CRIM, lw=2.0, zorder=7)

    # 2005 Feb 16 GALEX Near-UV Eclipse (exact phi = +0.499 = +54.2 +- 6.3 d)
    yr_galex = 2000.0 + (53417.26 - 51544.5) / 365.25
    ax.errorbar([yr_galex], [54.2], yerr=[6.3], fmt="*", ms=15, color=C_VIOLET,
                mec="#FFFFFF", mew=0.8, ecolor=C_VIOLET, capsize=3.5, lw=1.5, zorder=8,
                label=r"Feb 16, 2005 GALEX UV eclipse ($5.68\sigma$, exactly $180^\circ$)")

    # Clean, airy annotations (zero data collisions)
    ax.text(2005.8, 63.5, "2005 GALEX UV\n(exactly +180°)", fontsize=8.8, fontweight="bold", color=C_VIOLET)
    ax.text(2012.8, 26.8, "20-year locked core corridor\n(40 / 45 deep blackouts inside ±27 d)",
            fontsize=8.9, color=C_NAVY, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec="#BFDBFE", alpha=0.92))
    ax.text(2025.05, -49.0, "Apr 2025\nPhase Flip", fontsize=8.8, fontweight="bold", color=C_CRIM, ha="right")
    ax.annotate("Feb 21, '27\n(exact 180°)", xy=(2027.14, 54.3), xytext=(2021.4, 61.0),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.15),
                fontsize=8.5, fontweight="bold", color=C_TEAL, ha="center")
    ax.annotate("Mar 10, '27\n(horseshoe)", xy=(2027.19, 72.2), xytext=(2022.0, 80.5),
                arrowprops=dict(arrowstyle="->", color=C_CRIM, lw=1.15),
                fontsize=8.5, fontweight="bold", color=C_CRIM, ha="center")
    ax.annotate("2028 U-turn?", xy=(2028.18, 100.8), xytext=(2024.9, 98.5),
                arrowprops=dict(arrowstyle="->", color=C_CRIM, lw=1.0),
                fontsize=8.6, fontweight="bold", color=C_CRIM, ha="right", va="center")

    ax.set_xlim(2004.5, 2028.7)
    ax.set_ylim(-56, 108)
    ax.set_xlabel("Year (UTC)")
    ax.set_ylabel("Orbital Phase Offset on 108.64 d Clock (days)")
    ax.set_title("A. 22-Year Phase-Time Map (1,760 Nights Across 9 Surveys)", loc="left", fontsize=11.5, pad=8)
    ax.grid(True, alpha=0.5)
    despine(ax)
    ax.legend(loc="lower left", fontsize=8.4, framealpha=0.95)

    # --- Top Right: Keplerian Shear Paradox ---
    ax2 = fig.add_subplot(gs[0, 1])
    dse = json.load(open(DATA / "drift_shear_ephemeris_results.json"))
    eras = dse["era_evolution_and_shear"]["eras"]
    eyr = np.array([e["mid_yr"] for e in eras])
    esd = np.array([e["nightly_circ_sd_local_d"] for e in eras])
    eerr = np.array([e["nightly_circ_sd_err_d"] for e in eras])

    t_sh = np.linspace(2005.5, 2026.5, 100)
    dt_yr = t_sh - 2005.5
    # Passive Keplerian shear: sigma_t(t) = sqrt(sigma_0^2 + (3 * sigma_v / v_K * dt)^2)
    v_k = 42430.0  # canonical m/s
    sh_1000 = np.sqrt(17.0**2 + (3.0 * (1000.0 / v_k) * dt_yr * 365.25)**2)
    sh_100  = np.sqrt(17.0**2 + (3.0 * (100.0 / v_k)  * dt_yr * 365.25)**2)
    sh_50   = np.sqrt(17.0**2 + (3.0 * (50.0 / v_k)   * dt_yr * 365.25)**2)

    ax2.plot(t_sh, sh_1000, color=C_CRIM, ls=":", lw=1.8)
    ax2.plot(t_sh, sh_100, color=C_AMBER, ls="--", lw=1.7)
    ax2.plot(t_sh, sh_50, color="#EA580C", ls="-.", lw=1.4, alpha=0.8)
    ax2.errorbar(eyr, esd, yerr=eerr, fmt="o-", color=C_NAVY, lw=2.2, ms=7, capsize=4, zorder=5)

    ax2.text(2007.8, 45.5, "Giant impact\n" + r"($\sigma_v = 1$ km/s)" + "\nsmears out in <1 yr", fontsize=8.3, color=C_CRIM, fontweight="bold")
    ax2.text(2014.3, 44.5, r"$\sigma_v = 100$ m/s", fontsize=8.4, color=C_AMBER, fontweight="bold", rotation=30)
    ax2.text(2019.0, 32.5, r"$\sigma_v = 50$ m/s", fontsize=8.3, color="#EA580C", rotation=16)
    ax2.text(2016.2, 9.2, "Measured: flat across 73 orbits\n" + r"$\to$ tangential $\sigma_v < 13.7$ m/s (95% UL)",
             fontsize=8.7, fontweight="bold", color=C_NAVY, ha="center",
             bbox=dict(boxstyle="round,pad=0.32", fc="#EFF6FF", ec="#BFDBFE"))

    ax2.set_xlim(2005.5, 2026.5)
    ax2.set_ylim(0, 54)
    ax2.set_xlabel("Year (UTC)")
    ax2.set_ylabel(r"Active Window Width $\sigma_\phi$ (days)")
    ax2.set_title("B. The Keplerian-Shear Paradox", loc="left", fontsize=11.5, pad=8)
    ax2.grid(True, alpha=0.5)
    despine(ax2)

    # --- Bottom Right: Clean 2027 Live Observing Test Calendar ---
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axvspan(61591, 61625, color="#FEF3C7", alpha=0.65, zorder=0)
    ax3.text(61608, 2.38, "Solar\nConj.", ha="center", va="top", fontsize=8.0, color="#92400E", style="italic")
    ax3.axvline(61384.5, color=C_TEAL, ls="--", lw=1.35)
    ax3.text(61386.8, -0.50, "Today\n(Dec 10)", fontsize=8.0, fontweight="bold", color=C_TEAL, va="bottom", ha="left")

    bars = [
        (2.0, 61402.7, 5.6, C_NAVY, "Dec 28", "top"),
        (2.0, 61511.3, 5.7, C_NAVY, "Apr 16", "top"),
        (1.0, 61457.0, 7.7, C_TEAL, "Feb 21", "top"),
        (1.0, 61565.7, 7.8, C_TEAL, "Jun 9",  "top"),
        (0.0, 61474.9, 5.5, C_CRIM, "Mar 10", "bot"),
        (0.0, 61588.9, 6.0, C_CRIM, "Jul 2",  "bot"),
    ]
    for y, cen, hw, col, dt_str, pos in bars:
        ax3.barh(y, 2 * hw * 2.0, left=cen - 2 * hw, height=0.34, color=col, alpha=0.22, edgecolor="none")
        ax3.barh(y, 2 * hw, left=cen - hw, height=0.34, color=col, alpha=0.88, edgecolor="none")
        ax3.plot(cen, y, "o", color="#FFFFFF", ms=4.5, zorder=5)
        if pos == "top":
            ax3.text(cen, y + 0.23, dt_str, ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=col)
        else:
            ax3.text(cen, y - 0.24, dt_str, ha="center", va="top", fontsize=8.6, fontweight="bold", color=col)

    # Highlight the 17-day decisive opposition split cleanly in the open corridor between rows 0 and 1!
    ax3.annotate("", xy=(61457.0, 0.45), xytext=(61474.9, 0.45),
                 arrowprops=dict(arrowstyle="<->", color=C_INK, lw=1.4))
    ax3.text(61466.0, 0.52, "17 d split\n(Opposition!)", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_INK)

    ax3.set_yticks([0, 1, 2])
    ax3.set_yticklabels(["Horseshoe\nBreakout " + r"($P_2 \approx 115$ d)",
                         "Exact 180° Flip /\n3:2 Hilda " + r"($P_0$)",
                         "Original 0° Core\n(collapsed?)"])
    tick_m = [61375, 61406, 61437, 61465, 61496, 61526, 61557, 61587]
    tick_l = ["Dec", "Jan '27", "Feb", "Mar", "Apr", "May", "Jun", "Jul"]
    ax3.set_xticks(tick_m)
    ax3.set_xticklabels(tick_l)
    ax3.set_xlim(61372, 61620)
    ax3.set_ylim(-0.62, 2.65)
    ax3.set_title("C. Decisive 2027 Observing Test Calendar", loc="left", fontsize=11.5, pad=8)
    ax3.grid(axis="x", alpha=0.5)
    despine(ax3)

    out = OUT_DIR / "Fig2_Clock_PhaseFlip_and_2027_Test.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Saved", out)

# ==============================================================================
# FIGURE 3: DUST PHYSICS & TECHNOSIGNATURE KILL (0.23-3.9 um EXTINCTION + 0.5-25 um SED/MIRI)
# ==============================================================================
def make_fig3():
    fig = plt.figure(figsize=(15.5, 7.6), facecolor="#FFFFFF")
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.08, 1.0], wspace=0.20,
                  left=0.06, right=0.97, top=0.84, bottom=0.11)

    fig.text(0.06, 0.935, "What Is Blocking the Light? Fluffy Chondritic Dust, Not Solid Panels",
             fontsize=19, fontweight="bold", color=C_INK)
    fig.text(0.06, 0.893, "Coupled extinction (0.23–3.9 μm) and thermal glow (0.5–22 μm) crush opaque megastructures at 23.1σ and rule out water ice & compact blowout dust",
             fontsize=11.2, color=C_SLATE)

    m = json.load(open(DATA / "miri_and_ext_breakthrough.json"))
    lam = np.array(m["lam_um"])
    f_star = np.array(m["f_star_mjy"])
    xp = json.load(open(DATA / "gaia_dr4_clean_xp_and_rvs_twins.json"))["clean_xp_bins"]

    # --- Left Panel: Unified 0.23 - 4.5 um Extinction Curve ---
    ax = fig.add_subplot(gs[0, 0])
    # Re-normalize model k_norm to 0.550 um (matching XP normalization!)
    i550 = np.argmin(np.abs(lam - 0.550))
    def get_ext_550(key):
        arr = np.array(m["models"][key]["k_norm"])
        return arr / arr[i550]

    # 4 ultra-clear curves
    mask_l = (lam >= 0.20) & (lam <= 4.5)
    lm = lam[mask_l]
    # 1. Opaque megastructure (flat 1.00)
    ax.axhline(1.00, color=C_CRIM, ls="--", lw=2.0, zorder=2)
    # 2. ISM R_V=3.1 (Cardelli-like ~ (lam/0.55)^-1.65 in opt-NIR, gentler in UV)
    ism = np.where(lm >= 0.35, (lm / 0.55)**(-1.55), (0.35 / 0.55)**(-1.55) * (lm / 0.35)**(-0.9))
    ax.plot(lm, ism, color="#94A3B8", ls=":", lw=1.7, zorder=1)
    # 3. Blowout-enforced compact silicate+C (fails 24.3 sigma!)
    k_blow = get_ext_550("astrosil_blow")[mask_l]
    ax.plot(lm, k_blow, color=C_AMBER, ls="-.", lw=1.8, alpha=0.85, zorder=2)
    # 4. Champion fluffy porous carbonaceous silicate (por85_sil_carb / por75_sil_carb)
    k_fluf = get_ext_550("por85_sil_carb")[mask_l]
    ax.plot(lm, k_fluf, color=C_TEAL, lw=2.8, zorder=5)

    # Data points:
    # (a) Decontaminated Gaia DR4 XP_EPOCH (13 non-overlapping bins, skip duplicate RP 662)
    xl_bp, y_bp, ey_bp = [], [], []
    xl_rp, y_rp, ey_rp = [], [], []
    for bk, bv in xp.items():
        if bk == "Overlap_RP_662nm":
            continue
        w_um = bv["wl_c"] / 1000.0
        if w_um <= 0.665:
            xl_bp.append(w_um); y_bp.append(bv["A_over_A550"]); ey_bp.append(bv["eA_over_A550"])
        else:
            xl_rp.append(w_um); y_rp.append(bv["A_over_A550"]); ey_rp.append(bv["eA_over_A550"])
    ax.errorbar(xl_bp, y_bp, yerr=ey_bp, fmt="o", ms=6.2, color=C_NAVY, mec="#FFFFFF", mew=0.6,
                ecolor=C_NAVY, elinewidth=1.2, capsize=2.5, zorder=7, label="Gaia DR4 XP spectra (BP, 350–662 nm)")
    ax.errorbar(xl_rp, y_rp, yerr=ey_rp, fmt="s", ms=5.8, color=C_BLUE, mec="#FFFFFF", mew=0.6,
                ecolor=C_BLUE, elinewidth=1.2, capsize=2.5, zorder=7, label="Gaia DR4 XP spectra (RP, 704–990 nm)")

    # (b) SPHEREx Apr 25 (scaled consistently to A(0.55) via A(0.809)/A(0.55)=0.845 -> A_550 = 1.76/0.845 = 2.083)
    A550_sp1 = 1.76 / 0.845
    sp1_l = np.array([0.754, 0.809, 2.450, 2.654])
    sp1_y = np.array([1.93, 1.76, 0.70, 0.69]) / A550_sp1
    sp1_e = np.array([0.08, 0.07, 0.05, 0.05]) / A550_sp1
    ax.errorbar(sp1_l, sp1_y, yerr=sp1_e, fmt="D", ms=7.2, color=C_CRIM, mec="#FFFFFF", mew=0.7,
                ecolor=C_CRIM, elinewidth=1.3, capsize=3, zorder=8, label="NASA SPHEREx live dip (Apr 25, 2025)")

    # (c) SPHEREx Apr 26 (29 hr later: A(1.111)=0.567 -> A(1.11)/A(0.55)=0.68 -> A_550=0.834)
    A550_sp2 = 0.567 / 0.68
    sp2_l = np.array([1.111, 1.165, 3.868])
    sp2_y = np.array([0.567, 0.501, 0.148]) / A550_sp2
    sp2_e = np.array([0.028, 0.028, 0.071]) / A550_sp2
    ax.errorbar(sp2_l, sp2_y, yerr=sp2_e, fmt="^", ms=7.2, color="#EA580C", mec="#FFFFFF", mew=0.7,
                ecolor="#EA580C", elinewidth=1.3, capsize=3, zorder=8, label="NASA SPHEREx recovery (+29 hr, Apr 26)")

    # (d) GALEX Near-UV band shaded marker (231 nm: placed cleanly at y=0.65 well above legend!)
    ax.axvspan(0.20, 0.27, color="#EDE9FE", alpha=0.65, zorder=0)
    ax.text(0.233, 0.65, "GALEX NUV\n(231 nm)\n2005 eclipse\n" + r"$\Delta$NUV > 1.5m", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=C_VIOLET)

    # Direct clean curve labels (zero overlaps!)
    ax.text(2.05, 1.035, r"Opaque megastructure / Dyson panels (ruled out $23.1\sigma$)",
            fontsize=8.5, fontweight="bold", color=C_CRIM, ha="center")
    ax.annotate("Blowout compact silicate\n" + r"(fails $24.3\sigma$)",
                xy=(1.95, 1.33), xytext=(2.85, 1.43),
                arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.2),
                fontsize=8.5, fontweight="bold", color=C_AMBER, ha="center")
    ax.text(0.32, 1.46, "Fine ISM\ndust", fontsize=8.3, color="#64748B", ha="center")
    ax.annotate("Fluffy porous silicate + 20% C\n" + r"($P=85\%$, $\beta<0.5$, $\chi^2=11.7/19$ dof)",
                xy=(1.55, 0.54), xytext=(1.50, 0.74),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3),
                fontsize=8.6, fontweight="bold", color=C_TEAL, ha="center")
    ax.annotate("Near-UV turnover\n" + r"(8/8 Gaia visits, $3.3\sigma$)",
                xy=(0.41, 1.04), xytext=(0.48, 1.25),
                arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.15),
                fontsize=8.4, fontweight="bold", color=C_NAVY, ha="center")

    ax.set_xscale("log")
    ax.set_xticks([0.23, 0.35, 0.55, 0.8, 1.2, 2.5, 4.0])
    ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_xlim(0.20, 4.5)
    ax.set_ylim(0.05, 1.60)
    ax.set_xlabel(r"Wavelength $\lambda$ ($\mu$m)")
    ax.set_ylabel(r"Normalized Extinction  $A(\lambda) / A(0.55\,\mu\mathrm{m})$")
    ax.set_title("A. Multi-Band Extinction Law (0.23–3.9 μm)", loc="left", fontsize=11.5, pad=8)
    ax.grid(True, which="major", alpha=0.5)
    despine(ax)
    ax.legend(loc="lower left", fontsize=8.2, framealpha=0.95)

    # --- Right Panel: Coupled Thermal SED + JWST/MIRI Fingerprint ---
    ax2 = fig.add_subplot(gs[0, 1])
    mask_s = (lam >= 0.45) & (lam <= 26.0)
    ls = lam[mask_s]
    ax2.plot(ls, f_star[mask_s], color="#94A3B8", ls="--", lw=1.5, label=r"Host star photosphere (5450 K, H$^-$ + CO)")
    ax2.plot(ls, np.array(m["models"]["por85_sil_carb"]["f_tot"])[mask_s], color=C_TEAL, lw=2.6,
             label=r"Fluffy amorphous silicate + C (9.1 $\mu$m)")
    ax2.plot(ls, np.array(m["models"]["por75_forst_carb"]["f_tot"])[mask_s], color=C_BLUE, lw=1.7, ls="-.", alpha=0.85,
             label=r"Fluffy crystalline olivine + C (9.8 / 11.3 $\mu$m)")
    ax2.plot(ls, np.array(m["models"]["por75_silica_carb"]["f_tot"])[mask_s], color=C_VIOLET, lw=1.5, ls=":", alpha=0.85,
             label=r"Impact-vapor silica SiO$_2$ + C (8.7 $\mu$m)")

    # Shaded JWST/MIRI gold zone
    ax2.axvspan(7.5, 16.5, color="#FEF9C3", alpha=0.55, zorder=0)
    ax2.text(11.3, 0.145, "JWST / MIRI\nSilicate Fingerprint", ha="center", va="bottom",
             fontsize=8.5, fontweight="bold", color="#92400E")

    # Observed QUIESCENT SED points (explicitly filter out the 6 live Apr 25-26 dip channels shown in Panel A!)
    sp_bin = pd.read_csv(REPO_DATA / "spherex_dr1_binned.csv")
    dip_lams = np.array([0.7539, 0.8090, 1.1116, 1.1647, 2.4225, 2.6544])
    is_quiescent = np.array([np.all(np.abs(l - dip_lams) > 0.02) for l in sp_bin["lam_um"]])
    sp_clean = sp_bin[is_quiescent]
    ax2.scatter(sp_clean["lam_um"], sp_clean["flux_mjy"], s=18, color="#64748B", alpha=0.72, zorder=4,
                label="NASA SPHEREx DR1 quiescent (0.79–5.0 μm)")
    # 2MASS J, H, Ks
    tm_l = [1.235, 1.662, 2.159]
    tm_f = [5.78, 5.30, 3.80]
    ax2.scatter(tm_l, tm_f, s=38, marker="s", color=C_INK, zorder=6, label="2MASS JHKs (1998 quiescent)")
    # WISE W1, W2, W3
    w_l = [3.353, 4.603, 11.56]
    w_f = [1.959, 1.321, 1.441]
    w_e = [0.05, 0.04, 0.166]
    ax2.errorbar(w_l, w_f, yerr=w_e, fmt="o", ms=7.2, color=C_CRIM, mec="#FFFFFF", mew=0.7,
                 ecolor=C_CRIM, elinewidth=1.4, capsize=3, zorder=8, label="NEOWISE W1/W2 + AllWISE W3")
    # W4 3-sigma UL = 2.80 mJy (canonical)
    ax2.annotate("", xy=(22.09, 1.65), xytext=(22.09, 2.80),
                 arrowprops=dict(arrowstyle="-|>", color=C_CRIM, lw=1.8))
    ax2.plot([19.5, 24.8], [2.80, 2.80], color=C_CRIM, lw=1.8)
    ax2.text(22.09, 3.05, r"W4 $3\sigma$ UL" + "\n(<2.8 mJy)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_CRIM)

    # Clean callout for 2025-2026 SPHEREx thermal mass conservation
    ax2.text(0.54, 0.36,
             "Thermal glow at 4.6 μm:\n• +32.5% above star\n• Unchanged after Apr 2025\n  (ASASSN-21qj surge\n  rejected at " + r"$30\sigma$!)" + "\n• Free fit r = 0.433 AU\n  (matches 108.6d clock to 1.4%!)",
             fontsize=8.3, color=C_INK, va="top",
             bbox=dict(boxstyle="round,pad=0.38", fc="#F8FAFC", ec="#CBD5E1"))

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks([0.5, 1, 2, 3.4, 4.6, 10, 22])
    ax2.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    ax2.set_xlim(0.45, 26.5)
    ax2.set_ylim(0.12, 11.5)
    ax2.set_xlabel(r"Wavelength $\lambda$ ($\mu$m)")
    ax2.set_ylabel(r"Flux Density  $F_\nu$ (mJy)")
    ax2.set_title("B. Coupled Thermal Glow & JWST/MIRI Prediction", loc="left", fontsize=11.5, pad=8)
    ax2.grid(True, which="major", alpha=0.5)
    despine(ax2)
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.95)

    out = OUT_DIR / "Fig3_Dust_Physics_and_Technosignature.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Saved", out)

# ==============================================================================
# FIGURE 4: SYSTEM ARCHITECTURE SCHEMATIC & HONEST COMPANION EXCLUSION MAP
# ==============================================================================
def make_fig4():
    fig = plt.figure(figsize=(15.5, 7.6), facecolor="#FFFFFF")
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.18], wspace=0.22,
                  left=0.04, right=0.97, top=0.84, bottom=0.11)

    fig.text(0.04, 0.935, "Architecture of the System & Where Companions Can Still Hide",
             fontsize=19, fontweight="bold", color=C_INK)
    fig.text(0.04, 0.893, r"Leading physical model (L5$\to$L3$\to$L4 Trojan Dust Fountain at 0.424 AU) paired with honest multi-instrument companion exclusion bounds",
             fontsize=11.2, color=C_SLATE)

    # --- Left Panel: Top-Down Orbital Schematic (Clean Magazine Diagram) ---
    ax = fig.add_subplot(gs[0, 0])
    ax.set_aspect("equal")
    ax.axis("off")

    # Star at origin
    ax.add_patch(plt.Circle((0, 0), 0.11, fc="#F59E0B", ec="#B45309", lw=1.6, zorder=10))
    ax.add_patch(plt.Circle((0, 0), 0.17, fc="#FEF3C7", ec="none", alpha=0.55, zorder=9))
    ax.text(0, -0.23, "Host Star\n" + r"0.86 $M_\odot$ · ~6–8 Gyr", ha="center", va="top", fontsize=8.8, fontweight="bold", color=C_INK)

    # Orbit circle at R = 1.0 (= 0.424 AU, P = 108.64 d)
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(th), np.sin(th), color="#94A3B8", lw=1.4, ls="--", zorder=1)
    # Place orbital scale cleanly INSIDE upper empty interior of orbit circle!
    ax.text(0.0, 0.56, r"Orbit: $a_0 = 0.424$ AU" + "\n" + r"$P_0 = 108.64$ d  ($v_K = 42.4$ km/s)",
            fontsize=8.3, color=C_SLATE, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.26", fc="#F8FAFC", ec="#E2E8F0", alpha=0.92))

    # Coordinate convention (CCW orbital motion = increasing theta):
    th_p  = np.deg2rad(65)
    th_l5 = np.deg2rad(5)
    th_l4 = np.deg2rad(125)
    th_l3 = np.deg2rad(-115)

    # Plot L5 parent swarm & dust fountain (2005-2024 reservoir, now 23% remnant)
    rng = np.random.default_rng(7)
    t_sw = np.deg2rad(5 + rng.normal(0, 14, 140))
    r_sw = 1.0 + rng.normal(0, 0.055, 140)
    ax.scatter(r_sw * np.cos(t_sw), r_sw * np.sin(t_sw), s=18, color=C_NAVY, alpha=0.35, edgecolors="none", zorder=4)
    arc_l5 = np.deg2rad(np.linspace(-25, 32, 80))
    ax.plot(1.0 * np.cos(arc_l5), 1.0 * np.sin(arc_l5), color=C_NAVY, lw=6.5, alpha=0.25, solid_capstyle="round", zorder=3)
    ax.text(1.13, 0.08, "L5 Reservoir\n(2005–2024 core;\n23% remnant now)",
            fontsize=8.8, fontweight="bold", color=C_NAVY, ha="left", va="center")

    # April 2025 Horseshoe Breakout Stream
    arc_hs = np.deg2rad(np.linspace(-5, -205, 160))
    r_hs = 1.06 + 0.025 * np.sin(np.linspace(0, np.pi, 160))
    ax.plot(r_hs * np.cos(arc_hs), r_hs * np.sin(arc_hs), color=C_CRIM, lw=3.0, zorder=5)
    i_arr = 85
    ax.annotate("", xy=(r_hs[i_arr+4]*np.cos(arc_hs[i_arr+4]), r_hs[i_arr+4]*np.sin(arc_hs[i_arr+4])),
                xytext=(r_hs[i_arr]*np.cos(arc_hs[i_arr]), r_hs[i_arr]*np.sin(arc_hs[i_arr])),
                arrowprops=dict(arrowstyle="-|>", color=C_CRIM, lw=2.2, mutation_scale=16), zorder=6)
    arc_u = np.deg2rad(np.linspace(-205, -260, 50))
    ax.plot(1.06 * np.cos(arc_u), 1.06 * np.sin(arc_u), color=C_CRIM, lw=1.8, ls=":", zorder=4)
    t_cl = np.deg2rad(-185 + rng.normal(0, 12, 90))
    r_cl = 1.06 + rng.normal(0, 0.045, 90)
    ax.scatter(r_cl * np.cos(t_cl), r_cl * np.sin(t_cl), s=20, color=C_CRIM, alpha=0.42, edgecolors="none", zorder=5)

    # Mark Planet, L3, L4
    ax.scatter([np.cos(th_p)], [np.sin(th_p)], s=170, color=C_TEAL, edgecolors="#FFFFFF", lw=1.4, zorder=10)
    ax.text(np.cos(th_p) + 0.12, np.sin(th_p) + 0.09, "Unseen Shepherd Planet\n(Saturn–Jupiter class,\n" + r"$0.1$–$0.8\,M_J$)",
            fontsize=8.6, fontweight="bold", color=C_TEAL, ha="left", va="bottom")

    ax.plot(np.cos(th_l3), np.sin(th_l3), "x", color=C_CRIM, ms=8, mew=2.0, zorder=8)
    ax.text(np.cos(th_l3) - 0.16, np.sin(th_l3) - 0.22, "L3 Saddle\n(Dec '25–Mar '26 stall)",
            fontsize=8.4, fontweight="bold", color=C_CRIM, ha="center", va="top")

    ax.plot(np.cos(th_l4), np.sin(th_l4), "o", mfc="#FFFFFF", mec=C_SLATE, ms=7, mew=1.5, zorder=8)
    ax.text(np.cos(th_l4) - 0.14, np.sin(th_l4) + 0.12, "L4 Zone\n(Mar '27 crossing;\n2028 U-turn?)",
            fontsize=8.4, color=C_SLATE, fontweight="bold", ha="right", va="bottom")

    # Apr 2025 breakout label cleanly placed in lower-right open quadrant with pointer arrow!
    ax.annotate("Apr 2025 Breakout Stream\n(mass conserved; " + r"$P_2 \approx 115$ d)",
                xy=(0.45, -0.96), xytext=(1.12, -1.04),
                arrowprops=dict(arrowstyle="->", color=C_CRIM, lw=1.3),
                fontsize=8.5, fontweight="bold", color=C_CRIM, ha="center", va="top")

    # Orbital direction arrow (CCW)
    arc_ccw = np.deg2rad(np.linspace(155, 195, 30))
    ax.annotate("", xy=(0.72*np.cos(arc_ccw[-1]), 0.72*np.sin(arc_ccw[-1])),
                xytext=(0.72*np.cos(arc_ccw[0]), 0.72*np.sin(arc_ccw[0])),
                arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=1.3, connectionstyle="arc3,rad=0.22"))
    ax.text(-0.56, 0.08, "Orbit\n(CCW)", fontsize=8.0, color="#64748B", ha="center")

    # Earth edge-on line of sight indicator cleanly centered at bottom (zero collisions!)
    ax.annotate("To Earth\n" + r"(nearly edge-on, $i \approx 85^\circ$–$90^\circ$)", xy=(0.0, -1.58), xytext=(0.0, -1.40),
                ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=C_INK,
                arrowprops=dict(arrowstyle="-|>", color=C_INK, lw=1.5))

    ax.set_xlim(-1.50, 1.92)
    ax.set_ylim(-1.66, 1.48)
    ax.set_title("A. Co-Orbital Trojan Dust Fountain (Top-Down, Rotating Frame)", loc="left", fontsize=11.5, pad=8)

    # --- Right Panel: Honest Companion Exclusion Map (0.01 - 100,000 AU) ---
    ax2 = fig.add_subplot(gs[0, 1])

    s2 = json.load(open(DATA / "gaia_dr4_epoch_astrometry_results.json"))["orbit_search"]["mass_limits_dark_companion"]
    s6 = json.load(open(DATA / "gaia_dr4_pma_and_rvs_discriminator.json"))["long_period_mass_limits_3_100au"]

    a_orb = np.array([r["a_rel_au"] for r in s2])
    m_orb997 = np.array([r["m2_ul997_mjup"] for r in s2])
    a_acc = np.array([r["a_au"] for r in s6 if r["m2_ul997_acc_mjup"] is not None])
    m_acc997 = np.array([r["m2_ul997_acc_mjup"] for r in s6 if r["m2_ul997_acc_mjup"] is not None])

    # 1. Excluded: Gaia DR4 Epoch Astrometry (0.18 - 3.4 AU)
    ax2.fill_between(a_orb, m_orb997, 2500, color=C_TEAL, alpha=0.22, zorder=2)
    ax2.plot(a_orb, m_orb997, color=C_TEAL, lw=2.2, zorder=4, label="Gaia DR4 Epoch Astrometry (99.7% CL)")

    # 2. Excluded: Gaia DR4 7-Param Acceleration (3.0 - 20 AU)
    ax2.fill_between(a_acc, m_acc997, 2500, color=C_BLUE, alpha=0.20, zorder=2)
    ax2.plot(a_acc, m_acc997, color=C_BLUE, lw=2.2, ls="--", zorder=4, label="Gaia DR4 7-Param Acceleration (99.7% CL)")

    # 3. Excluded: TESS S48 Coplanar MS Binaries (0.008 - 0.065 AU)
    ax2.fill_between([0.008, 0.065], [157, 157], [2500, 2500], color=C_VIOLET, alpha=0.22, zorder=2)
    ax2.plot([0.008, 0.065, 0.065], [157, 157, 2500], color=C_VIOLET, lw=1.8, zorder=4,
             label="TESS S48 Eclipses (coplanar M/K dwarfs)")

    # 4. Excluded: Gaia DR4 Wide Co-Moving Cone (> 775 AU)
    ax2.fill_between([775, 200000], [230, 230], [2500, 2500], color="#475569", alpha=0.22, zorder=2)
    ax2.plot([775, 775, 200000], [2500, 230, 230], color="#475569", lw=1.8, zorder=4,
             label="Gaia DR4 1° Wide Co-Moving Search")

    # Horizontal physical mass benchmarks (placed cleanly in wide-open whitespace!)
    ax2.axhline(80.0, color=C_CRIM, ls=":", lw=1.3, alpha=0.8)
    ax2.text(5500, 92, r"Hydrogen-burning limit ($80\,M_J$)", fontsize=8.2, color=C_CRIM, fontweight="bold", ha="center")
    ax2.axhline(630.0, color="#64748B", ls=":", lw=1.1, alpha=0.7)
    ax2.text(105, 720, r"Typical White Dwarf ($0.6\,M_\odot$)", fontsize=8.1, color="#475569", ha="center")
    ax2.axhline(1.0, color="#94A3B8", ls=":", lw=0.9, alpha=0.7)
    ax2.text(0.012, 1.18, r"Jupiter ($1\,M_J$)", fontsize=8.0, color="#64748B")

    # Vertical dust belt radius
    ax2.axvline(0.424, color=C_AMBER, ls="--", lw=1.4, alpha=0.85)
    ax2.text(0.47, 0.055, "Dust belt\n0.424 AU", fontsize=8.2, fontweight="bold", color=C_AMBER, ha="left")

    # Plot allowed key physical candidates!
    ax2.errorbar([0.424], [0.30], yerr=[[0.20], [0.50]], fmt="o", ms=9, color=C_TEAL,
                 mec="#FFFFFF", mew=1.0, ecolor=C_TEAL, capsize=4, lw=2.0, zorder=8)
    ax2.annotate("Trojan Shepherd\n" + r"($0.1$–$0.8\,M_J$)" + "\nOpen to RV!", xy=(0.424, 0.30), xytext=(3.2, 0.16),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.25),
                 fontsize=8.6, fontweight="bold", color=C_TEAL, ha="center")

    ax2.scatter([0.555], [0.35], s=60, marker="s", color=C_AMBER, edgecolors="#FFFFFF", lw=0.8, zorder=8)
    ax2.annotate("3:2 Hilda\n(0.555 AU)", xy=(0.555, 0.35), xytext=(3.2, 1.55),
                 arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.15),
                 fontsize=8.2, fontweight="bold", color=C_AMBER, ha="center")

    # Open Cool WD / Misaligned M-dwarf channel (0.065-0.18 AU + cool WD down to 0.025 AU) — clean arrow from below!
    ax2.add_patch(mpatches.Rectangle((0.065, 220), 0.115, 620, fc="#FEF3C7", ec=C_AMBER, lw=1.2, ls="--", alpha=0.75, zorder=1))
    ax2.annotate("Open: cool WD\nor tilted M-dwarf\n(P = 1.5–20 d)", xy=(0.11, 220), xytext=(0.055, 22),
                 arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.15),
                 ha="center", va="center", fontsize=8.0, fontweight="bold", color="#92400E",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec="#FCD34D", alpha=0.95))

    # Honest Red-Team Blind Spot (15 - 500 AU)
    ax2.axvspan(18, 620, color="#F1F5F9", alpha=0.8, zorder=0)
    ax2.text(105, 8.5, "Honest Blind Spot\n(15–500 AU)\nAstrometry & seeing\ngap for faint M/WD",
             ha="center", va="center", fontsize=8.3, color="#475569", style="italic")

    # Label Excluded zone cleanly with crisp white pill box
    ax2.text(2.4, 340, "EXCLUDED\n" + r"(down to $26$–$80\,M_J$" + "\nacross 1.1–7 AU!)",
             ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_TEAL,
             bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec="#99F6E4", alpha=0.88))

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(0.008, 150000)
    ax2.set_ylim(0.04, 2200)
    ax2.set_xlabel(r"Orbital Separation  $a$ (AU)")
    ax2.set_ylabel(r"Companion Mass  $M_2$ (Jupiter Masses, $M_J$)")
    ax2.set_title("B. Honest Multi-Instrument Companion Exclusion Map", loc="left", fontsize=11.5, pad=8)
    ax2.grid(True, which="major", alpha=0.45)
    despine(ax2)
    ax2.legend(loc="lower right", fontsize=8.0, framealpha=0.95)

    out = OUT_DIR / "Fig4_System_Architecture_and_Exclusion_Map.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Saved", out)

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("ALL 4 EDITORIAL FIGURES GENERATED!")
