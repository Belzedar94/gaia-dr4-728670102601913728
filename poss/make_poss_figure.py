"""Figure: Gaia DR4 728670102601913728 on every POSS-I, Quick-V and POSS-II plate, 1955-2000.

Each panel is a 90 arcsec cutout of a Digitized Sky Survey plate, resampled onto a common grid (north
up, east left, 0.5 arcsec pixels) and centered on the star's Gaia DR4 position moved to the plate epoch.
Ticks mark the star. Each label gives the plate series, its date, the star's brightness relative to its
normal Pan-STARRS1 magnitude, and the plate date's offset from the Test A9 dip-window centre.

Inputs: poss/dss/*.fits and poss/poss_plates.json, both written by poss/poss_plates.py.
Run from the repository root:
    uv run --no-project -q --with numpy,matplotlib,astropy,reproject python poss/make_poss_figure.py
"""

import datetime
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.visualization import AsinhStretch, ImageNormalize, ZScaleInterval
from astropy.wcs import WCS
from reproject import reproject_interp

HERE = Path(__file__).resolve().parent
RA, DEC = 156.444968, 27.054524
HALF, PIX = 45.0, 0.5  # arcsec
BAND = {"g": "$g$", "r": "$r$", "i": "$i$"}

res = json.loads((HERE / "poss_plates.json").read_text())
phot = {k: v for k, v in res["photometry"].items() if isinstance(v, dict) and "series" in v}
ast = res["astrometry"]

n = int(2 * HALF / PIX)
fig, axs = plt.subplots(2, 3, figsize=(9.6, 7.0))
ext = [HALF, -HALF, -HALF, HALF]  # east left
for ax, (name, d) in zip(axs.flat, phot.items()):
    ep = datetime.date.fromisoformat(d["date"])
    dt = (ep.year + (ep.timetuple().tm_yday - 0.5) / 365.25) - ast["dr4_ref_epoch"]
    ra = RA + ast["dr4_pmra"] * dt / 3.6e6 / np.cos(np.radians(DEC))
    de = DEC + ast["dr4_pmdec"] * dt / 3.6e6
    out = WCS(naxis=2)
    out.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    out.wcs.crval = [ra, de]
    out.wcs.crpix = [(n + 1) / 2, (n + 1) / 2]
    out.wcs.cdelt = [-PIX / 3600, PIX / 3600]
    h = fits.open(HERE / "dss" / f"{name}.fits")[0]
    img, _ = reproject_interp((h.data.astype(float), WCS(h.header)), out, shape_out=(n, n))
    lo, _ = ZScaleInterval().get_limits(img[np.isfinite(img)])
    c0 = n // 2
    hi = np.nanmax(img[c0 - 8:c0 + 9, c0 - 8:c0 + 9])  # the star's peak, so its core is not clipped
    ax.imshow(img, origin="lower", cmap="gray_r", norm=ImageNormalize(vmin=lo, vmax=hi, stretch=AsinhStretch(0.05)),
              extent=ext, interpolation="nearest")
    for dx, dy in [(1, 0), (0, 1)]:  # ticks west and south of the star
        ax.plot([-4 * dx, -11 * dx], [-4 * dy, -11 * dy], color="#d62728", lw=1.5)
    ax.set_title(f"{d['series']} ({d['plate']}), {ep.year} {ep:%b} {ep.day}", fontsize=9, pad=3)
    dm = f"{d['dmag']:+.2f}".replace("-", "\N{MINUS SIGN}")
    off = d["ephemeris"]["A9"]["offset_d"]
    ax.text(0.03, 0.03, f"{dm} $\\pm$ {d['dmag_err']:.2f} mag ({BAND[d['ps1_band']]})\nA9 window offset {off:+.0f} d",
            transform=ax.transAxes, fontsize=8, va="bottom",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(HALF, -HALF)
    ax.set_ylim(-HALF, HALF)
    ax.set_xticks([30, 0, -30])
    ax.set_yticks([-30, 0, 30])
    ax.tick_params(labelsize=8)
for ax in axs[1]:
    ax.set_xlabel(r"$\Delta\alpha\cos\delta$ ($''$)", fontsize=9)
for ax in axs[:, 0]:
    ax.set_ylabel(r"$\Delta\delta$ ($''$)", fontsize=9)
fig.suptitle("Gaia DR4 728670102601913728 on the DSS plates (N up, E left; negative = fainter than normal)",
             fontsize=10)
fig.tight_layout()
fig.savefig(HERE / "poss_plates.png", dpi=150)
print("wrote", HERE / "poss_plates.png")
