# Deep Forensic Investigation of Gaia DR4 728670102601913728 (`analysis/deep_forensics_2026`)

Community contribution extending the investigation of **Gaia DR4 728670102601913728** (`AllWISE J102546.80+270316.3`) across 91 years of archival data, Gaia DR4 VOParquet products, 3-epoch NASA SPHEREx mid-IR data, coupled Mie–Kirchhoff radiative transfer, 3D symplectic N-body dynamics, and an independent adversarial Red-Team audit.

## Start Here
- **[`REPORT.md`](REPORT.md)** — Full layered Breakthrough Report with all four publication figures rendered inline, constructive audit of PRs #1–#4 (including the May 2015 `MJD 57172` Gaia mirror-ice decontamination artifact in PR #4), and the live **Dec 2026 – 2027 falsification calendar**.
- **[`RED_TEAM_AUDIT.md`](RED_TEAM_AUDIT.md)** — Independent adversarial Red-Team referee report, enforced kills/downgrades, and the single canonical reconciled parameter table.

## One-Command Offline Figure Reproduction
All four publication figures (`figures/Fig1`–`Fig4`) regenerate completely offline straight from the included raw 1935/1938 Harvard glass plate FITS cutouts, 2004–2005 GALEX UV FITS cutouts, Gaia DR4 extracts, and reconciled survey tables:

```bash
python3 analysis/deep_forensics_2026/scripts/make_editorial_figures.py
```

Requires standard scientific Python (`numpy`, `pandas`, `scipy`, `astropy`, `matplotlib`).

## Reproducing the analyses

From the repository root, the figure command above and numbered scripts 01, 05, 06, 08, 09, 10 and 14 run with the included tables. Script 08 uses the archived stellar and dust spectra to repeat the thermal statistics. Regenerating the grain models requires the upstream radiative-transfer modules. Other numbered scripts also refer to Gaia parquet files, field catalogs, additional plate cutouts or GALEX maps from the research workspace. The tables and plots retain the authors' reported fits.

On the 1935 plate three magnitude-matched field stars remain visible. The target lies near the single-plate detection limit. For GALEX, 16 counts against 51.63 expected give a one-sided 5.68-sigma deficit conditional on the adopted 2011 flux and background. The MIS reference carries reflection flag 1. The 2004 and 2005 AIS apertures have flag 0.

The 30.0-sigma statistic concerns a specified 0.9-mag W2 brightening under the adopted calibration. The 23.15-sigma value is a model comparison with an assumed covariance. The selected free-radius fit gives 0.43262 AU, 2.09% above the 0.42375 AU timing radius. Several grain compositions give comparable fits. As of the audit, IRSA had no target exposures for the predicted November 2026 Season 4 window. [Maintainer’s review and observing dates](https://github.com/Belzedar94/gaia-dr4-728670102601913728/pull/5#issuecomment-7603481170)

## Directory Structure
- `REPORT.md` — Main narrative & quantitative synthesis (all 4 figures embedded).
- `RED_TEAM_AUDIT.md` — Adversarial audit & canonical parameter table.
- `figures/` — Four high-resolution editorial figures (`Fig1`–`Fig4`).
- `data/` — Reconciled 1,760-night 9-survey optical light curve, 87-episode table, Gaia DR4 astrometry / `XP_EPOCH` / `RvsMeanSpectrum` extracts, 204-twin RVS broadening audit, coupled RT & megastructure profile-likelihood JSONs, 3-epoch SPHEREx thermal-surge JSONs, 3D N-body JSONs, and Red-Team audit JSONs.
- `data/cutouts/` — Raw archival FITS cutouts used in Figure 1 to test the candidate 1935, 1938 and 2005 dimming events (`1935-01-05 mc27590`, `1935-01-12 mc27606`, `1938-03-21 a20044`, `1938-04-21 a20094`, and `2004/2005 GALEX AIS_213_0001/0002` NUV count & exposure maps).
- `scripts/` — Reproducible analysis scripts spanning periodicity/shear, Gaia DR4 VOParquet forensics, faint-twin RVS & TESS close-binary exclusion, 3D Galactic orbit, coupled Mie–Kirchhoff RT, SPHEREx 3-epoch thermal conservation, 3D symplectic L5→L3→L4 & 3:2 Hilda dynamics, 20-band megastructure bounds, the Red-Team referee suite, and `make_editorial_figures.py`.

## Primary Public Archive Sources
- **Harvard DASCH DR7:** Direct raw plate cutouts & APASS-calibrated photometry (`dasch.cfa.harvard.edu`)
- **NASA GALEX (MAST):** `AIS_213_0001`, `AIS_213_0002`, and `MIS` visit-level count, exposure (`rrhr`), flag, and sky maps
- **ESA Gaia DR4:** `gaiadr4.gaia_source` TAP + CDN77 VOParquet products (`EpochAstrometry`, `XpEpochSpectrum`, `RvsMeanSpectrum`, `EpochPhotometry`)
- **NASA SPHEREx DR1 & IRSA `spherex.obscore`:** 2025–2026 multi-season spectroscopy (`0.74–5.05 μm`)
- **Optical & Multi-Wavelength Archives:** CRTS, Pan-STARRS1, PTF, ZTF, TESS Sector 48, ATLAS, ASAS-SN, 2MASS, AllWISE/NEOWISE-R, VLASS, eROSITA eRASS1
