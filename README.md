# Gaia DR4 728670102601913728 (`AllWISE J102546.80+270316.3`)

**An Uncataloged, Mature High-Latitude Solar-Type Star with Deep Optical Occultations Recorded Since 2005 (up to 95%), Two Mid-IR Dips Sampled 200 Days Apart, a Live 2025 NASA SPHEREx Eclipse, and a Co-Spatial 12 μm Thermal Excess**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25015554.svg)](https://doi.org/10.5281/zenodo.25015554)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Data: Public Archives](https://img.shields.io/badge/Data-Gaia%20DR4%20%7C%20SPHEREx%20%7C%20TESS%20%7C%20ZTF%20%7C%20WISE-0f766e.svg)](data/)

![Overview Card](media/card1_discovery_overview.png)

### 18-Second Synced Light-Curve & SPHEREx Eclipse Preview
![Animation Preview](media/preview_728670102601913728.gif)

---

## Discovery Summary

Searching **100% of all 403,061,676 variable stars** in the December 2026 ESA **Gaia DR4** `VariSummary` catalog (following an initial blind sweep of 8.39 million stars in `VariShortTimescale`), I identified **Gaia DR4 728670102601913728** (`AllWISE J102546.80+270316.3`) as the **sole uncataloged high-latitude (`|b| >= 20°`), isolated (`RUWE < 1.25`), warm-IR (`W1 - W3 >= 0.80`) extreme gray-dipping solar-type dwarf** in the entire Gaia DR4 sky.

It has **zero prior entries** in SIMBAD, AAVSO VSX, Gaia DR3 variability catalogs, ASAS-SN, ZTF periodic catalogs, arXiv, or Zenodo.

| Property | Measured Value | Source / Verification |
|---|---|---|
| **Coordinates (ICRS)** | `RA = 156.444968°`, `Dec = +27.054524°` (`10h 25m 46.79s`, `+27° 03' 16.3"`) | Gaia DR3/DR4 |
| **Galactic Position** | `l = 204.54°`, `b = +57.70°` · `d = 777.0 pc` (`2,534 ly`) · **`z = +656.7 pc` (`+2,142 ly`)** | Gaia parallax (`ϖ/σ_ϖ > 15`) |
| **Host Star** | G8V/K0V dwarf · `Teff = 5,348 K`, `log g = 4.54`, `[M/H] = -0.13`, `M_G = 5.28` (out of eclipse) | Gaia GSP-Phot/FLAME + 500-twin check |
| **Age & Kinematics** | **`Age-FLAME = 8.1 Gyr` (68% CI: `4.4–10.8 Gyr`)** · `V_tan = 55.1 km/s` (thick disk) | Gaia FLAME + proper motion |
| **Astrometric Quality** | `RUWE = 0.9996`, `AEN_sig = 0.0`, **`0` Gaia neighbors within `63"`** | Gaia DR3 + TESS pixel check |
| **Optical Occultations** | `38%` duty cycle in Gaia DR4 (`ΔG` to `+2.44 mag`); **ZTF to `+3.18 mag` (94.6% blocked)** | Gaia DR4 EP + ZTF DR22 (`5` controls `<0.01m`) |
| **Continuous Space Dip** | **18 flat days → abrupt asymmetric `15.2%` drop** + 8 days clumpy wake | NASA TESS Sector 48 (`0.54 pix` diff shift) |
| **2016 Mid-IR Dips** | Two NEOWISE visits 200 days apart, with seven intervening optically normal nights (A12). Maximum observed depths were `ΔW1 = +0.72 mag` (49%), `ΔW2 = +0.53 mag` (39%) | NEOWISE-R (`3` controls `<=0.016m`) |
| **Pan-STARRS1 Optical Dips** | **3 dip nights in 2012–2015: `Δg = +0.43` / `Δr = +0.46 mag` (2012 Jan 19), `Δz = +2.21 mag` (87%, 2013 Nov 22), `Δy = +1.66 mag` (78%, 2015 Jan 20)** | Pan-STARRS1 DR2 detections (`12` controls: `0/513` dets `>=0.30m`) |
| **Live SPHEREx Dip** | **2025 Apr 25: `17–20%` at `0.75–0.81 μm` & `53%` at `2.45–2.65 μm` (`A_2.65/A_0.81 = 0.39`)** | NASA SPHEREx DR1 (same-frame ctrls `97–109%`) |
| **Gaia Extinction Law** | `d(BP - RP)/dG = +0.144` (**`3.5×` grayer than `R_V=3.1` ISM dust**, non-opaque) | 61 simultaneous Gaia DR4 epochs |
| **Spectral Extinction Curve** | **`A ∝ λ^-0.40 ± 0.02` over `410–900 nm`** (interstellar: `λ^-1.36`; equivalent `R_V ≈ 11`); blue dimmed more than red in `27/27` clean dip transits, same colour from `0.3` to `2.4 mag` depth → semi-transparent large-grain dust, not an opaque screen | Gaia DR4 epoch BP/RP spectra, 80 transits (Test A11: `24` control stars; `2` transits affected by Gaia mirror ice in spring 2015 excluded; matches epoch photometry `A_BP/A_RP = 1.16`) |
| **12 μm Thermal Excess** | `W3 = 10.855` (`1.44 mJy`, `~10×` star, `9.2σ`, `0.71"` offset, **`P_chance = 8.5×10⁻⁶`**) | AllWISE 2D Gaussian + profile 2-BB (`~385 K`, `1.4%`) |
| **Dense Ground Monitoring** | **`1,497` nights (2012–2026): dimmed by `>25%` on `27.3%` of nights**, `>50%` on `~16%`, `>80%` on `~6%` · `58` dip episodes (`45` robust) · most recent `2026 Nov 4–16` (down to `~15%`) | ATLAS forced phot. + ASAS-SN Sky Patrol V3 (`4` controls each: `0` ASAS-SN dip nights; ATLAS `<=1` after bad-frame cut; ATLAS flux scale measured on reduced images) |
| **Periodicity** | **Quasi-periodic: dips recur in a `~44 d`-wide window every `109.2 d`** (`56%` of nights dimmed at window centre vs `2%` at the opposite phase; `36/49` cycles populated). Pre-specified `109.94 d` test on `34` episodes absent from Test A6: `p < 0.0005`. The window drifts: local period `107.8 → 111.7 d` over 2013–2026 (`dP/dt ≈ +0.4 d/yr`, suggestive only). *Supersedes the 15-episode "aperiodic" result (Test A6).* | Test A9: window-preserving + gap-permutation Rayleigh nulls; independent Gaia DR4 fold agrees |

![SPHEREx Live Dip and Physics](media/card2_spherex_live_and_physics.png)

---

## Independent Adversarial Refereeing Bundle

Before sharing this object publicly, I ran a **7-test Independent Adversarial Refereeing Suite** explicitly trying to disprove every claim (eclipse bias on stellar age, ZTF/NEOWISE field controls, TESS pixel-level difference-image centroiding, SPHEREx same-frame controls and pixel bitmasks, optical artifact/chance-galaxy density, and block-level periodicity testing).

- Full written report & honest list of open caveats: **[`ADVERSARIAL_REFEREE_REPORT.md`](ADVERSARIAL_REFEREE_REPORT.md)**
- Machine-readable JSON results: **[`referee_bundle/adversarial_referee_results.json`](referee_bundle/adversarial_referee_results.json)**
- 6-panel visual verification figure: **[`referee_bundle/ADVERSARIAL_REFEREE_TESTS.png`](referee_bundle/ADVERSARIAL_REFEREE_TESTS.png)**
- Community add-on **[Test A8](scripts/adversarial_a8_panstarrs_dr2_epochs.py)** (Pan-STARRS1 DR2 single-epoch dips in 2012–2015 + 12 same-exposure control stars): `python scripts/adversarial_a8_panstarrs_dr2_epochs.py` (offline; add `--refetch` to re-download from MAST)
- Community add-on **[Test A9](scripts/adversarial_a9_atlas_asassn_109d_cycle.py)** (ATLAS + ASAS-SN nightly monitoring 2012–2026, 4 control stars per survey, and a re-test of the `~110 d` period that **overturns Test A6's "aperiodic" verdict**): `python scripts/adversarial_a9_atlas_asassn_109d_cycle.py` (offline, ~30 s)
- **[Test A10](scripts/adversarial_a10_catalina_2005_2016.py)** applies the fixed A9 ephemeris to Catalina observations from 2005 onward. Run `python scripts/adversarial_a10_catalina_2005_2016.py`.
- Community add-on **[Test A11](scripts/adversarial_a11_gaia_xp_epoch_dust_colour.py)** (Gaia DR4 epoch BP/RP spectra of 27 clean dip transits: the dimming is nearly but not perfectly grey, `A ∝ λ^-0.40`): `python scripts/adversarial_a11_gaia_xp_epoch_dust_colour.py` (offline; `pip install miepython` for the optional grain-size models)
- Community add-on **[Test A12](scripts/adversarial_a12_dust_infrared_and_grain_model.py)** (infrared dimming paired with same-time optical, Mie grain models, and a check showing the 2016 "200-day blackout" is two separate dips): `python scripts/adversarial_a12_dust_infrared_and_grain_model.py` (offline, run after A11; `pip install miepython` for the grain models)
- Community add-on **[POSS plates](poss/README.md)** (POSS-I, Quick-V and POSS-II plates, 1955–2000: no deep dip on 5 nights, a possible 0.23 mag dimming on 1984 Jan 11, and plate positions that agree with the Gaia DR4 proper motion): `python poss/poss_plates.py` (downloads the DSS cutouts, which are not committed because of their CC BY-NC-SA licence)

---

Dan Manastireanu contributed tests A8 through A12. The archival analysis by astronomy-AI extends the comparison to Harvard plates and GALEX. Its pre-2025 deep episodes give 108.64 d. After April 2025 the original core had deep minima in 0/4 well-covered cycles, and the opposite half-cycle had them in 4/5. The original paper and discovery graphics record the earlier interpretation. [Archival analysis and reproducibility notes](analysis/deep_forensics_2026/README.md)

## Quick Offline Reproduction (Zero Network Needed)

The core verification script reads the bundled survey tables and runs offline after installation. [Survey data](data/)

```bash
pip install numpy pandas scipy astropy matplotlib pillow requests
python scripts/reproduce_all_numbers.py
```

To regenerate the social visual cards and 30-FPS MP4 animation (requires `ffmpeg` on PATH):

```bash
python scripts/build_social_visuals_and_animation.py
```

---

## Repository Contents

```text
.
├── README.md                                     # This overview
├── ADVERSARIAL_REFEREE_REPORT.md                 # Original tests A1–A7 and community tests A8–A12
├── CITATION.cff                                  # Standard software/dataset citation metadata
├── .zenodo.json                                  # Zenodo archival metadata
├── LICENSE                                       # MIT License
├── data/
│   ├── gaia_dr4_epoch_phot.csv                   # 80 raw ESA Gaia DR4 EpochPhotometry visits (G, BP, RP)
│   ├── ztf_lightcurve.csv                        # 136 ZTF DR22 epochs (g, r; 2018-2024)
│   ├── tess_s48_clean_lc.csv                     # 3,182 NASA TESS Sector 48 cadences (Feb 2022)
│   ├── neowise_10yr.csv                          # 274 NEOWISE-R single-exposure measurements (2014-2024)
│   ├── panstarrs_dr2_detections.csv              # 56 Pan-STARRS1 DR2 single-epoch detections (g, r, i, z, y; 2009-2015)
│   ├── panstarrs_dr2_controls.csv                # 610 PS1 DR2 detections of 12 same-field control stars (1.3'-8.8')
│   ├── atlas_forced_phot.csv                     # 4,043 ATLAS forced-photometry epochs (o, c difference fluxes; 2015-2026)
│   ├── atlas_forced_phot_controls.csv            # ATLAS forced photometry of 4 same-field control stars
│   ├── atlas_forced_phot_reduced.csv             # ATLAS forced photometry on reduced (undifferenced) images: sets the flux scale
│   ├── asassn_skypatrol_v3.csv                   # 4,328 ASAS-SN Sky Patrol V3 epochs (V, g; 2012-2026)
│   ├── asassn_skypatrol_v3_controls.csv          # ASAS-SN Sky Patrol V3 light curves of the same 4 control stars
│   ├── catalina_css_lc.csv                       # 646 Catalina Sky Survey DR2 exposures (unfiltered V; 2005-2016)
│   ├── catalina_css_controls.csv                 # Catalina light curves of 4 same-field control stars (same 164 nights)
│   ├── allwise_mep_2010.csv                      # 26 AllWISE multi-epoch exposures (W1-W4; May and Nov 2010)
│   ├── allwise_mep_2010_controls.csv             # AllWISE multi-epoch photometry of 4 same-field control stars
│   ├── ptf_lightcurve.csv                        # 16 PTF points (g, R; 2009-2014), consistency check only
│   ├── gaia_dr4_xp_epoch_spectra.csv             # 80 Gaia DR4 epoch BP/RP spectra, raw samples (pseudo-wavelength, flux, error)
│   ├── gaia_dr4_xp_epoch_resampled.csv           # The same 80 spectra interpolated onto 410-900 nm (20 nm grid)
│   ├── gaia_dr4_xp_epoch_controls_resampled.csv  # Epoch spectra of 24 non-variable control stars on the same grid
│   ├── optical_nightly_atlas_asassn.csv          # Nightly normalised ATLAS + ASAS-SN fluxes (2012-2026), for pairing with infrared epochs
│   ├── neowise_controls.csv                      # NEOWISE single exposures of 4 same-field control stars
│   ├── spherex_dr1_raw.csv                       # 85 clean NASA SPHEREx DR1 exposures (0.75-5.05 um)
│   └── spherex_dr1_binned.csv                    # Binned out-of-eclipse SPHEREx DR1 spectrum
├── paper/
│   ├── RNAAS_GaiaDR4_728670102601913728.tex      # AAS-compliant Research Note (RNAAS) LaTeX manuscript
│   ├── Figure1_GaiaDR4_728670102601913728.png    # Publication multi-panel Figure 1
│   └── Figure1_GaiaDR4_728670102601913728.pdf    # Vector PDF Figure 1
├── referee_bundle/
│   ├── adversarial_referee_results.json          # Structured output of tests A1–A12
│   └── ADVERSARIAL_REFEREE_TESTS.png             # 6-panel adversarial diagnostic plot
├── media/
│   ├── card1_discovery_overview.png              # 1920x1080 overview visual card
│   ├── card2_spherex_live_and_physics.png        # 1920x1080 SPHEREx live dip + dust physics card
│   ├── animation_728670102601913728.mp4          # 18-second 30fps synced physical animation
│   └── preview_728670102601913728.gif            # Compact looping GIF preview
└── scripts/
    ├── reproduce_all_numbers.py                  # Offline 1-second verification of all key metrics
    ├── build_social_visuals_and_animation.py     # Reproduces cards & MP4/GIF animation
    ├── adversarial_referee_728670102601913728.py # Tests A1-A4 (age bias, ZTF/NEOWISE ctrls, TESS diff image)
    ├── adversarial_spherex_sameframe_addon.py    # SPHEREx live-dip same-frame controls & sequential NEOWISE
    ├── adversarial_part2_a5_a6_a7.py             # Tests A5-A7 (AllWISE W3 chance align, Lomb-Scargle, bounds)
    ├── adversarial_a8_panstarrs_dr2_epochs.py    # Test A8 add-on (Pan-STARRS1 DR2 epoch dips + same-exposure controls)
    ├── adversarial_a9_atlas_asassn_109d_cycle.py # Test A9 add-on (ATLAS + ASAS-SN controls, 58 episodes, 109.2 d cycle)
    ├── adversarial_a10_catalina_2005_2016.py     # Test A10 add-on (Catalina 2005-2016 + controls: out-of-sample test of the 109 d window)
    ├── adversarial_a11_gaia_xp_epoch_dust_colour.py # Test A11 add-on (Gaia DR4 epoch BP/RP spectra: dimming vs wavelength)
    └── adversarial_a12_dust_infrared_and_grain_model.py # Test A12 add-on (NEOWISE + SPHEREx vs same-time optical, grain models, 2016 check)
```

---

## Physical Interpretation & Call for Follow-Up

The combination of (1) a mature, isolated thick-disk solar-type host far outside star-forming clouds (`z = +657 pc`), (2) recurrent, nearly gray occultations up to 95% depth including separate infrared dips in May and November 2016, and (3) a warm `~385 K` (`1.4%` fractional luminosity) mid-IR excess points toward:
1. **A catastrophic late-stage terrestrial planetary collision cloud** (an older, deeper thick-disk analog of `ASASSN-21qj`),
2. **A tidally disintegrating planetary or sub-stellar body**, or
3. **An unseen dusty circumsecondary disk** around a tight or wide companion.

**Follow-up urgently needed:** optical spectroscopy (`Li I 6708 Å`, `Hα`, radial velocity monitoring) and **JWST/MIRI (`5–28 μm`)** spectroscopy to search for the `10 μm` silicate collision feature.

---

## AI Disclosure

In line with AAS Journals policy and community norms, large language models (**Google Antigravity / Gemini**) assisted with archival data-mining scripts, adversarial validation tests, visualization rendering, and drafting of the manuscript and referee bundle. All archival data products, images, statistical tests, and physical interpretations were independently inspected and verified by the author.
