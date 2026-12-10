# Independent Adversarial Refereeing Report — `Gaia DR4 728670102601913728` (`AllWISE J102546.80+270316.3`)

**Date:** 2026-12-09  
**Target:** `Gaia DR4 728670102601913728` = `AllWISE J102546.80+270316.3` (`RA = 156.444968 deg`, `Dec = +27.054524 deg`, `l = 204.54 deg`, `b = +57.70 deg`)  
**Goal:** Aggressively attempt to **falsify** every major claim about this star—age, eclipse reality, TESS blend contamination, SPHEREx live-dip instrumental artifacts, WISE background-galaxy contamination, and hidden binary periodicity—before public release.

![Adversarial Referee Summary](ADVERSARIAL_REFEREE_TESTS.png)

---

## Executive Verdict

**SURVIVES ALL 7 ADVERSARIAL ATTACKS — WITH 3 IMPORTANT SELF-CORRECTIONS & OPEN CAVEATS DOCUMENTED BELOW.**

Every single instrumental, crowding, zero-point, and sampling-artifact explanation was tested directly on raw archival data and same-field/same-frame control stars. At the same time, this adversarial audit uncovered **three important quantitative refinements** that we corrected prior to publication:
1. **Age uncertainty reported explicitly:** Gaia FLAME gives `8.12 Gyr` with a wide main-sequence 68% confidence interval `[4.4, 10.8] Gyr` (normal for a G8V/K0V dwarf); spectroscopic youth/lithium (`Li I 6708 Å`) confirmation is still required.
2. **SPHEREx `2.65 μm` live-dip depth corrected to exact wavelength-matched baseline:** Comparing `2.654 μm` against clean exposures at the *same* wavelength (`2.65 ± 0.15 μm`, rather than the broad D4 median across `2.42–3.82 μm`) increases the real IR dimming from `34%` to **`46.8%` (`A_2.65 = 0.69 mag`)**, making the extinction law even grayer (`A_2.65 / A_0.81 = 0.39`, `2.7×` grayer than `R_V=3.1` dust!).
3. **False `109.94 d` periodicity caught and rejected:** A naive point-wise Lomb–Scargle permutation test falsely flagged `P = 109.94 d` (`perm FAP = 0.000`) because multi-day dips are autocorrelated in time; collapsing to the **15 independent dip episodes** yields a blind Rayleigh `LEE p = 0.72` (`p = 1.00` at `109.94 d`), confirming **aperiodic / stochastic occultations**.

---

## Detailed 7-Test Adversarial Breakdown

### Test A1 — Could Eclipses Bias Catalog `G`/`M_G`, or Is This a Misclassified Young/Pre-MS Star?
- **Attack hypothesis:** Deep dips occurring in 38% of Gaia epochs could bias `phot_g_mean_mag` fainter, artificially pushing the star downward on the CMD and fooling `Age-FLAME` into reporting an old age.
- **Measured test:**
  - Catalog mean `G_cat (DR3) = 14.752` vs. clean out-of-eclipse DR4 baseline (`brightest 40% of 61 simultaneous epochs`) `G_base = 14.765` (brightest single visit `14.749`) → **catalog bias = `-0.014 mag` (negligible)** because Gaia's flux-weighted mean down-weights fainter, lower-SNR dip epochs.
  - Out-of-eclipse absolute magnitude `M_G = 5.277` compared against **500 high-latitude (`|b| > 45°`, `RUWE < 1.15`, `ϖ/σ_ϖ > 20`) Gaia DR3 twins** at the exact out-of-eclipse color (`BP - RP = 0.958 ± 0.025`): twin median `M_G = 5.315 ± 0.278` → **`ΔM_G = -0.038 mag` (`0.14σ` from the mature main sequence)**, ruling out pre-main-sequence (T Tauri) elevation.
  - `Age-FLAME = 8.12 Gyr` (**68% CI: `[4.4, 10.8] Gyr`**).
  - Height above the Galactic plane: `z = +656.7 pc` (`+2,142 ly`). Even if ejected vertically from the Galactic midplane at `30 km/s`, the minimum flight time is **`>= 21.4 Myr`** (`V_tan = 55.1 km/s`, classic thick-disk kinematics).
  - Zero GALEX FUV detection (`NUV - g = +6.58`), zero eROSITA eRASS1 X-ray detection, zero NVSS/FIRST radio detection.
- **Verdict:** **PASS.** Mature field / thick-disk G8V–K0V star. *Open caveat:* optical spectroscopy (`Li I 6708 Å`, `Hα`, `Ca II H&K`, `v sin i`, radial velocity) is needed to lock down exact age and 3D `(U, V, W)` space motion.

### Test A2 — Could the April 2019 ZTF Blackout (`+3.18 mag`) or 2016 NEOWISE Dip (`+0.72 mag`) Be Clouds, Zero-Point Drift, or Instrumental Artifacts?
- **Attack hypothesis:** Atmospheric transparency drops, bad ZTF zero points, or NEOWISE-R seasonal/scan-direction calibration drifts created fake multi-day/multi-month dips.
- **Measured test:**
  - Queried **5 nearby, same-magnitude (`G = 14.0–15.1`), non-variable Gaia control stars** (`1.33'–8.29'` away) in **ZTF DR22** (`136–1,207` epochs each) and **3 sequential control stars** (`1.33'–4.69'`) in **NEOWISE-R** (`248–259` exposures each):
    - **ZTF April 2019 (`MJD 58570–58605`):** Target dropped **`+3.18 mag` (94.6% blocked, `catflags=0`, `limitmag = 20.4–21.5`)**, while the 5 same-field controls shifted by **`-0.0031, -0.0091, -0.0098, -0.0095, -0.0002 mag`** (`< 0.010 mag`, **>300× smaller**).
    - **NEOWISE-R 2016 200-day dip (`MJD 57490–57730`):** Target dropped **`ΔW1 = +0.722 mag` (48.6%)** and **`ΔW2 = +0.531 mag` (38.7%)**, while the 3 same-field controls shifted by **`ΔW1 = +0.012, -0.016, +0.003 mag`** and **`ΔW2 = -0.004, -0.009, +0.005 mag`** (`<= 0.016 mag`, **>45× smaller**).
- **Verdict:** **PASS.** Both extreme optical and mid-IR blackouts are 100% localized to the target star.

### Test A3 — Could the TESS Sector 48 Dip (`15.2%`) Come from a Blended Background Eclipsing Binary?
- **Attack hypothesis:** TESS pixels are `21"` wide; a bright or moderately bright eclipsing binary `20"–60"` away often contaminates TESS apertures.
- **Measured test:**
  - Queried ESA Gaia DR3 for ALL sources within **`63"` (3 full TESS pixels)**: **`0` neighbors found**.
  - Computed the pixel-level **Out-of-Eclipse minus In-Eclipse difference image** across `3,182` Sector 48 cadences (`TESScut` `11×11` TPF): out-of-eclipse centroid `(5.88, 5.81)` vs. difference-image peak `(5.61, 6.27)` → shift = **`0.54 pixels (11.3")`** on the exact central target pixel.
- **Verdict:** **PASS.** The TESS dip originates strictly on `Gaia DR4 728670102601913728`.

### Test A4 — Could the Live April 25, 2025 NASA SPHEREx DR1 Dip Be a Detector Glitch, Cosmic Ray, or Frame-Wide Attenuation?
- **Attack hypothesis:** SPHEREx DR1 is a brand-new survey; an unflagged detector drop, cosmic ray, or pointing glitch on `MJD 60790.43` could mimic an eclipse.
- **Measured test:**
  - Pulled the raw `0.20°` (`12'`) Level-2 FITS image cutouts from IRSA IBE for **both Band D1 and Band D4** on `2025 April 25 (MJD 60790.4320)` and out-of-eclipse `2025 May 9 (MJD 60804.3627)`.
  - Inspected exact core pixel `FLAGS` bitmask on the target: **`2097152` (Bit 21 = `SOURCE` only)**—zero cosmic-ray (Bit 17), saturation, edge, or bad-pixel flags, identical on both dates, located near the center of the cutout (`x ≈ 46, y ≈ 47`).
  - Measured **4 bright field control stars inside the EXACT SAME FITS FRAMES (`1.33'–4.73'` away)**:
    - **Band D1 (`0.754 μm`, Apr 25 / May 9):** Target = **`0.168×`** (`83.2%` blocked) vs. 4 same-frame controls = **`0.989×, 0.972×, 1.085×, 1.004×`**.
    - **Band D4 (`2.45–2.58 μm`, Apr 25 / May 9):** Target = **`0.507×`** (`49.3%` blocked) vs. 3 clean same-frame controls = **`0.996×, 0.989×, 1.031×`** *(the 4th control, `728671030314846592`, had an unmasked cosmic-ray spike in its May 9 baseline aperture)*.
  - Wavelength-matched simultaneous extinction (`±0.15 μm` clean baseline): `A(0.754 μm) = 1.93 mag`, `A(0.809 μm) = 1.76 mag`, `A(2.450 μm) = 0.70 mag`, `A(2.654 μm) = 0.69 mag` → **`A(2.65)/A(0.81) = 0.392`** (`2.72×` grayer than `R_V=3.1` ISM dust `0.144`, incompatible with an opaque body `1.00`).
- **Verdict:** **PASS.** The April 25, 2025 live SPHEREx occultation is rock-solid and independently proves micron-sized (`~1–4 μm`) dust.

### Test A5 — Optical Artifacts, Hidden Spectra, and Empirical `W3 (12 μm)` Background-Galaxy Chance Alignment
- **Attack hypothesis:** (a) A faint purple horizontal bar appears on the star in Legacy Surveys DR10 cutouts—could it be a background galaxy? (b) Could the `9.2σ` AllWISE `W3 = 10.855` detection (`0.71"` offset) be a chance-aligned infrared-bright background galaxy?
- **Measured test:**
  - **Optical imaging:** SDSS DR18 imaging shows a completely clean, round, isolated stellar PSF with zero extended structure or nearby galaxies. The horizontal bar in Legacy DR10 (and its Tractor residual) is a standard CCD saturation bleed trail on a `G = 14.75` star. *(Note: SDSS catalog `i = 15.155` vs `r = 14.898` has an unphysical `r - i = -0.26` outlier; we therefore anchor our clean SED strictly to Gaia baseline + 2MASS + out-of-eclipse SPHEREx + NEOWISE + AllWISE W3.)*
  - **Empirical W3 chance-alignment calculation:** Querying IRSA `allwise_p3as_psd` directly in a `1.0°` radius cone (`3.1416 deg²`) around the star finds exactly **`219` clean sources (`cc_flags LIKE '000%'`, `w3snr >= 5`) with `W3 <= 10.90` and `W1 - W3 >= 2.0`**. Multiplying this local sky density by the `0.71"` match circle yields:
    $$P_{\text{chance}}(\le 0.71'') = 8.52 \times 10^{-6} \quad (\text{1 in } 117{,}394)$$
  - **Archival spectroscopy check:** Zero public spectra found in SDSS DR18, LAMOST DR7/DR9, or Gaia DR3/DR4 RVS (`G = 14.75` is below the bright RVS release cutoff).
- **Verdict:** **PASS.** Background galaxy contamination is extremely improbable (`1 in 117,000`), though high-angular-resolution mid-IR imaging (JWST/MIRI or VLT/VISIR) remains the definitive confirmation.

### Test A6 — Could There Be a Hidden Periodic Binary or Ring Orbit? (Critical Self-Correction!)
- **Attack hypothesis:** What if the dips are periodic (e.g., an eccentric eclipsing binary or single orbiting body) rather than stochastic debris clouds?
- **Measured test:**
  - Combined `197` optical epochs (`Gaia DR4 + ZTF DR22`, `4,005.8 d` baseline). A naive Lomb–Scargle scan peaks at `P = 109.937 d` (`power = 0.206`), and naive point-wise shuffling gives `perm FAP = 0.000`—a classic **trap** caused by multi-day dip autocorrelation (e.g., 5 clustered points during April 2019 falling in the same phase bin).
  - **Adversarial fix:** Collapsed all deep epochs (`Δm >= 0.50 mag`) separated by `<= 15 days` into **`15` independent occultation episodes** (`MJD 57172.3 .. 60571.9`, inter-event gaps ranging irregularly from `20.8 d` to `1,104.6 d`). A blind Rayleigh `Z_1^2` scan over `P = 15–400 d` (calibrated with 300 Monte Carlo uniform trials) gives `Z_1^2 = 4.84` at `109.94 d` (`single-trial p = 0.089`, **`blind LEE p = 1.000`**) and a global maximum `Z_1^2 = 10.34` at `26.15 d` (**`blind LEE p = 0.720`**).
- **Verdict:** **PASS (APERIODIC).** No statistically significant strict periodicity exists across 11 years.
- **Update (Test A9):** with `45` robust ATLAS + ASAS-SN episodes instead of `15`, this verdict no longer holds — the dips recur in a window every `109.2 d`. See Test A9 below.

### Test A7 — Profile-Likelihood Dust Bounds & Unseen Companion Limits
- **Profile-likelihood 2-blackbody fit** (incorporating the AllWISE `W4` `3σ` upper limit `< 3.5 mJy` and NEOWISE baseline `W1=13.00, W2=12.81`):
  - **`T_dust = 385 K` (90% CL: `340–425 K`)**, **`L_IR / L_* = 1.38%` (90% CL: `1.31–1.39%`)**, predicted `W4 = 1.03 mJy`, equilibrium orbital radius **`r_eq ≈ 0.39 AU`** (`v_K ≈ 44.6 km/s`, `P_orb ≈ 95 d`).
  - *Open physical caveat:* With only one `>5σ` thermal-excess band (`W3 = 11.6 μm`) plus mild `W2` excess and a `W4` upper limit, a multi-temperature dust distribution or silicate emission feature near `10 μm` could shift `T_dust` by `±100 K`.
- **Unseen binary limits:** `RUWE = 0.9996`, `AEN_sig = 0.0`, and `ipd_frac_multi_peak = 0` disfavor luminous/equal-mass astrometric binaries at `~0.3–5 AU`, but **do not rule out** a tight (`P < 10 d`) binary or a faint/wide (`P > 15 yr`) companion hosting a dusty circumsecondary disk.

---

### Test A8 (Community Add-On) — Do the Dips Pre-Date Gaia, and Are the Pan-STARRS1 Single-Epoch Dips Real?
- **Attack hypothesis:** The optical record in this bundle starts with Gaia DR4 (2014). Pan-STARRS1 was used only through its catalog *mean* magnitudes (Test A5). If the individual PS1 exposures (2009–2015) show dips, they could be saturation, bad PSF fits, or frame-wide zero-point errors rather than real occultations.
- **Measured test:**
  - Downloaded the **Pan-STARRS1 DR2 `Detection` table** for the target (`objID = 140461564450355992`, **`56` detections**, `42` clean with `psfQfPerfect > 0.95`, `MJD 55194.4–57042.7`) and for **12 same-field point-source control stars** (`i = 14.1–15.5`, `1.33'–8.79'` away, **`513` clean detections**). Dimming is measured per band against the 20th-percentile clean magnitude (same convention as the Gaia/ZTF baselines).
  - **Three dip nights, each seen in two consecutive exposures:**
    - **2012 Jan 19 (`MJD 55945.44–55945.59`):** `Δg = +0.435, +0.425 mag` and, 3.4 hours later, `Δr = +0.457, +0.460 mag` (33–34% blocked; nearly gray). `i` was normal 3.8 days earlier.
    - **2013 Nov 22 (`MJD 56618.58`):** `Δz = +2.225, +2.196 mag` (**86.9% blocked**). `z` was back to normal 25 days later.
    - **2015 Jan 20 (`MJD 57042.68`):** `Δy = +1.649, +1.666 mag` (**78.3% blocked**). `i` was normal 5.1 days earlier (four exposures).
  - **Same-exposure controls** (same filter, `|Δt| < 3 min`): `14` control detections in `[-0.018, +0.055] mag` (2012 `g`), `9` in `[-0.020, +0.052]` (2012 `r`), `8` in `[+0.002, +0.115]` (2013 `z`), `18` in `[-0.004, +0.137]` (2015 `y`).
  - **Whole-survey control rate:** `0/513` clean control detections reach `Δm >= +0.30 mag` (maximum `+0.248`, robust `σ = 0.018 mag`), versus **`8/42`** for the target.
  - **Photometry cross-check:** PSF and aperture magnitudes agree to `<= 0.04 mag` at every dip exposure, with `psfQfPerfect >= 0.996`.
- **Verdict:** **PASS.** The occultations are present in an independent ground-based survey before the first dip episode in the Test A6 list (`MJD 57172.3`), extending the directly sampled optical dip record back to January 2012. *Open caveat:* each PS1 dip is a single night in one band (two bands in 2012), so dip durations and in-dip colours are not constrained, and these nights are **not** yet folded into the Test A6 episode list.

---

### Test A9 (Community Add-On) — With 4× More Episodes, Are the Dips Still Aperiodic? (Overturns Test A6)
- **Attack hypothesis:** Test A6 rejected the naive `109.94 d` Lomb–Scargle peak using only `15` Gaia DR4 + ZTF episodes. With so few events a real quasi-period could not be distinguished from chance. Conversely, any period found in ground-based data could be an observing-window artifact, and the dips themselves could be survey systematics.
- **Measured test:**
  - **Data:** ATLAS forced photometry (`884` clean nights, 2015 Oct – 2026 Dec, difference fluxes) and ASAS-SN Sky Patrol V3 (`905` nights, 2012 Feb – 2026 Dec, `V` + `g`); `1,497` distinct nights combined. The two surveys agree on `292` common nights (flux correlation `r = 0.969`).
  - **ATLAS flux scale:** difference photometry has no absolute level, so the star's out-of-dip flux is **measured** from ATLAS forced photometry on the reduced (undifferenced) images: `5,127 μJy` (`o`) and `3,812 μJy` (`c`), the 70th percentile of `atlas_forced_phot_reduced.csv`. The previously assumed scale was `~6%` lower, which overstated dip depths. With the measured scale the November 2026 minimum is `13%` of normal in ATLAS against `15%` in ASAS-SN, and the reduced-image photometry itself puts the deepest nights at `~5–9%` of normal.
  - **Same-field controls (4 stars, `G = 14.56–15.13`, `1.3'–9.5'`):** ASAS-SN: **`0` dip nights** in any control (`888–915` nights each) vs **`243`** for the target. ATLAS: `3–6` control dip nights each, all but `<=1` on **`6` shared nights where `>= 2` controls dim together** (bad frames, removed from the target too: `236 → 233` dip nights). On the target's dip nights the controls sit at `97–99%` of normal in both surveys.
  - **Dip statistics:** dimmed by `>25%` on **`27.3%`** of nights; **`58` episodes** (gap `> 15 d`), **`45` robust** (`>= 2` dip nights, or the same night dimmed in both surveys); median span `17 d`, longest `54 d`.
  - **Pre-specified period (no look-elsewhere penalty):** at `P = 109.94 d` the `45` robust episode minima give Rayleigh `Z_1^2 = 18.1` (**window-preserving `p < 0.0005`**). Because ATLAS/ASAS-SN partly re-observe the events behind Test A6, the cleaner test uses only the **`34` robust episodes with no Test A6 event within `±20 d`**: `Z_1^2 = 13.6`, **`p < 0.0005`**.
  - **Blind scans:** best period `109.2 d` in every case. Window-preserving `p = 0.011` over `20–300 d`; only `p = 0.21` over `20–1500 d`, where `~3/4` of null maxima are the `~1 yr` observing-season peak. Gap-permutation null: `p = 0.06`.
  - **Sub-samples (scan `95–125 d`):** ATLAS only `109.81 d` (`p = 0.006`), ASAS-SN only `109.26 d` (`p < 0.001`), first half of baseline `108.05 d` (`p = 0.011`), second half `110.87 d` (`p = 0.016`). The dip-window centre is at the same phase in both halves (`+0.01` vs `−0.01` cycle).
  - **Folded dimmed fraction (tenths of a cycle):** `2%, 7%, 25%, 51%, 56%, 52%, 35%, 25%, 14%, 8%`.
  - **Independent check (Gaia DR4 epoch photometry, not used in the fit):** transits with `ΔG >= 0.30` by fifth of the cycle: `1/7`, `7/20`, **`11/14`**, `10/28`, `2/11` — the same fold.
  - **Ephemeris:** `P = 109.21 d` (bootstrap 16–84%: `108.74–109.67`), dip-window centre `T0 = MJD 60001.0 + N·P`; episode minima scatter by `20.6 d` rms; `36/49` cycles contain a robust episode.
  - **Window drift:** against the fixed cycle the dips ran `11–17 d` early in 2020–2022 and `~4 weeks` late in 2026. The local best period rises with time: `107.8 d` (2013–2018, `Z` within 2 of peak: `105.3–110.0`), `109.0 d` (2018–2023, `107.8–110.3`), `111.7 d` (2022–2027, `108.8–114.1`). A quadratic O−C fit to the `45` episode minima gives **`dP/dt = +0.37 d/yr`** (bootstrap 95%: `+0.06…+0.71`; `F = 6.9`, `p = 0.010` against independent scatter), but a random-walk phase wander of `4 d` per cycle produces curvature this strong in **`~20%`** of simulations, and per-episode scatter barely improves (`20.6 → 19.0 d`). The folded dip distribution stays single-peaked in 2012–2018, 2019–2023 and 2024–2027 (no second clump).
  - **Physical cross-check:** `P = 109.2 d` around `0.876 M_sun` is `a = 0.428 AU`, against the independent Test A7 dust blackbody radius `r_eq ≈ 0.39 AU`.
- **Verdict:** **QUASI-PERIODIC — Test A6 is overturned.** The occulting material returns to the line of sight every `109.2 d` within a window about `±22 d` wide, stable in phase over 14 years, and at an orbital radius that matches the warm dust. *Open caveats:* (1) it is a window, not a clock — about 1 in 6 episodes fall outside it (including the TESS 2022 drop, the SPHEREx 2025 event, and November 2026) and a quarter of cycles show no robust episode; (2) the window drifts: a period lengthening by `~0.4 d/yr` is favoured but not established, and a wandering clump is not excluded — the two readings differ by `~4 weeks` for the early-2027 window, so the next two windows are decisive; (3) the fully blind significance is modest (`p ≈ 0.01–0.06`); the strong evidence is the pre-specified period on out-of-sample episodes; (4) only episode minima are fitted, with no model of dip shape or window evolution.

---
### Test A10 (Community Add-On) — Does the 109 d Window Predict Dips It Was Never Fitted On?
- **Attack hypothesis:** The Test A9 dip window was derived from 2012–2026 data. If it is real it should also describe earlier, independent photometry; if it is an artifact of that data set, or if the period is changing quickly, it should fail there.
- **Measured test:**
  - **Data:** Catalina Sky Survey DR2 (`CSS_J102546.8+270316`, unfiltered `V`): `646` exposures on `164` nights, 2005 Apr – 2016 Apr. **`58/164` nights are dimmed by `>= 0.30 mag`**, the earliest on 2005 Apr 30 (`MJD 53490`, `+0.48 mag`). On `56/58` dip nights every exposure of the night is faint (median within-night scatter `0.017 mag`); all `Blend` flags are `0`.
  - **Same-field control stars, same nights:** the 4 control stars of Test A9 (`V = 14.6–15.2`, `1.3'–9.5'` away) were observed by Catalina on the same `164` nights. **`0` dip nights in `656` control-nights**; the largest dimming of any control on any night is `+0.04 mag` (night-to-night scatter `0.010–0.014 mag`), and on the `38` target dip nights before 2012 no control dims by more than `+0.03 mag`. The target dims by up to several magnitudes on those nights.
  - **Cross-check against ASAS-SN (2012–2016 overlap):** `24` Catalina nights have an ASAS-SN night within 1 d; fluxes correlate at `r = 0.961`; `10/10` Catalina dip nights are also dimmed in ASAS-SN and `0/14` normal nights are.
  - **Second instrument on a pre-2012 dip (WISE, with control stars):** the 2010 AllWISE multi-epoch photometry has two visits. On 2010 May 13–21 the star is normal (`W1 = 12.989`, `W2 = 12.834`, `W3 = 10.79`; equal to the later NEOWISE baseline). On **2010 Nov 19–20 it is fainter by `ΔW1 = +0.56 mag` (40% blocked) and `ΔW2 = +0.27 mag` (22%)** after subtracting the median Nov−May shift of 4 control stars (`+0.02…+0.06` in `W1`), and `W1` fades at `+0.22 mag/day` during the one-day visit. Catalina has the star `+1.12 mag` four nights earlier (`MJD 55516`) and `+1.49 mag` three weeks later. The dimmed visit is `−3 d` from the predicted window centre; the normal visit is `+26 d` (outside the window). *Side note:* `W3` was measured only in the May visit, i.e. out of dip, and the AllWISE catalogue `W1 = 13.23` is an average of a normal and a dimmed visit.
  - **Fixed Test A9 ephemeris (`P = 109.21 d`, centre `MJD 60001.0 + N·P`) on 2005–2011 (fully out of sample):** `24/43` nights dimmed inside the `±22 d` window vs `14/50` outside; mean dip offset `+9 d`; alignment `p < 0.00025` (window-preserving null). On 2012–2016: `11/30` vs `9/41`, offset `+18 d`, `p = 0.037`.
  - **Test A9 lengthening model (`dP/dt = +0.37 d/yr`) on 2005–2011:** `16/36` inside vs `22/57` outside, `p = 0.43` — it loses the dips, so that rate is too fast.
  - **Joint 2005–2026 list (`73` episodes; `28` from Catalina alone):** one period **`P = 108.79 d`** (bootstrap 16–84%: `108.59–109.02`); **`dP/dt = +0.11 d/yr`** (bootstrap 95%: `+0.02…+0.19`, `F = 7.0`). Local best period by era: `106.2 d` (2005–2011), `108.7 d` (2011–2017), `109.1 d` (2017–2022), `111.7 d` (2022–2027).
  - **Has the window changed size? (each era folded on its own best local period):** spread of dip nights about the window centre `±19.7 ± 2.1 d` (Catalina 2005–2011), `±17.3 ± 2.4` (2016–2019), `±14.8 ± 1.7` (2019–2022), `±18.5 ± 2.1` (2022–mid 2024), `±19.4 ± 2.0` (mid 2024–2026). Between the two halves of the ATLAS era the change is `+3.7 ± 2.2 d` (`1.7σ`). The share of nights dimmed (`25–32%` in ATLAS + ASAS-SN), the contrast (`53–55%` dimmed inside the window vs `5–12%` outside), and the length and depth of episodes show no trend. **The window drifts in time but does not measurably widen.** (The local period of the last era, `~116 d`, rests on 8 cycles and is poorly constrained.)
  - **PTF (2009–2014, `g`/`R`):** only `16` points on `10` nights; none dimmed by `>= 0.30 mag` (max `+0.26`), and only `3` fall inside the predicted window. Consistent with the cycle, too sparse to add weight.
- **Verdict:** **PASS.** The dipping goes back at least to 2005, and the ~109 d window holds over 21 years with a slow drift, slower than Test A9 suggested. *Open caveats:* (1) the 2005–2011 dips are seen by one optical survey only (with clean control stars, and one of them confirmed in the infrared by WISE); (2) sampling is only ~15 nights per year and `21` of `34` Catalina episodes are single nights; (3) the deepest nights reach `V ≈ 19–20`, near the survey limit, so depths beyond ~3 mag are unreliable; (4) the random-walk alternative to a secular drift (Test A9) is not re-tested here.

---

## Priority Follow-Up Observations Requested from the Community

1. **Medium/High-Resolution Optical Spectroscopy** (e.g., NOT/FIES, TNG/HARPS-N, Keck/HIRES, VLT/UVES, MMT/Hectochelle): measure radial velocity (test for unseen companion), `Li I 6708 Å` (definitive age), `Hα` / `Ca II H&K` activity, `v sin i`, and `[Fe/H]`.
2. **Active Photometric Monitoring** (amateur/robotic `0.3–1 m` telescopes at `g/r/i`): the star (`G = 14.77` baseline, dipping to `18.4`) has a `~38%` duty cycle—simultaneous multi-band photometry (`u/g/r/i/z/J/H/K`) during a deep dip will map grain-size evolution in real time.
3. **JWST/MIRI (`5–28 μm`) Spectroscopy:** directly test for the `10 μm` crystalline silicate / silica collision signature (as in `BD+20 307` and `ASASSN-21qj`) and rule out any compact sub-arcsecond background source.
