# Round 3B Independent Adversarial Red-Team Referee Report
**Target:** `Gaia DR4 728670102601913728` / `AllWISE J102546.80+270316.3`  
**Audit Standard:** *Nature Astronomy* / *ApJ* Adversarial Pre-Submission Audit  
**Methodology:** Zero trust in prior summaries. Every headline claim independently re-audited directly from raw FITS images, Gaia DR4 Parquet/CSV tables, ASAS-SN/ATLAS target & control light curves, and standalone first-principles N-body / radiative-transfer / Monte Carlo scripts under `analysis/deep_forensics_2026/data/round3_red_team/`.

---

## Executive Red-Team Scorecard (All 7 Headline Claims + Bonus Cross-Round Kill-Shot)

| # | Headline Claim Audited | Verdict | Surviving Safe Claim (Publishable) | Mandatory Corrections / Kills Before Publication |
|---|---|---|---|---|
| **1** | **1935 & 1938 Harvard Glass Plate (DASCH) Eclipses (91-Yr Longevity)** | **PASS-WITH-CAVEAT** | **91-year dipping longevity (1935–2026) is genuine and uncontaminated** by the `atlas.csv` twin bug: `1935-01-12 mc27606` (`ΔB > +1.5 mag`, empirical $3\sigma$) and `1938-03-21 a20044` (`ΔB ≈ +0.96 ± 0.15 mag`, recovered 31 d later on same telescope `a20094`). | **(1) KILL `1935-01-13 rh06410` as a "10-hr independent confirmation"**: empirical blank-sky SNR proves `B=15.65–16.00` comparison stars are themselves undetected (`0.10–1.08σ`). **(2) Downgrade `mc27606` `B > 17.94 (ΔB > +2.02)`** (uncorrelated noise + quadratic extrapolation) to conservative **`B > 17.4–17.5 (ΔB > +1.5 mag)`**. |
| **2** | **2005 Feb 16 GALEX Near-UV Eclipse (`5.66σ`) & `φ = +0.50` Antipodal Claim** | **PASS** | **100% bulletproof astrophysical NUV eclipse:** `r_det = 0.4616° < 0.50°` identical across AIS V1, AIS V2, and MIS Deep; `flags=[0]`, `rrhr=93.1–94.1 s`; zero PSF broadening; exact Poisson **`5.68σ` (`p=6.59e-9`, `r=7.5"`)** (`5.21σ` even with conservative field scaling; `4.47σ` MIS-independent V1-vs-V2); exact antipodal phase **`φ = +0.499 ± 0.058`** on canonical 2005–2024 clock. | None required — strongest single archival discovery in the paper. (Note: must use canonical `P_0 = 108.64 d`; stale `109.15 d` shifts `φ` to `-0.32`.) |
| **3** | **`P = 108.64 d` Clock, `5.7σ–5.9σ` April 2025 Two-Way Flip, & `σ_v < 13.7 m/s`** | **PASS-WITH-CAVEAT (DOWNGRADE SIG.)** | **Real astrophysical two-way regime shift** independently confirmed by ASAS-SN `g` ALONE, ATLAS `o+c` ALONE, and SPHEREx `D1` (all 4 ASAS-SN & 4 ATLAS controls flat to `< 1.2%`). Exact Keplerian-shear math verified (`σ_{v,t} < 13.7 m/s`, `σ_a/a < 6.44e-4`). | **DOWNGRADE `5.7σ–5.9σ` (`p ~ 10^-9`) to `3.0σ–3.5σ` (`p_LEE = 2.0e-4` to `1.4e-3`)!** Naive night-level Fisher tests ignore within-orbit autocorrelation and split-date look-elsewhere. Clarify `σ_v < 13.7 m/s` constrains **tangential** dispersion (`σ_{v,⊥} < 1.08 km/s` for radial/vertical kicks). |
| **4** | **`4.19σ` Gaia DR4 `XP_EPOCH` Near-UV Turnover, Fluffy Porous Champion (`χ²=11.7`), & NEOWISE Fading** | **PASS-WITH-CAVEAT (DOWNGRADE)** | **Near-UV flattening (`350–500 nm`) is 100% astrophysical — NOT an additive BP background/stray-light floor** (identical in moderate `0.40–1.05 m` vs deep `≥ 1.45 m` dips; BG floors `≤ 0 e-/s`; **`8/8` independent visits** have `β_UV < β_red`, `t = -5.47, p = 9.4e-4`, `3.31σ`). Fluffy porous carbonaceous silicates (`χ² = 11.7`) are the *preferred blowout-bound* dust model. | **(1) Downgrade `4.19σ` to `2.4σ–3.3σ`** (`4.19σ` double-counted `525 nm` and ignored Gaia BP Hermite bin covariance: `2.43σ` under R2C fiducial covariance, `3.31σ` 8-visit t-test, `3.55σ` uncorrelated). **(2) Soften "ONLY viable dust model"**: compact sub-blowout grains (`χ² = 12.4–15.1`) escape in `t_blow = 21–35 d ≈ t_coll = 26 d`! **(3) KILL the NEOWISE `W2` "25-yr cascade age"**: trend is only **`1.65σ`** (`p=0.10`) and contradicts 1935/1938 longevity! |
| **5** | **Gaia DR4 Companion Exclusion Map ("Total Desert `0.14–200,000 AU`") & `ipd_gof_harmonic_amplitude`** | **DOWNGRADE** | Strong exclusion of dark companions **`> 40–100 M_J` at `0.8–7 AU`**, comoving companions **`> 775 AU`**, and coplanar MS binaries **`P < 5.5–10 d`** (TESS). `ipd_gof_harmonic_amplitude = 0.1341` (67th percentile) is normal; `RUWE_DR4 = 1.053`, VIM null `< 58 μas` (95%). | **KILL "Total companion desert `0.14–200,000 AU`"!** Three blind spots exist: **(i) `a = 15–500 AU`** (acceleration limit `> 0.49 M_☉` at `15 AU`, `> 1.57 M_☉` at `20 AU`, unconstrained at `30–100 AU`); **(ii) `a = 0.18–0.43 AU`** (`M_2 < 0.27–0.85 M_☉` allows low-M/BD); **(iii) luminous photocenter cancellation (`40%–85%` for `0.6–0.8 M_☉`)** + `1.4×` edge-on 1D-AL factor. Do NOT cite `step2 raw_psf_audit` (`NaN`). **Enforce Round 2B's KILL of the `3.4σ` RVS broadening (`1.20σ`, `p_emp = 0.175–0.290`)!** |
| **6** | **3D Galactic Kinematic Age (`6–8 Gyr`, `P(<100 Myr) = 10^-13`) & Runaway Stripping (`0.14 AU`)** | **PASS-WITH-CAVEAT** | **Youth (`< 100–300 Myr`) is decisively ruled out** jointly by 3D kinematics (`Z_max = 0.99 kpc, J_z = 14.8 kpc km/s, W_0 = 43.5 km/s`; even hotter `Z_max = 1.16 kpc` if RV is `+54.7 km/s`), GALEX UV `(NUV-J)_0 = 7.41`, and zero Hα/X-ray. Median kinematic age **`~6–8 Gyr`** (68% CI `3–11 Gyr`, robustly `> 1–2 Gyr`). `a_strip = 0.140 AU` math verified. | **DROP `P(<100 Myr) = 10^-13`** (fragile Gaussian-tail artifact; Ting & Rix `J_z` gives `5.5e-7`, and 2×–3× outer-disk flare / bar scattering allows `P(< 3 Gyr) = 16.5%–24.4%`). Qualify `a_strip = 0.14 AU` (applies to perpendicular `73.8 km/s` kick of a pre-existing disk; vertical-only `43.5 km/s` gives `0.40 AU`, and does not preclude post-ejection dust creation). |
| **7** | **Trojan Dust Fountain (`M_p ≈ 0.165 M_J`) & Hybrid C+A Architecture** | **PASS-WITH-CAVEAT (DOWNGRADE CERTAINTY)** | **Strongest working physical hypothesis** for 91-yr phase-locked dipping with zero shear. Our 500-orbit 3D `DOP853` N-body integration **confirms `0.165 M_J` stably holds L4 Trojans up to `i = 40°` (`H/R ≤ 0.64`)**, and 20% C + clump multiple scattering refines `H/R` from `0.275` (`i=16°`) to **`0.14–0.20` (`i=8°–12°`)**. | **(1) Downgrade `M_p = 0.165 M_J` to conditional**: pinned ONLY by an unconfirmed `2.6σ` OOS-failing `9.65–9.87 yr` libration candidate (`M_p` otherwise `~0.05–1.0 M_J`). **(2) Flag simultaneous Apr 2025 core collapse (`22/24 -> 0/4`)** as an open challenge for a steady multi-body L4 swarm. **(3) Note cascade lifetime `≤ 1 Myr << 7.5 Gyr`** (still transient). **(4) Strip Round 2C's Hybrid C+A of its falsified `3.4σ` RVS claim & coplanar `3.4–5 d` M-dwarf** (killed by Round 2B!). **(5) Keep `M4a` (fixed `108.64 d` exact-`180°` flip, `ΔBIC = -4.22` better!) vs `M4b` (`P_2 ≈ 115 d`) open until Feb–Mar 2027!** |

---

## Detailed Forensic Findings by Attack

### Attack #1: 1935 & 1938 Harvard Glass Plate (DASCH) Eclipses
**Audit Scripts:** `attack1_dasch_audit.py`, `attack1b_dasch_fullfield.py` | **Verdict: PASS-WITH-CAVEAT**

1. **Contamination Audit (`dasch_dr7_lc_atlas.csv` vs `dasch_dr7_lc_apass.csv`):**
   - Confirmed `dasch_dr7_lc_atlas.csv` tracks the `B_syn = 15.99` twin neighbor (`Gaia DR4 728669896443484544`) at median separation `79.77"`, whereas `dasch_dr7_lc_apass.csv` tracks the true target at median separation `2.99"`.
   - Crucially, this bug did **NOT** contaminate the raw FITS cutout proof: in `apass.csv` (true target), both `mc27606` (`lim=16.47`) and `a20044` (`lim=16.23`) were genuine catalog non-detections while `atlas.csv` (twin) detected the twin at `15.39` and `15.62`. Our independent aperture photometry on all 9 raw `835 × 835` (`20' × 20'`, `1.440"/pix`) FITS cutouts—using Gaia DR4 proper motion back-propagated by `Δt = -82.5 yr` (`ΔRA* = +1.04", ΔDec = -0.66"`, total `1.23"` shift), multi-star WCS registration, and **empirical blank-sky aperture noise (`emp_sig` across 800 star-free sky apertures)**—directly checks the true target against `B = 15.65`, `15.93`, `15.99 (twin)`, `16.57`, and `17.09–17.21` field stars:

| Plate (UTC) | `r_center` | Target `SNR_emp` (`SNR_an`, `pk`) | Twin `B=16.00` `SNR_emp` (`pk`) | `B=15.97` `SNR_emp` | `B=15.65` `SNR_emp` | `B=17.09–17.21` `ap_snr` | Red-Team Verdict |
|---|---|---|---|---|---|---|---|
| `1920-01-19 mc16606` | `2.63°` | **19.5** (37.7, 11.2) | 14.4 (8.2) | — | — | 9.4–13.2 | Quiescent (Target `1.36×` Twin) |
| `1935-01-05 mc27590` | `3.70°` | **8.35** (15.3, 4.9) | 8.04 (6.9) | — | — | 0.7–9.3 | Quiescent (7.6 d pre-eclipse) |
| **`1935-01-12 mc27606`** | **`3.23°`** | **1.65** (3.55, 2.18) | **20.08** (10.01) | **20.74** | **26.17** | **10.7–12.4** | **CONFIRMED DEEP ECLIPSE (`ΔB > +1.5 m`, clean glass!)** |
| **`1935-01-13 rh06410`** | `N/A` | **0.11** (0.92, 1.19) | **1.08** (2.35) | **0.94** | **0.10** | — | **FAIL AS CONFIRMATION! Plate too shallow (`lim=15.89`) for ANY `B≈16` star!** |
| `1935-03-10 rh06485` | `2.32°` | **6.61** (40.7, 8.2) | 5.74 (5.5) | 4.60 | 8.17 | 15.0–23.6 | Recovered (Target `1.15×` Twin) |
| `1938-03-08 mc29434` | `3.46°` | **12.62** (25.6, 6.7) | 11.78 (7.9) | 11.97 | 13.97 | 9.1–14.6 | Quiescent (13.7 d pre-eclipse) |
| **`1938-03-21 a20044`** | **`2.70°`** | **6.31** (8.75, 2.99) | **14.41** (5.30) | **17.72** | **20.01** | **7.2–10.0** | **CONFIRMED ECLIPSE (`ΔB ≈ +0.96 ± 0.15 m`, clean glass!)** |
| `1938-04-21 a20094` | `1.73°` | **25.40** (25.3, 8.2) | 21.20 (9.0) | 21.50 | 27.71 | — | Full recovery on **same 24-in Bruce telescope** (31 d later!) |
| `1939-03-20 mc30045` | `3.57°` | **21.67** (45.7, 10.3) | 18.64 (9.7) | 22.14 | 20.48 | 16.9–23.1 | Quiescent (Target `1.16×` Twin) |

2. **Two Mandatory Corrections Caught by Red-Team Audit:**
   - **KILL #1 — `1935-01-13 rh06410` is NOT an independent 10-hour confirmation:** On this 3-inch Ross-Fecker plate (`lim = 15.89`), emulsion/scanner spatial correlation inflates true aperture noise over naive `mad * sqrt(n_ap)` by **`8.1×`**. Consequently, **every `B = 15.65–16.00` comparison star is undetected (`SNR_emp = 0.10, 0.94, 1.08`)**! The prior `apSNR = 7.14 vs 3.26` claim was an uncorrelated-pixel noise illusion. Drop `rh06410` as a confirmation; keep only `mc27606` (which already stands solidly on its own against 6 calibrators down to `B = 17.21`).
   - **DOWNGRADE #2 — `mc27606` upper limit `B > 17.94 (ΔB > +2.02)` is extrapolated:** Script `03e` used uncorrelated pixel noise (underestimating true `emp_sig` on `mc27606` by `1.93×`) and extrapolated a degree-2 polynomial past the faintest calibrator (`B = 17.21`, detected at `ap_snr = 12.36`, `SNR_emp ~ 6.4σ`). The non-extrapolated, empirical-noise `3σ` limit is **`B > 17.4–17.5` (`ΔB > +1.5 mag`, 99.7% CL)**. Neither `mc27606` nor `a20044` shows scratches, plate-edge masking (`zero_dist = 999 px`), or WCS mis-registration (`±3 px` grid scan confirms `mc27606` max `SNR_emp ≤ 3.1`, `a20044` max `≤ 5.4–6.3`).

---

### Attack #2: 2005 Feb 16 GALEX Near-UV Eclipse (`5.66σ`) & `φ = +0.50` Antipodal Claim
**Audit Script:** `attack2_galex_audit.py` | **Verdict: PASS (100% BULLETPROOF)**

1. **Detector-Edge Geometry (`r_det`) & Instrumental Forensics:**
   - Directly from raw GALEX FITS headers (`CRVAL1 = 156.1433°, CRVAL2 = +26.6795°`, matching `RA_CENT/DEC_CENT` in coadd & MIS), the target's radial distance from the GALEX circular MCP detector center (`R_FOV = 0.625°`) is **`r_det = 0.4616°` (`73.8%` of FOV, safely inside `< 0.50°`)** and **IDENTICAL across all three epochs** (`AIS Visit 1: 2004-04-24`, `AIS Visit 2: 2005-02-16`, `MIS Deep: 2011-02-23`)!
   - `AIS Visit 2` (`EXPTIME = 109.05 s`, `rrhr = 93.14–94.09 s` across `r ≤ 12"`, `<1%` variation, `flags = [0]`, zero dead pixels) has **LONGER** effective exposure than `AIS Visit 1` (`78.1 s`), yet zero counts above sky:
     - `r = 4.5"`: `8` obs vs `33.63` MIS-pred (`sky = 7.27`) $\to$ exact Poisson **`p = 1.30e-7` (`5.15σ`)**; V1-vs-V2 binomial `4.21σ`.
     - `r = 6.0"`: `13` obs vs `43.47` MIS-pred (`sky = 13.04`) $\to$ **`p = 5.93e-8` (`5.30σ`)**; V1-vs-V2 `4.03σ`.
     - `r = 7.5"`: `16` obs vs `51.63` MIS-pred (`sky = 19.82`) $\to$ **`p = 6.59e-9` (`5.68σ`)**; V1-vs-V2 **`4.47σ`** (reproducing prior `5.66σ` to `0.02σ`).
     - `r = 9.0"`: `26` obs vs `61.18` MIS-pred (`sky = 28.62`) $\to$ **`p = 3.22e-7` (`4.98σ`)**.
   - **±15" Shifted-Source Search in V2:** Maximum `r = 6"` counts anywhere within `15"` of target is `21` (`sky = 13.1`) at `(+4", +14")` — zero astrometric shift or PSF smear.
   - **Independent 38-Source Field Control & PSF Concentration Audit:** Across `N = 11` bright field sources (`F_MIS ≥ 15 μJy`, extending out to `r_det = 0.558°`), median PSF concentration `F(4.5")/F(10.5")` is **`0.667` (MIS), `0.730` (V1), `0.737` (V2)** (zero edge broadening!) and median flux ratios are **`V1/MIS = 1.044`, `V2/MIS = 1.023`**. (The lower `0.878` median across all 38 sources down to `5 μJy` is Eddington bias from selecting on MIS; even applying that worst-case `0.878` scaling yields **`p = 9.55e-8` (`5.21σ`)** at `r = 7.5"` and `4.80σ` at `r = 6.0"`!)
2. **Exact Antipodal Phase Verification (`MJD 53417.2587`):**
   - Canonical 2005–2024 deep-dip clock (`P_0 = 108.6435 ± 0.1462 d, T_0 = 57708.82 ± 2.47`): **`N_cyc = -39.501`, `φ = +0.4987 ± 0.0578` (`+54.2 ± 6.3 d`)** — dead-on antipodal!
   - 2005–2024 GLS clock (`P = 108.8305 d`): `φ = -0.451 ± 0.057`; 2005–2026 M0 (`108.753 d`): `φ = -0.462 ± 0.059`. *(Warning: stale Round-1 `P = 109.15 d` shifts it to `φ = -0.318`; never use `109.15 d`!)*

---

### Attack #3: The `P = 108.64 d` Clock, April 2025 Two-Way Flip, & `σ_v < 13.7 m/s`
**Audit Scripts:** `attack3_clock_and_flip_audit.py`, `attack3b_fast_finish.py` | **Verdict: PASS-WITH-CAVEAT (DOWNGRADE `5.7σ–5.9σ` TO `3.0σ–3.5σ`)**

1. **Per-Survey Independence & 2025–2026 Control-Star Zero-Point Audit (100% PASS):**
   - **ASAS-SN `g` ALONE (`2016–2026`):** Core (`|Δt| ≤ 20 d`) collapses from **`14/19` cycles (`med pk 2.43 m`) $\to$ `0/4` cycles (`[0.44, 0.12, 0.44, 0.78]`, `cyc Fisher p = 0.014, MWU p = 0.0052`)** while antipodal (`|φ| ≥ 0.25`) explodes from **`3/20` cycles (`0.41 m`) $\to$ `4/4` cycles (`[4.25, 2.06, 2.96, 2.05]`, `cyc Fisher p = 0.0033, MWU p = 9.4e-5`)**!
   - **ATLAS (`o+c`) ALONE (`2016–2026`):** Core collapses from **`19/22` cycles (`2.20 m`) $\to$ `0/4` post-Apr-2025 cycles (`[0.37, 0.65, 0.33, 0.66]`, `MWU p = 5.2e-4`)** while antipodal explodes from **`2/24` cycles (`0.27 m`) $\to$ `4/5` cycles (`[2.63, 1.20, 1.82, 0.08, 2.13]`, `cyc Fisher p = 0.0030, MWU p = 0.0053`)**!
   - **Simultaneous Multi-Survey / Space Confirmation on Every Post-2025 Antipodal Cycle:** `EP 77B (Apr 2025)`: ATLAS `o` (`2.63 m`) + ASAS-SN `g` (`4.25 m`) + **SPHEREx `D1` (`1.84 m`)**; `EP 80 (Dec 2025)`: ATLAS `o` (`1.20 m`) + ASAS-SN `g` (`2.06 m`); `EP 83 (Mar 2026)`: simultaneous same-night ATLAS `o` (`1.71 m`) + ASAS-SN `g` (`2.96 m`) on `MJD 61126.3`; `EP 86 (Nov 2026)`: simultaneous within 33 minutes ATLAS `c` (`2.13 m`) + ASAS-SN `g` (`2.05 m`) on `MJD 61358.6`!
   - **All 8 Control Stars Rock-Solid in 2025–2026:** All 4 ASAS-SN `g` controls have `Δmed = -0.47%` to `+0.43%` (`MAD = 5.4–9.0%`); all 4 ATLAS `o` difference-flux controls have `Δmed = +0.00%` to `+1.20%` (`MAD = 2.8–3.4%`, zero spurious dip storms).
2. **CRITICAL STATISTICAL DOWNGRADE — 5,000-Trial Autocorrelation-Safe Look-Elsewhere (LEE) Monte Carlo:**
   - **The Fatal Flaw in Round 2A's `5.7σ–5.9σ` (`p ~ 10^-9`) Claim:** Consecutive nights inside a 10–25 day eclipse are strongly autocorrelated; treating 69 nights across 4 post-2025 cycles as 69 independent Bernoulli trials AND evaluating at a post-hoc split date inflates the significance by **`~2.5σ`**!
   - Scanning ALL half-cycle split dates (testing both flip directions) across 5,000 orbit-block-permuted stationary nulls (which preserve 100% of within-orbit autocorrelation and exact solar-conjunction cadence):
     - **`2016–2026 (min_n=5)`:** Cycle-level binary Fisher **`p_LEE = 4.00 × 10^-4` (`3.35σ`)**; Orbit-block Night Fisher **`p_LEE = 6.00 × 10^-4` (`3.24σ`)**; Cycle peak-depth MWU `p_LEE = 3.50 × 10^-3` (`2.70σ`).
     - **`2005–2026 (min_n=5)`:** Cycle-level binary Fisher **`p_LEE = 8.00 × 10^-4` (`3.16σ`)**; Orbit-block Night Fisher **`p_LEE = 2.00 × 10^-4` (`3.54σ`)** (`min_n=3`: `2.99σ` / `3.54σ`).
   - **Honest Headline:** Report the April 2025 two-way flip as a **`3.0σ–3.5σ` (`p_LEE = 2×10^-4` to `1.4×10^-3`)** autocorrelation-safe, look-elsewhere-corrected regime shift — completely real, multi-survey verified, and scientifically exciting without an indefensible `5.9σ` inflation!
3. **Exact Keplerian-Shear Velocity Bound (`σ_v < 13.7 m/s`):**
   - Math **verified to 3 digits**: `dσ_t/dt < 0.3526 d/yr` $\implies$ `(0.3526 / 365.25) / 3 × 42,430 m/s = 13.67 m/s` (`13.75 m/s` at `M_* = 0.876 M_☉`), `σ_a/a < 6.44 × 10^-4`.
   - **Required Physics Qualifier:** From `δP/P = 3 (δv_t/v_K) + (3/2)(δv_r² + δv_z²)/v_K²`, `< 13.7 m/s` strictly bounds the **tangential (azimuthal)** velocity dispersion `σ_{v,t}` of a passively shearing swarm; purely radial/vertical kicks enter at second order (`σ_{v,⊥} < 1.08 km/s` — still `~8–11×` below `v_z ≈ 8–12 km/s`!).

---

### Attack #4: `4.19σ` Gaia DR4 `XP_EPOCH` Near-UV Turnover, Fluffy Porous Dust Champion, & NEOWISE `W2`
**Audit Script:** `attack4_xp_dust_audit.py` | **Verdict: PASS-WITH-CAVEAT (DOWNGRADE `4.19σ -> 2.4–3.3σ`, SOFTEN UNIQUENESS, KILL `1.65σ` W2 AGE)**

1. **Additive Background / BP Stray-Light Floor Attack — COMPLETELY REFUTED (100% ASTROPHYSICAL!):**
   - Directly measuring raw unnormalized and PhotPipe-normalized fluxes from `XpEpochSpectrumGoldenSample_728670102601913728.parquet` (`60` clean transits, `18` dips with `ΔG ≥ 0.40`):
     - **MODERATE dips (`0.40 ≤ ΔG ≤ 1.05`, `N = 9`, raw BP `350–432 nm` flux still `53%–58%` of baseline):** `A(350)/A(550) = 0.938 ± 0.149`, `A(378) = 1.038 ± 0.090`, `A(402) = 1.062 ± 0.068`, `A(432) = 1.027 ± 0.047`, `A(475) = 1.032 ± 0.040` (`β_UV = +0.081 ± 0.162` vs `β_red = +0.384 ± 0.070`).
     - **DEEP dips (`ΔG ≥ 1.45`, `N = 4`, raw BP flux `9%–14%` of baseline):** `A(350) = 1.251 ± 0.306`, `A(378) = 1.094 ± 0.147`, `A(402) = 1.010 ± 0.080`, `A(432) = 1.032 ± 0.051`, `A(475) = 1.043 ± 0.046` (`β_UV = +0.116 ± 0.196` vs `β_red = +0.491 ± 0.067`).
     - **`Deep - Mod` difference at `350, 378, 402, 432, 475 nm`:** `+0.92σ, +0.33σ, -0.50σ, +0.07σ, +0.20σ` — **statistically identical!**
     - **Explicit additive background floor fit (`e-/s`):** `-4.4 ± 5.0` (`350 nm`), `-2.2 ± 3.4` (`378 nm`), `-0.5 ± 6.1` (`402 nm`), `-8.8 ± 6.9` (`432 nm`) — **ZERO positive floor** (and zero Spearman correlation with dip depth: `r = -0.147, p = 0.573`).
     - **Model-free Independent-Visit Sign & t-Test:** **`8 out of 8` independent Gaia visits** (`visits 7, 16, 17, 18, 19, 25, 26, 29`) individually exhibit `β_UV(405–550) < β_red(550–840)`, with mean `Δβ = -0.283 ± 0.052`, **`t = -5.47` (`dof = 7`, 1-sided `p = 4.68 × 10^-4`, 2-sided `p = 9.36 × 10^-4`, `3.31σ`)**!
2. **Mandatory Downgrade of `4.19σ` $\to$ `2.4σ–3.3σ`:**
   - Script `06b` double-counted `V1_525nm` in BOTH `<= 550` and `>= 520` fits AND treated all 14 bins as uncorrelated!
   - Non-overlapping uncorrelated fits (`350–525` vs `575–990 nm`) give **`3.55σ`** (`3.36σ` on raw unnormalized XP; `3.87σ` continuous broken power law).
   - **Applying Round 2C's own Gaia XP Hermite prism correlation matrix (`L_BP = 65 nm, L_RP = 85 nm, ρ_cross = 0.10`) drops the broken-power-law turnover to `Δχ² = 5.92` (`2.43σ`)** (`2.87σ` mild correlation `L_BP = 35 nm`; `2.23σ` strong correlation `L_BP = 110 nm`)!
   - 500-draw independent-visit cluster bootstrap gives `Δβ = -0.297 ± 0.076` (`P(Δβ ≥ 0) = 0.0057`). Quote honestly as **`~2.4σ–3.3σ` (`8/8` independent visits)**!
3. **Mandatory Softening of Fluffy Porous "Uniqueness" (Blowout vs Collisional Timescale):**
   - Round 2C dismissed compact sub-blowout carbonaceous-silicate grains (`silica_carb_85_15`: `χ² = 12.4`; `forst_carb_85_15`: `χ² = 13.2`; `sil_carb_85_15`: `χ² = 15.1` — within `Δχ² = 0.7–3.4` of `por85_sil_carb20`'s `χ² = 11.7`!) solely because `β_max = 0.77–0.84 > 0.50`.
   - **Exact Radial Blowout Integration from `r_0 = 0.427 AU`:** For `β = 0.77–0.84`, a compact sub-blowout grain takes **`t(r_0 → 1.5 r_0) = 21.2–22.3 d`** and **`t(r_0 → 2.0 r_0) = 33.3–35.1 d`** to escape the warm dust zone—**VIRTUALLY IDENTICAL to the porous aggregates' own collisional destruction lifetime (`t_coll = 26 d`)**! Both models therefore require the same `~10^15 g/s` steady-state collisional replenishment. Fluffy porous aggregates (`P = 75–85%`, `15–20% C`) remain the **preferred radiation-pressure-bound champion (`χ² = 11.7`, free-`r = 0.433 AU`)**, but continuously replenished compact sub-blowout silicates (`a_min ≈ 0.12–0.16 μm`) CANNOT be declared ruled out until UV (`200–350 nm`) dip colors or JWST/MIRI `8–22 μm` spectra break the degeneracy.
4. **KILL the NEOWISE `W2` "25-Year Cascade Age" (`1994–2009 CE` Onset):**
   - Quiescent NEOWISE `W2` fading is only **`+0.0800 ± 0.0484 mag/dec` (`1.65σ`, `p = 0.10`)** (`W1`: `+0.0215 ± 0.0269`, `0.80σ`). Inverting a statistically insignificant `1.65σ` slope to a `~1994–2009` collision onset directly contradicts the 1935/1938 Harvard plate eclipses and MUST be removed!

---

### Attack #5: Gaia DR4 Companion Exclusion Map, Photocenter Cancellation, & Close-Binary Audit
**Audit Script:** `attack5_6_companion_and_age_audit.py` | **Verdict: DOWNGRADE ("Total Desert `0.14–200,000 AU`" IS FALSE)**

1. **What IS Verified Solid:**
   - Gaia DR4 `RUWE = 1.053`, `AEN = 0.0487 mas`, `ipd_gof_harmonic_amplitude = 0.1341` (66.8th percentile, `+0.57σ` among 672 field stars), VIM null (`< 58 μas` 95% CL), zero comoving stars within `1°`, and strong dark-companion exclusion **`M_2 < 40–100 M_J` (`0.04–0.10 M_☉`, 95–99.7% CL) across `a = 0.8–7 AU`** (`P = 0.8–20 yr`).
   - Round 2B's TESS Sector 48 close-binary exclusion (`100%` exclusion of coplanar `0.15–0.65 M_☉` MS binaries at `P = 0.25–5.5 d`, `67–85%` at `7–10 d`; ellipsoidal exclusion of ANY `M_2 ≥ 0.30 M_☉` including WDs at `P ≤ 1.2 d`) passes independent formula verification to `< 5%` (actually `+12%` stronger on `A_ell` at canonical `R_* = 0.885 R_☉`).
   - **CRITICAL CROSS-ROUND ENFORCEMENT:** Round 2B's falsification of the Round-1 `3.4σ` Gaia RVS `40 km/s` broadening (`Δχ² = +1.44`, `1.20σ`, `p_emp = 0.175–0.290`; `Ca II 8662` sharp) is **DECISIVE** — EVERY reference to a `3.4σ` RVS broadening detection in Round 2C MUST be purged!
2. **Four Loopholes That Kill the "Total Companion Desert (`0.14–200,000 AU`)" Overclaim:**
   - **Blind Spot #1 (`a = 15–500 AU`, `ρ = 0.02"–0.65"`):** In `step6`, the 7-parameter acceleration 99.7% limit degrades to **`M_2 < 0.494 M_☉` at `15 AU`**, **`< 1.57 M_☉` at `20 AU`**, and **`None` (unconstrained) at `30–100 AU`**, while 20-yr PMA (`ul997 = 9.3 mas/yr`) provides zero mass constraint at `d = 775 pc`, and seeing-limited imaging (`~0.8"`) only resolves `> 620 AU`. Low-mass M-dwarfs and WDs at `15–500 AU` are **NOT excluded**!
   - **Blind Spot #2 (`a = 0.18–0.43 AU`, `P = 30–109 d`):** Gaia DR4 dark-companion 95%/99.7% limits are only `M_2 < 0.27–0.85 M_☉` (`< 0.35 M_☉` at `P = 109 d`) — wide open for giant planets, brown dwarfs, and low-mass M dwarfs!
   - **Loophole #3 (Luminous Photocenter Cancellation + Edge-On `1.4×` Projection):** For `M_2 = 0.50, 0.60, 0.70, 0.75, 0.80 M_☉` MS stars, `|q/(1+q) - f_L|` suppresses `α_phot` by **`26%, 41%, 61%, 74%, 85%`** (reducing a `0.70–0.80 M_☉` companion at `0.43 AU` to `α_phot = 40–96 μas` < `132 μas` 95% UL!). Excluding `0.60–0.85 M_☉` twins relies on CMD luminosity (`ΔM_G = -0.20 to -0.75 mag`) + lack of SB2 lines, NOT Gaia astrometry alone. Furthermore, an edge-on (`i = 90°`) circular orbit projects onto Gaia's 1D AL axis with RMS `α_phot / 2` vs face-on `α_phot / sqrt(2)` (`1.41×` weaker astrometric sensitivity).
   - **Broken Product Catch:** `step2`'s `raw_psf_audit` outputs `NaN` for `mean_sigma_al_mas`, `harmonic2_amp_mas`, `p_in_vs_out`, and `r_dg_psf` — do NOT cite PSF-width constraints from that table.

---

### Attack #6: 3D Galactic Kinematic Age (`6–8 Gyr`, `P(<100 Myr) = 10^-13`) & Runaway Stripping (`0.14 AU`)
**Audit Script:** `attack5_6_companion_and_age_audit.py` | **Verdict: PASS-WITH-CAVEAT**

1. **Exact 3D Kinematics & RV-Shift Stress Test (PASS):**
   - Independently verified `(U, V, W)_LSR = (-55.6, +21.5, +19.4) km/s`, `z = +676 pc`, midplane `W_0 = 43.4 km/s`, `v_pec = 73.7 km/s`, `Z_max = 0.99 kpc`, `J_z = 14.8 kpc km/s` to `0.1 km/s`.
   - **Crucial Cross-Check Against Round 2B's `+14 km/s` Ca II Shift (`RV = +54.7 km/s`):** If true systemic RV is `+54.7 km/s` instead of Gaia's `+40.7 km/s`, the orbit becomes **EVEN HOTTER AND OLDER**: `W_LSR = +31.3 km/s`, `W_0 = 49.9 km/s`, `v_pec = 82.0 km/s`, `J_z ≈ 19.7 kpc km/s`, `Z_max ≈ 1.16 kpc`! Even at `-2σ` (`RV = +30.9 km/s`), `W_0 = 40.4 km/s`, `Z_max = 0.91 kpc` — maturity is completely robust to RV uncertainty.
2. **Bayesian Kinematic Age Sensitivity & `10^-13` Downgrade:**
   - **Ting & Rix (2019) `J_z` action:** Fiducial (`γ = 1.8`): **`7.8 Gyr [4.2, 11.3]`**, `P(<100 Myr) = 5.5 × 10^-7`, `P(<3 Gyr) = 7.2%`. With `2×` outer-disk flaring (`γ = 3.6`): **`6.4 Gyr [3.0, 10.6]`**, `P(<100 Myr) = 1.9 × 10^-6`, **`P(<2 Gyr) = 7.3%`, `P(<3 Gyr) = 16.5%`**. With `3×` extreme bar/spiral heating (`γ = 5.4`): **`5.6 Gyr [2.3, 10.2]`**, **`P(<3 Gyr) = 24.4%`**.
   - **Holmberg et al. (2009) 3D `(U,V,W)`:** Gives `P(<100 Myr) ~ 10^-10` to `10^-16` ONLY by extrapolating Gaussian secular-heating tails far beyond `4σ` (ignoring non-Gaussian bar/GMC/dynamical scattering). **DROP `10^-13`!** Quote **kinematic age `~6–8 Gyr` (`68%` CI `3–11 Gyr`, robustly `> 1–2 Gyr`)**, with youth `< 100–300 Myr` decisively excluded by the **joint conjunction** of 3D dynamics + quiescent GALEX `(NUV-J)_0 = 7.41` + `FUV > 22 AB` + zero Hα/X-ray.
3. **Runaway Stripping Radius (`a_strip = 0.14 AU`) Qualifier:**
   - Exact math confirmed: `a_strip = G M_* / v_kick^2 = 0.140 AU` for a perpendicular `73.8 km/s` kick (`0.024 AU` prograde). Caveats to state: (i) a purely vertical kick `W_0 = 43.5 km/s` gives `a_strip = 0.403 AU` (borderline with `0.424 AU`), and (ii) stripping removes a *pre-existing* outer disk, not dust generated post-ejection from surviving inner bodies; hence UV + chromospheric + X-ray quiescence are essential partners to the runaway argument.

---

### Attack #7: Trojan Dust Fountain (`M_p ≈ 0.165 M_J`) Physical Audit
**Audit Script:** `attack7_trojan_and_reconciliation.py` | **Verdict: PASS-WITH-CAVEAT (DOWNGRADE CERTAINTY)**

1. **Vertical Thickness `H/R` Discrepancy Resolved & 3D Inclination Stability Verified (PASS):**
   - Naive blackbody (`ω = 0`) gave `H/R = 0.06–0.078` (`i = 3.5°–4.5°`), whereas Round 1's single-scattering porous `por75_sil_carb15` (`ω_eff = 0.716`) gave `H/R = 0.0184 / (0.2358 × 0.284) = 0.275` (`i_rms = 15.9°`, `v_z = 11.7 km/s`).
   - **Independent 500-Orbit (149-Year) 3D CR3BP Integration (`DOP853`, `ΔC_J ≤ 4 × 10^-9`) for `M_p = 0.165 M_J` (`μ = 1.83 × 10^-4`):** L4 tadpole orbits are **100% STABLE across `i = 5°, 12°, 16°, 20°, 25°, 30°, 35°, 40°` (`H/R = 0.087 → 0.643`)** (just like Jupiter's real `i = 10°–35°` Trojans)!
   - **RT Refinement:** Using the darker `20% C` champion (`por85_sil_carb20`, `ω ~ 0.60`) AND accounting for multiple forward scattering (`g = 0.96–0.98`, deflection `~11° < 16°` belt height) inside `τ ~ 1.5` clumps lowers the true required scale height to **`H/R ≈ 0.14–0.20` (`i_rms ≈ 8°–12°`, `v_z ≈ 6–8.5 km/s`, `v_rel ≈ 8.5–12 km/s`)** — completely stable AND deeply hypervelocity (`Q ~ 5 × 10^11 erg/g >> Q_D^*`)!
2. **Five Critical Caveats / Downgrades Required on the Trojan Fountain & Hybrid C+A Narrative:**
   1. **`M_p = 0.165 M_J` is conditional, NOT a detection:** It rests entirely on the `9.65–9.87 yr` libration period, which had only **`p_LEE = 0.010` (`2.58σ`)** and **FAILED forward out-of-sample CV** (`2005–2019 → 2020–2024`: `testLL = -41.9` vs constant-P `-21.2`) in Round 2A! Without it, `M_p` spans `~0.05–1.0 M_J` (`0.1–0.6 M_J` if horseshoe `P_2 ≈ 114–115 d` is confirmed in 2027).
   2. **Simultaneous April 2025 Core Collapse (`22/24 → 0/4`) vs Multi-Body Trojan Swarm:** A steady multi-body colliding L4 swarm does NOT naturally shut down globally (`2.45 m → 0.55 m`) in the exact same month a fragment swarm launches onto the horseshoe leg—unless pre-2025 core dust was dominated by **one primary shattering rubble pile inside L4** (disrupted/depleted in early 2025) or the 4-cycle drop is a temporary stochastic lull (testable Dec 2026–Apr 2027!).
   3. **Transient Cascade Lifetime (`≤ 1 Myr << 7.5 Gyr`):** Even a maximal stable Trojan mass (`~0.1 M_p ≈ 5 M_⊕`) grinds away in **`≤ 1 Myr`** at `10^15 g/s`. The system is a late-stage transient cascade around a mature star.
   4. **Round 2C's "Hybrid C+A" (`3.4–13.5 d` M-Dwarf) MUST Be Revised:** It was motivated by the **FALSIFIED `3.4σ` RVS broadening** (killed by Round 2B!) and violates Round 2B's **100% TESS exclusion of coplanar M-dwarfs at `P = 0.25–5.5 d` (`67–85%` at `7–10 d`)**. Relegate tight binarity to an **unconfirmed open channel** (cool WD or misaligned M-dwarf at `P = 1.5–20 d`, testable with 4 × 20-min ground spectra).
   5. **Fixed Exact-`180°` Flip (`M4a`, `P_1 = 108.63 d`) Currently Beats Drifting Horseshoe (`M4b`, `P_2 = 115.09 d`):** Round 2A showed `M4a` beats `M4b` by **`ΔBIC = -4.22`** (`2ΔLL = 3.00`, `p = 0.084` not yet significant), AND `M4a` naturally matches the 2005 GALEX eclipse at `φ = +0.50`! Treat both `M4a` (co-orbital L4↔L5 flip, **Feb 21, 2027**) and `M4b` (drifting horseshoe/ejecta, **Mar 9, 2027**) as open until early 2027!

---

## Single Canonical Parameter Reconciliation Table (Use Exclusively in Final Report & Figures!)

Every discrepancy across the five Round-1 and Round-2 reports has been traced to its exact catalog/model origin and reconciled below so the final manuscript is 100% arithmetically self-consistent:

| Parameter | **CANONICAL VALUE (ADOPT)** | Conflicting Values Found in Prior Reports | Exact Source of Discrepancy |
|---|---|---|---|
| **Gaia DR4 Parallax (raw)** | `1.2305 ± 0.0212 mas` (`812.7 ± 14.0 pc`) | Used in `step6` PMA (`813 pc`) | Raw `gaiadr4.gaia_source.parallax` (no ZP bias) |
| **Gaia DR4 Parallax (ZP-corr)** | **`1.2908 ± 0.0212 mas`** (`d = 774.7 ± 12.7 pc`, round **`775 ± 13 pc`**) | `777 pc` (Physics R1, R2C) vs `774.7 pc` (Forensic R1) vs `813 pc` (Gaia R1) | `tentative_parallax_bias = -0.06036 mas` $\to$ `774.7 pc`; **`777.48 pc` was `distance_gspphot`** (0.36% diff) |
| **Galactic Height `z`** | **`+676 ± 11 pc`** (midplane-referenced, `z_☉ = 20.8 pc`; `+655 pc` heliocentric) | `+657 pc` (Physics R1) vs `+677 pc` (Forensic R1) | Heliocentric (`d sin b = 655 pc`) vs Galactocentric (`+ 20.8 pc = 676 pc`) |
| **Gaia `RUWE` & `AEN`** | **`RUWE_DR4 = 1.053`**, **`AEN_DR4 = 0.0487 mas`**, **`ipd_gof_harm_amp = 0.1341`** | `RUWE = 1.000` (Forensic R1 line 5) | `1.000` was **Gaia DR3**; `1.0532` is **Gaia DR4** (`gaiadr4.gaia_source`) |
| **Quiescent `G`, `BP-RP`, `M_G`** | **`G_0 = 14.762`**, **`(BP-RP)_0 = 0.950`**, **`M_G = 5.26 ± 0.04`** (`A_G = 0.05`) | Mean catalog `G = 15.047, BP-RP = 1.002` (eclipse-biased!) | Always distinguish quiescent baseline from eclipse-biased Gaia DR4 means |
| **Host `T_eff`, `log g`, `[M/H]`** | **`T_eff = 5450 ± 100 K`**, **`log g = 4.54 ± 0.05`**, **`[M/H] = -0.25 ± 0.15`** | `5348 K / -0.13` (DR3 GSP-Phot, Forensic R1) vs `5450 K` (MARCS SED, R1/R2C) vs `5506 K / -0.35` (DR4 GSP-Phot) | Quiescent MARCS SED (`5450 K`) cleanly brackets DR3 (`5348 K`) and DR4 (`5506 K`) GSP-Phot |
| **Host `M_*`, `R_*`, `L_*`** | **`M_* = 0.86 ± 0.04 M_☉`**, **`R_* = 0.885 ± 0.030 R_☉`**, **`L_* = 0.623 ± 0.050 L_☉`** | `M_* = 0.86` vs `0.876` vs `0.90 M_☉`; `R_* = 0.85` (R2B) vs `0.87–0.91` (Forensic) vs `0.885 R_☉` (Physics/R2C) | Exact Stefan-Boltzmann at `5450 K, 0.885 R_☉`: `L_* = 0.6225 L_☉` (consistent with `d = 775 pc`) |
| **Gaia DR4 `RV` (Catalog)** | **`+40.7 ± 4.9 km/s`** (`+40.68 ± 4.89`; `rv_single_outlier_prob = 0.83`, Ca II template hints `+54.7 km/s` pending ground RV) | Treated as exact `+40.68` in R1; `+14 km/s` shift found in R2B | Note `25` stacked transits include `10` dips; orbit stays old (`Z_max = 0.99–1.16 kpc`) either way |
| **Fractional IR Excess `L_IR/L_*`** | **`1.8 ± 0.2%`** (`1.68%–1.96%` across MARCS-calibrated coupled RT models) | `1.38%` (early naive BB) vs `1.68%` (Forensic BB / Forsterite) vs `1.84%` (Silicate+C RT) | Naive BB photosphere omits `1.64 μm H-` bump & `4.67 μm CO` band, underestimating `W2` excess (`+32.5%` true vs `+8%` naive) |
| **Canonical Orbital Clock `P_0`, `T_0`** | **`P_0 = 108.64 ± 0.15 d`** (`108.6435 ± 0.1462 d`), **`T_0 = MJD 57708.82 ± 2.47`** | `108.64 d` (R2A pre-2025 deep) vs `108.75 d` (M0 full) vs `108.83 d` (GLS) vs `109.15 d` (R1 biased!) | Pre-eruption 2005–2024 deep-dip clock (`N=45`) is uncontaminated by the Apr 2025 flip; **retire `109.15 d`** |
| **Orbital `a_0`, `v_K`, `T_BB(a_0)`** | **`a_0 = 0.424 ± 0.007 AU`**, **`v_K = 42.4 ± 0.7 km/s`**, **`T_BB = 380 K`** | `0.427 AU` / `42.68 km/s` (used `M_* = 0.876` or `P = 109.15 d`); `R_eq = 0.34 AU` (blackbody `412 K`) | Exact Kepler's 3rd Law for `P_0 = 108.6435 d, M_* = 0.860 M_☉` gives **`a_0 = 0.4237 AU, v_K = 42.43 km/s`** |
| **Vertical Scale Height `H/R`** | **`H/R ≈ 0.14–0.28`** (`i_rms ≈ 8°–16°`; `0.14–0.20` with `20% C` + multiple scattering; `0.275` single-scattering `15% C`) | `0.06` (naive BB) vs `0.275` (Physics R1 single-scat `ω = 0.716`) | Explicit albedo factor `1/(1 - ω_eff)` plus forward-scattering trapping inside `τ ~ 1.5` clumps |
| **Dust Mass & Loss Rate** | **`M_dust(<500 μm) ≈ (4–5) × 10^21 g` (`~5–7 × 10^-5 M_Moon`)**, **`Ṁ ≈ (0.5–1.7) × 10^15 g/s`** (`~0.02–0.07 M_Moon/century`) | `2.9 × 10^15 g/s` (`1.9 M_Ceres/20 yr`, R1) vs `(0.53–1.7) × 10^15 g/s` (R2C size-resolved) | R2C uses exact size-resolved `por85_sil_carb20` opacity and mass distribution (`a ∈ [0.85, 500] μm`) |
| **April 2025 Flip Significance** | **`3.0σ–3.5σ` (`p_LEE = 2.0e-4` to `1.4e-3`)** (orbit-block LEE-corrected; 2016–2026 & 2005–2026) | `5.7σ–5.9σ` (`p ~ 10^-9`, R2A naive night-level Fisher) | Accounting for within-orbit night autocorrelation + scanning all split dates |
| **XP Near-UV Turnover Significance** | **`2.4σ–3.3σ`** (`3.31σ` model-free 8-visit t-test `8/8` visits; `2.43σ` under R2C Hermite covariance; `3.55σ` uncorrelated) | `4.19σ` (Gaia R1 `06b`, double-counted `525 nm` + diagonal errors) | Removing `525 nm` overlap and properly treating intra-prism BP covariance |
| **Gaia DR4 RVS Broadening** | **NULL (`Δχ² = +1.44, 1.20σ, p_emp = 0.175–0.290`, 95% UL `K_orb < 94 km/s`)** | `3.24σ–3.65σ` (`σ = 40 km/s`, R1 & R2C) | **Falsified by Round 2B** (pure `+14 km/s` RV offset + noisy 26-twin template + correlated RVS noise + sharp `Ca II 8662`) |
| **Kinematic Age** | **`~6–8 Gyr` (`68%` CI `3–11 Gyr`; robustly `> 1–2 Gyr`; `< 100 Myr` ruled out jointly by dynamics + UV + Hα/X-ray)** | `P(<100 Myr) = 10^-13` (Gaussian tail) | Drop fragile `10^-13` Gaussian extrapolation; note `16–24%` `1–3 Gyr` tail under `2–3×` outer-disk flare |

---

## Saved Audit Scripts & Machine-Readable Products
All files saved under `analysis/deep_forensics_2026/data/round3_red_team/`:
- `RED_TEAM_REFEREE_REPORT.md` — This full adversarial referee report and canonical reconciliation table
- `attack1_dasch_audit.py`, `attack1b_dasch_fullfield.py`, `attack1_dasch_results.json`, `attack1b_fullfield_results.json`
- `attack2_galex_audit.py`, `attack2_galex_results.json`
- `attack3_clock_and_flip_audit.py`, `attack3b_fast_finish.py`, `attack3b_results.json`
- `attack4_xp_dust_audit.py`, `attack4_xp_dust_results.json`
- `attack5_6_companion_and_age_audit.py`
- `attack7_trojan_and_reconciliation.py`
