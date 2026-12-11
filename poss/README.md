# Gaia DR4 728670102601913728 on the POSS-I, Quick-V and POSS-II plates (1955–2000)

This folder checks the star on every Digitized Sky Survey (DSS) plate that covers it: five nights from 1955 to 2000, six plates in all. The plates show no deep dip. On five of the six plates the star is within 0.1 mag of its normal Pan-STARRS1 brightness. On the 1984 Quick-V plate it is 0.23 ± 0.05 mag fainter than normal. The proper motion fitted to the plate positions agrees with Gaia DR4 within 2σ in each coordinate.

![The star on each plate](poss_plates.png)

Each panel is 90″ square, with north up and east left, and is centred on the Gaia DR4 position moved to the plate date. The ticks mark the star. The label gives its brightness relative to normal (negative means fainter) and the plate date's offset from the Test A9 dip-window centre.

## Brightness

| Plate | Plate ID | Date | Band | Δm (mag) | Comparison stars (fainter than the star) | Test A9 offset (d) | Deep-forensics offset (d) |
|---|---|---|---|---|---|---|---|
| POSS-I O | A3H9 | 1955 Apr 14 | g | −0.07 ± 0.15 | 10 (4) | +1 | −9 ± 31 |
| POSS-I E | 06OA | 1955 Apr 14 | r | −0.01 ± 0.11 | 12 (6) | +1 | −9 ± 31 |
| Quick V | 01AK | 1984 Jan 11 | g (V) | **−0.23 ± 0.05** | 9 (0) | +16 | −48 ± 17 |
| POSS-II J | A0KR | 1986 Dec 29 | g | −0.03 ± 0.14 | 10 (3) | +6 | −52 ± 15 |
| POSS-II F | A0KX | 1990 Jan 5 | r | +0.05 ± 0.07 | 12 (9) | +17 | −35 ± 14 |
| POSS-II N | A41G | 2000 Jan 4 | i | −0.05 ± 0.08 | 15 (4) | −45 | +31 ± 9 |

Δm is the star's normal magnitude minus its calibrated magnitude on the plate, so a negative value means fainter. The normal magnitude is the median of the brighter half of the star's Pan-STARRS1 DR2 single-epoch detections (g 15.19, r 14.71, i 14.57). The PS1 mean is biased faint by the dips (r 14.82). The error is the leave-one-out scatter of the comparison stars. The `phase2_gsc1` and `phase2_gsc2` DSS products are the Quick-V and POSS-II F plates again and are not counted twice.

- **No deep dip on any of the five nights.** The star dims by more than 25 per cent on 27 per cent of nights (ATLAS and ASAS-SN, 2012–2026), so about one or two of five random nights would catch a dip of that depth. The plates are consistent with that rate.
- **1984 Jan 11 (Quick V).** The adopted 8″ aperture gives −0.226 mag, or 18.8 per cent less flux. The 6″ and 3″ checks give −0.253 and −0.280 mag. None of the nine selected 8″ comparison stars has a more negative leave-one-out residual. The V plate is calibrated to PS1 g with a g−r colour term. A possible colour mismatch of 0.05–0.1 mag limits the interpretation to a candidate shallow dip.
- **The plates cannot test the ephemerides.** Taken at face value, the fixed Test A9 ephemeris puts the 1955, 1984, 1986 and 1990 plates inside its ±22 d window, yet only 1984 shows dimming. The table uses a fixed A9 period. A9 reports a bootstrap interval of 108.74–109.67 d (16th–84th percentiles), and local estimates range from 107.2 to 111.7 d. On the deep-forensics clock (108.64 ± 0.15 d), the period error alone grows to ±31 d by 1955, so the 1955 phase is unknown. The 1984 and 1986 plates land 48–52 d from its core, near the opposite half-cycle. The 2000 plate lands +31 ± 9 d from the core. Dips fill about a 44 d window only about half the time, even at the window centre, so one normal plate inside a window is not evidence against either ephemeris. [A9 bootstrap results](../referee_bundle/adversarial_referee_results.json)

### Why the reference method was changed

The star is close to saturation on every plate: its peak reaches 78–99 per cent of the plate maximum. The 3″ aperture and the cubic calibration from the reference script (the POSS check for Gaia DR4 420785642573832576) then measure only the flat-topped core. They put the star 0.39 mag (O) and 1.04 mag (E) too faint on the 1955 plates. That looked like a dip at the A9 window centre. However, the red plate came out fainter than the blue one, which runs against the star's dip colour (A_BP/A_RP = 1.16). The effect also vanished as the aperture grew. The adopted photometry uses an 8″ aperture (background 20–30″) and a local linear calibration with a color term on isolated PS1 stars within 1.5 mag of the star. The 6″ and 3″-cubic results are kept in `poss_plates.json` as checks.

## Position

Gaussian centroids were mapped onto Gaia DR4 with a cubic plate model, using 73–83 isolated reference stars per plate. The reference stars have 12.5 < G < 19 and were moved from the DR4 epoch (2017.5) to each plate date with their proper motions. The star's offsets (measured minus predicted) were then fitted with a constant offset plus a proper-motion difference. Each plate is weighted by the scatter of the 14 reference stars within 1 mag of the star (40–79 mas).

| Plate | Epoch | ΔRA* (mas) | ΔDec (mas) | Scatter RA*, Dec (mas) |
|---|---|---|---|---|
| POSS-I O | 1955.28 | +53 | +111 | 76, 79 |
| POSS-I E | 1955.28 | +121 | +69 | 67, 62 |
| Quick V | 1984.03 | −26 | +21 | 61, 76 |
| POSS-II J | 1986.99 | +66 | +84 | 40, 43 |
| POSS-II F | 1990.01 | −12 | +48 | 40, 52 |
| POSS-II N | 2000.01 | −18 | −130 | 39, 52 |

- **Proper motion, plates minus DR4.** In RA\*, the difference is −2.4 ± 1.4 mas/yr (χ² = 2.9 for 4 dof). In Dec it is −3.3 ± 2.1 mas/yr, with the error scaled up by √(χ²/dof) from χ² = 7.7 for 4 dof. DR4 gives (−12.66, +8.02) mas/yr. The differences over 1955–2000 are 1.74σ in RA\* and 1.58σ in Dec.
- **Neighbours.** The nearest other Gaia DR4 source with G < 21 is 68″ away at the catalogue epoch. This limits blending from catalogued neighbours in the 8″ aperture. The constant offsets (−57 and −85 mas) are of the size expected for the star's colour and saturation relative to the reference stars.

## Files

- `poss_plates.py` fetches the DSS cutouts and does the photometry, ephemeris phases and astrometry, and writes `poss_plates.json`.
- `make_poss_figure.py` makes `poss_plates.png`.
- `dss/` holds the 20′ DSS cutouts and the cached PS1 field catalogue. It is git-ignored because the DSS images are licensed CC BY-NC-SA 4.0. `poss_plates.py` downloads them again from `https://archive.stsci.edu/cgi-bin/dss_search`.

Run from the repository root:

```bash
uv run --no-project -q --with astroquery,astropy,photutils,numpy,requests,scipy python poss/poss_plates.py
uv run --no-project -q --with numpy,matplotlib,astropy,reproject python poss/make_poss_figure.py
```
