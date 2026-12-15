# KINETIX turnover comparison

The left panel compares an exemplar 3D solution experiment and an exemplar membrane experiment digitized from Bai, Lin & Lin (2025). The right panel is a conditional comparison for the KINETIX transport hypothesis.

## Source and provenance

> Bai, Ru-Hsuan; Lin, Chun-Chen; Lin, Chun-Wei. *Enzymatic Reactions Dictated by the 2D Membrane Environment.* **J. Phys. Chem. Lett.** **2025**, *16*, 6745–6756. [doi:10.1021/acs.jpclett.5c00988](https://doi.org/10.1021/acs.jpclett.5c00988)

- Open-access full text: [PMC12235624](https://pmc.ncbi.nlm.nih.gov/articles/PMC12235624/) (CC BY).
- Supporting archive: [ACS figshare 29393587](https://acs.figshare.com/articles/journal_contribution/Enzymatic_Reactions_Dictated_by_the_2D_Membrane_Environment/29393587), doi:10.1021/acs.jpclett.5c00988.s001, deposited 2025-06-24.
- Bibliographic details verified against Crossref on 2026-12-16.
- The committed CSVs were produced by `bai_turnover.py` from the 1917 × 1533 Figure 2 raster embedded in the 12-page journal PDF (fourth page, zero-based index 3). The journal PDF is not redistributed here; place it in `../sources/` or pass `--pdf`.

| KINETIX | Paper | Measurement | CSV |
| --- | --- | --- | --- |
| A, 3D bulk | Fig. 2C | SDS-PAGE cleavage fraction. Use the starting substrate-to-enzyme molar ratio of 50 and difference consecutive plotted fractions over the original gel sampling intervals. | `bai_fig2C_bulk_3d_digitized.csv` |
| B, passive 2D | Fig. 2A | TIRF turnover-rate bars for both reactants on the supported lipid bilayer. Read red bar heights at 5 s intervals, calibrating separately above and below the printed 0.2–0.5 axis break. | `bai_fig2A_passive_2d_digitized.csv` |
| C, directed surface transport | KINETIX hypothesis | Apply an illustrative fractional recovery and a productive-processing factor to the digitized B reference trace. | `c_conditional_scenarios.csv` |

B includes the first 570 s, while A includes the plotted 0–120 min intervals. To compare the initial 120 s on a common time axis, the chart shows one A interval and B's 24 five-second intervals. The measured quantities, input concentrations, and enzyme geometries differ. The 2D enzyme is recruited over time and diffuses laterally. The plots measure apparent turnover per enzyme under the specified conditions.

## Data dictionary

`bai_fig2A_passive_2d_digitized.csv` — 114 rows, one per 5 s bin of Figure 2A (0–570 s):

- `interval_start_s`, `interval_end_s` — bin edges on the printed time axis.
- `approx_substrates_per_enzyme_s` — apparent turnover rate of the plotted red bars, from pixel height.

`bai_fig2C_bulk_3d_digitized.csv` — 8 rows, one per plotted gel-lane interval (0–7200 s):

- `interval_start_s`, `interval_end_s` — lane interval on the printed time axis.
- `approx_fraction_cleaved_at_end` — cumulative SDS-PAGE cleavage fraction at the interval end (0–1).
- `approx_substrates_per_enzyme_s` — interval mean apparent rate, using the starting substrate-to-enzyme ratio of 50.

`c_conditional_scenarios.csv` — 24 rows on B's 0–120 s reference clock:

- `interval_start_s_on_B_reference_clock`, `interval_end_s_on_B_reference_clock` — bin edges on B's clock.
- `B_relative_reactivity` — Figure 2A rate divided by B's first 5 s rate.
- `C_scenario_productive_delivery` — `c(t) = 0.85 · ((1 − 0.30) · b(t) + 0.30)`.
- `C_scenario_weak_engagement` — `c(t) = 0.20 · ((1 − 0.10) · b(t) + 0.10)`.

## Digitization uncertainty

The CSV values are estimates from graphics. The public supporting archive contains a PDF with methods, controls, and summary statistics, but neither the full time-series coordinates nor the replicate traces are included in its file list. Pixel picking and raster rounding limit the precision, especially near zero and near the axis break:

- Figure 2A y-scale: the 0.5–0.7 branch spans 795 px and the 0–0.2 branch 790 px, i.e. about 0.0013 substrates/(enzyme·s) per pixel. A ±0.5 px bar-top pick is ±0.0007 substrates/(enzyme·s), reduced by the median over the ~3 sampled columns; published values are rounded to 4 decimals.
- Figure 2A x-scale: 0.706 px/s, so each 5 s bin samples the bar over 2–3 columns.
- Figure 2C y-scale: 0–100 % cleavage spans 298.6 px, so 1 px ≈ 0.34 % cleaved and a ±0.5 px pick is ±0.17 %. Interval mean rates inherit `50 · Δf / Δt` of that error — for example ≈ ±0.0014 substrates/(enzyme·s) over the first 120 s bin. Fractions are rounded to 4 decimals and rates to 5.
- Identical terminal cleavage fractions indicate a plateau at the resolution of the figure.

## Conditional C curves

Let `b(t)` be B's apparent rate divided by its first plotted 5 s rate. The scenario equation is `c(t) = q * ((1 - rho) * b(t) + rho)`. Here `rho` is the assumed fraction of B's apparent decline recovered by improved local supply, and `q` is an assumed factor for productive processing under delivery. The two displayed settings are `(rho, q) = (0.30, 0.85)` and `(0.10, 0.20)`. The scenarios use B's reference clock over 120 s and carry no calibration to absolute FJ rate or time. The equation is a bounded descriptive sensitivity illustration over this window.

## Verify and regenerate

Run from this directory after installing the pinned dependencies (`python3 -m pip install -r requirements.txt`):

```sh
MPLBACKEND=Agg python3 bai_turnover.py                          # guide figure + CSVs
MPLBACKEND=Agg python3 bai_turnover.py --verify                 # committed-CSV checks, no PDF needed
MPLBACKEND=Agg python3 bai_turnover.py --verify --pdf PATH      # adds a Fig. 2A re-digitization diff
```

`--verify` checks the schemas, interval continuity, value ranges, the bulk-rate differences, the conditional-scenario equations, and exact agreement with the deterministic Figure 2C calibration. With `--pdf` it re-digitizes Figure 2A and requires agreement with the committed CSV to within 1e-4, the rounding level. The same checks run repository-wide with `MPLBACKEND=Agg python3 tests/run_checks.py` from the root.

The default input is the 12-page journal PDF in the project's `sources` directory. Use `--pdf` for a copy at a different path and `--out` for another output directory.

Add `--individual` to export three separate transparent PNGs at 2560 × 1440. Each image has labeled axes, one trace and its own legend. Use `--individual --panel A` to regenerate A alone. All three display 0–120 s and normalize turnover to B's first 5 s rate, with the same y-axis limits. A shows the first 120 s interval mean from Fig. 2C. B is the digitized five-second trace, and C is the productive-delivery scenario shown as a dashed line on B's reference clock.
