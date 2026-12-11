# KINETIX turnover comparison

The left panel compares an exemplar 3D solution experiment and an exemplar membrane experiment digitized from Bai, Lin & Lin, J. Phys. Chem. Lett. 16 (2025), 6745–6756. The right panel is a conditional comparison for the KINETIX transport hypothesis. Sources are the [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12235624/) and the [ACS supporting PDF](https://acs.figshare.com/articles/journal_contribution/Enzymatic_Reactions_Dictated_by_the_2D_Membrane_Environment/29393587).

| KINETIX | Paper | Measurement | CSV |
| --- | --- | --- | --- |
| A, 3D bulk | Fig. 2C | SDS-PAGE cleavage fraction. Use the starting substrate-to-enzyme molar ratio of 50 and difference consecutive plotted fractions over the original gel sampling intervals. | `bai_fig2C_bulk_3d_digitized.csv` |
| B, passive 2D | Fig. 2A | TIRF turnover-rate bars for both reactants on the supported lipid bilayer. Read red bar heights at 5 s intervals, calibrating separately above and below the printed 0.2–0.5 axis break. | `bai_fig2A_passive_2d_digitized.csv` |
| C, directed surface transport | KINETIX hypothesis | Apply an illustrative fractional recovery and a productive-processing factor to the digitized B reference trace. | `c_conditional_scenarios.csv` |

B includes the first 570 s, while A includes the plotted 0–120 min intervals. To compare the initial 120 s on a common time axis, the chart shows one A interval and B's 24 five-second intervals. The measured quantities, input concentrations, and enzyme geometries differ. The 2D enzyme is recruited over time and diffuses laterally. The plots measure apparent turnover per enzyme under the specified conditions.

The CSV values are estimates from graphics. The public supporting archive contains a PDF with methods, controls, and summary statistics. Neither the full time-series coordinates nor the replicate traces are included in its file list. Pixel picking and raster rounding limit precision, especially near zero and near the axis break. Identical terminal cleavage fractions indicate a plateau at the resolution of the figure.

## Conditional C curves

Let `b(t)` be B's apparent rate divided by its first plotted 5 s rate. The scenario equation is `c(t) = q * ((1 - rho) * b(t) + rho)`. Here `rho` is the assumed fraction of B's apparent decline recovered by improved local supply, and `q` is an assumed factor for productive processing under delivery. The two displayed settings are `(rho, q) = (0.30, 0.85)` and `(0.10, 0.20)`. The scenarios use B's reference clock over 120 s and carry no calibration to absolute FJ rate or time. The equation is a bounded descriptive sensitivity illustration over this window.

## Regenerate

Run from this directory after installing `pymupdf`, `numpy`, `pillow` and `matplotlib`:

```sh
MPLBACKEND=Agg python3 bai_turnover.py
```

The default input is the 12-page journal PDF already in the project's `sources` directory. Use `--pdf` for a copy at a different path and `--out` for another output directory.

Add `--individual` to export three separate transparent PNGs at 2560 × 1440. Each image has labeled axes, one trace and its own legend. Use `--individual --panel A` to regenerate A alone. All three display 0–120 s and normalize turnover to B's first 5 s rate, with the same y-axis limits. A shows the first 120 s interval mean from Fig. 2C. B is the digitized five-second trace, and C is the productive-delivery scenario shown as a dashed line on B's reference clock.
