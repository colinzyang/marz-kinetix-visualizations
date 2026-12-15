# KINETIX | Beyond diffusion

The transparent videos are `kinetix_A_3d_bulk_alpha.mov`, `kinetix_B_passive_membrane_alpha.mov` and `kinetix_C_fj_helical_alpha.mov`. Each is a silent 2560 × 1440 ProRes 4444 clip with an alpha channel, 9 seconds long including the final hold. The x, y and z axes share the model's orthographic projection and meet at a corner of the bulk box or at the base of the curved membrane scene. Each tick represents one arbitrary model length unit.

`kinetix_ABC_group_alpha.mov` compares the three mechanisms in one horizontal row, synchronized frame by frame with a shared legend. The group uses 12 fixed enzymes in each panel. Its common reference area is A's horizontal footprint, B's planar patch and the corresponding unwrapped patch of C. The enzymes share the same coordinates in that reference plane. A distributes them over depth, and C wraps them onto the cylinder. Flash rings mark entry into a fixed enzyme's 0.34-unit contact neighborhood. The group focuses on transport and uses steady label brightness in C. `kinetix_ABC_group_alpha.png` is the matching transparent still at model time 3.68.

The three `*_model.mov` files export the matched mechanisms separately with unlabeled axes, membrane grids and transparent 2560 × 1440 frames. A magenta diamond marks a sampled catalytic event, the event counted in a turnover rate. Contacts without catalysis have no flash. The frames contain no titles, legends, readouts or plots. Each clip has 225 frames at 25 fps, including the common final hold.

In the model-only export, A and B share a per-contact reaction hazard of 3.5 per model time unit. Productive events remove a substrate label. B can start with more productive contacts because the substrates share a membrane plane with the enzymes. Consumption can then outpace local replenishment. C shows 48 persistent cargo markers with a mean track circuit of 6.8 model time units. Cargo diffuses along the track and fluctuates weakly across it under lateral confinement, while remaining on the cell surface. The blue ring highlights one of the 48 trajectories. Any cargo can trigger a modeled processing step. C assumes a 0.12 productive fraction per encounter and a 0.29-unit enzyme reset time. These illustrative assumptions help determine the comparison.

At seed 2027, the simulated A/B/C counts are 6/18/7 in the first two model-time units and 3/2/12 in the last two, for totals of 18/31/32 over the eight model-time units. Identical fixed-enzyme counts and time windows make these ratios directly interpretable as ratios of the mean modeled event rate per enzyme for these animations.

The white-background standalone MP4s remain available. Both sets of standalone videos leave out the time-series plots.

The earlier three-panel figure with synchronized plots remains available as `kinetix_motion.mp4`, `kinetix_motion.gif` and a PNG still.

## Reproduce

With Python 3.9+ and either Arial or DejaVu Sans installed, run the following from this directory.

```sh
python3 -m pip install -r requirements.txt
python3 kinetix_motion.py --transparent --seed 2027
python3 kinetix_motion.py --group --seed 2027
python3 kinetix_motion.py --models --seed 2027
```

The script writes the three transparent MOVs beside itself. Use `--panel B` with `--transparent` to render only panel B, and `--out PATH` to write elsewhere. Use `--separate` for the white-background standalone MP4s, or run without either flag to generate the three-panel figure with plots. The transparent export uses FFmpeg from the system or from `imageio-ffmpeg`. The H.264 exports can also use an OpenCV build with H.264 encoding support.

## How to read the slide

- **3D bulk.** A mobile enzyme and substrates undergo independent isotropic Brownian motion inside a reflecting box. Reactive encounters take place in 3D, regardless of how the particles overlap in the projection.
- **Passive 2D membrane (B).** The transparent video shows a flat, local window of the unwrapped membrane. Coordinates are axial distance and distance along the membrane's circumference. The planar grid uses the same surface spacing as the mesh on C's cylindrical barrel. The model starts with 48 fluorescent substrates, and the window shows the particles and fixed enzymes within its bounds. Green substrate labels disappear upon modeled processing. The dashed circle identifies the shared observation region and its live count excludes the separate blue-ringed tracer. The tracer starts at the corresponding position used for the marked product in C.
- **FJ helical trafficking (C).** The transparent video shows the same 15 fixed enzyme positions and one fluorescently marked product moving around the closed track. The 0/1 readout reports whether it is inside the shared observation region. Native PMF-dependent SprB motion motivates the track geometry. The placement of enzymes and the transport of an engineered product are conceptual.
- **Site visits in transparent B and C.** An orange hexagon is a fixed enzyme. A blue ring briefly highlights it as the tracked molecule passes within 0.22 model length units. B counts distinct sites visited within its window, while C counts visits over the whole cell. The tracked label remains intact throughout both clips. Site visits are proximity events.
- **TIRF.** The glass is at zero height for the optical readout. At the cyan dashed guide, excitation has fallen to `1/e` of its value at the glass. The intensity of C's single marked product follows `I(z)/I(0) = exp(-z/d)`. Its outline stays visible at all heights. The decay depth `d = 0.185` uses model length units. Absolute experimental counts would require single-label brightness calibration and treatment of background, excitation height and photobleaching.

All lengths, time and rates use arbitrary model units. Each free Cartesian coordinate or unwrapped membrane coordinate has an independent increment with variance `2D dt`. The integrator uses `dt = 0.01`, `D = 0.19` for bulk substrates, `D = 0.065` for the bulk enzyme and `D = 0.012` for membrane substrates. Directed motion completes one circuit per 6.8 model-time units. Substrate processing has hazard `3.5` per enzyme within radius `0.34`, and the shared observation region has geodesic radius `0.55`. The earlier white-background figure uses a single-enzyme illustration with ensembles in both membrane panels.

## Scientific sources

- Bai, Ru-Hsuan; Lin, Chun-Chen; Lin, Chun-Wei. Enzymatic Reactions Dictated by the 2D Membrane Environment. *J. Phys. Chem. Lett.* **2025**, *16*, 6745–6756. [doi:10.1021/acs.jpclett.5c00988](https://doi.org/10.1021/acs.jpclett.5c00988) — the uploaded reference figure and this TEV supported-bilayer study on membrane enrichment and local substrate depletion inform the membrane geometry, local depletion, and calibrated fluorescence readout.
- Nakane, Daisuke; Sato, Keiko; Wada, Hirofumi; McBride, Mark J.; Nakayama, Koji. Helical flow of surface protein required for bacterial gliding motility. *Proc. Natl. Acad. Sci. USA* **2013**, *110* (27), 11145–11150. [doi:10.1073/pnas.1219753110](https://doi.org/10.1073/pnas.1219753110) — native SprB movement consistent with a closed helical loop.
- Vincent, Maxence S.; Comas Hervada, Caterina; Sebban-Kreuzer, Corinne; Le Guenno, Hugo; Chabalier, Maïalène; Kosta, Artemis; Guerlesquin, Françoise; Mignot, Tâm; McBride, Mark J.; Cascales, Eric; Doan, Thierry. Dynamic proton-dependent motors power type IX secretion and gliding motility in *Flavobacterium*. *PLOS Biol.* **2022**, *20* (3), e3001443. [doi:10.1371/journal.pbio.3001443](https://doi.org/10.1371/journal.pbio.3001443) — evidence for the PMF-dependent GldLM motor.
- Liu, H.; Aouizerate, Y.; Liu, X.; Zhang, Z.; Hervada, C. C.; Zhu, Y.; Vincent, M. S.; Cascales, E.; Hu, B.; Doan, T. Structure and dynamics of the cellular belt driving bacterial gliding motility. *Sci. Adv.* **2026**, *12* (47), eaef5514. [doi:10.1126/sciadv.aef5514](https://doi.org/10.1126/sciadv.aef5514) — the GldJKN helical belt whose closed-track geometry motivates the model in C.
- The K-03 DRIVE section of the project proposal motivates the modeled cargo-delivery hypothesis.

Bibliographic details were verified against Crossref and Europe PMC on 2026-12-16. The seed-2027 event counts quoted above are asserted by `tests/test_kinetix_motion.py`; run `MPLBACKEND=Agg python3 tests/run_checks.py` from the repository root to re-check them.

## C readout vignette

`kinetix_C_readout_alpha.mov` and `kinetix_C_readout_alpha.gif` show the same tracked C cargo and one highlighted fixed enzyme. The green trace is simulated TIRF intensity, `I(z)/I(0)`, due to height. The magenta trace is an idealized product-specific readout that changes state at a staged processing event. A cyan ring marks the prior arrival. Playback stretches the contact interval for visibility, while both traces use model time. The two channels illustrate the readout distinction without assuming a particular experimental reporter.

Regenerate with `python3 kinetix_readout.py --seed 2027`.
