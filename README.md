# Membrane-Associate Reaction Zone (MARZ)

Source code and digitized reference data for the KINETIX visualizations of membrane transport, enzymatic turnover, and TIRF readout. The project contrasts three transport settings for membrane-associated enzymes: **A** 3D bulk diffusion, **B** passive 2D membrane diffusion, and **C** directed transport along the *Flavobacterium johnsoniae* gliding machinery.

| Directory | Contents |
| --- | --- |
| [kinetix-animation](kinetix-animation) | Separate transparent A/B/C models, comparison layouts, and the TIRF readout vignette |
| [kinetix-kinetics](kinetix-kinetics) | Separate transparent A/B/C turnover plots, digitized reference data, and illustrative scenarios |
| [brownian](brownian) | Brownian motion and first-contact visualizations |
| [tests](tests) | Scientific self-checks; run with `python3 tests/run_checks.py` |

## Scope, provenance, and limitations

- The animations and the C curves are **mechanism illustrations in model units** (arbitrary length and time units). They are not fits to experimental data.
- Turnover curves A and B are digitized from the published experimental figures of Bai, Lin & Lin (2025). The [kinetics notes](kinetix-kinetics/README.md) document the digitization method, the uncertainty of each series, and what the conditional Curve C does and does not assume.
- The digitized CSVs are committed for citation and review. Full citations for the biological motifs (SprB helical flow, the PMF-dependent GldLM motor, the GldJKN belt) are in each module's README.

## Reproducibility

- Python 3.9 or later; validated on 3.9.6. Each module pins its dependencies in `requirements.txt` ([brownian](brownian/requirements.txt), [kinetix-animation](kinetix-animation/requirements.txt), [kinetix-kinetics](kinetix-kinetics/requirements.txt)).
- Every stochastic script defaults to seed **2027** and draws from fixed NumPy PCG64 streams, so the pinned versions reproduce the committed digitized CSVs, the documented animation event counts, and the checked statistics exactly.
- `kinetix-kinetics/bai_turnover.py --verify` re-checks the committed CSVs (schema, interval continuity, scenario equations); with `--pdf` it re-digitizes Figure 2A and compares. The [kinetics notes](kinetix-kinetics/README.md) document the tolerances.

## Verify the scientific claims

```sh
. .venv/bin/activate
python3 -m pip install -r brownian/requirements.txt -r kinetix-animation/requirements.txt -r kinetix-kinetics/requirements.txt
MPLBACKEND=Agg python3 tests/run_checks.py
```

Without the source PDF, the checks re-validate: the free-diffusion MSD against `2dDt` theory, the paired-increment projection identities, the first-contact geometry against its analytic case, the Figure 2 digitization calibration on a synthetic raster, the committed CSVs, and the seed-2027 A/B/C event counts quoted in the animation README. The same functions are pytest-discoverable (`pytest tests`).

## Reproduce the slide assets

Run from the repository root with Python 3.9 or later and Arial or DejaVu Sans installed.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r kinetix-animation/requirements.txt
python3 kinetix-animation/kinetix_motion.py --models --seed 2027 --out exports
```

The three transparent 2560 × 1440 MOVs run for 9 seconds at 25 fps. To generate 10 fps looping GIFs at the same resolution, use FFmpeg with a transparent palette entry.

```sh
ffmpeg_bin=$(python3 -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
for mov in exports/*_model.mov; do
  "$ffmpeg_bin" -i "$mov" -filter_complex \
    'fps=10,format=rgba,split[s0][s1];[s0]palettegen=reserve_transparent=1:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3:alpha_threshold=128' \
    -loop 0 "${mov%.mov}.gif"
done
```

To render the three independent 0–120 s curve images, supply the journal PDF containing Bai et al. Figure 2. See the [kinetics notes](kinetix-kinetics/README.md) for the citation and digitization method.

```sh
MPLBACKEND=Agg python3 kinetix-kinetics/bai_turnover.py --individual \
  --pdf "/path/to/Enzymatic Reactions Dictated by the 2D Membrane Environment.pdf" \
  --out exports
```

The animations are mechanism illustrations. Curves A and B are based on digitized reference data. Curve C is a conditional model scenario.

## License and citation

Code and generated figures are released under the [MIT License](LICENSE). The digitized values derive from Bai et al. (2025); the open-access version (PMC12235624) is distributed CC BY, and the original paper should be credited when the data are reused.

To cite this repository, use the metadata in [CITATION.cff](CITATION.cff) — GitHub renders it under "Cite this repository" — or the short form: Yang, Z. *MARZ KINETIX visualizations*, 2026. https://github.com/colinzyang/marz-kinetix-visualizations (MIT).
