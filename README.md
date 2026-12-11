# Membrane-Associate Reaction Zone (MARZ)

Source code for the KINETIX visualizations of membrane transport, enzymatic turnover, and TIRF readout.

| Directory | Contents |
| --- | --- |
| [kinetix-animation](kinetix-animation) | Separate transparent A/B/C models, comparison layouts, and the TIRF readout vignette |
| [kinetix-kinetics](kinetix-kinetics) | Separate transparent A/B/C turnover plots, digitized reference data, and illustrative scenarios |
| [brownian](brownian) | Brownian motion and first-contact visualizations |

## Reproduce the slide assets

Run from the repository root with Python 3.9 or later and Arial or DejaVu Sans installed.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install numpy pillow matplotlib pymupdf imageio-ffmpeg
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
