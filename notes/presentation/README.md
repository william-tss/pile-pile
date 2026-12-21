# Presentation material

Files behind the 5–8 minute talk. The slides are edited in a claude.ai Slides artifact (shared
by William); `deck/` is a copy of it, taken on 2026-12-16 from artifact version
`1797427243-abb8` (every file's SHA256 matched the online copy); `slides/blind.html` and
`slides/takeaways.html` updated on 2026-12-17 to artifact version `1797504235-3fad` (T+replay added,
labelled post hoc; on the blind slide also not blind). The appendix slides `app_lr` and `app_settings` were added in
artifact version `1797505782-be34`.

| File | What it is |
|---|---|
| `MiniPLE_track_F_slides.pdf` | **The slides as presented** (19 pages, exported from the artifact on 2026-12-21), without speaker notes. |
| `deck/SPEAKER_NOTES.md` | **What to say on each slide**: speaker, timing and text, generated from the slides. |
| `deck/deck.json`, `deck/deck.css`, `deck/slides/*.html` | The slide deck: order and sections, shared style, one HTML file per slide (speaker notes in each `<aside>`). |
| `deck/build_preview.py` | Builds an offline HTML preview of all slides with their notes, and regenerates `SPEAKER_NOTES.md`. |
| `make_charts.py` | Draws every chart image used in the slides, from data already in the repository. |
| `extract_training_logs.py` | Writes `data/lr_schedule.csv` and `data/lr_pilots.csv` from the run logs in `runs/` (not in git), for the learning-rate appendix chart. |
| `data/lr_schedule.csv`, `data/lr_pilots.csv` | Logged learning rate of the four 1B-token runs (identical, checked by the script) and the final validation of the five 150M-token LR pilots. |
| `token_explorer/index.html` | Interactive token-geometry explorer (2D PCA, exact L2 vs rotation, false friends) for R1, R1+replay, T and T+replay. |
| `token_explorer/data.json` | The data of that explorer: 200 tokens, rebuilt by `token_explorer/build_data.py`. |
| `token_explorer/build_data.py` | Rebuilds the explorer data from the checkpoints (original 120 tokens plus 40 more Italian and 40 more English), after checking that it reproduces the original 120-token file. |
| `data/token_geometry_120.json` | The original 120-token explorer data, unchanged; kept as the reference for `build_data.py --check`. |
| `token_3d/index.html`, `token_3d/data.json` | Interactive 3D token trajectories (shared 3D PCA) for R1, R1+replay and T, in the slide palette, with a light/dark switch. |
| `token_3d/build_from_run.py` | Rebuilds `token_3d/` from `runs/token_trajectories.html`: restyles the page and copies its data unchanged. |

R1+replay is the run called **R2** in `notes/LEDGER.md` and the run folders; the slides and
the LaTeX report use the clearer name.

## Draw the charts

```bash
.venv/bin/python notes/presentation/make_charts.py /tmp/slide_charts
```

Inputs: `notes/report/latex/fig_curves.csv`, `notes/report/latex/fig_tradeoff.csv`,
`data/lr_schedule.csv`, `data/lr_pilots.csv` and `token_explorer/data.json`. The script also prints the numbers quoted on the token slide
(mean L2 shift and mean 1 − cos of the 80 Italian and 80 English tokens, final checkpoints,
input token table). Since 2026-12-20 all token charts (slide 9 and the appendix) use the
200-token explorer data; slide 9's animated layers come from `make_chart_layers.py`.

## Preview the slides offline

```bash
.venv/bin/python notes/presentation/make_charts.py /tmp/slide_charts
.venv/bin/python notes/presentation/deck/build_preview.py /tmp/slide_charts /tmp/deck.html
open /tmp/deck.html
```

The slide images point at artifact blobs (`/_blob/<id>`); the preview swaps each one for the
chart of the same name (the mapping is `BLOBS` in `build_preview.py`; each blob's SHA256 equals
the PNG that `make_charts.py` draws). Fonts load from Google Fonts. After editing the notes in a
slide, refresh the notes file with
`.venv/bin/python notes/presentation/deck/build_preview.py --notes notes/presentation/deck/SPEAKER_NOTES.md`.

The notes add up to about 9.5 minutes (Speaker 1 ≈ 3.5, Speaker 2 ≈ 2.8, Speaker 3 ≈ 3.3),
above the 8-minute limit: trim in rehearsal (first candidate: move `falsefriends` to the
appendix).

## Open the token explorer

The page loads `data.json`, which browsers refuse from `file://`, so serve the folder:

```bash
python3 -m http.server 8000 --directory notes/presentation/token_explorer
```

then open <http://localhost:8000>. It needs internet access once, to load Plotly 2.35.2 from
cdn.plot.ly. The 3D page works the same way, with `notes/presentation/token_3d`.

Online copies (claude.ai artifacts, linked from the appendix slides): 2D explorer
<https://claude.ai/artifact/4cVtieYL8ksfa6HyqyspQF>, 3D trajectories
<https://claude.ai/artifact/8fiHi49Rs1erzev3rsLwTv>.

## Provenance and limits

- **Exploratory, not a pre-registered metric.** The original selection had 120 tokens (40 Italian, 40 English,
  25 shared/punctuation/numbers, 15 accent byte fragments), the R0, 25/50/75% and final
  checkpoints of each run, both embedding tables. The 2D PCA keeps 34.7% + 3.7% of the
  variance (input token table); the L2 and cosine values are exact (640-d and 1152-d).
- `data/token_geometry_120.json` is the `DATA` object of `runs/token_trajectories_2d.html`
  (not in git, as all of `runs/`), extracted unchanged; source file SHA256
  `4a1ab8c4ed516ed541f6f95025599a80045f854a1d376143ad55911765b03821`. The script that made it
  is not in the repository.
- `token_explorer/build_data.py` recomputes it from the checkpoints (full-vocabulary
  mean-centering and orthogonal Procrustes onto R0; PCA on the selected tokens over all runs
  and steps). `--check` rebuilds the 120 tokens and compares: L2, cosine and the token-table
  PCA match to the stored 4-decimal rounding; the PLE-table PCA coordinates differ by at most
  0.0038 on a 12-wide axis. Checked on 2026-12-20: `CHECK PASS`.
- The explorer's `data.json` adds 40 Italian and 40 English tokens with the original rule
  (most frequent tokens at least 5x more frequent in Italian, or 7x in English, two or more
  letters), built with
  `.venv/bin/python notes/presentation/token_explorer/build_data.py --extra 40 --out notes/presentation/token_explorer/data.json`.
  Adding tokens changes the 2D PCA (it is fitted on the selected tokens: 30.2% + 3.7% on the
  input token table, shown as 34% on the appendix slide).
- `index.html` is an edited copy of that page: R2 shown as R1+replay, the slide palette,
  data moved to `data.json`, the PNG button removed.
- `token_3d/data.json` is the `DATA` object of `runs/token_trajectories.html` (not in git),
  extracted unchanged by `token_3d/build_from_run.py` (checked equal after parsing); source
  file SHA256 `fff50565d2d7e8b068dd87267e1e19b2fbebae62aa93b7b89a3416c73c960789`. Same
  limits as above: exploratory, 120 tokens, the 3 PCA axes are approximate, and T+replay is
  not in this view. The page only changes colours, theme and run names (R2 shown as R1+replay).
