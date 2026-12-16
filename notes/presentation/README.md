# Presentation material

Files behind the 5–8 minute talk (the slides themselves live in a claude.ai Slides artifact,
shared by William).

| File | What it is |
|---|---|
| `make_charts.py` | Draws every chart image used in the slides, from data already in the repository. |
| `token_explorer/index.html` | Interactive token-geometry explorer (2D PCA, exact L2 vs rotation, false friends) for R1, R1+replay, T and T+replay. |
| `token_explorer/data.json` | The data of that explorer. |

R1+replay is the run called **R2** in `notes/LEDGER.md` and the run folders; the slides and
the LaTeX report use the clearer name.

## Draw the charts

```bash
.venv/bin/python notes/presentation/make_charts.py /tmp/slide_charts
```

Inputs: `notes/report/latex/fig_curves.csv`, `notes/report/latex/fig_tradeoff.csv` and
`token_explorer/data.json`. The script also prints the numbers quoted on the token slide
(mean L2 shift and mean 1 − cos of the 40 Italian and 40 English tokens, final checkpoints,
input token table).

## Open the token explorer

The page loads `data.json`, which browsers refuse from `file://`, so serve the folder:

```bash
python3 -m http.server 8000 --directory notes/presentation/token_explorer
```

then open <http://localhost:8000>. It needs internet access once, to load Plotly 2.35.2 from
cdn.plot.ly.

## Provenance and limits

- **Exploratory, not a pre-registered metric.** 120 hand-picked tokens (40 Italian, 40 English,
  25 shared/punctuation/numbers, 15 accent byte fragments), the R0, 25/50/75% and final
  checkpoints of each run, both embedding tables. The 2D PCA keeps 34.7% + 3.7% of the
  variance (input token table); the L2 and cosine values are exact (640-d and 1152-d).
- `data.json` is the `DATA` object of `runs/token_trajectories_2d.html` (not in git, as all
  of `runs/`), extracted unchanged; source file SHA256
  `4a1ab8c4ed516ed541f6f95025599a80045f854a1d376143ad55911765b03821`.
- **The script that computed this data from the checkpoints is not in the repository.**
  Until it is added, treat these numbers as an illustration, not as evidence.
- `index.html` is an edited copy of that page: R2 shown as R1+replay, the slide palette,
  data moved to `data.json`, the PNG button removed.
