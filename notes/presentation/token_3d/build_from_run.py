"""Restyle runs/token_trajectories.html with the slide palette; data copied unchanged."""
import json, re, sys
from pathlib import Path
src, outdir = Path(sys.argv[1]), Path(sys.argv[2])
lines = src.read_text().splitlines()
i = next(k for k, l in enumerate(lines) if l.startswith("const DATA = "))
data = json.loads(lines[i][len("const DATA = "):].rstrip().rstrip(";"))
outdir.mkdir(parents=True, exist_ok=True)
(outdir / "data.json").write_text(json.dumps(data, separators=(",", ":")))
h = "\n".join(lines[:i] + ["let DATA = null;"] + lines[i + 1:]) + "\n"

def sub(old, new, count=1):
    global h
    n = h.count(old)
    assert n == count, (old[:60], n)
    h = h.replace(old, new)

# --- CSS: theme variables, as in token_explorer/index.html
css_start, css_end = h.index("<style>") + 7, h.index("</style>")
h = h[:css_start] + """
  :root {
    --bg: #14213D; --panel: #1B2A4A; --border: #33456B; --text: #FAF8F3;
    --muted: #B8BFCC; --btn: #1B2A4A; --btn-hover: #33456B; --accent: #3A9AD9;
  }
  body.light {
    --bg: #FAF8F3; --panel: #EFEBE1; --border: #E4E1D8; --text: #14213D;
    --muted: #5B6475; --btn: #FAF8F3; --btn-hover: #E4E1D8; --accent: #0072B2;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: "Helvetica Neue", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); display: flex; flex-direction: column; height: 100vh;
  }
  header {
    padding: 10px 18px; background: var(--panel); border-bottom: 1px solid var(--border);
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
  }
  header h1 { margin: 0; font-size: 15.5px; font-weight: 600; }
  header .sub { font-size: 11.5px; color: var(--muted); margin-top: 2px; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-size: 12.5px; }
  .run-group { display: inline-flex; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; }
  .run-btn {
    background: var(--btn); color: var(--text); border: none; border-right: 1px solid var(--border);
    padding: 6px 11px; font-size: 12.5px; font-weight: 600; cursor: pointer;
  }
  .run-btn:last-child { border-right: none; }
  .run-btn:hover { background: var(--btn-hover); }
  .run-btn.active { background: var(--accent); color: #fff; }
  button.ctrl, select {
    background: var(--btn); color: var(--text); border: 1px solid var(--border); border-radius: 6px;
    padding: 6px 10px; font-size: 12.5px; cursor: pointer;
  }
  button.ctrl:hover, select:hover { background: var(--btn-hover); }
  button.ctrl.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  label { display: inline-flex; align-items: center; gap: 5px; color: var(--text); }
  .main { display: flex; flex: 1; min-height: 0; }
  #plot { flex: 1; min-width: 0; }
  aside {
    width: 325px; background: var(--panel); border-left: 1px solid var(--border);
    padding: 13px; overflow-y: auto; font-size: 12px; line-height: 1.45;
  }
  aside h2 { font-size: 12.5px; margin: 11px 0 5px; color: var(--text); border-bottom: 1px solid var(--border); padding-bottom: 4px; }
  aside h2:first-child { margin-top: 0; }
  table { width: 100%; border-collapse: collapse; font-size: 11.5px; }
  th, td { text-align: left; padding: 3px 4px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 500; }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; }
  .slider-wrap { display: inline-flex; align-items: center; gap: 7px; background: var(--bg); padding: 4px 9px; border-radius: 6px; border: 1px solid var(--border); }
  #stepLabel { min-width: 78px; font-weight: 600; color: var(--accent); }
  .note { color: var(--muted); font-size: 11px; margin-top: 6px; }
  .badge { display: inline-block; padding: 2px 6px; border-radius: 4px; background: var(--accent); color: #fff; font-weight: 600; font-size: 11px; }
  .it { color: #009E73 } .en { color: #CC79A7 }
""" + h[css_end:]

sub("<title>MiniPLE 3D Token Trajectories: R1 vs R2 vs T</title>",
    "<title>Token trajectories in 3D</title>\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">")
sub("<body>", '<body class="light">')
sub('<h1>MiniPLE 3D Token Trajectories — <span id="runTitle">R1 (100% Italian, 1B)</span></h1>',
    '<h1>MiniPLE track F: token trajectories in 3D — <span id="runTitle">R1 (all params, 100% Italian)</span></h1>')
sub("Shared Procrustes-aligned 3D PCA across R1, R2, and T", "Shared Procrustes-aligned 3D PCA across R1, R1+replay and T")
sub('data-run="R2" title="Shortcut: 2">R2 (90/10)</button>', 'data-run="R2" title="Shortcut: 2">R1+replay</button>')
sub('data-run="R1" title="Shortcut: 1">R1 (100% IT)</button>', 'data-run="R1" title="Shortcut: 1">R1</button>')
sub('data-run="T" title="Shortcut: 3">T (Tables)</button>', 'data-run="T" title="Shortcut: 3">T (tables only)</button>')
sub('<button id="resetCamBtn" class="ctrl" title="Reset camera (R)">Reset</button>',
    '<button id="resetCamBtn" class="ctrl" title="Reset camera (R)">Reset</button>\n    <button id="themeBtn" class="ctrl" title="Switch light/dark theme">🌙 Dark</button>')
sub('<div id="plot"></div>', '<div id="plot"><p id="loading" style="padding:24px;color:var(--muted)">Loading data…</p></div>')
sub("switch R1 / R2 / T", "switch R1 / R1+replay / T")
sub("• <b>Hollow ring</b> = R0 · <b>Line</b> = 25/50/75% · <b>Dot</b> = current step\n    </div>",
    "• <b>Hollow ring</b> = R0 · <b>Line</b> = 25/50/75% · <b>Dot</b> = current step\n    </div>\n"
    "    <div class=\"note\">Exploratory analysis, 120 tokens. R1+replay is called R2 in the report ledger; T+replay is not in this view.</div>")

# --- palette: same as the slides and the 2D explorer
h = re.sub(r"const COLORS = \{.*?\};", """const COLORS = {
  "Italian": "#009E73",
  "English": "#CC79A7",
  "Shared / Punct / Num": "#8A8F98",
  "Accented / Byte fragments": "#E69F00",
  "False Friends / Repurposed": "#D55E00",
  "Italian-Meaning Anchors": "#009E73",
  "Old English-Meaning Anchors": "#CC79A7"
};
const RUN_NAMES = { "R1": "R1", "R2": "R1+replay", "T": "T" };
const RUN_TITLES = { "R1": "R1 (all params, 100% Italian)", "R2": "R1+replay (all params, 90% Italian + 10% English)", "T": "T (token tables only, 100% Italian)" };
let isLight = true;
function themeColors() {
  return isLight
    ? { bg: "#FAF8F3", grid: "#E4E1D8", zero: "#8A8F98", text: "#14213D", legend: "rgba(239,235,225,0.9)", border: "#E4E1D8" }
    : { bg: "#14213D", grid: "#27375A", zero: "#5B6475", text: "#FAF8F3", legend: "rgba(27,42,74,0.9)", border: "#33456B" };
}""", h, count=1, flags=re.S)
sub('const color = COLORS[cat] || "#cccccc";', 'const color = COLORS[cat] || "#8A8F98";')
sub('marker: { size: 3.8, color: "#0f1117",', 'marker: { size: 3.8, color: themeColors().bg,')
sub('line: { color: "#0f1117", width: 0.8 }', 'line: { color: themeColors().bg, width: 0.8 }')
sub("(${runName}) @", "(${RUN_NAMES[runName]}) @")
sub("<br>${runName} · ${cat}", "<br>${RUN_NAMES[runName]} · ${cat}")
sub('document.getElementById("runTitle").textContent = DATA.run_titles[runName];', 'document.getElementById("runTitle").textContent = RUN_TITLES[runName];')
sub('document.getElementById("sideRunBadge").textContent = runName;', 'document.getElementById("sideRunBadge").textContent = RUN_NAMES[runName];')
sub("Shared PCA variance (R1+R2+T)", "Shared PCA variance (R1, R1+replay, T)")
sub("Semantic Shift (Cosine R0 → ${runName})", "Semantic Shift (Cosine R0 → ${RUN_NAMES[runName]})")
sub("<th class='num'>${runName}</th>", "<th class='num'>${RUN_NAMES[runName]}</th>")
sub("Top Moved Tokens (${runName}, 32k Vocab)", "Top Moved Tokens (${RUN_NAMES[runName]}, 32k Vocab)")
sub("<td style='color:#3fb950'>", "<td class='it'>")
sub("<td class='num' style='color:#3fb950'>", "<td class='num it'>")
sub("<td style='color:#58a6ff'>", "<td class='en'>")
sub("<td class='num' style='color:#58a6ff'>", "<td class='num en'>")
sub("""    paper_bgcolor: "#0f1117", plot_bgcolor: "#0f1117", font: { color: "#e6edf3" },""",
    """    paper_bgcolor: th.bg, plot_bgcolor: th.bg, font: { color: th.text, family: '"Helvetica Neue", Arial, sans-serif' },""")
sub('bgcolor: "rgba(22,27,34,0.85)", bordercolor: "#30363d"', 'bgcolor: th.legend, bordercolor: th.border')
sub('bgcolor: "#0f1117",\n', 'bgcolor: th.bg,\n')
sub('gridcolor: "#21262d", zerolinecolor: "#30363d"', 'gridcolor: th.grid, zerolinecolor: th.zero', count=3)
sub("  const vw = DATA.views[currentView];\n\n  const layout", "  const vw = DATA.views[currentView];\n  const th = themeColors();\n\n  const layout")

# --- theme button and data loading
sub("document.getElementById(\"playBtn\").addEventListener",
    """document.getElementById("themeBtn").addEventListener("click", () => {
  isLight = !isLight;
  document.body.classList.toggle("light", isLight);
  document.getElementById("themeBtn").textContent = isLight ? "🌙 Dark" : "☀ Light";
  render(true);
});

document.getElementById("playBtn").addEventListener""")
assert h.rstrip().endswith("</html>")
k = h.rindex("</script>")
h = h[:k] + """
fetch("data.json").then(r => r.json()).then(d => { DATA = d;
  document.getElementById("plot").innerHTML = ""; render(false); })
  .catch(() => { document.getElementById("loading").textContent = "Could not load data.json."; });
""" + h[k:]
assert h.count("\nrender(false);\n") == 1
h = h.replace("\nrender(false);\n", "\n")
(outdir / "index.html").write_text(h)
print("ok", len(h), "chars;", sorted(data["views"]))
