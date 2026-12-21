"""Build a standalone preview of the slide deck, and the speaker-notes file.

The slides in this folder are a copy of the claude.ai Slides artifact. Their images point
at artifact blobs (/_blob/<id>); this script swaps each blob for the PNG of the same name
drawn by ../make_charts.py, so the deck can be opened offline in a browser.

Usage:
    .venv/bin/python notes/presentation/make_charts.py /tmp/slide_charts
    .venv/bin/python notes/presentation/deck/build_preview.py /tmp/slide_charts /tmp/deck.html
    .venv/bin/python notes/presentation/deck/build_preview.py --notes notes/presentation/deck/SPEAKER_NOTES.md
"""

import argparse
import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Artifact blob id -> chart file; sha256 of each blob equals make_charts.py's output.
BLOBS = {
    "8f6392ae4d0cbebd95b2cca0a0b5bb54": "curves.png",
    "2031b6dd9633d3c08640f8d4bbdfe1cf": "tradeoff.png",
    "b54c0d867991b0425144365ba582c33f": "l2rot_main.png",
    "9c6ca903a5bd227f80930f0e46616b04": "ff_4runs_main.png",
    "9d26adf3be85b5d98040d539478d81a7": "pca_ie_4runs.png",
    "d3a7edd53e812faa4c4fb295635cd9d6": "l2rot_tok_all.png",
    "c5e504f9305e24fd2ff8a394922f975b": "l2rot_ple_all.png",
    "4405f15f4269f33c57f5f670a74ce2aa": "lr_schedule.png",
    # Layers from make_chart_layers.py (tradeoff and tokens slides reveal them step by step).
    "b91c3dc4af8a9f4a024ee538df82afca": "tradeoff_0_base.png",
    "3365582da153b159e7c7b35325b30c82": "tradeoff_1_r0.png",
    "6a12dc412869e4683beb204b8bfa21a8": "tradeoff_2_b.png",
    "7aad4a40d099574ee168628889afe376": "tradeoff_3_r1.png",
    "5985c3ee9c95d19ba6860a33b59fb185": "tradeoff_4_r1_replay.png",
    "ebe7f1aed8d7ed1284ebcd00697b66aa": "tradeoff_5_t.png",
    "28c1ce0b36675d6b90de1d654477e444": "tradeoff_6_t_replay.png",
    "ec2d907f12cd668ed6b7e52b4551c450": "tradeoff_7_arrows.png",
    "1271ce2939528a3e7d67f98d19baba78": "l2rot_main_0_base.png",
    "44bf07ee9125da60d47fea5aa5b8f877": "l2rot_main_1.png",
    "909671211ab42ab270d00f0bd012cb1e": "l2rot_main_2.png",
    "15bcbe5c0100bb7525c591f2da3a2557": "l2rot_main_3.png",
    "cc0431fb45f61a6cdf78ec7be25bb162": "l2rot_main_4.png",
    "c598e2e598e207c4a0e45877b2f08504": "l2rot_main_5.png",
    "83ae5d4fd8be1bd2d6bc30c6e37f4b25": "l2rot_main_6_avg.png",
}

BASE_CSS = """
* { margin: 0 } body { font: 32px/1.2 sans-serif; margin: 0; background: #555 }
.frame { width: 1920px; margin: 40px auto; }
.frame > section { width: 1920px; height: 1080px; overflow: hidden; box-sizing: border-box; position: relative; isolation: isolate }
section aside { display: none }
.speaker { background: #fff; font: 24px/1.45 Inter, Arial, sans-serif; padding: 24px 32px; margin-top: 8px; }
.speaker b { display: block; margin-bottom: 6px }
h1 { font-size: 96px; font-weight: 600 } h2 { font-size: 64px; font-weight: 600 } h3 { font-size: 44px; font-weight: 600 }
p, li, h1, h2, h3, td, th { overflow-wrap: break-word; text-wrap: pretty }
table { width: 100%; border-collapse: separate; border-spacing: 0; border: solid #0003; border-width: 2px 0 0 2px }
th, td { padding: .35em .6em; text-align: left; border: solid #0003; border-width: 0 2px 2px 0 }
.in { animation: none !important }
"""


# Scale the 1920-px slides down to the window width.
FIT_JS = ("function fit(){document.body.style.zoom=Math.min(1,innerWidth/2000)}"
          "addEventListener('resize',fit);fit()")


def slides():
    deck = json.loads((HERE / "deck.json").read_text())
    for sid in deck["order"]:
        yield sid, (HERE / "slides" / f"{sid}.html").read_text()


def notes_of(text):
    m = re.search(r"<aside[^>]*>(.*?)</aside>", text, re.S)
    if not m:
        return ""
    body = re.sub(r"<br\s*/?>", "\n", m.group(1))
    text = html.unescape(re.sub(r"<[^>]+>", "", body)).replace("\xa0", " ")
    return "\n".join(line.strip() for line in text.splitlines()).strip()


def title_of(text):
    m = re.search(r"<h[12][^>]*>(.*?)</h[12]>", text, re.S)
    return html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip() if m else ""


def build_preview(charts_dir, out):
    charts_dir = Path(charts_dir).resolve()
    faces = json.loads((HERE / "deck.json").read_text())["faces"]
    links = "".join(f'<link rel="stylesheet" href="{f["href"]}">' for f in faces.values())
    parts = []
    for i, (sid, text) in enumerate(slides(), 1):
        for blob, name in BLOBS.items():
            text = text.replace(f"/_blob/{blob}", (charts_dir / name).as_uri())
        note = html.escape(notes_of(text)) or "(no notes)"
        parts.append(f'<div class="frame">{text}<div class="speaker"><b>{i} · {sid}</b>{note}</div></div>')
    css = (HERE / "deck.css").read_text()
    Path(out).write_text(
        f"<!doctype html><html><head><meta charset=utf-8>{links}"
        f"<style>{BASE_CSS}</style><style>{css}</style></head><body>{''.join(parts)}"
        f"<script>{FIT_JS}</script></body></html>"
    )
    print(f"wrote {out}")


def build_notes(out):
    lines = ["# Speaker notes", "",
             "Generated by `build_preview.py --notes` from the `<aside>` of each slide in",
             "`slides/`. Edit the slides, not this file.", ""]
    for i, (sid, text) in enumerate(slides(), 1):
        lines += [f"## {i}. {title_of(text)} (`{sid}`)", "", notes_of(text) or "(no notes)", ""]
    Path(out).write_text("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("charts_dir", nargs="?", help="folder written by make_charts.py")
    ap.add_argument("out", nargs="?", help="output HTML file")
    ap.add_argument("--notes", help="write the speaker notes as Markdown to this path")
    a = ap.parse_args()
    if a.notes:
        build_notes(a.notes)
    if a.charts_dir and a.out:
        build_preview(a.charts_dir, a.out)
    elif not a.notes:
        ap.error("give charts_dir and out, or --notes")
