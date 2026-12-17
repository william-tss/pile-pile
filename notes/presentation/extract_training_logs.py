"""Extract the learning-rate schedule and the LR-pilot results from the run logs.

runs/ is not in git, so this writes two small CSV files that make_charts.py reads:
  notes/presentation/data/lr_schedule.csv  step, tokens, AdamW and Muon learning rate as logged
                                           by R1, after checking that R2, T and t_replay logged
                                           exactly the same values;
  notes/presentation/data/lr_pilots.csv    final validation of the 150M-token LR pilots.
It also prints the SHA256 of every metrics file it read.
Usage (repository root, on the Mac that holds runs/):
  .venv/bin/python notes/presentation/extract_training_logs.py
"""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path.cwd()
OUT = ROOT / "notes/presentation/data"
RUNS = ["r1", "r2", "t", "t_replay"]
PILOTS = [("pilot_q", "runs/day1/pilot_q", "all"), ("pilot_h", "runs/day1/pilot_h", "all"),
          ("pilot_f", "runs/day1/pilot_f", "all"), ("tpilot_1x", "runs/day2/tpilot_1x", "tables"),
          ("tpilot_2x", "runs/day2/tpilot_2x", "tables")]


def events(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


OUT.mkdir(parents=True, exist_ok=True)
schedules = {}
for run in RUNS:
    path = ROOT / "runs" / run / "metrics.jsonl"
    print(f"{path.relative_to(ROOT)}  {sha(path)}")
    schedules[run] = [(e["step"], e["tokens"], e["adamw_lr"], e["muon_lr"])
                      for e in events(path) if e.get("event") == "train"]
for run in RUNS[1:]:
    if schedules[run] != schedules["r1"]:
        raise SystemExit(f"{run} logged a different learning-rate schedule from r1")
with open(OUT / "lr_schedule.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "tokens", "adamw_lr", "muon_lr"])
    w.writerows(schedules["r1"])

with open(OUT / "lr_pilots.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "train_only", "lr_scale", "adamw_lr", "tokens", "dev_ita_loss", "val_eng_loss"])
    for name, folder, train_only in PILOTS:
        path = ROOT / folder / "metrics.jsonl"
        print(f"{path.relative_to(ROOT)}  {sha(path)}")
        ev = events(path)
        args = next(e["args"] for e in ev if e.get("event") == "start")
        if args["train_only"] != train_only:
            raise SystemExit(f"{name}: expected train_only={train_only}, got {args['train_only']}")
        last = [e for e in ev if e.get("event") == "validation"][-1]
        scale = json.loads((ROOT / folder / "launch.json").read_text())[-1]["lr_scale"]
        w.writerow([name, train_only, scale, args["lr"], last["tokens"],
                    f"{last['dev_ita_loss']:.4f}", f"{last['val_eng_loss']:.4f}"])
print(f"wrote {OUT / 'lr_schedule.csv'} and {OUT / 'lr_pilots.csv'}")
