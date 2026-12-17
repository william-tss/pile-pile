#!/usr/bin/env bash
# Launch one preset adaptation run of the proposal (notes/proposal.md) with train_adapt.py.
#
#   bash scripts/run_adapt.sh NAME
#
# NAME       what                                                       tokens        LR scale
# smoke      first GPU check: compile, bf16, FlashAttention, memory,    30 steps      0.25
#            throughput (10% replay, schedule of a 1B run)
# pilot_q    learning-rate pilot, 100% Italian                          PILOT_TOKENS  0.25
# pilot_h    learning-rate pilot, 100% Italian                          PILOT_TOKENS  0.5
# pilot_f    learning-rate pilot, 100% Italian                          PILOT_TOKENS  1.0
# noise      the winning pilot on another Italian slice (from token     PILOT_TOKENS  LR_SCALE
#            1,050,000,000, which no main run reads)
# r1         100% Italian, all parameters                               TOTAL_TOKENS  LR_SCALE
# r2         90% Italian / 10% English replay, all parameters           TOTAL_TOKENS  LR_SCALE
# t          100% Italian, token tables only (--train-only tables)      TOTAL_TOKENS  LR_SCALE
# t_replay   90% Italian / 10% English replay, token tables only        TOTAL_TOKENS  LR_SCALE
#            (post hoc, after the report; not in the proposal)
# rewarm     first 250 steps of r1's schedule on English replay only    250 steps     LR_SCALE
# tpilot_1x  optional: tables only, 100% Italian                        PILOT_TOKENS  LR_SCALE
# tpilot_2x  optional: tables only, 100% Italian                        PILOT_TOKENS  2 x LR_SCALE
#
# LR scale multiplies the original 50B peak rates (AdamW 6e-4, Muon 8e-4). For every run after
# the pilots set LR_SCALE to the pilot winner (selection rule in the proposal). PILOT_TOKENS
# defaults to 150000000 (75000000 in the fallback); TOTAL_TOKENS defaults to 1000000000
# (500000000 in the fallback; always the same for r1, r2, t, t_replay and rewarm). r1, r2, t and
# t_replay save model-only snapshots at 25/50/75% of the steps.
#
# Environment: RESUME=1 continues runs/NAME from latest.pt; DRY_RUN=1 prints the command only;
# PYTHON (default .venv/bin/python). Output: runs/NAME/ (metrics.jsonl, train.log, launch.json,
# checkpoints). Run inside tmux: tmux new -s NAME
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
(( $# == 1 )) || { sed -n '2,31p' "$0" >&2; exit 2; }
name="$1"
python_bin="${PYTHON:-$PWD/.venv/bin/python}"
out="runs/$name"

replay=0; train_only=all; extra=()
pilot_tokens="${PILOT_TOKENS:-150000000}"
winner() { echo "${LR_SCALE:?set LR_SCALE to the pilot winner (0.25, 0.5 or 1.0)}"; }
case "$name" in
  smoke)   scale=0.25; tokens=1000000000; replay=0.1; extra=(--stop-after-steps 30 --eval-interval 0 --save-interval 0) ;;
  pilot_q) scale=0.25; tokens="$pilot_tokens" ;;
  pilot_h) scale=0.5;  tokens="$pilot_tokens" ;;
  pilot_f) scale=1.0;  tokens="$pilot_tokens" ;;
  noise)   scale="$(winner)"; tokens="$pilot_tokens"; extra=(--ita-start-token 1050000000) ;;
  r1|r2|t|t_replay)
    scale="$(winner)"
    tokens="${TOTAL_TOKENS:-1000000000}"
    [[ "$name" == r2 || "$name" == t_replay ]] && replay=0.1
    [[ "$name" == t || "$name" == t_replay ]] && train_only=tables
    extra=(--snapshot-fractions 0.25,0.5,0.75)
    ;;
  rewarm)
    # Same schedule as r1 (same TOTAL_TOKENS, so the same warmup and peak), stopped at step 250 where
    # r1 is also evaluated; English only, so the Italian stop rule is off.
    scale="$(winner)"; tokens="${TOTAL_TOKENS:-1000000000}"; replay=1
    extra=(--stop-after-steps 250 --stop-ita-evals 0)
    ;;
  tpilot_1x|tpilot_2x)
    scale="$(winner)"; tokens="$pilot_tokens"; train_only=tables
    [[ "$name" == tpilot_2x ]] && scale="$(awk -v s="$scale" 'BEGIN { printf "%.6g", 2 * s }')"
    ;;
  *) echo "Unknown run: $name" >&2; exit 2 ;;
esac
lr="$(awk -v s="$scale" 'BEGIN { printf "%.6g", 6e-4 * s }')"
muon_lr="$(awk -v s="$scale" 'BEGIN { printf "%.6g", 8e-4 * s }')"

if [[ "${RESUME:-0}" == 1 ]]; then
  start=(--resume "$out/latest.pt")
else
  start=(--init-weights baselines/50b/final_l3_mix.pt)
fi
cmd=("$python_bin" -u train_adapt.py "${start[@]}"
  --ita-dir data/ita_v2 --replay-dir data/eng_replay_v1 --replay "$replay" --train-only "$train_only"
  --out-dir "$out" --total-tokens "$tokens" --lr "$lr" --muon-lr "$muon_lr"
  --micro-batch 20 --grad-accum 4 --seq-len 2048 --warmup-tokens 10000000 --decay-fraction 0.2
  --eval-interval 250 --eval-sequences 128 --save-interval 500 --log-interval 10
  --device cuda --dtype bf16 --attn flash --loss-backend auto --compile --seed 1337
  ${extra[@]+"${extra[@]}"})

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${cmd[@]}"; echo
  exit 0
fi
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then
  echo "Another process is using the GPU (nvidia-smi); not starting $name" >&2
  exit 1
fi
python3 scripts/verify_data.py >/dev/null || { echo "Data differ from the frozen corpora" >&2; exit 1; }
mkdir -p "$out"
"$python_bin" - "$out" "$name" "$scale" "$tokens" "${cmd[@]}" <<'EOF'
import json, subprocess, sys
from datetime import datetime, timezone
out, name, scale, tokens, *cmd = sys.argv[1:]
run = lambda *a: subprocess.run(a, capture_output=True, text=True).stdout.strip()
path = f"{out}/launch.json"
record = {"name": name, "lr_scale": float(scale), "total_tokens": int(tokens), "command": cmd,
          "git_commit": run("git", "rev-parse", "HEAD"), "git_dirty": bool(run("git", "status", "--porcelain")),
          "gpu": run("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"),
          "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
previous = json.load(open(path)) if __import__("os").path.exists(path) else []
json.dump((previous if isinstance(previous, list) else [previous]) + [record], open(path, "w"), indent=2)
EOF
"${cmd[@]}" 2>&1 | tee -a "$out/train.log"
