#!/usr/bin/env bash
# Run every evaluation of the project on one checkpoint and write OUT_DIR/summary.json.
# The protocol is fixed in notes/evaluation_plan.md.
#
# Usage: bash scripts/evaluate_all.sh CHECKPOINT OUT_DIR LABEL
#   LIMIT=N        quick check: at most N items per benchmark task (results are NOT reportable)
#   WITH_TEST=1    also evaluate the Italian test split (final evaluation only, roadmap Phase 8)
#   DEVICE=auto    auto | cuda | mps | cpu
#   PYTHON=...     interpreter (default .venv/bin/python)
#
# Steps: English validation loss with the course script; Italian dev (and test) loss and bits per
# byte; English validation bits per byte; ItaEval subset; English course benchmarks; frozen prompts;
# per-item results on the twin tasks (scripts/evaluate_items.py, for scripts/analyze_unlocking.py).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if (( $# != 3 )); then
  echo "Usage: [LIMIT=N] [WITH_TEST=1] bash scripts/evaluate_all.sh CHECKPOINT OUT_DIR LABEL" >&2
  exit 2
fi
checkpoint="$1"; out="$2"; label="$3"
python_bin="${PYTHON:-$PWD/.venv/bin/python}"
device="${DEVICE:-auto}"
limit="${LIMIT:-}"
[[ -f "$checkpoint" ]] || { echo "Checkpoint not found: $checkpoint" >&2; exit 1; }
if [[ -e "$out/summary.json" ]]; then
  echo "$out already has a summary.json; use a new OUT_DIR" >&2
  exit 1
fi
mkdir -p "$out"
exec > >(tee -a "$out/evaluate_all.log") 2>&1

device="$("$python_bin" -c "import sys; sys.path.insert(0, '.'); from train import choose_device; print(choose_device('$device').type)")"
# bf16 on CUDA (as in training); fp32 elsewhere (the course script would use fp16 on MPS).
if [[ "$device" == cuda ]]; then dtype=bf16; else dtype=fp32; fi
limit_args=(); [[ -n "$limit" ]] && limit_args=(--limit "$limit")

"$python_bin" - "$checkpoint" "$out" "$label" "$device" "$dtype" "$limit" <<'EOF'
import json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
from train import sha256_file
checkpoint, out, label, device, dtype, limit = sys.argv[1:]
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
Path(out, "run_info.json").write_text(json.dumps({
    "label": label, "checkpoint": checkpoint, "checkpoint_sha256": sha256_file(Path(checkpoint)),
    "git_commit": commit, "git_dirty": dirty, "device": device, "dtype": dtype, "limit": limit or None,
    "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=2) + "\n")
EOF

echo "== 1/7 English validation loss (course script)"
"$python_bin" scripts/evaluate_loss.py --checkpoint "$checkpoint" --device "$device" --dtype "$dtype" \
  --out "$out/loss_eng_val_course.json"
echo "== 2/7 Italian dev loss and bits per byte (all windows)"
"$python_bin" scripts/evaluate_loss_ita.py --checkpoint "$checkpoint" --split dev --device "$device" \
  --dtype "$dtype" --out "$out/loss_ita_dev.json"
if [[ "${WITH_TEST:-0}" == 1 ]]; then
  echo "== 2b Italian TEST loss and bits per byte (final evaluation)"
  "$python_bin" scripts/evaluate_loss_ita.py --checkpoint "$checkpoint" --split test --device "$device" \
    --dtype "$dtype" --out "$out/loss_ita_test.json"
fi
echo "== 3/7 English validation bits per byte (128 x 2048, course protocol windows)"
"$python_bin" scripts/evaluate_loss_ita.py --checkpoint "$checkpoint" --split eng-val --device "$device" \
  --dtype "$dtype" --out "$out/loss_eng_val.json"
echo "== 4/7 ItaEval subset"
"$python_bin" scripts/evaluate_ita.py --checkpoint "$checkpoint" ${limit_args[@]+"${limit_args[@]}"} --out "$out/itaeval.json"
echo "== 5/7 English course benchmarks"
"$python_bin" scripts/evaluate.py --checkpoint "$checkpoint" --data-dir baselines/validation \
  ${limit_args[@]+"${limit_args[@]}"} --out "$out/eval_eng.json"
echo "== 6/7 Frozen prompts"
"$python_bin" scripts/fixed_prompts.py --checkpoint "$checkpoint" --label "$label" --out "$out/fixed_prompts"

echo "== 7/7 Twin-task items, English and Italian (research question 2)"
"$python_bin" scripts/evaluate_items.py --checkpoint "$checkpoint" ${limit_args[@]+"${limit_args[@]}"} \
  --out-dir "$out"

"$python_bin" scripts/summarize_eval.py "$out"
