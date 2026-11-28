#!/usr/bin/env bash
# One-time setup of a rented Linux GPU instance (Vast.ai RTX 3090) for the track F runs.
# Run from the repository root inside tmux; every step is skipped if already done.
#
#   bash scripts/gpu_setup.sh            # full setup, including data regeneration (~30-60 min)
#   SKIP_DATA=1 bash scripts/gpu_setup.sh   # environment, checks and checkpoint only
#
# Steps: Python 3.12 (via uv if missing) -> course install.sh (torch 2.8.0/cu128, FlashAttention,
# Liger) -> evaluation requirements -> environment record -> course checks and unit tests ->
# 50B checkpoint download and verification -> Italian and English corpora regenerated with the
# frozen commands -> byte-for-byte check against notes/frozen_data.json.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p runs
exec > >(tee -a runs/gpu_setup.log) 2>&1
echo "== gpu_setup.sh $(date -Is) on $(hostname), commit $(git rev-parse --short HEAD)"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then
  echo "WARNING: other processes are using the GPU (see nvidia-smi)"
fi

echo "== 1 Python 3.12 and course environment"
if [[ ! -x .venv/bin/python ]]; then
  python_bin="${PYTHON_BIN:-}"
  if [[ -z "$python_bin" ]]; then
    if command -v python3.12 >/dev/null; then
      python_bin="$(command -v python3.12)"
    else
      python3 -m pip install --quiet --user uv
      python3 -m uv python install 3.12
      python_bin="$(python3 -m uv python find 3.12)"
    fi
  fi
  PYTHON_BIN="$python_bin" bash scripts/install.sh
else
  echo ".venv exists; skipping install.sh"
fi
.venv/bin/python -m pip install --quiet -r requirements-eval.txt
.venv/bin/python -m pip freeze > runs/environment_gpu.txt
nvidia-smi > runs/nvidia_smi_setup.txt

echo "== 2 Course checks and unit tests"
python3 scripts/check_starter.py
.venv/bin/python -m unittest discover -s tests

echo "== 3 50B checkpoint"
.venv/bin/python scripts/download_checkpoints.py --checkpoint 50b
.venv/bin/python scripts/verify_artifacts.py --checkpoints 50b

if [[ "${SKIP_DATA:-0}" == 1 ]]; then
  echo "SKIP_DATA=1: corpora not regenerated"
  exit 0
fi

echo "== 4 Frozen corpora (same commands as notes/data_preparation.md)"
if [[ ! -f data/ita_v2/metadata.json ]]; then
  rm -rf data/ita_v2  # an interrupted build leaves a partial directory; the script refuses to reuse it
  .venv/bin/python -u prepare_data_ita.py --out-dir data/ita_v2
fi
if [[ ! -f data/eng_replay_v1/metadata.json ]]; then
  .venv/bin/python -u prepare_data.py --out-dir data/eng_replay_v1 \
    --stage1-tokens 260000000 --mix-start-tokens 250000000 --decay-tokens 4000000 \
    --val-tokens 5000000 --validation-reference baselines/validation/val_l2.bin \
    --tokenizer-json baselines/validation/tokenizer.json
fi

echo "== 5 Byte-for-byte check"
python3 scripts/verify_data.py
echo "== Setup complete: $(date -Is)"
