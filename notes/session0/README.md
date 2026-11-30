# GPU session 0 (2026-11-30): hardware smoke test

Vast.ai, 1x RTX 3090 24 GB (driver 570.133.20, CUDA 12.8), on-demand, verified host,
0.217 $/h, 100 GB disk, template `vastai/base-image` (Ubuntu 24.04, Python 3.12).
Code copied to the instance as a git bundle of `main` at `33ec07e` (clean tree).

| Step | Time (CET) |
|---|---|
| Instance rented | 10:55 |
| `bash scripts/gpu_setup.sh` | 10:58 → 11:50 (52 min; Italian corpus rebuild ≈ 45 min) |
| `bash scripts/run_adapt.sh smoke` | 11:56 → 12:04 |
| Instance destroyed | 12:13 |

GPU time 1.30 h (10:55–12:13). Console credit went from 5.00 $ to 4.70 $ (0.30 $, rental plus
bandwidth).

## Setup

`gpu_setup.sh` ended with `PASS: all 9 checked files are identical to the frozen corpora`
(`data/ita_v2` and `data/eng_replay_v1`); course checks PASS, 95 unit tests OK (6 skipped); 50B
checkpoint downloaded and verified.

## Smoke test (30 steps, files in this directory)

| Measure | Value | Reference |
|---|---:|---|
| Italian dev loss, step 0 (128 × 2048, bf16) | 4.190322 | 4.189227 (Mac CPU fp32) |
| English validation loss, step 0 (128 × 2048, bf16) | 2.799646 | 2.799718 (course GPU training log, bf16) |
| Compile + first step | 355 s | – |
| Throughput steps 2–10 / 11–20 / 21–30 | 63,397 / 57,505 / 54,824 tok/s | – |
| Median logged throughput (`summarize_runs.py`, first step excluded) | 57,505 tok/s | budget threshold ≈ 55,600 |
| Peak GPU memory (`nvidia_smi_smoke.csv`) | 20,196 MiB of 24,576 | – |
| GPU utilization | 100% | – |
| Max gradient norm | 1.84 (step 1), then < 1 | clip 1.0 |

Italian training loss 4.23 → 3.88 over the 30 steps. The `OutOfMemoryError: out of resource:
triton_mm` lines in the log come from `--compile` autotuning: candidate kernels that need more shared
memory than the 3090 has are skipped; the run continued normally.

Budget decision: by the runbook rule (median ≥ 55,600 tok/s) R1, R2 and T keep 1B tokens. The
throughput fell in each 10-step block and the last block is below the threshold; temperature and
clocks were not logged, so the cause is not known. At 54,824 tok/s a 1B-token run takes about 5.1 h
of training. **Team decision (2026-11-30): keep 1B tokens for R1, R2 and T** (the runbook rule), the same for
all three runs; watch the throughput in the Day 1 pilots.

## Lessons for the next sessions

- The university network blocked the instance's SSH ports (direct and proxy, and the Jupyter
  terminal); a phone hotspot worked. Connect from a network that allows outbound non-standard ports.
- The setup takes about 52 minutes on this host, mostly the Italian corpus rebuild; budget it on
  every new instance.
