# GPU Day 2 (2026-12-02): pilot reruns, R2, T, re-warm check and T pilots

Vast.ai, 1x RTX 3090 24 GB (driver 610.57.04), on-demand, Belgium (machine 25986), 0.242 $/h,
template `vastai/base-image` (`cuda-13.3.1-auto` tag; PyTorch uses its own CUDA 12.8 runtime, see
`environment_gpu.txt`). Code: `main` at `bf47a73` (as Day 1); the re-warm check ran at `4469a18`
(PR #17, see below). Every run's `launch.json` records `git_dirty: false`.

| Step | Time (CET) |
|---|---|
| Instance rented | 10:33 |
| `bash scripts/gpu_setup.sh` | → 11:20 (PASS) |
| `rewarm` (first attempt) | 11:21, refused at start, no training (see "Failed attempts") |
| `LR_SCALE=1.0 bash scripts/run_adapt.sh pilot_f` | 11:21 → 12:00 |
| `LR_SCALE=1.0 bash scripts/run_adapt.sh noise` | 12:00 → 12:35 |
| `LR_SCALE=1.0 bash scripts/run_adapt.sh r2` | 12:36 → 16:23 |
| `t`, blocked on purpose | 16:23 (team decision at 12:38 to stop after R2; reversed at 16:50) |
| `LR_SCALE=1.0 bash scripts/run_adapt.sh t` | 16:50 → 19:45 |
| `LR_SCALE=1.0 bash scripts/run_adapt.sh rewarm` at `4469a18` | 19:45 → 19:55 |
| `LR_SCALE=1.0 bash scripts/run_adapt.sh tpilot_1x`, then `tpilot_2x` (back at `bf47a73`) | 20:06 → 20:59 |
| All 77 files under `runs/` and the logs on the instance compared with the Mac (SHA256 identical) | 21:05 |
| Instance destroyed | 21:36 |

GPU time about 11.05 h (10:33–21:36). Console credit went from 7.02 $ to 2.37 $ (4.65 $). This is
more than 11.05 h × 0.242 $/h ≈ 2.67 $; the difference (storage, bandwidth or something else) is
not explained yet and must be checked in the Vast.ai billing page. Project total so far: about
22.7 GPU-hours of the 30 h cap.

Throughput was about 74,500 tok/s for the full-parameter runs and about 97,300 tok/s for the
tables-only runs (Day 1 host: about 48,000 tok/s; a different machine, so speeds are not compared
across days).

## Training runs (GPU validation: 128 × 2,048 tokens, bf16)

From `summary.txt` (`python3 scripts/summarize_runs.py ...`). Step 0 is 4.1903 Italian dev / 2.7996
English validation for every run.

| Run | What | Steps | Italian tokens | English tokens | Italian dev | English val | Clipped steps | Median tok/s | Wall time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pilot_f | Day 1 pilot_f repeated (checkpoint kept this time) | 915 | 149,913,600 | 0 | 2.1899 | 4.2698 | 721 | 74,638 | 0.65 h |
| noise | Day 1 noise pilot repeated | 915 | 149,913,600 | 0 | 2.1917 | 4.2375 | 708 | 74,486 | 0.58 h |
| r2 | 90% Italian / 10% English replay, all parameters, 1B tokens | 6103 | 899,932,160 | 99,983,360 | **1.9572** | **3.2917** | 1,442 | 74,548 | 3.78 h |
| t | 100% Italian, token tables only, 1B tokens | 6103 | 999,915,520 | 0 | **2.6053** | **4.4025** | 15 | 97,324 | 2.92 h |
| rewarm | first 250 steps of R1's schedule, English replay only | 250 / 6103 | 0 | 40,960,000 | 4.6042 | **3.0685** | – | 74,728 | 0.16 h |
| tpilot_1x | tables only, 150M Italian, LR scale 1.0 (AdamW 6e-4) | 915 | 149,913,600 | 0 | 2.9152 | 3.7014 | 6 | 97,276 | 0.44 h |
| tpilot_2x | tables only, 150M Italian, LR scale 2.0 (AdamW 1.2e-3) | 915 | 149,913,600 | 0 | 2.8175 | 4.0626 | 7 | 97,355 | 0.44 h |

pilot_f and noise repeat Day 1 with the same code, data and seed: 2.1899 / 4.2698 against 2.1888 /
4.2676 (pilot_f) and 2.1917 / 4.2375 against 2.1909 / 4.2326 (noise). The small differences come
from a different GPU host (non-deterministic kernels), not from a change.

R2 and T validation during training (from `r2/metrics.jsonl`, `t/metrics.jsonl`):

| Step | 0 | 250 | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 | 6103 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R2 Italian dev | 4.1903 | 2.5275 | 2.2700 | 2.1789 | 2.1413 | 2.0979 | 2.0626 | 1.9618 | 1.9572 |
| R2 English val | 2.7996 | 3.4236 | 3.4823 | 3.5117 | 3.4893 | 3.4792 | 3.4612 | 3.2989 | 3.2917 |
| T Italian dev | 4.1903 | 3.1752 | 2.9020 | 2.7843 | 2.7159 | 2.6740 | 2.6390 | 2.6065 | 2.6053 |
| T English val | 2.7996 | 3.3288 | 3.8221 | 4.0141 | 4.2263 | 4.3479 | 4.4119 | 4.4045 | 4.4025 |

With 10% replay the English loss stays near 3.5 instead of climbing towards 4.8 as in R1, and falls
in the final LR decay. T's English loss rises slowly and steadily; it never touches the transformer
blocks, so all of its forgetting comes from the token tables.

**Re-warm check.** At step 250 R1 (100% Italian) had English validation 4.2084; the re-warm run,
same schedule on English replay only, has 3.0685 (step 0: 2.7996). So about a fifth of R1's early
English loss increase ((3.0685 − 2.7996) / (4.2084 − 2.7996) ≈ 0.19) appears with no Italian data at
all, from re-warming the learning rate on new data; the rest comes with the Italian data.

**T pilots.** At 150M tokens the doubled rate gives a lower Italian dev loss (2.8175 against 2.9152)
and a higher English loss (4.0626 against 3.7014). T used LR scale 1.0 (the full-parameter pilot
winner), so T's rate was not tuned for tables-only training: T's verdict carries this note, as the
proposal requires.

## Mac evaluations (CPU, fp32; reportable)

`DEVICE=cpu bash scripts/evaluate_all.sh CHECKPOINT OUT_DIR LABEL` for pilot_f and noise (dev only);
`WITH_TEST=1 DEVICE=cpu bash scripts/evaluate_all.sh ...` for R2 and T. All at `bf47a73`,
`git_dirty: false` in `run_info.json`. Summaries in `notes/results/<label>_summary.json` and
`<label>_items_summary.json`. Paired differences: `scripts/paired_stats.py` (block SE, blocks of 10
windows, 10,000 resamples).

| Model | Italian test | Italian dev | English val | HS-ita | ARC-E-ita | XCOPA-it | ItaCoLA | HS | ARC-E | PIQA | ARC-C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 (reference) | 4.2158 | 4.2222 | 2.7963 | 0.2928 | 0.2706 | 0.496 | 0.000 | 0.3904 | 0.5838 | 0.6779 | 0.2782 |
| R1 (Day 1) | 1.9164 | 1.9499 | 4.4337 | 0.3199 | 0.3413 | 0.572 | −0.010 | 0.2819 | 0.3258 | 0.5669 | 0.2287 |
| pilot_f | – | 2.1866 | 4.2690 | 0.3058 | 0.3169 | 0.520 | 0.008 | 0.2941 | 0.3405 | 0.5729 | 0.2235 |
| noise | – | 2.1846 | 4.2359 | 0.3083 | 0.3114 | 0.534 | −0.001 | 0.2973 | 0.3582 | 0.5669 | 0.2253 |
| **R2** | **1.9310** | 1.9646 | **3.2886** | 0.3209 | 0.3670 | 0.548 | −0.012 | 0.3057 | 0.4676 | 0.6175 | 0.2389 |
| **T** | **2.5606** | 2.5940 | **4.3997** | 0.2934 | 0.3013 | 0.502 | −0.021 | 0.3239 | 0.3590 | 0.5805 | 0.2466 |

Paired differences (other − reference; block SE in brackets):

| Comparison | Italian test | Italian dev | English val |
|---|---:|---:|---:|
| R2 − R0 | −2.2848 (0.0102) | −2.2576 (0.0173) | +0.4923 (0.0048) |
| R2 − R1 | +0.0146 (0.0005) | +0.0148 (0.0008) | −1.1451 (0.0219) |
| T − R0 | −1.6552 (0.0070) | −1.6282 (0.0136) | +1.6035 (0.0200) |
| T − R1 | +0.6443 (0.0054) | +0.6442 (0.0080) | −0.0339 (0.0109) |
| noise − pilot_f | – | −0.0019 | −0.0331 |

- **R2 against R1.** 10% English replay costs 0.0146 nats of Italian test loss and saves 1.145 nats of
  English loss: English forgetting against R0 falls from +1.637 (R1) to +0.492, about 70% less.
- **T against R1.** Training only the token tables gives about 72% of R1's Italian test gain
  (1.655 / 2.299) with about the same English forgetting (−0.034, SE 0.011).
- **Noise.** pilot_f and noise differ by 0.002 in Italian dev loss, 0.033 in English loss, and up to
  about 2 points on single benchmarks (ARC-Easy 0.3405 against 0.3582): differences of that size
  between runs are not evidence of anything.

Loss-only Mac evaluations of the re-warm check and the T pilots (CPU fp32, steps 1–3 of
`evaluate_all.sh`: `scripts/evaluate_loss.py`, `scripts/evaluate_loss_ita.py --split dev` and
`--split eng-val`; never the test split), run on 2026-12-02 22:23–23:47 at `bf47a73`:

| Model | Italian dev (1,221 windows) | English val |
|---|---:|---:|
| rewarm (step 250) | 4.6396 | 3.0633 |
| tpilot_1x | 2.9054 | 3.6979 |
| tpilot_2x | 2.8055 | 4.0587 |

They agree with the GPU numbers above (GPU bf16 uses the first 128 dev windows only).

## Analyses (Mac, 2026-12-03 00:52–01:24)

Planned analyses of the proposal, with the scripts merged before the runs (`9bcfc05`). Outputs in
`notes/results/analysis/`.

**Weight change against R0** (`scripts/analyze_weight_change.py baselines/50b/final_l3_mix.pt
runs/<run>/final.pt --out ...`; relative change ‖ΔW‖ / ‖W‖ per group):

| Group | R1 | R2 | T |
|---|---:|---:|---:|
| all parameters | 0.179 | 0.175 | 0.194 |
| token tables (embedding + PLE) | 0.113 | 0.115 | 0.199 |
| attention | 0.990 | 0.925 | 0 |
| MLP | 1.048 | 0.997 | 0 |
| PLE block / PLE context | 0.968 / 1.028 | 0.870 / 0.935 | 0 / 0 |

T changes only the tables (every other group exactly 0, as designed) and moves them about twice as
much as R1. The per-layer rows of `analyze_weight_change.py` fall from about 0.9–1.0 in the first
layers to about 0.47 in layers 12–17, but this is **not** a layer effect: see the check below.

### Check of the large change of the block matrices (2026-12-03)

Scripts and outputs in `weight_check/` (`check_weights.py`, `per_layer.py`, `norms_per_layer.py`, run
with `.venv/bin/python` from the repository root; Mac CPU). Findings:

1. **The measurement is right.** The RMS of the Muon-trained matrices computed from the checkpoints
   (R0 0.03939, R1 0.05343) equals the `muon_weight_rms` logged by `train_adapt.py` during R1 (0.0394 at
   step 1, 0.0534 at the end).
2. **Its size is what the optimizer produces.** Muon moves every matrix element by about 0.18 × the
   learning rate per step (`muon_update_rms` ≈ 0.18 in the log, whatever the gradient size), and R1
   re-warms to the original peak rate (8e-4) for 6,103 steps. From the logged rates, independent steps
   would give a relative change of 0.27, steps correlated by the momentum (0.95) about 1.66, fully
   aligned steps 20; weight decay alone shrinks the weights by a factor 0.65. Measured: 1.04. The
   change grows smoothly with training: 0.66, 0.87, 1.00, 1.04 at steps 1526, 3052, 4577, 6103.
3. **Most of it is not "learning".** The change is mostly orthogonal to the weights (cosine(R0, R1)
   0.65; RMS 0.039 → 0.053, +36%). pilot_f and noise (same rates and seed, different Italian slices,
   nearly identical losses: dev 2.187 / 2.185) differ from each other by 0.46, almost as much as each
   differs from R0 (0.50). R1 and R2 differ by 0.70. So a large part of the relative change is
   data-specific drift of a fixed-size optimizer that does not change the measured behaviour; the
   number cannot be read as "R1 rewrote its transformer".
4. **The per-layer trend is an artifact of the norm weights.** Counting only the matrices, the change
   is flat across layers (R1: 0.95–1.10 in every layer). The per-layer rows of
   `analyze_weight_change.py` also include the RMSNorm weights and attention sinks, whose squared
   norm grows from about 1,200 (layer 0) to about 35,000 (layer 15) against about 7,000–8,800 for the
   matrices, and which barely change; they dilute the later layers. The group rows (attention, MLP,
   tables) are not affected, because norms are a separate group.

Reading for the report: compare weight changes only between runs with the same optimizer and
schedule (R1 against R2, T's tables against R1's tables), with the pilot_f–noise difference as the
noise reference, and use the matrices-only per-layer numbers.

**Per-token loss on the Italian dev split** (`scripts/analyze_token_loss.py baselines/50b/final_l3_mix.pt
runs/r1/final.pt runs/r2/final.pt runs/t/final.pt --labels R0 R1 R2 T --device mps --out ...`; all
1,221 windows; MPS fp32, an analysis, not an official score). Its mean losses equal the official CPU
dev losses to 1e-5 (R0 4.222207 / 4.222192, T 2.594049 / 2.594039).

| Category | Share of tokens | R0 | R1 | T | Share of R1's gain | Share of T's gain |
|---|---:|---:|---:|---:|---:|---:|
| all | 100% | 4.2222 | 1.9499 | 2.5940 | 100% | 100% |
| top 100 tokens | 48.2% | 2.7485 | 1.2492 | 1.6797 | 31.8% | 31.7% |
| top 100–1k | 37.6% | 4.9163 | 2.1310 | 2.9148 | 46.1% | 46.2% |
| top 1k–10k | 13.6% | 7.3746 | 3.7421 | 4.7414 | 21.7% | 22.0% |
| rare | 0.6% | 7.9678 | 6.5538 | 7.5983 | 0.4% | 0.1% |
| in a function word | 16.3% | 3.6702 | 2.1235 | 2.6438 | 11.1% | 10.2% |
| in an accented word | 4.8% | 3.4819 | 1.4536 | 1.9702 | 4.2% | 4.4% |
| byte fragment | 1.9% | 2.1667 | 0.7821 | 1.0430 | 1.1% | 1.3% |

R1 and T split their gains across categories in almost the same proportions; T gains less in every
category. No category is improved only by full training.

## Failed attempts (kept in `failed_attempts/`)

- **rewarm, 11:21.** `train_adapt.py` refused to start: its data check required the English tokens
  of the whole 1B schedule (999,915,521) even with `--stop-after-steps 250`, and the replay corpus has
  250,000,001. No training happened. Fixed in PR #17 (`4469a18`: the check covers only the steps the
  run will read, with a new test), then run at 19:45.
- **t, 16:23.** Blocked on purpose: after the team decided at 12:38 to stop after R2, an empty
  `runs/t/metrics.jsonl` made `train_adapt.py` refuse the queued T ("already contains a run"; tested
  on the Mac first). The files were moved, not deleted, before the real T started at 16:50.

## Checkpoints (on the Mac, not in git)

SHA256 equal to the `checkpoint_sha256` of each `snapshot` / `complete` event and to the file on the
instance before it was destroyed; recomputed on the Mac on 2026-12-03.

| File | Step | SHA256 |
|---|---:|---|
| `runs/day2/pilot_f/final.pt` | 915 | `4edcc61a0a2426501619a5c0f9234b327c2d06b3defa361e2de712287286cc26` |
| `runs/day2/noise/final.pt` | 915 | `5702ad39e517c738e0cc97693c21bbfeaf16f17cab89bb68978cb39691f4de92` |
| `runs/r2/snapshot_step01526.pt` | 1526 | `aec6a72c8b7c7c4447fda7dabe4816c68f9af1c27d5fdcb6e270cab668b9924f` |
| `runs/r2/snapshot_step03052.pt` | 3052 | `f7f290d8b9849e34316005a76f0a99ddb5f04b796e56f827253ccf158f2249f2` |
| `runs/r2/snapshot_step04577.pt` | 4577 | `4a6d41fa0f59ae44b073387237194503cc2aba4e41e18be7d2442e7e23a1ff36` |
| `runs/r2/final.pt` | 6103 | `1d64f0661a62d318ea57974539e245658f884c289cb72adb75851385a01b9478` |
| `runs/t/snapshot_step01526.pt` | 1526 | `5fb6dd71e70e70ced41be93a3b403091b33f6de8957e75187c9f6b3e58536ba0` |
| `runs/t/snapshot_step03052.pt` | 3052 | `21714f6b93422438f0843ff4fe45563aa96452dfe0c79ab9605856d6c04687fc` |
| `runs/t/snapshot_step04577.pt` | 4577 | `51b58b6fcc844f1b1c597593c6d534c08698fc400b866e7686302ec0d8f53a36` |
| `runs/t/final.pt` | 6103 | `79006da98e4fd3517f12360a3310321256a17796756c80a91cb5bd70dd3c2940` |
| `runs/day2/rewarm/latest.pt` | 250 | `bbf4870898fe9c9a32221be9414fcdd76db28d91187b29c3cd7683e3526c8b9a` |
| `runs/day2/tpilot_1x/final.pt` | 915 | `7c185e506255ffef1c02a1fddbe575063cad784053cff1fccfcc9f2bff282014` |
| `runs/day2/tpilot_2x/final.pt` | 915 | `fc419b36ec4bd877861c40d3790d8ded95bc804771f508cd5f152f2955790acc` |

The `latest.pt` files of the completed runs were copied too (same weights as `final.pt`, plus
optimizer state).

## Notes

- **Waiters on the Mac.** Two background scripts that were meant to copy checkpoints as soon as runs
  finished never ran ssh, because zsh does not split a command stored in a variable. Nothing was lost
  (the files were copied by hand and compared); later waiters used literal commands and were tested
  in both states first.
- **Data checks before a queue.** The morning re-warm failure would have been caught by a dry run of
  each queued run's data checks before renting; do this for every future queue.
- **T evaluation on the Mac.** A first attempt started with an uncommitted `notes/play_log.jsonl`, so
  `git_dirty` was true; it was stopped and restarted on a clean tree. The aborted files are kept in
  `runs/eval/t_aborted_dirty/` (not in git).
