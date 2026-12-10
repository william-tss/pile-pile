# GPU Day 3 (2026-12-10): `t_replay`, token tables only with 10% English replay

**Post hoc.** This run is not in the frozen proposal; it was chosen after seeing R1, R2 and T. The
question and the reading rule were written before the run (`notes/t_replay_plan.md`). It changes no
verdict of questions 1–3.

Vast.ai, 1x RTX 3090 24 GB (driver 595.112.07, 300 W cap), on-demand, Alberta (machine 46206),
0.300 $/h, template `vastai/base-image` (`cuda-13.2.1-auto` tag). Code: branch `train/t-replay` at
`ca416c3`, `git_dirty: false` in `launch.json`.

| Step | Time (CET) |
|---|---|
| Instance rented | 10:49 |
| `bash scripts/gpu_setup.sh` | 10:51 → 11:19 (PASS; corpora identical to the frozen ones) |
| `LR_SCALE=1.0 bash scripts/run_adapt.sh t_replay` | 11:19 → 14:21 (exit code 0) |
| All 17 files (run and logs) compared with the Mac by SHA256, twice: identical | 14:33, 14:36 |
| Instance destroyed | 14:36 |

GPU time about 3.8 h. Console credit went from 2.36 $ to 1.11 $ (1.25 $). Project total: about 26.5 of
30 GPU-hours and 8.89 of 10 $. The automatic speed check planned for the first minutes did not work (a
mistake in the monitoring command, not in the run); speed and cost were first checked at step 3030,
when the projected total was within the budget.

## Training (GPU validation: 128 × 2,048 tokens, bf16)

6,103 steps, 999,915,520 tokens (899,932,160 Italian + 99,983,360 English), 11 clipped steps, median
93,326 tok/s (`summary.txt`). `final.pt` SHA256
`91bc23800b9968dec84cf378d89db3f55792ae07f8855a8d701f966ad1a29b14`. Only the two token tables differ from
the 50B (`notes/results/analysis/weight_change_t_replay.json`: tables 0.191, every other group 0).

| Step | 0 | 250 | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 | 6103 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t_replay` Italian dev | 4.1903 | 3.1843 | 2.9174 | 2.8040 | 2.7472 | 2.6999 | 2.6626 | 2.6280 | 2.6267 |
| `t_replay` English val | 2.7996 | 2.9843 | 3.0578 | 3.1024 | 3.1274 | 3.1434 | 3.1509 | 3.0879 | 3.0856 |
| T Italian dev | 4.1903 | 3.1752 | 2.9020 | 2.7843 | 2.7159 | 2.6740 | 2.6390 | 2.6065 | 2.6053 |
| T English val | 2.7996 | 3.3288 | 3.8221 | 4.0141 | 4.2263 | 4.3479 | 4.4119 | 4.4045 | 4.4025 |

## Final evaluation (Mac CPU, fp32; reportable)

`WITH_TEST=1 DEVICE=cpu bash scripts/evaluate_all.sh runs/t_replay/final.pt runs/eval/t_replay t_replay`
at `ca416c3` (clean tree). Summaries: `notes/results/t_replay_summary.json`, `t_replay_items_summary.json`.

| Model | Italian test | Italian dev | English val | HS-ita | ARC-E-ita | XCOPA-it | ItaCoLA | HS | ARC-E | PIQA | ARC-C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 | 4.2158 | 4.2222 | 2.7963 | 0.2928 | 0.2706 | 0.496 | 0.000 | 0.3904 | 0.5838 | 0.6779 | 0.2782 |
| R1 | 1.9164 | 1.9499 | 4.4337 | 0.3199 | 0.3413 | 0.572 | −0.010 | 0.2819 | 0.3258 | 0.5669 | 0.2287 |
| R2 | 1.9310 | 1.9646 | 3.2886 | 0.3209 | 0.3670 | 0.548 | −0.012 | 0.3057 | 0.4676 | 0.6175 | 0.2389 |
| T | 2.5606 | 2.5940 | 4.3997 | 0.2934 | 0.3013 | 0.502 | −0.021 | 0.3239 | 0.3590 | 0.5805 | 0.2466 |
| **`t_replay`** | **2.5860** | 2.6174 | **3.0826** | 0.2939 | 0.3009 | 0.510 | 0.010 | 0.3701 | 0.5295 | 0.6387 | 0.2773 |

Paired differences (`scripts/paired_stats.py`; block SE in brackets):

| Comparison | Italian test | Italian dev | English val |
|---|---:|---:|---:|
| `t_replay` − R0 | −1.6297 (0.0067) | −1.6048 (0.0128) | +0.2864 (0.0054) |
| `t_replay` − T | +0.0254 (0.0006) | +0.0234 (0.0010) | −1.3171 (0.0218) |
| `t_replay` − R2 | +0.6551 (0.0053) | +0.6528 (0.0081) | −0.2060 (0.0049) |

## The rule written before the run

```bash
.venv/bin/python scripts/analyze_replay.py --r0 runs/eval/r0 --r1 runs/eval/t --r2 runs/eval/t_replay \
  --pilots runs/eval/pilot_f runs/eval/noise --curves runs/t/metrics.jsonl runs/t_replay/metrics.jsonl \
  --out runs/analysis/t_replay/replay_tables.json
```

The question 1 script is used unchanged, so in its output (`notes/results/analysis/t_replay_vs_t.json`)
**the key `r1` means T and the key `r2` means `t_replay`**.

| Condition | Threshold | `t_replay` against T | R2 against R1 (question 1) |
|---|---:|---:|---:|
| Forgetting ratio, with 95% interval | ≤ 0.5 | 0.179 [0.171, 0.188] | 0.301 [0.292, 0.310] |
| Italian gain ratio, with 95% interval | ≥ 0.9 | 0.985 [0.984, 0.985] | 0.994 [0.993, 0.994] |
| English loss saved, against the noise-pilot difference | > 0.033 | 1.317 | 1.145 |
| Out-of-domain forgetting saved (nats/byte), against 2 SE | > 0.002 | 0.282 | 0.275 |

All conditions hold: **replay protects the tables too**. With 10% replay, tables-only training forgets
about 82% less English than T and keeps 98.5% of T's Italian gain.

- **Against R2.** `t_replay` has the lowest English loss of the four 1B runs, but it gets only about 71%
  of R2's Italian gain (1.630 / 2.285). It is a different trade-off, not a better model overall.
- **Benchmarks.** English accuracy is higher than T's (HellaSwag +4.6 points, ARC-Easy +17.0) and still
  below R0's (−2.0 and −5.4); McNemar's test is significant for all four comparisons (exploratory). On
  Italian HellaSwag and ARC-Easy, `t_replay` and T do not differ significantly.
- **Fewer Italian tokens.** At the same number of Italian tokens, T's dev loss (GPU log, interpolated) is
  2.6218 against 2.6267. This suggests that much of the small Italian cost comes from seeing 10% fewer
  Italian tokens; it is a rough diagnostic, because the learning-rate schedules differ at that point.

Limits: one seed; the intervals cover evaluation noise, not training noise; the learning rate was not
tuned for tables-only training; T and `t_replay` ran on different hosts; the noise pilots trained all
parameters, so their difference is only a rough noise reference for tables-only runs. The frozen
prompts were generated but not graded: the blind grading was closed before this run.
