# GPU Day 1 (2026-12-01): learning-rate pilots, noise pilot and R1

Vast.ai, 1x RTX 3090 24 GB (driver 595.91.07, host power limit 200 W), on-demand, verified host
(Austria, machine 153430, reliability 99.53%), 0.242 $/h, 100 GB disk, template `vastai/base-image`
(the console picked the `cuda-13.2.1-auto` tag; PyTorch uses its own CUDA 12.8 runtime, see
`environment_gpu.txt`). Code copied to the instance as a git bundle of `main` at `bf47a73`.

| Step | Time (CET) |
|---|---|
| Instance rented | 09:04 |
| `bash scripts/gpu_setup.sh` | 09:05 → 09:47 (PASS) |
| `pilot_q`, `pilot_h`, `pilot_f` (`bash scripts/run_adapt.sh NAME`) | 09:47 → 12:29 |
| `LR_SCALE=1.0 bash scripts/run_adapt.sh noise` | 12:30 → 13:22 |
| `LR_SCALE=1.0 bash scripts/run_adapt.sh r1` | 13:22 → 19:16 |
| Checkpoints copied to the Mac, SHA256 checked, instance destroyed | 19:25 |

GPU time 10.35 h (09:04–19:25). Console credit went from 4.70 $ to 2.02 $ (2.68 $, rental plus
storage and bandwidth).

## Setup

`gpu_setup.sh` ended with `PASS: all 9 checked files are identical to the frozen corpora`; course
checks PASS; 95 unit tests OK (6 skipped); 50B checkpoint downloaded and verified.

## Learning-rate pilots (150M Italian tokens, 915 steps, all parameters)

Step 0 for every run: Italian dev 4.1903, English validation 2.7996 (128 × 2048, bf16).

| Run | LR scale | Italian dev (end) | English val (end) | Max grad norm | Clipped steps | Median tok/s |
|---|---:|---:|---:|---:|---:|---:|
| pilot_q | 0.25 | 2.2992 | 3.5593 | 1.84 | 188 / 915 | 48,087 |
| pilot_h | 0.5 | 2.2182 | 3.8536 | 2.34 | 539 / 915 | 48,786 |
| pilot_f | 1.0 | **2.1888** | 4.2676 | 3.46 | 723 / 915 | 49,055 |

Selection rule of the proposal (lowest Italian dev loss; English breaks ties within 0.01):
**pilot_f, LR scale 1.0** (`pilot_selection.txt`). The next run, pilot_h, is 0.029 behind, so no tie.
Higher rates learn more Italian and forget more English.

## Noise pilot

The winner repeated on another Italian slice (`--ita-start-token 1050000000`):

| Run | Italian dev | English val |
|---|---:|---:|
| pilot_f | 2.1888 | 4.2676 |
| noise | 2.1909 | 4.2326 |
| difference | 0.0021 | 0.0350 |

A change of data slice alone moves the Italian dev loss by about 0.002 and the English validation
loss by about 0.035 at this scale: one pair of runs, so a rough size of the noise, not a standard error.

## R1 (1B Italian tokens, all parameters, LR scale 1.0)

999,915,520 tokens in 6,103 steps; 1,112 clipped steps; max gradient norm 4.04; median 47,387 tok/s.
Validation (128 × 2048, bf16, from `r1/metrics.jsonl`):

| Step | 0 | 250 | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 | 6103 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Italian dev | 4.1903 | 2.5122 | 2.2526 | 2.1530 | 2.1026 | 2.0787 | 2.0463 | 1.9487 | **1.9446** |
| English val | 2.7996 | 4.2084 | 4.5255 | 4.6332 | 4.6102 | 4.7642 | 4.8387 | 4.4477 | **4.4356** |

The English loss rises fastest in the first 250 steps, peaks around step 5000 (4.84) and falls during the
final LR decay (last 20% of the steps) to 4.44. These are GPU bf16 numbers on 128 windows; the reportable
R1 numbers come from the Mac CPU fp32 evaluation (`scripts/evaluate_all.sh`), as for R0.

Checkpoints on the Mac (`runs/r1/`, not in git), SHA256 equal to the `checkpoint_sha256` of each
`snapshot` / `complete` event:

| File | Step | SHA256 |
|---|---:|---|
| `snapshot_step01526.pt` | 1526 | `6f96e3f6f5eb71eeac82fdbadcc381629e1992c9e1380e0bae6855e5647acecb` |
| `snapshot_step03052.pt` | 3052 | `d6b328bb77f7b471a0dd037009b2fdc9a76bdd54137cbccb40c3ce4b6a094e41` |
| `snapshot_step04577.pt` | 4577 | `2366338d9de55613a3145b9fb3b6e3696f983358ce5c762b2f6a1f58614e2b39` |
| `final.pt` | 6103 | `efe65138ef54b45bd08f2324370c5074934201dcf10b17715cd144f8137ac0cb` |

The pilot checkpoints were not copied before the instance was destroyed; their hashes are in each
`metrics.jsonl`. This was a mistake for `pilot_f` and `noise`: the proposal evaluates both on the
Mac (all 1,221 Italian dev windows, English validation, Italian twin tasks) to obtain D and the
question 2 noise references. Those two checkpoints no longer exist; see the Day 2 plan.

## Notes

- **Throughput.** About 48,000 tok/s, against 57,505 in session 0. The host caps the GPU at 200 W
  (`nvidia-smi`: power limit 200 W, maximum 470 W). We did not change it. All of today's runs used the
  same machine, so the comparison between them is not affected. A 1B-token run takes about 5.9 h here
  instead of about 5 h. The project estimate rises to about 24 GPU-hours, still under the 30 h cap.
- **`git_dirty: true` in `launch.json`.** The tree was a clean clone of `bf47a73`. Before the pilots
  we wrote logs as untracked files in the repository root (`runs_setup.log`, `runs_<name>.stdout`), and
  `git status --porcelain` counts untracked files. The setup alone leaves the tree clean (session 0:
  `git_dirty: false`). The instance is destroyed, so this cannot be re-checked. Next time, write these
  logs outside the repository.
- **Network.** SSH to the instance worked from today's network.
