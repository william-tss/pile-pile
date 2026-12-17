# MiniPLE track F: checkpoints and evaluation outputs (Italian adaptation of the 50B)

Shared folder: <https://drive.google.com/drive/folders/1ARjYg0n91YuLYgnYftPC6ngX3ipivFVV>

Artifacts for the report `notes/report/REPORT.md` in the team repository
(`william-tss/pile-pile`). The shared folder holds exactly the files below plus this `README.md`
and `SHA256SUMS`. Every file is unchanged from the file the reported numbers were measured on;
the checkpoint hashes are also in the repository's `notes/results/result_json/<run>.json`.

| File | What | Size |
|---|---|---:|
| `r1_final.pt` | R1: 50B adapted on 1B Italian tokens, all parameters | 1.41 GB |
| `r2_final.pt` | R2: as R1 with 10% English replay (900M Italian + 100M English tokens) | 1.41 GB |
| `t_final.pt` | T: as R1, but only the token tables trained (58,720,256 parameters) | 1.06 GB |
| `t_replay_final.pt` | `t_replay`: as T with R2's 10% English replay; post hoc run, not in the proposal (SHA256 also in `notes/results/t_replay_summary.json`) | 1.06 GB |
| `runs_eval_t_replay.zip` | Evaluation outputs of `t_replay`; unzip in the repository root (creates `runs/eval/t_replay/`) | 2.8 MB |
| `b_bias.pt` | B: one output-logit bias (32,768 values) added to the unchanged 50B | 133 KB |
| `runs_eval.zip` | The team's `runs/eval/` folder: every final evaluation output (see below) | 16.7 MB |

All four `final.pt` start from the course 50B checkpoint (`baselines/50b/final_l3_mix.pt`,
SHA256 `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`), which is not
included: download it with the course script (`docs/DISTRIBUTION.md`). B needs it too.

## Verify

Download the whole folder and run, inside it:

```bash
shasum -a 256 -c SHA256SUMS
```

## Use (from the repository root, after `docs/SETUP.md`)

Copy each checkpoint to `runs/<run>/final.pt` (`r1`, `r2`, `t`, `t_replay`) and `b_bias.pt` to `runs/b/bias.pt`.
The `final.pt` files are full course-format checkpoints (model weights, model config, optimizer
state, schedule); load them only because they come from this team.

- Quick look (exploration, not an evaluation):

```bash
.venv/bin/python scripts/play_mac.py generate --checkpoint runs/r1/final.pt --prompt "La capitale d'Italia è"
```

- Full evaluation (English validation CE, Italian dev/test loss, benchmarks, frozen prompts):

```bash
WITH_TEST=1 DEVICE=cpu bash scripts/evaluate_all.sh runs/r1/final.pt runs/eval/r1 r1
```

- B (Italian test loss; `--split eng-val --val-file baselines/validation/val_l2.bin` for English):

```bash
.venv/bin/python scripts/frequency_control.py score --bias runs/b/bias.pt --checkpoint baselines/50b/final_l3_mix.pt --ita-dir data/ita_v2 --split test --device cpu --dtype fp32 --out runs/eval/b/loss_ita_test.json
```

The Italian data (`data/ita_v2`) is rebuilt with the commands in `notes/data_preparation.md`.

## Full evaluation outputs

`runs_eval.zip` holds the team's `runs/eval/` folder (155 files, 74 MB unpacked) that the analysis
scripts read. From the repository root:

```bash
unzip runs_eval.zip                    # creates runs/eval/
shasum -a 256 -c notes/checkpoints/runs_eval_files.sha256
```

Its contents are described in the repository's `notes/checkpoints/EVAL_OUTPUTS.md`.
