# MiniPLE track F: full evaluation outputs (`runs/eval/`)

`runs_eval.zip` (this file: `runs_eval_README.md`, next to the zip in the shared folder) holds the team's `runs/eval/` folder as it is on the Mac that ran every final
evaluation (155 files, 74 MB unpacked). The analysis scripts in the repository read these files;
the repository itself keeps only summaries (`notes/results/`). SHA256 of the archive in
`runs_eval_SHA256SUMS` (copy in the repository: `notes/checkpoints/runs_eval_zip.sha256`); SHA256 of every file inside in the repository's
`notes/checkpoints/runs_eval_files.sha256`.

## Use

From the repository root:

```bash
shasum -a 256 -c runs_eval_SHA256SUMS  # in the folder with the zip
unzip runs_eval.zip                    # creates runs/eval/
shasum -a 256 -c notes/checkpoints/runs_eval_files.sha256
```

The analysis commands in `notes/LEDGER.md` then run unchanged (for example
`.venv/bin/python scripts/analyze_question3.py ...`).

## Contents

| Folder | What (ledger row) |
|---|---|
| `r0`, `r1`, `r2`, `t` | Final Mac CPU fp32 evaluation of each model (`eval-*-final`): English validation CE (`loss_eng_val*.json`), Italian dev/test loss (`loss_ita_*.json`, per-window losses), English and Italian benchmarks (`eval_eng.json`, `itaeval.json`), per-item answers (`items_*.jsonl`), frozen-prompt generations (`fixed_prompts.*`), `run_info.json` (checkpoint SHA256, code revision), `evaluate_all.log` |
| `b` | Control B scores (`controlb`) |
| `pilot_f`, `noise` | Final evaluation of the two 150M-token reference runs (data-slice noise) |
| `rewarm`, `tpilot_1x`, `tpilot_2x` | Loss evaluation of the re-warm check and the two T pilots |
| `items_check`, `pr2_check` | Earlier check outputs of the per-item evaluation; not used in the report |
| `r0_limit20` | Smoke test with benchmarks limited to 20 items: **not reportable** (`eval-r0-limit20`) |
| `t_aborted_dirty` | First T evaluation attempt, stopped because the working tree was not clean (`eval-t-final`); kept as a failed attempt |
| `*_stdout.log` | Console output of the evaluation runs |
