# Grading of T+replay on the frozen prompts (post hoc, not blind)

`t_replay` (T+replay: token tables only, 10% English replay) was trained after the blind grading of
R0, R1, R2 and T was done, so its outputs were not in those sheets. These sheets add its 80 outputs
(12 Italian prompts × 4 = 48, 8 English prompts × 4 = 32; per prompt 1 greedy + 3 sampled), with the
same rubric (`notes/grading_rubric.md`) and the same tools.

**This grading is not blind.** Every row comes from the same model, and the graders know which.
Label any result **post hoc, unblinded** and do not mix it into the blind table without saying so.
The team accepted this on 2026-12-17.

Made on 2026-12-17 at commit `645fcf0` with:

```bash
.venv/bin/python scripts/blind_prompts.py make --models "T+replay=runs/eval/t_replay" --seed 20261217 --out notes/blind_grading/t_replay --key-out runs/blind_t_replay_key/key.json
```

Input: `runs/eval/t_replay/fixed_prompts.json` (ledger row `eval-t-replay-final`; checkpoint
`runs/t_replay/final.pt`, SHA256 `91bc2380…1a29b14`, step 6103, CPU fp32, frozen prompt file).

| File | SHA256 |
|---|---|
| `sheet_grader1.csv`, `sheet_grader2.csv` (identical, blank) | `4ab564c34603d182f25642c037475e70c03ba424fabb6124215fb54fa21853d3` (as stored in git, LF line ends) |
| `key.json` (all items are T+replay, so it is committed at once) | `c402263318f37620184eab5f01ba0b26d5b8ec07ffc09470f6b444e16cc2edd9` |

## For the two graders

1. Each grader fills in their own sheet alone: `language`, `grammar`, `coherence`, `loop` for every
   row (yes / no; coherence 1 / 2 / 3; if `language` is no, `grammar` is no). `note` is optional.
   Do not change the other columns; spreadsheets are fine, saved back as CSV (UTF-8).
2. Merge, settle the rows left blank in `agreed.csv` together, then score:

```bash
.venv/bin/python scripts/blind_prompts.py merge notes/blind_grading/t_replay/sheet_grader1.csv notes/blind_grading/t_replay/sheet_grader2.csv --key notes/blind_grading/t_replay/key.json --out notes/blind_grading/t_replay/agreed.csv
```

```bash
.venv/bin/python scripts/blind_prompts.py score notes/blind_grading/t_replay/agreed.csv --key notes/blind_grading/t_replay/key.json --out notes/blind_grading/t_replay/scores.json
```

3. Add a ledger row with the result. The slide and the report can then show T+replay next to the
   blind counts, marked post hoc and unblinded.
