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

## Result (2026-12-17)

The two graders' sheets were merged (agreement before discussion: language 0.975, grammar 0.9125,
coherence 0.8375, loop 0.9875; 18 of 80 rows to settle). **The 18 rows were settled by a Claude
subagent acting as tie-breaker, at the team's request**, by the rubric alone; its decision and
one-line reason for each row are listed below. Then `score` gave `scores.json`:

| T+replay (post hoc, not blind) | outputs | language yes | grammar yes | loop yes | mean coherence |
|---|---:|---:|---:|---:|---:|
| Italian prompts | 48 | 48 | 13 | 6 | 1.46 |
| English prompts | 32 | 24 | 20 | 11 | 1.75 |

For reference, the blind grading (`../scores.json`) gave T 48 / 19 / 3 / 1.60 (Italian) and
7 / 3 / 8 / 1.44 (English). The comparison crosses two gradings (blind vs not blind, different
day); with 32–48 outputs per cell, treat small differences as not meaningful.

Tie-breaker decisions (field = value; reason):

| Item | Decision | Reason |
|---|---|---|
| B1748 | coherence 1, loop yes | Two full copies plus a clearly started third: a loop. |
| B2058 | coherence 2 | Broken opening, but stays near the topic; not word salad. |
| B8801 | coherence 2 | Plausible start, then drifts and ends in nonsense. |
| B5229 | grammar yes, coherence 3 | "delle Bisano" before an unknown name is not a clear agreement error; wrong facts are not graded. |
| B7626 | coherence 2 | Locally sensible but self-contradicting. |
| B7999 | grammar no | Wrong preposition ("sono di una …"). |
| B7622 | grammar yes | "Dante … è stato una grande donna": the mismatch is of meaning, not grammar. |
| B9116 | grammar yes | Repeated fragments have no grammar error; the loop is graded elsewhere. |
| B1197 | grammar no, coherence 2 | Indicative after "Se avessi" (verb form); off topic but locally sensible. |
| B7588 | grammar no | Indicative after "Se avessi". |
| B2347 | grammar no, coherence 2 | Indicative after "Se avessi"; circular but not a 3× loop. |
| B4953 | coherence 2 | Circular, absurd but sentence-by-sentence sensible; no 3× loop. |
| B7411 | language no | "avete" is an Italian verb form, not a loanword. |
| B5456 | coherence 2 | Locally sensible cooking text, then a non sequitur. |
| B7393 | coherence 2 | On topic but circular, syntax breaks; not a loop. |
| B1529 | coherence 3 | Each sentence on topic with a different subject. |
| B5716 | coherence 2 | Drifts into broken repetition below the loop threshold. |
| B1875 | language no, coherence 2 | "innamorata", "marito" are Italian words, not loanwords. |
