# Blind grading of the frozen prompts

Sheets for the blind procedure of `notes/grading_rubric.md`: 320 outputs (R0, R1, R2 and T; per model
12 Italian prompts × 4 = 48 and 8 English prompts × 4 = 32), shuffled across models within each prompt,
with random item codes and no model names.

Made on 2026-12-03 at commit `b596047` with:

```bash
.venv/bin/python scripts/blind_prompts.py make --models R0=runs/eval/r0 R1=runs/eval/r1 R2=runs/eval/r2 T=runs/eval/t --out runs/blind/sheets --key-out runs/blind_key/key.json
```

The key (which model wrote each item) is **not** in the repository. It stays on the Mac that made it,
in `runs/blind_key/key.json`, SHA256 `eed0c31d7fe2111e00449bdec33ab13da9ef35aab14af3b3355e5cbda80e501b`.
It is committed only after grading, and its hash must still match.

## For the two graders

1. Each grader takes their own sheet (`sheet_grader1.csv` or `sheet_grader2.csv`) and grades alone,
   without talking about items with the other grader and without opening the key.
2. Fill in `language`, `grammar`, `coherence`, `loop` for every row, following the rubric
   (yes / no; coherence 1 / 2 / 3; if `language` is no, `grammar` is no). `note` is optional.
3. Do not change the other columns. Spreadsheets are fine (Excel, Google Sheets, LibreOffice):
   save back as CSV (UTF-8).
4. When both sheets are done:

```bash
.venv/bin/python scripts/blind_prompts.py merge notes/blind_grading/sheet_grader1.csv notes/blind_grading/sheet_grader2.csv --key runs/blind_key/key.json --out notes/blind_grading/agreed.csv
```

5. Discuss together only the rows left blank in `agreed.csv` and fill in the agreed value (both
   original values stay in the `_grader1` / `_grader2` columns). Then unblind:

```bash
.venv/bin/python scripts/blind_prompts.py score notes/blind_grading/agreed.csv --key runs/blind_key/key.json --out notes/blind_grading/scores.json
```

6. Check `shasum -a 256 runs/blind_key/key.json` against the hash above, copy the key to
   `notes/blind_grading/key.json`, and add a ledger row.
