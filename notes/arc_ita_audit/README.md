# ARC-Easy-ita translation audit

Planned in `notes/proposal.md` (version 3, "Recommended, no GPU"): 50 random ARC-Easy-ita items
(seed 1234), each tagged by a person, to estimate how often the machine translation makes an item
unanswerable. The result is reported as a limitation of question 2 (a bad translation lowers
recovery for both K and U items).

`sheet.csv` was made on 2026-12-03 with:

```bash
HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/arc_ita_audit.py make --out notes/arc_ita_audit/sheet.csv
```

(ARC-Easy test split, `allenai/ai2_arc` @ `210d026f…` and `RiTA-nlp/ai2_arc_ita` @ `e1987bac…`, the
revisions used by the evaluation; the two splits hold the same ids, gold letters and choice labels,
checked by the script.)

Model answers are deliberately not in the sheet: whoever tags the items should not know whether
R0 or R1 answered them correctly.

## How to fill it in (about 1–1.5 hours)

For each row, read the English question and choices, then the Italian ones, and fill:

| Column | Values | Meaning |
|---|---|---|
| `tag` | `answerable` | the Italian question makes sense and the gold answer is still the only right one |
| | `translation_error` | the translation changed the meaning, or made the gold answer wrong or unrecognisable |
| | `ambiguous` | in Italian more than one choice looks right, or none does |
| `cognate` | `yes` / `no` | the Italian gold answer is nearly the same word as the English one (e.g. *gravity* → *gravità*), so a model could match it through English |
| `note` | free text, optional | why, especially for `translation_error` and `ambiguous` |

Small style problems (a double full stop, a capital letter) do not make an item a translation
error; only problems that change what a reader would answer do.

Do not change the other columns, add, remove or reorder rows. A spreadsheet is fine (Excel, Google
Sheets, LibreOffice): save back as CSV (UTF-8). Grade on your own, without looking at model
outputs. If a second person also tags the items, they use a copy (`sheet_tagger2.csv`) and the two
are not discussed before both are done.

## When the sheet is filled in

```bash
.venv/bin/python scripts/arc_ita_audit.py summarize notes/arc_ita_audit/sheet.csv --out notes/arc_ita_audit/summary.json
```

It refuses an incomplete sheet (empty or misspelled `tag` / `cognate`) and checks that the rows are
still the 50 sampled items. Then add a row to `notes/LEDGER.md` with the counts and who tagged, and
fill the TODO in `notes/report/REPORT.md` (question 2).
