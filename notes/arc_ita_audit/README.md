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

## Rules for filling in `sheet.csv`

### Before you start

- Work alone. Do not look at model outputs, at the evaluation results, or at another tagger's sheet,
  and do not discuss items with anyone until every sheet is finished.
- Fill only the columns `tag`, `cognate` and `note`. Do not edit any other cell, and do not add,
  remove, sort or reorder rows (the summary checks this).
- Spreadsheets are fine (Excel, Google Sheets, LibreOffice). Save back as **CSV, UTF-8**, with the
  same file name; keep the header row.
- Write the values exactly as below, without quotes or extra words: `answerable`,
  `translation_error`, `ambiguous`; `yes`, `no`. Upper or lower case does not matter.
- Judge as a reader with school-level science knowledge (the questions are for school pupils). Do
  not search the web.
- Budget: about 1–2 minutes per item, 1–1.5 hours in all. If an item takes much longer, choose the
  best tag and explain in `note`.

### For each row, in this order

1. **Read the Italian only** (`question_it`, `choices_it`). Ask: *would an Italian pupil who knows
   the science pick `gold_it`, and only `gold_it`?*
2. **Then read the English** (`question_en`, `choices_en`, `gold_en`) to see whether a problem you
   found comes from the translation.
3. Fill `tag` with exactly one value:

| `tag` | When |
|---|---|
| `answerable` | Step 1 is yes: the Italian question makes sense and `gold_it` is the only right choice. Awkward Italian is still answerable if the meaning is clear. |
| `translation_error` | Step 1 is no **and** the English original is fine: the translation changed the meaning of the question, made `gold_it` wrong or unrecognisable, made a wrong choice look right, or gives the answer away. |
| `ambiguous` | Step 1 is no **and** the English original has the same problem (more than one choice is defensible, or none is right, also in English). |

4. Fill `cognate` with `yes` or `no` (rules below).
5. Write a short `note` whenever the tag is not `answerable`, and also for an `answerable` item with
   a noticeable translation problem that did not change the answer (see "Does not count").

### What counts as a translation error (examples are invented, not from the sheet)

- The question's meaning changes: "Which force *slows* the cart?" → "Quale forza *accelera* il
  carrello?".
- A completion stem loses its blank or becomes a statement: "Two magnets placed close together
  will" → "Due magneti vicini si attraggono sempre." (the sentence no longer asks anything, or it
  states an answer).
- The stem now contradicts or gives away the answer, e.g. it already contains the correct word.
- `gold_it` is mistranslated so that it is no longer right or no longer recognisable as the right
  idea: "conductor" → "conducente" (a driver).
- A distractor is mistranslated **into a right answer**, so two choices are now correct.
- A key term is left in English or mistranslated **in the gold answer or the stem**, so an Italian
  reader cannot understand it.

### What does not count (tag `answerable`, optionally with a note)

- Style: double full stops (`..`), a capital letter in the middle, a missing article, a slightly
  unnatural word order, "Essi" at the start of a sentence.
- A wrong grammatical gender or agreement that does not change the meaning ("una cuneo").
- A **distractor** (wrong choice) that is mistranslated or left in English but is still clearly
  wrong; mention it in `note` (e.g. `distractor B mistranslated`).
- The same problem in all choices, if the right one is still clearly the best.

### Rules for `cognate`

Look at `gold_en` and `gold_it`. Write `yes` if the word or words that make the gold answer right
(the ones that distinguish it from the other choices) are recognisably the same word in both
languages, so a model could match the Italian to the English answer by spelling alone:

- `yes`: same root with Italian endings or regular spelling changes, e.g. gravity → gravità,
  evaporation → evaporazione, photosynthesis → fotosintesi (-tion → -zione, ph → f, th → t, y → i,
  accents); identical numbers, symbols and units (5 N, 3,0 m/s); proper names with close spelling
  (Mars → Marte).
- `no`: a different word that you would not recognise without knowing Italian, e.g. water → acqua,
  wood → legno, coal → carbone, seasons → stagioni.
- When in doubt, write `no` and add `cognate unsure` to `note`.
- For multi-word answers, decide on the key content word(s), not on articles or prepositions.
- The `cognate` value does not depend on the `tag`: fill it for every row.

### Writing notes

Short and specific, in English or Italian: which part is wrong and why, e.g.
`stem says "aumenta", which is the wrong choice`, `gold "conducente" means driver`,
`distractor C left in English`. No need to rewrite the whole sentence.

### When you finish

- Check that every row has a `tag` and a `cognate`.
- Run:

```bash
.venv/bin/python scripts/arc_ita_audit.py summarize notes/arc_ita_audit/sheet.csv --out notes/arc_ita_audit/summary.json
```

  It refuses an incomplete sheet (empty or misspelled `tag` / `cognate`, listing the rows) and
  checks that the rows are still the 50 sampled items.
- Add a row to `notes/LEDGER.md` with the counts and who tagged, and fill the TODO in
  `notes/report/REPORT.md` (question 2).

### Optional: a second tagger

A second person can tag a copy (`sheet_tagger2.csv`) with the same rules, without seeing the first
sheet. Then both files are summarized separately and the agreement (same `tag` on how many of the 50
items) is reported; disagreements are discussed only after both sheets are finished.
