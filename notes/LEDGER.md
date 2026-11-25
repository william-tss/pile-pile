# Experiment ledger

Table taken from `templates/PROPOSAL.md`. One row per run (pilots and failed runs included).
For each run also record, below the table or in `runs/<name>/`: the exact command, code
commit/diff, and the hashes of the data and starting checkpoint (see `AGENTS.md`).

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| fixed-prompts-50B | No training. Qualitative snapshot of the original 50B on the frozen prompt set (`notes/fixed_prompts.json`, 12 it + 8 en, greedy + T=0.7/top-p 0.9 seeds 1–3, 40 tokens, CPU fp32). Command: `.venv/bin/python scripts/fixed_prompts.py --label 50B-original --out notes/prompts_baseline` | 0–3 | 0 | 0 (Mac, 59 s) | Done 2026-11-24 → `notes/prompts_baseline.{md,json}`. Rerun gives identical outputs. Italian: repetition loops, Spanish/French/English mixing, gender errors ("la sistema"). English: fluent, greedy loops. Not graded yet (graded blind in Phase 8). | Prompts and rubric frozen. |
| R0-ita-eval | No training. Zero-shot Italian evaluation of the original 50B (ItaEval subset: hellaswag_ita, arc_easy_ita, xcopa_it, itacola). Command: `.venv/bin/python scripts/evaluate_ita.py --out runs/eval_ita_50b_full.json` | – | 0 | 0 (Mac CPU, 21 min) | Done 2026-11-25. hellaswag_ita acc_norm 0.293, arc_easy_ita acc 0.271, xcopa_it acc 0.496, itacola MCC 0.000 (always "No"). Details in `notes/benchmark_ita.md`. | HellaSwag-ita and ARC-Easy-ita are the main Italian task metrics. |
| init-weights-check | No training. Correctness check of `train.py --init-weights`: load only the 50B weights, then the course validation loss. Command: `RUN_50B_INIT_CHECK=1 .venv/bin/python -m unittest tests.test_init_weights -v`. Reference: `scripts/evaluate_loss.py --device cpu --dtype fp32` on the original checkpoint. | – | 0 | 0 (Mac CPU, ~4 min) | Passed 2026-11-25: 2.796270 after loading = reference 2.796270 (GPU bf16 training log: 2.799718). Details in `notes/training_changes.md`. | Weight loading is correct; next: Italian data/mixture options. |
