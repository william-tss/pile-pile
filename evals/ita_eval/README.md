# Italian evaluation tasks (ItaEval subset)

Task definitions for `scripts/evaluate_ita.py`, loaded with `lm_eval`'s `include_path`.

Copied from [RiTA-nlp/ita-eval](https://github.com/RiTA-nlp/ita-eval) at commit
`1844a8f31cb468e3750911191bbd911e3d628c13` (`lm_eval/tasks/ita_eval/`, license CC-BY-4.0),
the reference implementation of ItaEval (Attanasio et al., "ItaEval: A CALAMITA Challenge",
CLiC-it 2024, https://aclanthology.org/2024.clicit-1.117). Changes from the original:

- task names get an `_mp` suffix so they never clash with tasks of the pinned harness;
- helper functions are merged into `ita_utils.py`;
- `itacola`: reads the Hub's parquet conversion of the `scores` config (the original dataset
  repo only has a loading script, which `datasets` 5.x refuses to run); the custom macro-F1 metric is dropped (acc and MCC are kept), and the few-shot
  setting is not used: `scripts/evaluate_ita.py` runs every task zero-shot, like
  `scripts/evaluate.py` does for the English tasks.

`xcopa_it` is not copied: it already ships with the pinned harness (`lm_eval/tasks/xcopa`).
Dataset revisions are pinned in `scripts/evaluate_ita.py`.
