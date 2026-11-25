"""Single source of truth for the Italian benchmark data used by this project.

`scripts/evaluate_ita.py` takes the pinned dataset revisions from here, and
`decontamination.py` loads the very same evaluation items to remove them from the
Italian training data.
"""
from __future__ import annotations

import re

# lm_eval task name -> (dataset repo, pinned revision). Checked on 2026-11-25.
DATASETS = {
    "hellaswag_ita_mp": ("RiTA-nlp/hellaswag_ita", "dfe58f10e1b4de94ae95fd86b02385027b938ad2"),
    "arc_easy_ita_mp": ("RiTA-nlp/ai2_arc_ita", "e1987bacf2849d530138e6719966af7a1e6d6750"),
    "xcopa_it": ("cambridgeltl/xcopa", "042f78955ba48e6404616762fa6e05e839c3907a"),
    # The main branch only has a loading script, which datasets 5.x refuses to run; this is
    # the Hub's automatic parquet conversion (refs/convert/parquet) of the same data.
    "itacola_mp": ("gsarti/itacola", "e4130d4f2ecf193830785abe0b85b60d6fb44731"),
}

# How to load the split each task is evaluated on: (config name, split, extra load_dataset kwargs).
EVAL_SPLITS = {
    "hellaswag_ita_mp": (None, "validation", {}),
    "arc_easy_ita_mp": ("ARC-Easy", "test", {}),
    "xcopa_it": ("it", "test", {}),
    "itacola_mp": (None, "test", {"data_files": {"test": "scores/test/0000.parquet"}}),
}


def _hellaswag_clean(text: str) -> str:
    """Same cleaning as evals/ita_eval/ita_utils._preprocess: drop WikiHow markers such as
    "[intestazione]" or "[passo]", which the evaluated prompt does not contain."""
    text = text.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", text).replace("  ", " ")


def _item_texts(task: str, row: dict) -> list[str]:
    """Texts of one evaluation item, as the model sees them, that must not appear in training data."""
    if task == "hellaswag_ita_mp":
        context = _hellaswag_clean(f"{row['activity_label'].strip('.')}: {row['ctx'].strip('.')}")
        return [context] + [f"{context} {_hellaswag_clean(ending)}" for ending in row["endings"]]
    if task == "arc_easy_ita_mp":
        return [row["question"]] + [f"{row['question']} {choice}" for choice in row["choices"]["text"]]
    if task == "xcopa_it":
        return [row["premise"], row["choice1"], row["choice2"],
                f"{row['premise']} {row['choice1']}", f"{row['premise']} {row['choice2']}"]
    if task == "itacola_mp":
        return [row["sentence"]]
    raise KeyError(task)


def load_eval_items(tasks=None) -> dict[str, list[tuple[str, list[str]]]]:
    """task -> [(item id, [texts])] for the evaluation split of each task (pinned revisions)."""
    import datasets  # imported lazily: only needed when building a decontamination index

    items = {}
    for task in tasks or DATASETS:
        repo, revision = DATASETS[task]
        config, split, kwargs = EVAL_SPLITS[task]
        rows = datasets.load_dataset(repo, config, revision=revision, split=split, **kwargs)
        items[task] = [(str(index), _item_texts(task, row)) for index, row in enumerate(rows)]
    return items
