"""Helpers for the ItaEval task copies (from RiTA-nlp/ita-eval, CC-BY-4.0)."""
import re

import datasets


def remove_trailing_dot_question(example):
    if example["question"][-1] == ".":
        example["question"] = example["question"][:-1]
    return example


def _preprocess(text):
    text = text.strip()
    # Brackets are artifacts of the WikiHow portion of HellaSwag.
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text


def process_hellaswag(dataset: datasets.Dataset) -> datasets.Dataset:
    def _process_doc(doc):
        ctx = doc["ctx"].strip(".")
        return {
            "query": _preprocess(doc["activity_label"].strip(".") + ": " + ctx),
            "choices": [_preprocess(ending) for ending in doc["endings"]],
            "gold": int(doc["label"]),
        }

    return dataset.map(_process_doc)
