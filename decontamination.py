"""Find training documents that contain text from the Italian evaluation benchmarks.

Rule (decided 2026-11-25, see notes/data_preparation.md):

- texts are normalized (Unicode NFKC, lower case, every non-alphanumeric character becomes a
  space, so "L'oggetto" -> "l oggetto") and split into words;
- benchmark texts with at least NGRAM (13) words: a document is contaminated if it contains any
  13 consecutive words of the text (the n-gram overlap test used for GPT-3);
- benchmark texts with MIN_PHRASE (8) to 12 words: contaminated if the whole text appears as
  consecutive words;
- shorter texts (for example "Era piccolo.") are too generic to search and are only counted.

The items come from ita_benchmarks.load_eval_items, i.e. exactly the splits and revisions used
by scripts/evaluate_ita.py.
"""
from __future__ import annotations

from collections import Counter
import re
import unicodedata

NGRAM = 13
MIN_PHRASE = 8
_NON_WORD = re.compile(r"[\W_]+", re.UNICODE)


def normalize_words(text: str) -> list[str]:
    return _NON_WORD.sub(" ", unicodedata.normalize("NFKC", text).lower()).split()


class BenchmarkIndex:
    """N-gram index of benchmark texts; `find(text)` returns the matched (task, item) pairs."""

    def __init__(self, items: dict[str, list[tuple[str, list[str]]]]):
        self.ngrams: dict[str, set[tuple[str, str]]] = {}
        # Phrases of MIN_PHRASE..NGRAM-1 words, keyed by their first MIN_PHRASE words.
        self.phrases: dict[str, list[tuple[tuple[str, ...], str, str]]] = {}
        self.stats = Counter()
        for task, task_items in items.items():
            for item_id, texts in task_items:
                self.stats[f"{task}:items"] += 1
                for text in texts:
                    words = normalize_words(text)
                    if len(words) >= NGRAM:
                        for i in range(len(words) - NGRAM + 1):
                            self.ngrams.setdefault(" ".join(words[i:i + NGRAM]), set()).add((task, item_id))
                        self.stats[f"{task}:texts_ngram"] += 1
                    elif len(words) >= MIN_PHRASE:
                        key = " ".join(words[:MIN_PHRASE])
                        self.phrases.setdefault(key, []).append((tuple(words), task, item_id))
                        self.stats[f"{task}:texts_phrase"] += 1
                    else:
                        self.stats[f"{task}:texts_too_short"] += 1

    def find(self, text: str) -> set[tuple[str, str]]:
        words = normalize_words(text)
        hits: set[tuple[str, str]] = set()
        for i in range(len(words) - NGRAM + 1):
            found = self.ngrams.get(" ".join(words[i:i + NGRAM]))
            if found:
                hits |= found
        if self.phrases:
            for i in range(len(words) - MIN_PHRASE + 1):
                candidates = self.phrases.get(" ".join(words[i:i + MIN_PHRASE]))
                if candidates:
                    for phrase, task, item_id in candidates:
                        if tuple(words[i:i + len(phrase)]) == phrase:
                            hits.add((task, item_id))
        return hits


def build_index(tasks=None) -> BenchmarkIndex:
    from ita_benchmarks import load_eval_items

    return BenchmarkIndex(load_eval_items(tasks))
