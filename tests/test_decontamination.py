"""Checks for the benchmark decontamination rule (decontamination.py)."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decontamination import BenchmarkIndex, normalize_words  # noqa: E402

LONG = ("Un uomo è seduto su un tetto e sta togliendo con cura le vecchie tegole rotte "
        "una dopo l'altra prima della pioggia")
NINE = "L'oggetto era incartato nella plastica bollata del pacco"
SHORT = "Era piccolo."


class DecontaminationTests(unittest.TestCase):
    def setUp(self):
        self.index = BenchmarkIndex({"hellaswag": [("7", [LONG])],
                                     "xcopa": [("1", [NINE, SHORT])]})

    def test_normalization(self):
        self.assertEqual(normalize_words("L'Oggetto, ERA—incartato!"), ["l", "oggetto", "era", "incartato"])

    def test_thirteen_word_overlap_is_found_despite_case_and_punctuation(self):
        words = LONG.split()
        excerpt = " ".join(words[3:16]).upper() + "!!"
        self.assertEqual(self.index.find(f"Testo qualsiasi. {excerpt} Altro testo."), {("hellaswag", "7")})

    def test_twelve_words_are_not_enough(self):
        words = LONG.split()
        self.assertEqual(self.index.find(" ".join(words[3:15])), set())

    def test_medium_phrase_needs_the_whole_phrase(self):
        self.assertEqual(self.index.find(f"Ieri: {NINE.lower()}, poi sono uscito."), {("xcopa", "1")})
        partial = " ".join(normalize_words(NINE)[:-1])  # all but the last word
        self.assertEqual(self.index.find(partial), set())

    def test_short_texts_are_not_searched_but_counted(self):
        self.assertEqual(self.index.find("Era piccolo. Era piccolo davvero."), set())
        self.assertEqual(self.index.stats["xcopa:texts_too_short"], 1)
        self.assertEqual(self.index.stats["xcopa:texts_phrase"], 1)
        self.assertEqual(self.index.stats["hellaswag:texts_ngram"], 1)

    def test_unrelated_text(self):
        self.assertEqual(self.index.find("Oggi a Milano piove e fa freddo, domani forse sole."), set())


if __name__ == "__main__":
    unittest.main()
