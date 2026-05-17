import unittest
from pathlib import Path

from app import BM25Retriever, load_corpus, tokenize


ROOT = Path(__file__).resolve().parents[1]


class RetrievalTests(unittest.TestCase):
    def test_corpus_loads_one_entry_per_question_block(self):
        entries = load_corpus(ROOT / "devcolorfaq.txt")
        self.assertGreaterEqual(len(entries), 8)
        self.assertIn("How can /dev/color help me develop my career?", entries[1].text)

    def test_tokenizer_preserves_devcolor_signal(self):
        tokens = tokenize("How can /dev/color help me?")
        self.assertIn("/dev/color", tokens)
        self.assertIn("dev/color", tokens)

    def test_retrieves_career_entry(self):
        entries = load_corpus(ROOT / "devcolorfaq.txt")
        retriever = BM25Retriever(entries)
        results = retriever.search("How can /dev/color help me develop my career?", top_k=1)
        self.assertIn("develop my career", results[0].entry.text)

    def test_retrieves_cities_entry(self):
        entries = load_corpus(ROOT / "devcolorfaq.txt")
        retriever = BM25Retriever(entries)
        results = retriever.search("In which cities is /dev/color located?", top_k=1)
        self.assertIn("cities", results[0].entry.text.lower())


if __name__ == "__main__":
    unittest.main()
