import unittest
from app.scorer import simple_score, extract_entities


class TestScorerLogic(unittest.TestCase):

    def test_simple_keyword_score(self):
        s = "There was a robbery near the taxi rank"
        score = simple_score(s)
        self.assertIsInstance(score, float)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_extract_entities(self):
        text = "I got kidnapped near Rosebank Mall. He drove a blue polo."
        ent = extract_entities(text)
        self.assertIn("suspects", ent)
        self.assertIn("locations", ent)
        self.assertTrue(any("Rosebank" in loc for loc in ent["locations"]))

