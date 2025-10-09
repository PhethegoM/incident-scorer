import unittest
import requests
import os

BASE = os.getenv("INCIDENT_BASE", "http://127.0.0.1:8000")


class TestAPI(unittest.TestCase):

    def test_health(self):
        r = requests.get(f"{BASE}/health", timeout=5)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json().get("status"), "ok")

    def test_score_low_high(self):
        low = {"text": "Great shopping at the mall today!"}
        high = {"text": "I got kidnapped near Rosebank mall. Blue polo car."}
        r1 = requests.post(f"{BASE}/score", json=low, timeout=5)
        r2 = requests.post(f"{BASE}/score", json=high, timeout=5)
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        self.assertTrue(0.0 <= r1.json()["score"] <= 1.0)
        self.assertTrue(0.0 <= r2.json()["score"] <= 1.0)
        self.assertGreaterEqual(r2.json()["score"], r1.json()["score"])

