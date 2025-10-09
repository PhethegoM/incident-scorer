from app.scorer import score_text

def test_score_runs():
    s = score_text("I got kidnapped near Rosebank mall. He was driving a blue polo.")
    assert "score" in s
    assert 0.0 <= s["score"] <= 1.0