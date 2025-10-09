"""
Scoring utilities for the Incident Credibility Scorer.

This module provides three main responsibilities:
1. A simple rule-based scorer (baseline/fallback).
2. Optional loading of an embeddings + logistic-regression model saved under `models/`.
3. Lightweight entity extraction (suspect descriptors and naive location hints).

Design notes
------------
- The model loader is defensive: if artifacts are missing it falls back to the
  rule-based scorer so the API remains functional for demo purposes.
- The entity extraction is intentionally simple and should be replaced with a
  proper NER system (spaCy or transformer-based) for production.
"""
import os
import re
from typing import Dict, Any
from pathlib import Path

import joblib

# ---- simple rule-based fallback ----
KEYWORDS = {
    'kidnap': 2.0,
    'kidnapped': 2.0,
    'attack': 1.5,
    'robber': 1.5,
    'harass': 1.2,
    'assault': 2.0,
    'stalk': 1.3,
    'abduct': 2.0,
    'snatch': 1.5,
}
# SUSPECT_PATTERN is a compact heuristic to detect simple suspect descriptions
# like "blue polo" or "red bakkie". It is intentionally small to keep the
# prototype lightweight. You should expand or replace this with a proper
# entity extraction component for production.
SUSPECT_PATTERN = re.compile(r"(blue|red|white)\s+(polo|car|vivo|toyota|bakkie|sedan|motorbike)", re.I)

# ---- model artifacts paths ----
ROOT = Path(__file__).parents[1].absolute().parent  # project root
MODEL_DIR = ROOT / "models"
CLF_PATH = MODEL_DIR / "embed_lr_clf.joblib"
EMBEDDER_DIR = MODEL_DIR / "embedder_allminilm"

# lazy-load ML artifacts
EMBEDDER = None
CLF = None
try:
    if CLF_PATH.exists() and EMBEDDER_DIR.exists():
        CLF = joblib.load(CLF_PATH)
        from sentence_transformers import SentenceTransformer

        EMBEDDER = SentenceTransformer(str(EMBEDDER_DIR))
        print("Loaded embedder and classifier from models/")
    else:
        print("No trained model found; using rule-based fallback.")
except Exception as e:
    # If model loading fails we intentionally fall back to the rule-based scorer
    # so the API remains functional for demos.
    print("Model load failed:", e)
    CLF = None
    EMBEDDER = None


def simple_score(text: str) -> float:
    """Compute a very small, interpretable score using keyword weights.

    Parameters
    ----------
    text : str
        Raw input text to score.

    Returns
    -------
    float
        Score normalized to [0.0, 1.0]. This is a demo baseline and not a
        calibrated probability.
    """
    text_l = text.lower()
    score = 0.0
    for k, w in KEYWORDS.items():
        if k in text_l:
            score += w
    if SUSPECT_PATTERN.search(text):
        score += 1.0
    return min(1.0, score / 3.0)


def predict_with_model(text: str) -> float:
    """Predict a probability using the saved embedder + classifier.

    If the model artifacts are not available this function falls back to
    `simple_score`.

    Parameters
    ----------
    text : str
        Raw input text.

    Returns
    -------
    float
        Predicted probability (0.0-1.0).
    """
    if EMBEDDER is None or CLF is None:
        return simple_score(text)
    emb = EMBEDDER.encode([text], convert_to_numpy=True)
    proba = CLF.predict_proba(emb)[0, 1]
    return float(max(0.0, min(1.0, float(proba))))


def extract_entities(text: str) -> Dict[str, Any]:
    """Naive entity extraction for the demo.

    Currently extracts:
    - suspects : list of (color, object) tuples matched by SUSPECT_PATTERN
    - locations : list of naive location hints matched by patterns like
      'near <Place>' or 'at <Place>' (capitalized word heuristic)

    Parameters
    ----------
    text : str
        Raw input text.

    Returns
    -------
    Dict[str, Any]
        Dictionary with keys 'suspects' and 'locations'.
    """
    suspects = SUSPECT_PATTERN.findall(text)
    loc_matches = re.findall(r"(?:near|at|around)\s+([A-Z][a-zA-Z0-9\s]+)", text)
    return {"suspects": suspects, "locations": loc_matches}


def score_text(text: str) -> Dict[str, Any]:
    """Unified scoring API used by the FastAPI endpoints.

    This function returns a dictionary with the following shape:
    {
        'score': float,
        'entities': { 'suspects': [...], 'locations': [...] },
        'explain': { 'method': 'embed_lr'|'rule_based', 'keywords': [...] }
    }

    Parameters
    ----------
    text : str
        Raw text to analyze.

    Returns
    -------
    Dict[str, Any]
        Structured result suitable for JSON serialization.
    """
    model_score = predict_with_model(text)
    entities = extract_entities(text)

    explanation = {
        "method": "embed_lr" if EMBEDDER is not None and CLF is not None else "rule_based",
        "keywords": [k for k in KEYWORDS.keys() if k in text.lower()],
    }
    return {"score": float(model_score), "entities": entities, "explanation": explanation}


def explain_score(text: str) -> Dict[str, Any]:
    """
    Return a detailed breakdown of the score contributions for a given text.

    Args:
        text (str): The incident report text to evaluate.

    Returns:
        Dict[str, Any]: Contains raw_score, normalized score (0..1),
                        and a breakdown of contributions per keyword/pattern.
    """
    text_l = text.lower()
    contributions = {}
    total = 0.0
    for k, w in KEYWORDS.items():
        if k in text_l:
            contributions[k] = w
            total += w
    if SUSPECT_PATTERN.search(text):
        contributions["suspect_pattern"] = 1.0
        total += 1.0
    normalized = min(1.0, total / 3.0)
    return {"raw_score": total, "normalized": normalized, "contributions": contributions}
