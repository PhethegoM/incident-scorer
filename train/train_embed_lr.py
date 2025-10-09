"""
train_model.py
---------------
This script trains a text classification model for the Incident Scorer project.

Purpose:
--------
The model classifies incident reports (or text inputs) into binary categories (e.g., incident vs. non-incident).
It uses sentence embeddings from a pretrained transformer model ("all-MiniLM-L6-v2") combined with
a logistic regression classifier for interpretability and efficiency.

Workflow:
---------
1. Load labeled text data from a JSONL file (data/labels.jsonl).
2. Generate numerical embeddings using SentenceTransformers.
3. Split data into training and validation sets.
4. Train a logistic regression classifier with class balancing.
5. Evaluate model performance using standard metrics (precision, recall, F1, ROC AUC).
6. Save both the trained model and the embedder to the 'models/' directory for future inference.

Outputs:
--------
- models/embed_lr_clf.joblib        → Trained logistic regression model
- models/embedder_allminilm/        → Saved SentenceTransformer embeddings
- Console report showing model metrics on validation data
"""

import json
from pathlib import Path
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

ROOT = Path(__file__).parents[1]
DATA_PATH = ROOT / "data" / "labels.jsonl"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)


def load_data(path):
    """Load labeled text data from a JSONL file.

    Each line in the file must contain a JSON object with 'text' and 'label' keys.
    The labels should be integers (0 or 1).

    Args:
        path (Path): Path to the dataset file (labels.jsonl).

    Returns:
        tuple[list[str], np.ndarray]:
            - texts: List of text samples.
            - labels: Numpy array of corresponding integer labels.
    """
    texts, labels = [], []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            j = json.loads(line)
            texts.append(j["text"])
            labels.append(int(j["label"]))
    return texts, np.array(labels)


def main():
    """Train and evaluate a text classification model using sentence embeddings.

    Steps:
        1. Load labeled training data.
        2. Compute sentence embeddings using 'all-MiniLM-L6-v2'.
        3. Train a logistic regression classifier.
        4. Evaluate on a validation split using classification metrics.
        5. Save the model and embedder to the models directory.
    """
    print("Loading data...")
    texts, y = load_data(DATA_PATH)
    if len(texts) < 10:
        raise SystemExit("Add more training examples to data/labels.jsonl before training.")
    print(f"Examples: {len(texts)}")

    print("Loading embedder (all-MiniLM-L6-v2)...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    X = embedder.encode(texts, show_progress_bar=True, convert_to_numpy=True)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )

    print("Training logistic regression...")
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(X_train, y_train)

    y_proba = clf.predict_proba(X_val)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    print("Validation report:")
    print(classification_report(y_val, y_pred))
    try:
        auc = roc_auc_score(y_val, y_proba)
        print("ROC AUC:", auc)
    except Exception:
        print("ROC AUC not available")

    # Save model and embedder
    joblib.dump(clf, MODEL_DIR / "embed_lr_clf.joblib")
    embedder.save(str(MODEL_DIR / "embedder_allminilm"))
    print("Saved model to models/")


if __name__ == "__main__":
    main()
