"""
evaluate.py
------------
This script evaluates the performance of a text classification model used in the Incident Scorer project.

It does the following:
1. Loads labeled data from a `.jsonl` file (each line contains a JSON object with 'text' and 'label').
2. Uses the `score_text` function from `app.scorer` to generate model predictions.
3. Compares predictions against true labels to compute key evaluation metrics:
   - Precision
   - Recall
   - F1 Score
   - ROC AUC
   - Confusion Matrix
4. Prints out the metrics for analysis.

Purpose:
--------
The goal of this module is to provide a consistent evaluation pipeline to measure
how accurately the incident scorer identifies positive vs negative cases. 
This helps track model improvements and validate performance before deployment.
"""

import json
from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from app.scorer import score_text
from app.scorer import score_text

DATA_PATH = Path(__file__).parents[1] / 'data' / 'labels.jsonl'


def load_dataset(path):
    """Load labeled data from a JSONL file.

    Args:
        path (Path): Path to the JSONL file containing text samples and labels.

    Returns:
        list[dict]: A list of dictionaries, each containing 'text' and 'label'.
    """
    items = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            items.append(json.loads(line))
    return items


def predict_and_eval(items):
    """Generate predictions for the dataset and compute evaluation metrics.

    Args:
        items (list[dict]): List of records with 'text' and 'label' keys.

    Returns:
        dict: A dictionary containing precision, recall, F1, ROC AUC, and confusion matrix.
    """
    y_true = [int(it['label']) for it in items]
    y_scores = [score_text(it['text'])['score'] for it in items]
    y_pred = [1 if s >= 0.5 else 0 for s in y_scores]

    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_scores)
    except Exception:
        auc = float('nan')
    cm = confusion_matrix(y_true, y_pred)

    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": auc,
        "confusion_matrix": cm.tolist()
    }


if __name__ == '__main__':
    items = load_dataset(DATA_PATH)
    metrics = predict_and_eval(items)
    print("Evaluation results:\n")
    for k, v in metrics.items():
        print(f"{k}: {v}")
