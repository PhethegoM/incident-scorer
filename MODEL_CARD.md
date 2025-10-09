# Model Card — Incident Credibility Scorer (Prototype)

**Model**: embeddings (all-MiniLM-L6-v2) + LogisticRegression  
**Date**: 2025-10-07

## Purpose
Triage and prioritise social posts and short reports for moderator attention. NOT for automatic broadcasting.

## Who should (not) use this
- Use: moderators, analysts, and as a prioritization signal in an analyst-in-the-loop workflow.
- Do not use: as the sole trigger for emergency alerts or law-enforcement actions without human verification.

## Data
- Small, developer-seeded dataset in `data/labels.jsonl`.
- Language coverage: predominantly English, short-form posts. Does not cover Setswana, isiXhosa, or other local languages.

## Metrics
Run `python eval/evaluate.py` to get precision, recall, F1 and ROC AUC for the current labelled set.

## Limitations & Bias
- Small, non-representative dataset → biased toward phrasing seen in the examples.
- Poor handling of typoed slang, local languages, and nuanced descriptions.
- Heuristic entity extraction will miss many real-world mentions.

## Mitigations
- Expand labelled dataset with local-language examples and real-world posts.
- Replace heuristic extraction with a trained NER model.
- Keep human-in-the-loop verification for all broadcast-level actions.

## Privacy & Retention
- Prototype processes text transiently. For production:
    - store minimal metadata only,
    - encrypt at rest,
    - implement deletion endpoints,
    - keep short retention (e.g., 30 days) unless required for legal reasons.

## Ethical considerations
- False positives cause panic; false negatives miss real harm.
- Design for *precision-first* in automated actions, route ambiguous cases to moderators.