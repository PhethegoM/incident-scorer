# Incident Scorer (ML microservice) - Starter


This repo contains a minimal FastAPI microservice scaffold for an Incident Credibility Scorer.


Quick goals:
- `POST /ingest` to submit raw text reports
- `POST /score` to return a credibility score and extracted metadata
- Demo dataset and a lightweight rule-based scorer that you can replace with a real model later


Files included:
- `app/main.py` - FastAPI app and endpoints
- `app/scorer.py` - lightweight rule-based scorer + simple embedding demo
- `requirements.txt` - Python deps
- `Dockerfile` - container image
- `data/sample_reports.jsonl` - small sample reports for demos
- `notebooks/DEMO.md` - instructions for running a quick interactive demo


Run locally (recommended):
1. python -m venv .venv && source .venv/bin/activate
2. pip install -r requirements.txt
3. uvicorn app.main:app --reload --port 8001


Endpoints:
- GET /health
- POST /ingest -> store or forward a report (demo stub)
- POST /score -> returns { credibility_score, extracted_entities, summary }
