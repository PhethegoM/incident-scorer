"""
FastAPI application for the Incident Credibility Scorer microservice.

This module exposes three main endpoints:
- GET /health -> simple health check
- POST /ingest -> demo ingestion endpoint (parses and scores without persisting)
- POST /score -> returns the score, extracted entities, and an explanation

The service is intentionally minimal for rapid prototyping. For production you would
add authentication, persistent storage, structured logging, and a message bus.
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from .scorer import score_text, extract_entities, explain_score

app = FastAPI(title="Incident Credibility Scorer")

# allow local frontend to call API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class IngestItem(BaseModel):
    """Schema for demo ingestion of a text report.

    Fields
    ------
    text: str
        The raw text of the social post or report.
    timestamp: Optional[str]
        ISO timestamp when the post was created (optional for demo).
    source: Optional[str]
        Source platform (twitter, whatsapp, telegram, etc.).
    """
    text: str
    timestamp: Optional[str] = None
    source: Optional[str] = None


class ScoreRequest(BaseModel):
    """Schema for scoring requests.

    Only the `text` field is required for the demo service.
    """
    text: str


@app.get("/health")
async def health():
    """Health check endpoint.

    Returns a simple JSON object used by load balancers or deploy pipelines to
    verify the service is alive.
    """
    return {"status": "ok"}


@app.post("/ingest")
async def ingest(item: IngestItem):
    """Demo ingestion endpoint.

    For the Partner Day prototype this endpoint does not persist data. It
    parses entities and returns a score immediately. In a production pipeline
    this would validate, persist, emit events, and possibly enqueue moderation
    tasks.
    """
    score_obj = score_text(item.text)
    return {"ok": True, "score": score_obj["score"], "entities": score_obj["entities"]}


@app.post("/score")
async def score(req: ScoreRequest):
    """Score text and return structured result.

    The returned JSON includes:
    - score: float between 0.0 and 1.0 indicating model confidence / risk
    - entities: extracted suspect descriptors and naive location hints
    - explain: short explanation of method and discovered keywords

    On errors the endpoint returns a 500 with the exception text (demo-only).
    """
    try:
        # get generic score
        out = score_text(req.text)

        # # get detailed explanation
        # explanation = explain_score(req.text)
        #
        # # merge results
        # out.update({
        #     "explanation": explanation
        # })
        return out
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
