"""FastAPI backend wrapping the matcher + Claude agent."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .agent import generate_application
from .matcher import FitMatcher

load_dotenv()

DATA = Path(__file__).resolve().parent.parent / "data" / "resume.md"
WEB = Path(__file__).resolve().parent.parent / "web" / "index.html"

app = FastAPI(title="JobFit AI", version="0.1.0",
              description="AI job-application assistant: Claude + RAG + MCP")


@lru_cache(maxsize=1)
def _resume() -> str:
    return DATA.read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def _matcher() -> FitMatcher:
    return FitMatcher(_resume())


class AnalyzeRequest(BaseModel):
    job_description: str = Field(..., min_length=20)


class EvidenceOut(BaseModel):
    requirement: str
    best_match: str
    section: str
    score: float


class AnalyzeResponse(BaseModel):
    fit_score: int
    embedder: str
    used_llm: bool
    pitch: str
    gap_analysis: str
    draft_note: str
    matched: list[EvidenceOut]
    gaps: list[str]


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return WEB.read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm": bool(os.getenv("ANTHROPIC_API_KEY"))}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    report = _matcher().evaluate(req.job_description)
    app_out = generate_application(req.job_description, _resume(), report)
    return AnalyzeResponse(
        fit_score=report.score,
        embedder=report.embedder,
        used_llm=app_out.used_llm,
        pitch=app_out.pitch,
        gap_analysis=app_out.gap_analysis,
        draft_note=app_out.draft_note,
        matched=[EvidenceOut(**e.__dict__) for e in report.matched],
        gaps=report.gaps,
    )
