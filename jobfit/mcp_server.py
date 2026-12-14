"""MCP server exposing JobFit AI as tools.

Run (stdio):  python -m jobfit.mcp_server
Point any MCP client (Claude Desktop, etc.) at it to call these tools:
  - score_fit(job_description)        -> fit score + matched evidence + gaps
  - gap_analysis(job_description)     -> honest gaps and how to address them
  - draft_application(job_description) -> ready-to-send tailored note
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer

from .agent import generate_application
from .matcher import FitMatcher

load_dotenv()
mcp = MCPServer("jobfit-ai")
DATA = Path(__file__).resolve().parent.parent / "data" / "resume.md"


@lru_cache(maxsize=1)
def _resume() -> str:
    return DATA.read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def _matcher() -> FitMatcher:
    return FitMatcher(_resume())


@mcp.tool()
def score_fit(job_description: str) -> dict:
    """Score how well the candidate fits a job description (0-100) with RAG evidence."""
    r = _matcher().evaluate(job_description)
    return {
        "fit_score": r.score,
        "embedder": r.embedder,
        "matched": [
            {"requirement": e.requirement, "evidence": e.best_match,
             "section": e.section, "score": e.score}
            for e in r.matched
        ],
        "gaps": r.gaps,
    }


@mcp.tool()
def gap_analysis(job_description: str) -> str:
    """Return an honest gap analysis for the role (no fabricated experience)."""
    r = _matcher().evaluate(job_description)
    app = generate_application(job_description, _resume(), r)
    return app.gap_analysis


@mcp.tool()
def draft_application(job_description: str) -> str:
    """Return a ready-to-send tailored application / referral note for the role."""
    r = _matcher().evaluate(job_description)
    app = generate_application(job_description, _resume(), r)
    return app.draft_note


if __name__ == "__main__":
    mcp.run()
