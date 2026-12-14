"""Claude agent layer.

Turns a FitReport (from the RAG matcher) plus the job description into
candidate-facing output: a tailored pitch, an honest gap analysis, and a draft
application note. Uses Claude when ANTHROPIC_API_KEY is set; otherwise produces
a deterministic template so the project always runs.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import List

from .matcher import FitReport

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"


@dataclass
class Application:
    fit_score: int
    pitch: str
    gap_analysis: str
    draft_note: str
    used_llm: bool


SYSTEM_PROMPT = """You are an expert technical recruiter and career coach.
You help a candidate decide whether to apply to a role and, if so, present
their real experience in the strongest honest way. You never invent experience
the candidate does not have. You are concise and specific.""".strip()


def _build_user_prompt(job_description: str, resume: str, report: FitReport) -> str:
    evidence = "\n".join(
        f"- JD: {e.requirement}\n  Evidence ({e.section}): {e.best_match} [sim {e.score}]"
        for e in report.matched[:12]
    )
    gaps = "\n".join(f"- {g}" for g in report.gaps[:12]) or "- (none detected)"
    return f"""JOB DESCRIPTION:
{job_description}

CANDIDATE RESUME:
{resume}

RAG FIT ANALYSIS (overall {report.score}/100):
Matched requirements with evidence:
{evidence}

Requirements with weak/no evidence (potential gaps):
{gaps}

Produce exactly three sections with these headers:

## Pitch
3-4 sentences, first person, why the candidate fits this specific role. Use only
real evidence above. Lead with the strongest match.

## Gap Analysis
Bullet the real gaps and, for each, one honest way to address it (reframe true
experience, or a concrete thing to learn/build). Do not fabricate.

## Draft Note
A short application / referral message (120-160 words), first person, ready to
send, tailored to this role. No placeholders except [Name] for the recipient.
"""


def _fallback(job_description: str, resume: str, report: FitReport) -> Application:
    strong = ", ".join(sorted({e.section for e in report.matched[:6]})) or "your background"
    top = report.matched[:4]
    pitch = (
        f"I'm a strong fit for this role: my experience in {strong} lines up directly "
        f"with what you're looking for. "
        + " ".join(f"On \"{e.requirement}\", I bring: {e.best_match}." for e in top[:2])
    )
    gap_lines = [
        f"- {g}: reframe adjacent experience or build a small proof-of-concept to cover this."
        for g in report.gaps[:6]
    ] or ["- No major gaps detected against the stated requirements."]
    gap_analysis = "\n".join(gap_lines)
    draft = (
        "Hi [Name], I'd love to be considered for this role. "
        f"{top[0].best_match if top else 'I bring directly relevant experience.'} "
        "My background maps closely to your requirements, and I'd welcome the chance "
        "to go deeper. Happy to share my resume — thanks for your time!"
    )
    return Application(report.score, pitch, gap_analysis, draft, used_llm=False)


def _parse_sections(text: str) -> tuple[str, str, str]:
    import re
    def grab(name: str) -> str:
        m = re.search(rf"##\s*{name}\s*(.*?)(?=\n##\s|\Z)", text, re.S | re.I)
        return (m.group(1).strip() if m else "")
    return grab("Pitch"), grab("Gap Analysis"), grab("Draft Note")


def generate_application(job_description: str, resume: str, report: FitReport) -> Application:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return _fallback(job_description, resume, report)

    import anthropic

    model = os.getenv("JOBFIT_MODEL", DEFAULT_MODEL)
    try:
        client = anthropic.Anthropic(api_key=api_key)
        msg = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            output_config={"effort": "medium"},
            # On a safety refusal, retry server-side on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=SYSTEM_PROMPT,
            messages=[{"role": "user",
                       "content": _build_user_prompt(job_description, resume, report)}],
        )
    except anthropic.AuthenticationError:
        log.error("Claude call failed: invalid ANTHROPIC_API_KEY; using template output")
        return _fallback(job_description, resume, report)
    except anthropic.NotFoundError:
        log.error("Claude call failed: model %r not found (check JOBFIT_MODEL); "
                  "using template output", model)
        return _fallback(job_description, resume, report)
    except anthropic.RateLimitError:
        log.warning("Claude call rate-limited after retries; using template output")
        return _fallback(job_description, resume, report)
    except anthropic.APIStatusError as e:
        log.error("Claude API error %s: %s; using template output", e.status_code, e.message)
        return _fallback(job_description, resume, report)
    except anthropic.APIConnectionError:
        log.error("Could not reach the Claude API; using template output")
        return _fallback(job_description, resume, report)

    if msg.stop_reason == "refusal":
        log.warning("Claude declined the request; using template output")
        return _fallback(job_description, resume, report)
    if msg.stop_reason == "max_tokens":
        log.warning("Claude output hit max_tokens; sections may be truncated")

    text = "".join(block.text for block in msg.content if block.type == "text")
    pitch, gaps, draft = _parse_sections(text)
    if not (pitch and draft):  # model didn't follow format; fall back cleanly
        log.warning("Claude output missing expected sections; using template output")
        return _fallback(job_description, resume, report)
    return Application(report.score, pitch, gaps, draft, used_llm=True)
