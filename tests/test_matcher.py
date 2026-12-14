from jobfit.matcher import FitMatcher, extract_requirements, chunk_resume

RESUME = """# Candidate
## Skills
- Java, Spring Boot, microservices, Kafka, AWS
- RAG, MCP, Claude, AI agents
## Experience
- Built event-driven services with Kafka and Redis on AWS.
"""

JD = """We need a backend engineer with Java and Spring Boot.
Experience with Kafka and event-driven architecture.
Experience building RAG and agent systems.
Experience with Rust and Erlang telephony stacks.
"""


def test_chunking():
    chunks = chunk_resume(RESUME)
    assert any("Kafka" in c.text for c in chunks)
    assert all(c.section for c in chunks)


def test_requirements_extracted():
    reqs = extract_requirements(JD)
    assert any("Kafka" in r for r in reqs)
    assert len(reqs) >= 3


def test_fit_and_gaps():
    m = FitMatcher(RESUME)
    report = m.evaluate(JD)
    assert 0 <= report.score <= 100
    # Strong overlap on Java/Kafka/RAG should land a non-trivial score
    assert report.score > 20
    # The Rust/Erlang telephony requirement has no evidence -> gap
    joined_gaps = " ".join(report.gaps).lower()
    assert "rust" in joined_gaps or "erlang" in joined_gaps or "telephony" in joined_gaps
    # And we should have matched evidence too
    assert len(report.matched) >= 2


def test_headings_and_fluff_are_not_requirements():
    jd = """About the role
Senior Platform Engineer
Responsibilities
- 2+ years of experience with Java
- Strong Python skills
Requirements:
We offer competitive salary and health insurance.
"""
    reqs = extract_requirements(jd)
    assert "2+ years of experience with Java" in reqs   # leading digits kept
    assert "Strong Python skills" in reqs               # short real ask kept
    joined = " ".join(reqs).lower()
    for noise in ("about the role", "senior platform engineer", "responsibilities",
                  "requirements", "salary"):
        assert noise not in joined


def test_strong_fit_outscores_weak_fit():
    m = FitMatcher(RESUME)
    weak = """- Ship iPhone apps in Swift and SwiftUI
- Deep knowledge of UIKit and Core Data
- Optimise app startup time with Instruments
"""
    assert m.evaluate(JD).score > m.evaluate(weak).score + 20
