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
