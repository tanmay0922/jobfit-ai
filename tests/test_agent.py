from jobfit.agent import _parse_sections, generate_application
from jobfit.matcher import FitMatcher

RESUME = """# Candidate
## Skills
- Java, Spring Boot, Kafka, AWS
"""
JD = "Backend engineer with Java and Spring Boot.\nKafka experience required.\n"


def test_parse_sections():
    text = "## Pitch\nI fit.\n\n## Gap Analysis\n- none\n\n## Draft Note\nHi [Name]"
    assert _parse_sections(text) == ("I fit.", "- none", "Hi [Name]")


def test_fallback_without_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    report = FitMatcher(RESUME).evaluate(JD)
    app = generate_application(JD, RESUME, report)
    assert app.used_llm is False
    assert app.pitch and app.draft_note
    assert app.fit_score == report.score
