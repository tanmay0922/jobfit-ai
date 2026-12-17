from jobfit.matcher import FitMatcher, TfidfEmbedder
from jobfit.writer import (first_person, matched_terms, missing_terms, parse_resume,
                           role_of, role_title, write_application)

RESUME = """# Jane Doe — Software Engineer

## Summary
Backend Software Engineer with 3 years building services in Java and Python.

## Skills
- Backend: Spring Boot, Microservices, REST APIs
- Cloud & DevOps: AWS (ECS, Lambda), Docker

## Experience — Acme, Senior Engineer (Payments), Jan 2024–Present
- Leads a 4-person team building Kafka event pipelines on AWS.

## Experience — Beta Corp, Engineer, 2021–2023
- Built REST APIs in Spring Boot for a billing platform.
"""

STRONG_JD = """Backend Engineer
- Build event pipelines with Kafka on AWS
- Experience with Spring Boot and REST APIs
- Docker experience
"""

GAP_JD = """Platform Engineer
- Run Kubernetes clusters with Helm
- Write tooling in Go
- 6+ years of backend experience
- Experience with Spring Boot
"""


def _write(jd):
    report = FitMatcher(RESUME, embedder=TfidfEmbedder()).evaluate(jd)
    return report, write_application(jd, RESUME, report)


def test_parse_resume_and_roles():
    f = parse_resume(RESUME)
    assert f.name == "Jane Doe"
    assert f.headline == "Backend Software Engineer"
    assert f.years == 3
    r = role_of("Experience — Acme, Senior Engineer (Payments), Jan 2024–Present")
    assert (r.company, r.title, r.current) == ("Acme", "Senior Engineer", True)
    assert role_of("Skills") is None


def test_first_person():
    assert first_person("Leads a team.", current=True) == "I lead a team"
    assert first_person("Built REST APIs.", current=False) == "I built REST APIs"
    assert first_person("AWS migration done", current=False).startswith("I AWS")


def test_terms():
    assert matched_terms("Experience with Spring Boot and REST APIs",
                         "Backend: Spring Boot, Microservices, REST APIs") == ["Spring Boot", "REST APIs"]
    # ordinary words are not skills
    assert matched_terms("Set up core CI/CD", "set up core CI/CD scripts") == ["CI/CD"]
    # "Go" is the language here, not a stop word
    assert "Go" in missing_terms("Write tooling in Go", "java python")


def test_role_title():
    assert role_title("Senior Platform Engineer\nWe need...") == "Senior Platform Engineer"
    assert role_title("We are hiring a Backend Engineer to build things.") == "Backend Engineer"
    assert role_title("Join us!\n- Python") == ""


def test_strong_fit_output_is_grounded():
    report, (pitch, gaps, draft) = _write(STRONG_JD)
    assert report.score >= 70
    assert pitch.startswith("I'm a strong match")
    assert "Acme" in pitch and "I lead a 4-person team" in pitch
    assert "Experience —" not in pitch + draft          # no raw headings
    assert "Jane Doe" in draft and "Backend Engineer role" in draft
    assert draft.rstrip().endswith("Jane")


def test_gaps_are_specific_and_honest():
    report, (pitch, gaps, draft) = _write(GAP_JD)
    assert not pitch.startswith("I'm a strong match")    # claims scale with score
    assert "**Kubernetes**" in gaps and "Docker" in gaps  # closest real experience
    assert "**Go**" in gaps
    assert "6+ years asked; you have about 3 years" in gaps
    assert "Kubernetes" in draft                         # honest about the gap


def test_minimal_resume_reads_cleanly():
    resume = "## Skills\n- Java, Spring Boot, Kafka\n"
    jd = "Backend engineer with Java and Spring Boot.\nKafka experience required."
    report = FitMatcher(resume, embedder=TfidfEmbedder()).evaluate(jd)
    pitch, gaps, draft = write_application(jd, resume, report)
    assert "Java" in pitch
    assert "I'd like to be considered for this role." in draft
    assert ", ," not in draft and "a software engineer, a" not in draft
