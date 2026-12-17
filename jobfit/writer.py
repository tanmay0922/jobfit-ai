"""Built-in writer: turns a FitReport into a pitch, gap analysis and draft note
without any LLM or API key.

Everything it says comes from the resume and the RAG evidence: it rewrites real
resume bullets into first person, names the skills that actually matched, scales
its claims to the fit score, and gives per-gap advice based on whether the
resume has related experience. It never invents experience.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .matcher import Evidence, FitReport, TfidfEmbedder

# --------------------------------------------------------------------------- #
# Resume facts
# --------------------------------------------------------------------------- #
_ROLE_SECTION = re.compile(
    r"^(?:experience|work|employment)?\s*[—–-]?\s*"
    r"(?P<company>[^,—–]+),\s*(?P<title>[^,]+?)(?:\s*\([^)]*\))?,\s*(?P<dates>.+)$",
    re.I,
)
_SKILL_LINE = re.compile(r"^[A-Za-z][\w &/+.-]{1,40}:\s")
_YEARS = re.compile(r"(\d+(?:\.\d+)?)\+?\s*(?:years|yrs)", re.I)


@dataclass
class Role:
    company: str
    title: str
    current: bool


@dataclass
class ResumeFacts:
    name: str
    headline: str
    years: Optional[float]
    text_lower: str


def parse_resume(resume: str) -> ResumeFacts:
    lines = [l.strip() for l in resume.splitlines() if l.strip()]
    name = ""
    for l in lines:
        if l.startswith("# "):
            name = re.split(r"\s+[—–|-]\s+", l[2:].strip())[0]
            break
    summary = ""
    for i, l in enumerate(lines):
        if l.lstrip("#").strip().lower() == "summary" and i + 1 < len(lines):
            summary = lines[i + 1]
            break
    headline = ""
    m = re.match(r"^(.*?)\s+with\s+\d", summary)
    if m:
        headline = m.group(1).strip()
    years_m = _YEARS.search(summary)
    return ResumeFacts(
        name=name,
        headline=headline,
        years=float(years_m.group(1)) if years_m else None,
        text_lower=resume.lower(),
    )


def role_of(section: str) -> Optional[Role]:
    s = re.sub(r"^(?:experience|work|employment)\s*[—–-]\s*", "", section.strip(), flags=re.I)
    m = _ROLE_SECTION.match(s)
    if not m:
        return None
    return Role(
        company=m.group("company").strip(),
        title=m.group("title").strip(),
        current=bool(re.search(r"present|current|now", m.group("dates"), re.I)),
    )


def is_skill_line(text: str) -> bool:
    return bool(_SKILL_LINE.match(text))


# --------------------------------------------------------------------------- #
# Term matching
# --------------------------------------------------------------------------- #
_STOP = set(ENGLISH_STOP_WORDS) | TfidfEmbedder._EXTRA_STOP
# Words that start JD lines but are not skills.
_VERBS = {
    "own", "write", "operate", "ship", "optimise", "optimize", "lead", "manage",
    "deploy", "create", "maintain", "drive", "collaborate", "partner", "support",
    "help", "set", "run", "improve", "implement", "contribute", "mentor",
    "senior", "junior", "hands", "proven", "excellent", "app", "apps", "consumer",
    "infrastructure", "systems", "services", "tooling", "internal", "clusters",
    "monitoring", "startup", "time", "memory", "designers", "animations",
    "accessibility", "platform", "roles", "sre", "store",
}
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9+#./-]*[A-Za-z0-9+#]|[A-Za-z]")


def _words(text: str) -> List[str]:
    return [w.lower() for w in _TOKEN.findall(text)]


def matched_terms(requirement: str, evidence: str, as_list: bool = False) -> List[str]:
    """Skills named in both the requirement and the evidence, in the evidence's spelling.

    `as_list` treats the evidence as a comma-separated skills list.
    """
    req = {w for w in _words(requirement) if w not in _STOP}
    if as_list or is_skill_line(evidence):
        body = evidence.split(":", 1)[1] if is_skill_line(evidence) else evidence
        items = re.split(r"[,()]|\s+and\s+", body)
        out = []
        for it in items:
            it = it.strip(" .")
            ws = [w for w in _words(it) if w not in _STOP]
            if it and ws and all(w in req for w in ws):
                out.append(it)
        return out
    # Sentence: keep maximal runs of evidence tokens that the requirement also
    # names, and only runs that look like a technology (Kafka, CI/CD, AWS), so
    # ordinary words like "set up" or "core" don't count as skills.
    out, run = [], []
    toks = _TOKEN.findall(evidence)
    for i, tok in enumerate(toks + [""]):
        if tok and tok.lower() in req and tok.lower() not in _STOP:
            run.append((i, tok))
            continue
        # Trim plain words off the edges ("core CI/CD" -> "CI/CD").
        while run and not _looks_tech(run[0][1], run[0][0]):
            run.pop(0)
        while run and not _looks_tech(run[-1][1], run[-1][0]):
            run.pop()
        if run:
            out.append(" ".join(t for _, t in run))
        run = []
    return out


def _looks_tech(tok: str, position: int) -> bool:
    return (any(c.isupper() for c in tok[1:]) or any(c in tok for c in "+#/.")
            or any(c.isdigit() for c in tok) or (position > 0 and tok[0].isupper()))


def missing_terms(requirement: str, resume_lower: str) -> List[str]:
    """Skill-like words in a requirement that never appear in the resume."""
    out = []
    for i, tok in enumerate(_TOKEN.findall(requirement)):
        low = tok.lower()
        proper = i > 0 and tok[0].isupper()   # "Go" mid-sentence is the language
        if low in _VERBS or len(low) < 2 or (low in _STOP and not proper):
            continue
        looks_tech = (i > 0 and tok[0].isupper()) or any(c.isupper() for c in tok[1:]) \
            or any(c in tok for c in "+#/.") or i == 0
        if not looks_tech:
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(low)}(?![a-z0-9])", resume_lower):
            continue
        out.append(tok)
    return out


def _unique(items: Iterable[str]) -> List[str]:
    seen, out = set(), []
    for it in items:
        k = it.lower()
        if k not in seen:
            seen.add(k)
            out.append(it)
    return out


def _join(items: Sequence[str]) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


# Closest experience to point at when a requirement's skill is missing.
_ADJACENT: Dict[str, List[str]] = {
    "kubernetes": ["Docker", "ECS"], "k8s": ["Docker", "ECS"], "helm": ["Docker"],
    "openshift": ["Docker"], "eks": ["ECS", "Docker"],
    "terraform": ["AWS", "CI/CD"], "cloudformation": ["AWS"], "pulumi": ["AWS"],
    "ansible": ["CI/CD", "Docker"],
    "gcp": ["AWS"], "azure": ["AWS"],
    "prometheus": ["Dynatrace", "CloudWatch"], "grafana": ["Dynatrace", "CloudWatch"],
    "datadog": ["Dynatrace", "CloudWatch"], "splunk": ["CloudWatch"],
    "go": ["Java", "Python"], "golang": ["Java", "Python"], "rust": ["Java"],
    "kotlin": ["Java"], "scala": ["Java"], "c#": ["Java"], ".net": ["Java", "Spring Boot"],
    "django": ["Flask", "Python"], "fastapi": ["Flask", "Python"],
    "vue": ["React", "Angular"], "svelte": ["React"], "next.js": ["React"],
    "rabbitmq": ["Kafka", "IBM MQ", "JMS"], "sqs": ["Kafka", "JMS"], "kinesis": ["Kafka"],
    "dynamodb": ["MongoDB"], "cassandra": ["MongoDB"], "oracle": ["PostgreSQL", "MySQL"],
    "elasticsearch": ["PostgreSQL", "MongoDB"], "graphql": ["REST APIs"], "grpc": ["REST APIs"],
    "langchain": ["RAG", "AI Agents"], "llamaindex": ["RAG"], "openai": ["Claude"],
    "pytorch": ["Python"], "tensorflow": ["Python"],
}


def _adjacent_in_resume(term: str, resume_lower: str) -> List[str]:
    return [a for a in _ADJACENT.get(term.lower(), []) if a.lower() in resume_lower]


# --------------------------------------------------------------------------- #
# Sentences
# --------------------------------------------------------------------------- #
def first_person(bullet: str, current: bool) -> str:
    """'Leads a team ...' -> 'I lead a team ...'; 'Built X.' -> 'I built X'."""
    text = bullet.strip().rstrip(".")
    first, _, rest = text.partition(" ")
    if current and re.fullmatch(r"[A-Z][a-z]+s", first) and not first.endswith("ss"):
        first = first[:-1]  # Leads -> Lead, Owns -> Own
    if len(first) > 1 and first[1:].islower():
        first = first.lower()
    return f"I {first} {rest}".strip()


def role_title(job_description: str) -> str:
    """Best guess at the job title, for the draft note."""
    for line in job_description.splitlines():
        line = line.strip().strip("#*").strip()
        if not line:
            continue
        words = line.split()
        if (len(words) <= 6 and all(w[0].isupper() for w in words if w[0].isalpha())
                and re.search(r"engineer|developer|scientist|architect|analyst|manager|"
                              r"lead|designer|sre|devops|intern", line, re.I)):
            return line.rstrip(".:")
        break
    m = re.search(r"(?:hiring|looking for)\s+an?\s+([A-Z][\w/+-]*(?:\s+[A-Z][\w/+-]*){0,4})",
                  job_description)
    return m.group(1) if m else ""


def _strength(score: int) -> str:
    if score >= 70:
        return "strong"
    if score >= 45:
        return "partial"
    return "weak"


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def write_application(job_description: str, resume: str,
                      report: FitReport) -> tuple[str, str, str]:
    facts = parse_resume(resume)
    strength = _strength(report.score)

    accomplishments: List[Evidence] = []
    skill_terms: List[str] = []
    for e in report.matched:  # already sorted best-first
        role = role_of(e.section)
        terms = matched_terms(e.requirement, e.best_match, as_list=role is None)
        skill_terms.extend(terms)
        if (role and not is_skill_line(e.best_match)
                and e.best_match not in [a.best_match for a in accomplishments]):
            accomplishments.append(e)
    skill_terms = _unique(skill_terms)

    gap_terms = _unique(t for g in report.gaps for t in missing_terms(g, facts.text_lower))

    pitch = _pitch(facts, strength, accomplishments[:2], skill_terms, gap_terms)
    # Years requirements are a number check, not a text match: "6+ years of
    # backend experience" can "match" a resume that says "backend" and still be a gap.
    years_reqs = [e.requirement for e in report.matched if _YEARS.search(e.requirement)]
    gaps = _gap_analysis(facts, years_reqs + report.gaps, gap_terms, _scope_bullet(resume))
    draft = _draft(job_description, facts, strength, accomplishments[:2], skill_terms, gap_terms)
    return pitch, gaps, draft


def _accomplishment_sentence(e: Evidence, lead: bool) -> str:
    role = role_of(e.section)
    body = first_person(e.best_match, role.current if role else False)
    if not role:
        return body + "."
    if role.current and lead:
        return f"In my current role as {role.title} at {role.company}, {body}."
    return f"At {role.company}, {body}."


def _pitch(facts: ResumeFacts, strength: str, acc: List[Evidence],
           skills: List[str], gap_terms: List[str]) -> str:
    opener = {
        "strong": "I'm a strong match for this role.",
        "partial": "I match a good part of what this role needs.",
        "weak": "I match parts of this role, though it leans toward areas I haven't worked in yet.",
    }[strength]
    parts = [opener]
    parts += [_accomplishment_sentence(e, lead=(i == 0)) for i, e in enumerate(acc)]
    shown = [s for s in skills if not any(s.lower() in a.best_match.lower() for a in acc)][:5]
    if shown:
        parts.append(f"The role also asks for {_join(shown)}, which are part of my core stack.")
    if strength != "strong" and gap_terms:
        parts.append(f"I haven't worked with {_join(gap_terms[:3])} yet, and I'd be upfront about that.")
    return " ".join(parts)


def _scope_bullet(resume: str) -> Optional[str]:
    """A resume bullet that shows leadership/scope, to offset a years gap."""
    for line in resume.splitlines():
        text = line.strip().lstrip("-*• ").strip()
        if line.strip()[:1] in "-*•" and re.search(r"\b(?:lead|leads|led|managed?|mentor(?:s|ed)?)\b", text, re.I):
            return text.rstrip(".")
    return None


def _gap_analysis(facts: ResumeFacts, gaps: List[str], gap_terms: List[str],
                  scope: Optional[str]) -> str:
    if not gaps:
        return "- No major gaps detected against the stated requirements."
    lines: List[str] = []
    covered = set()
    for g in gaps:
        ym = _YEARS.search(g)
        if ym:
            need = float(ym.group(1))
            if facts.years is not None and facts.years >= need:
                continue
            have = f"about {facts.years:g} years" if facts.years is not None else "less experience"
            tip = (f" Lead with scope rather than tenure, e.g. \"{scope}.\""
                   if scope else " Lead with the scope and impact of your work rather than tenure.")
            lines.append(f"- **{need:g}+ years asked; you have {have}.**{tip}")
            continue
        terms = [t for t in missing_terms(g, facts.text_lower) if t.lower() not in covered]
        if not terms:
            if not missing_terms(g, facts.text_lower):
                lines.append(f"- **\"{g.rstrip('.')}\"**: no clear evidence on your resume. "
                             "If you've done this, add a bullet that shows it; otherwise "
                             "address it with a concrete example in your note.")
            continue
        covered.update(t.lower() for t in terms)
        for t in terms:
            adj = _adjacent_in_resume(t, facts.text_lower)
            if adj:
                lines.append(f"- **{t}**: not on your resume. Your closest experience is "
                             f"{_join(adj)}: present that as transferable, and be upfront "
                             f"that {t} itself is new to you.")
            else:
                lines.append(f"- **{t}**: not on your resume and no close equivalent. "
                             f"A small project using {t} on GitHub would cover it; otherwise "
                             f"name it as something you're actively learning.")
    return "\n".join(lines) or "- No major gaps detected against the stated requirements."


def _draft(job_description: str, facts: ResumeFacts, strength: str, acc: List[Evidence],
           skills: List[str], gap_terms: List[str]) -> str:
    title = role_title(job_description)
    yrs = f" with {facts.years:g} years of experience" if facts.years else ""
    desc = f"a {facts.headline}{yrs}" if facts.headline else (f"an engineer{yrs}" if yrs else "")
    who = ", ".join(x for x in (facts.name, desc) if x)
    role_phrase = f"the {title} role" if title else "this role"
    intro = (f"I'm {who}, and I'd like to be considered for {role_phrase}." if who
             else f"I'd like to be considered for {role_phrase}.")
    paras = ["Hi [Name],", intro]
    if acc:
        paras.append(" ".join(_accomplishment_sentence(e, lead=(i == 0))
                              for i, e in enumerate(acc)))
    if skills:  # only reached with real tech terms
        fit = "maps closely to" if strength == "strong" else "overlaps with"
        paras.append(f"That {fit} what you're looking for, particularly {_join(skills[:4])}.")
    if strength != "strong" and gap_terms:
        paras.append(f"I haven't used {_join(gap_terms[:2])} in production yet, "
                     "but I ramp up quickly and would be glad to talk through how I'd close that gap.")
    paras.append("I'd welcome a short chat about how I could contribute. Thanks for your time!")
    sign = facts.name.split()[0] if facts.name else ""
    if sign:
        paras.append(f"Best,\n{sign}")
    return "\n\n".join(paras)
