"""RAG fit-matcher.

Embeds resume chunks into a small vector index, then for each requirement in a
job description retrieves the most similar resume evidence and scores overall fit.

Embeddings: uses sentence-transformers if available (better semantics),
otherwise falls back to a TF-IDF vectorizer so the project runs with zero
model downloads. The vector store is a simple in-memory cosine index; swap in
Chroma / FAISS / pgvector in production without touching the rest of the code.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np


# --------------------------------------------------------------------------- #
# Embedders
# --------------------------------------------------------------------------- #
class Embedder:
    """Interface. fit() is optional (needed by TF-IDF)."""

    name = "base"
    # Calibration: cosine at/below `score_floor` earns no credit, at/above
    # `score_ceiling` earns full credit; below `gap_threshold` is a gap.
    # Each embedder has its own similarity scale, so these differ per embedder.
    score_floor = 0.0
    score_ceiling = 0.5
    gap_threshold = 0.18

    def fit(self, corpus: Sequence[str]) -> None:  # pragma: no cover - interface
        pass

    def encode(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class SentenceTransformerEmbedder(Embedder):
    name = "sentence-transformers/all-MiniLM-L6-v2"
    # MiniLM puts unrelated text around 0.25 and real matches at 0.5+.
    score_floor = 0.25
    score_ceiling = 0.60
    gap_threshold = 0.45

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer  # lazy import

        self._model = SentenceTransformer("all-MiniLM-L6-v2")

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(
            self._model.encode(list(texts), normalize_embeddings=True),
            dtype=np.float32,
        )


class TfidfEmbedder(Embedder):
    """Zero-download fallback. Semantic enough for a working demo."""

    name = "tfidf"

    # Job-ad / resume boilerplate that carries no skill signal: without these,
    # "experience building features" matches any bullet that says "built features".
    _EXTRA_STOP = {
        "experience", "experienced", "years", "year", "strong", "solid", "deep",
        "knowledge", "familiarity", "familiar", "understanding", "ability", "able",
        "skills", "skill", "work", "working", "build", "building", "built",
        "design", "designed", "develop", "developing", "developed", "requirements",
        "responsibilities", "role", "team", "teams", "nice", "plus", "preferred",
        "required", "using", "use", "features", "feature", "own", "owns",
        "including", "related", "similar", "like", "good", "great", "excellent",
    }

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

        self._vec = TfidfVectorizer(
            stop_words=sorted(ENGLISH_STOP_WORDS | self._EXTRA_STOP),
            ngram_range=(1, 2),
        )
        self._fitted = False

    def fit(self, corpus: Sequence[str]) -> None:
        self._vec.fit(list(corpus))
        self._fitted = True

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            self._vec.fit(list(texts))
            self._fitted = True
        mat = self._vec.transform(list(texts)).toarray().astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms


def default_embedder() -> Embedder:
    """Prefer real semantic embeddings; fall back to TF-IDF."""
    try:
        return SentenceTransformerEmbedder()
    except Exception:
        return TfidfEmbedder()


# --------------------------------------------------------------------------- #
# Vector index + document model
# --------------------------------------------------------------------------- #
@dataclass
class Chunk:
    text: str
    section: str


@dataclass
class Evidence:
    requirement: str
    best_match: str
    section: str
    score: float


@dataclass
class FitReport:
    score: int                      # 0-100 overall fit
    matched: List[Evidence] = field(default_factory=list)
    gaps: List[str] = field(default_factory=list)
    embedder: str = ""


class VectorIndex:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self._chunks: List[Chunk] = []
        self._matrix: np.ndarray | None = None

    def build(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        # Fit TF-IDF on the resume corpus so queries share a vocabulary.
        self.embedder.fit([c.text for c in self._chunks])
        self._matrix = self.embedder.encode([c.text for c in self._chunks])

    def search(self, query: str, k: int = 1) -> List[tuple[Chunk, float]]:
        assert self._matrix is not None, "index not built"
        q = self.embedder.encode([query])[0]
        sims = self._matrix @ q
        top = np.argsort(sims)[::-1][:k]
        return [(self._chunks[i], float(sims[i])) for i in top]


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def chunk_resume(markdown: str) -> List[Chunk]:
    """Split a markdown resume into bullet/line level chunks tagged by section."""
    chunks: List[Chunk] = []
    section = "General"
    for raw in markdown.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            section = line.lstrip("#").strip()
            continue
        text = line.lstrip("-* ").strip()
        if len(text) >= 3:
            chunks.append(Chunk(text=text, section=section))
    return chunks


_REQ_SPLIT = re.compile(r"(?:\n|•|•|;|\. )")


_BULLET = re.compile(r"^\s*(?:[-*•▪◦]+|\d{1,2}[.)])\s*")

# Lines about the company/perks rather than the candidate: not requirements.
_FLUFF = re.compile(
    r"\b(salary|compensation|benefits?|insurance|equity|stock options|perks|"
    r"pto|paid time off|vacation|culture|equal opportunity|we offer|"
    r"about (?:us|the (?:role|team|company))|our mission|fast[- ]growing|"
    r"learning budget|401k|apply now|(?:we are|we're) hiring|join (?:us|our team))\b",
    re.I,
)


def _is_requirement(line: str) -> bool:
    if not (8 <= len(line) <= 220) or not any(ch.isalpha() for ch in line):
        return False
    if line.endswith(":"):                 # "Requirements:", "What you'll do:"
        return False
    words = line.split()
    if not any(ch in line for ch in ",/()"):
        # Section headings ("Responsibilities") and job titles ("Senior Platform
        # Engineer"); keeps short real asks like "Strong Python skills".
        if len(words) <= 2 or (len(words) <= 4 and all(w[0].isupper() for w in words)):
            return False
    return not _FLUFF.search(line)


def extract_requirements(job_description: str) -> List[str]:
    """Pull candidate 'requirement' lines out of a free-form JD.

    Drops section headings, job titles and company/perks fluff, which would
    otherwise drag the score down (and can create false matches).
    """
    reqs: List[str] = []
    for part in _REQ_SPLIT.split(job_description):
        line = _BULLET.sub("", part).strip()
        if _is_requirement(line):
            reqs.append(line)
    # De-dup while preserving order
    seen, out = set(), []
    for r in reqs:
        key = r.lower()
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out[:40]


# --------------------------------------------------------------------------- #
# Matcher
# --------------------------------------------------------------------------- #
class FitMatcher:
    def __init__(self, resume_markdown: str, embedder: Embedder | None = None):
        self.embedder = embedder or default_embedder()
        self.index = VectorIndex(self.embedder)
        self.index.build(chunk_resume(resume_markdown))

    def evaluate(self, job_description: str,
                 gap_threshold: float | None = None) -> FitReport:
        if gap_threshold is None:
            gap_threshold = self.embedder.gap_threshold
        reqs = extract_requirements(job_description)
        if not reqs:
            return FitReport(score=0, embedder=self.embedder.name)

        matched: List[Evidence] = []
        gaps: List[str] = []
        scores: List[float] = []
        for req in reqs:
            chunk, sim = self.index.search(req, k=1)[0]
            scores.append(sim)
            if sim >= gap_threshold:
                matched.append(
                    Evidence(requirement=req, best_match=chunk.text,
                             section=chunk.section, score=round(sim, 3))
                )
            else:
                gaps.append(req)

        # Overall fit: each requirement earns 0-1 credit on the embedder's
        # calibrated scale (so one great match can't mask a missing one), then
        # the credits are averaged to 0-100.
        lo, hi = self.embedder.score_floor, self.embedder.score_ceiling
        credit = np.clip((np.asarray(scores) - lo) / (hi - lo), 0.0, 1.0)
        score100 = int(round(float(credit.mean()) * 100))
        matched.sort(key=lambda e: e.score, reverse=True)
        return FitReport(score=score100, matched=matched, gaps=gaps,
                         embedder=self.embedder.name)
