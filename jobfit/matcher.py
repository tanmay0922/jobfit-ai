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

    def fit(self, corpus: Sequence[str]) -> None:  # pragma: no cover - interface
        pass

    def encode(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class SentenceTransformerEmbedder(Embedder):
    name = "sentence-transformers/all-MiniLM-L6-v2"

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

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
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


def extract_requirements(job_description: str) -> List[str]:
    """Pull candidate 'requirement' lines out of a free-form JD."""
    reqs: List[str] = []
    for part in _REQ_SPLIT.split(job_description):
        line = part.strip().lstrip("-*0123456789. )").strip()
        # Keep lines that read like a requirement/skill, drop fluff.
        if 8 <= len(line) <= 220 and any(ch.isalpha() for ch in line):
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

    def evaluate(self, job_description: str, gap_threshold: float = 0.18) -> FitReport:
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

        # Overall fit: mean of per-requirement best similarities, squashed to 0-100.
        overall = float(np.mean(scores)) if scores else 0.0
        score100 = int(round(min(1.0, overall / 0.5) * 100))  # 0.5 cos ~ excellent
        matched.sort(key=lambda e: e.score, reverse=True)
        return FitReport(score=score100, matched=matched, gaps=gaps,
                         embedder=self.embedder.name)
