from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence

from talent_pro.skills import SKIP_HEURISTIC_ALIASES, extract_skills_from_text, get_skill_aliases

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
        "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were",
        "with", "will", "using", "used", "work", "worked", "experience", "experienced",
    }
)
_TECH_TOKEN_RE = re.compile(r"\.?[a-z0-9][a-z0-9+#./-]*")
_MAX_INDEX = (1 << 31) - 1  # Positive 31-bit uint range for Milvus SPARSE_FLOAT_VECTOR.


def _token_to_index(token: str) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    raw = int.from_bytes(digest, "big") & _MAX_INDEX
    return (raw % (_MAX_INDEX - 1)) + 1  # Avoid index 0


def tokenize_technical_text(text: str) -> list[str]:
    """Lowercase tokenizer that keeps tech punctuation (c++, c#, node.js, ci/cd, .net)."""
    tokens: list[str] = []
    for match in _TECH_TOKEN_RE.findall(text.lower()):
        cleaned = match.rstrip(".-/")
        if not cleaned or cleaned in _STOPWORDS:
            continue
        if len(cleaned) == 1 and cleaned not in {"c", "r"}:
            continue
        tokens.append(cleaned)
    return tokens


class SparseEmbedder:
    """Stateless local lexical sparse encoder returning {token_id: weight} for Milvus/Zilliz."""

    def __init__(self, *, k1: float = 1.2, b: float = 0.75, avg_doc_len: float = 120.0) -> None:
        self._k1 = k1
        self._b = b
        self._avg_doc_len = avg_doc_len

    def _encode_document(self, text: str) -> dict[int, float]:
        tokens = tokenize_technical_text(text)
        if not tokens:
            # Guard against empty sparse dict rejection on symbol-only text.
            return {1: 1e-6}

        counts = Counter(tokens)
        doc_len = len(tokens)
        norm = self._k1 * (1.0 - self._b + self._b * (doc_len / self._avg_doc_len))

        weights: dict[int, float] = {}
        for token, tf in counts.items():
            idx = _token_to_index(token)
            score = (tf * (self._k1 + 1.0)) / (tf + norm)
            weights[idx] = weights.get(idx, 0.0) + float(score)
        return weights

    def embed_documents(self, texts: Sequence[str]) -> list[dict[int, float]]:
        return [self._encode_document(t) for t in texts]

    def embed_query(self, text: str) -> dict[int, float]:
        tokens = tokenize_technical_text(text)
        if not tokens:
            return {}

        counts = Counter(tokens)
        weights: dict[int, float] = {}
        for token, tf in counts.items():
            idx = _token_to_index(token)
            weights[idx] = weights.get(idx, 0.0) + float(1.0 + math.log(tf))

        # Expand recognized technical skills with their unambiguous lexical variants
        # (e.g. "react js" <-> "reactjs" <-> "react.js") so BM25/IP hits any resume spelling.
        for skill in extract_skills_from_text(text):
            for alias in get_skill_aliases(skill):
                if alias in SKIP_HEURISTIC_ALIASES or " " in alias:
                    continue
                for alias_tok in tokenize_technical_text(alias):
                    if alias_tok in SKIP_HEURISTIC_ALIASES:
                        continue
                    idx = _token_to_index(alias_tok)
                    if idx not in weights:
                        weights[idx] = 0.65

        return weights