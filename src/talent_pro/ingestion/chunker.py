"""Section-aware resume chunking with deterministic IDs for Qdrant Cloud upserts."""

from __future__ import annotations

import hashlib
import logging
import math
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

logger = logging.getLogger(__name__)

SectionType = Literal[
    "header",
    "summary",
    "skills",
    "experience",
    "projects",
    "education",
    "certifications",
    "publications",
    "awards",
    "languages",
    "volunteering",
    "other",
]

# Fixed namespace so identical candidate chunks always produce the same Qdrant UUID.
_CHUNK_ID_NAMESPACE = uuid.UUID("7f3d5f2e-9a4b-4c1d-8e2f-0b5a6c7d8e9f")

_HEADING_SYNONYMS: dict[str, SectionType] = {
    # Summary
    "summary": "summary",
    "professional summary": "summary",
    "executive summary": "summary",
    "career summary": "summary",
    "profile": "summary",
    "professional profile": "summary",
    "objective": "summary",
    "career objective": "summary",
    "about": "summary",
    "about me": "summary",
    # Skills
    "skills": "skills",
    "technical skills": "skills",
    "core skills": "skills",
    "key skills": "skills",
    "core competencies": "skills",
    "core capabilities": "skills",
    "core technical capability": "skills",
    "core technical capabilities": "skills",
    "technical capability": "skills",
    "technical capabilities": "skills",
    "technologies": "skills",
    "tech stack": "skills",
    "technical stack": "skills",
    "tools and technologies": "skills",
    "tools & technologies": "skills",
    "skills and technologies": "skills",
    "skills & technologies": "skills",
    "proficiencies": "skills",
    # Experience
    "experience": "experience",
    "work experience": "experience",
    "professional experience": "experience",
    "relevant experience": "experience",
    "employment": "experience",
    "employment history": "experience",
    "work history": "experience",
    "career history": "experience",
    "internship": "experience",
    "internships": "experience",
    "internship experience": "experience",
    # Projects
    "projects": "projects",
    "key projects": "projects",
    "selected projects": "projects",
    "selected python & data engineering projects": "projects",
    "personal projects": "projects",
    "academic projects": "projects",
    "technical projects": "projects",
    "notable projects": "projects",
    # Education
    "education": "education",
    "academic background": "education",
    "academics": "education",
    "qualifications": "education",
    "academic qualifications": "education",
    "education and training": "education",
    # Certifications
    "certifications": "certifications",
    "certificates": "certifications",
    "licenses": "certifications",
    "licenses and certifications": "certifications",
    "licenses & certifications": "certifications",
    "courses": "certifications",
    "training": "certifications",
    "certifications and courses": "certifications",
    # Publications
    "publications": "publications",
    "research": "publications",
    "research papers": "publications",
    "papers": "publications",
    "patents": "publications",
    # Awards
    "awards": "awards",
    "honors": "awards",
    "honours": "awards",
    "achievements": "awards",
    "accomplishments": "awards",
    "honors and awards": "awards",
    "honors & awards": "awards",
    "awards and achievements": "awards",
    "awards & achievements": "awards",
    # Languages
    "languages": "languages",
    "spoken languages": "languages",
    "language skills": "languages",
    # Volunteering / Extracurricular
    "volunteering": "volunteering",
    "volunteer experience": "volunteering",
    "volunteer work": "volunteering",
    "community": "volunteering",
    "extracurricular": "volunteering",
    "extracurricular activities": "volunteering",
    "leadership": "volunteering",
    "leadership experience": "volunteering",
}

_DATE_RANGE_RE = re.compile(
    r"\b(?:"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{4}"
    r"|\d{1,2}/\d{4}"
    r"|(?:19|20)\d{2}"
    r")\s*(?:-|–|—|to)\s*(?:"
    r"present|current|now|ongoing"
    r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{4}"
    r"|\d{1,2}/\d{4}"
    r"|(?:19|20)\d{2}"
    r")\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_MD_HEADING_PREFIX_RE = re.compile(r"^#{1,6}\s+")
_NUMBERED_HEADING_PREFIX_RE = re.compile(r"^(?:0\d[.\-):]?|\d{1,2}[.\-):])\s+")
_DECORATION_TRIM_RE = re.compile(r"^[\s\-_=*~:|]+|[\s\-_=*~:|]+$")


class ChunkingError(Exception):
    """Raised when resume chunking fails or receives invalid input."""


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """Configuration controlling section splitting, size caps, and context prefixes."""

    max_chunk_chars: int = 1000
    min_chunk_chars: int = 200
    overlap_chars: int = 120
    max_tokens: int | None = None
    include_section_prefix: bool = True
    deduplicate_chunks: bool = True
    merge_small_header: bool = True

    def __post_init__(self) -> None:
        if self.max_chunk_chars < 200:
            raise ValueError("max_chunk_chars must be >= 200.")
        if self.min_chunk_chars < 0:
            raise ValueError("min_chunk_chars must be >= 0.")
        if self.min_chunk_chars >= self.max_chunk_chars:
            raise ValueError("min_chunk_chars must be < max_chunk_chars.")
        if self.overlap_chars < 0 or self.overlap_chars >= self.max_chunk_chars:
            raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chunk_chars.")
        if self.max_tokens is not None and self.max_tokens < 40:
            raise ValueError("max_tokens must be >= 40 when specified.")


@dataclass(frozen=True, slots=True)
class ResumeSection:
    """Intermediate logical resume section before size-bounded chunking."""

    section: SectionType
    heading: str
    content: str


@dataclass(frozen=True, slots=True)
class ResumeChunk:
    """Single retrievable resume chunk ready for embedding and Qdrant upsert."""

    chunk_id: str
    candidate_id: str
    chunk_index: int
    section: SectionType
    section_heading: str
    text: str
    embedding_text: str
    char_count: int
    estimated_tokens: int
    start_char: int
    end_char: int
    content_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)


def default_token_counter(text: str) -> int:
    """Fast dependency-free token estimate (~4 chars per token for English resumes)."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_heading_key(line: str) -> str:
    cleaned = _MD_HEADING_PREFIX_RE.sub("", line.strip())
    cleaned = _DECORATION_TRIM_RE.sub("", cleaned)
    cleaned = _NUMBERED_HEADING_PREFIX_RE.sub("", cleaned.strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def _detect_section_heading(line: str) -> tuple[SectionType, str] | None:
    """Detect whether a standalone line represents a resume section header."""
    stripped = line.strip()
    if not stripped or stripped.startswith("- "):
        return None
    if len(stripped) > 55 or stripped.endswith("."):
        return None

    candidate_key = _normalize_heading_key(stripped)
    if not candidate_key or len(candidate_key.split()) > 8:
        return None

    section = _HEADING_SYNONYMS.get(candidate_key)
    if section is None:
        return None

    display_heading = _MD_HEADING_PREFIX_RE.sub("", stripped)
    display_heading = _DECORATION_TRIM_RE.sub("", display_heading).strip()
    return section, display_heading or section.title()


def split_into_sections(text: str) -> list[ResumeSection]:
    """Segment cleaned resume text into ordered logical sections."""
    sections: list[ResumeSection] = []
    current_type: SectionType = "header"
    current_heading = "Header"
    buffer: list[str] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            sections.append(
                ResumeSection(
                    section=current_type,
                    heading=current_heading,
                    content=body,
                )
            )
        buffer.clear()

    for line in text.splitlines():
        detected = _detect_section_heading(line)
        if detected is not None:
            flush()
            current_type, current_heading = detected
            continue
        buffer.append(line)

    flush()
    return sections


def _split_into_atomic_blocks(section_text: str) -> list[str]:
    """Split a section into cohesive blocks (blank lines, date-anchored roles, or bullets)."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", section_text) if p.strip()]
    blocks: list[str] = []

    for para in paragraphs:
        lines = [line.strip() for line in para.splitlines() if line.strip()]
        if not lines:
            continue

        group: list[str] = []
        for idx, line in enumerate(lines):
            starts_new_role = (
                idx > 0
                and not line.startswith("- ")
                and bool(_DATE_RANGE_RE.search(line))
                and len(line) <= 140
            )
            if starts_new_role and group:
                blocks.append("\n".join(group).strip())
                group = [line]
            else:
                group.append(line)

        if group:
            blocks.append("\n".join(group).strip())

    return blocks


def _hard_split_by_words(text: str, max_chars: int) -> list[str]:
    """Split an oversized block strictly on word boundaries (or char slices for giant tokens)."""
    words = text.split()
    if not words:
        return []

    pieces: list[str] = []
    current: list[str] = []
    current_len = 0

    for word in words:
        if len(word) > max_chars:
            if current:
                pieces.append(" ".join(current))
                current = []
                current_len = 0
            for start in range(0, len(word), max_chars):
                pieces.append(word[start : start + max_chars])
            continue

        extra = len(word) + (1 if current else 0)
        if current and current_len + extra > max_chars:
            pieces.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += extra

    if current:
        pieces.append(" ".join(current))

    return pieces


def _split_oversized_block(block: str, max_chars: int) -> list[str]:
    """Break a block exceeding max_chars along bullets, lines, sentences, then words."""
    if len(block) <= max_chars:
        return [block]

    # Step 1: Try bullet/line boundaries.
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    if len(lines) > 1:
        sub_units: list[str] = []
        for line in lines:
            if len(line) <= max_chars:
                sub_units.append(line)
            else:
                sub_units.extend(_split_oversized_block(line, max_chars))
        return sub_units

    # Step 2: Single long line — try sentence boundaries.
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(block) if s.strip()]
    if len(sentences) > 1:
        sub_units = []
        for sentence in sentences:
            if len(sentence) <= max_chars:
                sub_units.append(sentence)
            else:
                sub_units.extend(_hard_split_by_words(sentence, max_chars))
        return sub_units

    # Step 3: Last resort — word/character boundary split (guaranteed forward progress).
    return _hard_split_by_words(block, max_chars)


def _fits_budget(
    candidate_text: str,
    max_chars: int,
    max_tokens: int | None,
    token_fn: Callable[[str], int],
) -> bool:
    if len(candidate_text) > max_chars:
        return False
    if max_tokens is not None and token_fn(candidate_text) > max_tokens:
        return False
    return True


def _select_overlap_tail(
    units: list[str],
    overlap_chars: int,
    max_chars: int,
) -> list[str]:
    """Carry trailing units from the previous chunk without exceeding the overlap cap."""
    if overlap_chars <= 0 or len(units) <= 1:
        return []

    budget = min(overlap_chars, max_chars // 2)
    tail: list[str] = []
    total = 0

    for unit in reversed(units[1:]):
        added = len(unit) + (1 if tail else 0)
        if total + added > budget:
            break
        tail.append(unit)
        total += added

    tail.reverse()
    return tail


def _pack_section_units(
    units: list[str],
    cfg: ChunkingConfig,
    token_fn: Callable[[str], int],
) -> list[str]:
    """Pack atomic units into size-bounded chunks with intra-section overlap."""
    if not units:
        return []

    chunks: list[str] = []
    current_units: list[str] = []

    for unit in units:
        if not current_units:
            current_units = [unit]
            continue

        joined = "\n".join(current_units + [unit])
        if _fits_budget(joined, cfg.max_chunk_chars, cfg.max_tokens, token_fn):
            current_units.append(unit)
            continue

        chunks.append("\n".join(current_units).strip())

        overlap = _select_overlap_tail(current_units, cfg.overlap_chars, cfg.max_chunk_chars)
        while overlap and not _fits_budget(
            "\n".join(overlap + [unit]),
            cfg.max_chunk_chars,
            cfg.max_tokens,
            token_fn,
        ):
            overlap.pop(0)

        current_units = overlap + [unit]

    if current_units:
        chunks.append("\n".join(current_units).strip())

    # Fold a tiny trailing remainder back into the prior chunk when budget allows.
    if len(chunks) >= 2 and len(chunks[-1]) < cfg.min_chunk_chars:
        merged = f"{chunks[-2]}\n{chunks[-1]}"
        if _fits_budget(merged, cfg.max_chunk_chars, cfg.max_tokens, token_fn):
            chunks[-2] = merged
            chunks.pop()

    return chunks


def _build_embedding_text(
    text: str,
    section_heading: str,
    context_prefix: str | None,
    include_section_prefix: bool,
) -> str:
    prefixes: list[str] = []
    if context_prefix and context_prefix.strip():
        prefixes.append(context_prefix.strip())
    if include_section_prefix and section_heading.strip():
        prefixes.append(f"Section: {section_heading.strip()}")
    if not prefixes:
        return text
    return f"[{' | '.join(prefixes)}]\n{text}"


def _locate_span(full_text: str, snippet: str, cursor: int) -> tuple[int, int]:
    """Find best-effort [start, end) character offsets for a chunk inside full_text."""
    idx = full_text.find(snippet, cursor)
    if idx != -1:
        return idx, idx + len(snippet)

    anchor = snippet[: min(len(snippet), 60)].strip()
    if anchor:
        idx = full_text.find(anchor, cursor)
        if idx != -1:
            return idx, min(len(full_text), idx + len(snippet))

    return cursor, min(len(full_text), cursor + len(snippet))


def _make_chunk_id(candidate_id: str, chunk_index: int, content_hash: str) -> str:
    return str(uuid.uuid5(_CHUNK_ID_NAMESPACE, f"{candidate_id}:{chunk_index}:{content_hash}"))


def chunk_resume(
    text: str,
    *,
    candidate_id: str,
    source_file: str | None = None,
    config: ChunkingConfig | None = None,
    context_prefix: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
    token_counter: Callable[[str], int] | None = None,
) -> list[ResumeChunk]:
    """Split cleaned resume text into section-aware ResumeChunk objects."""
    if not isinstance(text, str):
        raise TypeError(f"Expected str for text, got {type(text).__name__}.")
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ChunkingError("candidate_id must be a non-empty string.")

    cleaned = text.strip()
    if not cleaned:
        raise ChunkingError("Cannot chunk empty resume text.")

    cfg = config or ChunkingConfig()
    token_fn = token_counter or default_token_counter
    cid = candidate_id.strip()

    sections = split_into_sections(cleaned)
    if not sections:
        sections = [ResumeSection(section="other", heading="Resume", content=cleaned)]

    # Attach tiny header blocks into the contextual prefix rather than wasting a standalone chunk.
    effective_context = context_prefix
    if (
        cfg.merge_small_header
        and len(sections) > 1
        and sections[0].section == "header"
        and len(sections[0].content) < cfg.min_chunk_chars
    ):
        header_one_line = " | ".join(
            line.strip() for line in sections[0].content.splitlines() if line.strip()
        )
        effective_context = (
            f"{context_prefix} | {header_one_line}" if context_prefix else header_one_line
        )
        sections = sections[1:]

    raw_chunks: list[tuple[ResumeSection, str]] = []
    for section in sections:
        blocks = _split_into_atomic_blocks(section.content)
        units: list[str] = []
        for block in blocks:
            units.extend(_split_oversized_block(block, cfg.max_chunk_chars))

        packed = _pack_section_units(units, cfg, token_fn)
        for chunk_text in packed:
            if chunk_text:
                raw_chunks.append((section, chunk_text))

    # Deduplicate exact repeats and filter tiny noise chunks without dropping the whole resume.
    filtered_chunks: list[tuple[ResumeSection, str]] = []
    seen_hashes: set[str] = set()
    for section, chunk_text in raw_chunks:
        c_hash = _sha256_text(chunk_text)
        if cfg.deduplicate_chunks and c_hash in seen_hashes:
            continue
        if len(chunk_text) < cfg.min_chunk_chars and section.section != "header":
            continue
        seen_hashes.add(c_hash)
        filtered_chunks.append((section, chunk_text))

    if not filtered_chunks:
        fallback_text = cleaned[: cfg.max_chunk_chars].strip()
        filtered_chunks = [
            (ResumeSection(section="other", heading="Resume", content=fallback_text), fallback_text)
        ]

    base_meta = dict(extra_metadata) if extra_metadata else {}
    results: list[ResumeChunk] = []
    cursor = 0

    for idx, (section, chunk_text) in enumerate(filtered_chunks):
        c_hash = _sha256_text(chunk_text)
        start_char, end_char = _locate_span(cleaned, chunk_text, cursor)
        cursor = start_char

        embedding_text = _build_embedding_text(
            chunk_text,
            section.heading,
            effective_context,
            cfg.include_section_prefix,
        )
        metadata = {
            **base_meta,
            "candidate_id": cid,
            "chunk_index": idx,
            "section": section.section,
            "section_heading": section.heading,
            "content_hash": c_hash,
        }
        if source_file:
            metadata["source_file"] = source_file

        results.append(
            ResumeChunk(
                chunk_id=_make_chunk_id(cid, idx, c_hash),
                candidate_id=cid,
                chunk_index=idx,
                section=section.section,
                section_heading=section.heading,
                text=chunk_text,
                embedding_text=embedding_text,
                char_count=len(chunk_text),
                estimated_tokens=token_fn(embedding_text),
                start_char=start_char,
                end_char=end_char,
                content_hash=c_hash,
                metadata=metadata,
            )
        )

    logger.debug(
        "Chunked candidate=%s into %d chunk(s) across %d section(s).",
        cid,
        len(results),
        len(sections),
    )
    return results


__all__ = [
    "ChunkingConfig",
    "ChunkingError",
    "ResumeChunk",
    "ResumeSection",
    "SectionType",
    "chunk_resume",
    "default_token_counter",
    "split_into_sections",
]