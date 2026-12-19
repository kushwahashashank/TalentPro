"""Deterministic text cleaning tailored for resumes prior to extraction and chunking."""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

logger = logging.getLogger(__name__)

#----------------------------------------------------------------------

class CleaningError(Exception):
    """Raised when cleaning fails or removes all usable content."""

#----------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class CleaningConfig:
    """Knobs controlling resume text normalization."""

    normalize_unicode: bool = True
    normalize_punctuation: bool = True
    strip_zero_width: bool = True
    strip_control_chars: bool = True
    normalize_bullets: bool = True
    dehyphenate_line_breaks: bool = True
    remove_page_numbers: bool = True
    remove_repeated_headers_footers: bool = True
    repair_broken_lines: bool = False
    max_consecutive_blank_lines: int = 1
    mask_pii: bool = False
    min_output_chars: int = 10

    def __post_init__(self) -> None:
        if self.max_consecutive_blank_lines < 0:
            raise ValueError("max_consecutive_blank_lines must be >= 0.")
        if self.min_output_chars < 0:
            raise ValueError("min_output_chars must be >= 0.")

#----------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class CleaningStats:
    """Lightweight observability metrics for a cleaning pass."""

    original_chars: int
    cleaned_chars: int
    removed_page_numbers: int
    removed_repeated_lines: int


@dataclass(frozen=True, slots=True)
class CleanedText:
    """Cleaned resume text paired with diagnostic stats."""

    text: str
    stats: CleaningStats

#----------------------------------------------------------------------

_PUNCTUATION_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u2026": "...",
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "st",
        "\ufb06": "st",
    }
)

_ZERO_WIDTH_RE = re.compile(r"[\u00ad\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
_NON_BREAKING_SPACE_RE = re.compile(r"[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_UNICODE_BULLET_RE = re.compile(r"^[ \t]*[•●▪■◦‣⁃▸▹►❖➢➤][ \t]*", re.MULTILINE)
_ASCII_BULLET_RE = re.compile(r"^[ \t]*[\*–—][ \t]+", re.MULTILINE)
_DEHYPHENATE_RE = re.compile(r"(?<=[a-z]{2})-[ \t]*\n[ \t]*(?=[a-z]{2})")
_INLINE_WHITESPACE_RE = re.compile(r"[ \t]{2,}")

_PAGE_NUMBER_RE = re.compile(
    r"^\s*(?:"
    r"page\s+\d+(?:\s*(?:of|/)\s*\d+)?|"
    r"\d+\s*/\s*\d+|"
    r"[-–—|]\s*\d+\s*[-–—|]"
    r")\s*$",
    re.IGNORECASE,
)

_INLINE_PAGE_FOOTER_RE = re.compile(
    r"^\s*.{0,80}?\bpage\s+\d+\s*(?:of|/)\s*\d+\s*$",
    re.IGNORECASE,
)
_DIVIDER_LINE_RE = re.compile(r"^[-=_*~]{3,}$")

# Avoid treating genuine resume headings as repeated header/footer noise.
_PROTECTED_HEADING_TOKENS: frozenset[str] = frozenset(
    {
        "summary",
        "experience",
        "education",
        "skills",
        "projects",
        "certifications",
        "publications",
        "awards",
        "languages",
        "references",
    }
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?(?:\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]?\d{4})(?!\w)")


def _normalize_for_dedup(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip().lower()


def _normalize_base(text: str, cfg: CleaningConfig) -> str:
    out = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n\n")
    if cfg.strip_zero_width:
        out = _ZERO_WIDTH_RE.sub("", out)
    if cfg.normalize_punctuation:
        out = out.translate(_PUNCTUATION_MAP)
    if cfg.normalize_unicode:
        out = unicodedata.normalize("NFKC", out)
    out = _NON_BREAKING_SPACE_RE.sub(" ", out)
    if cfg.strip_control_chars:
        out = _CONTROL_CHARS_RE.sub("", out)
    return out


def _detect_repeated_edge_lines(
    page_texts: Sequence[str],
    cfg: CleaningConfig,
) -> set[str]:
    """Identify header/footer lines repeated across top or bottom edges of 3+ pages."""
    if len(page_texts) < 3:
        return set()

    counts: Counter[str] = Counter()
    for page in page_texts:
        normalized_page = _normalize_base(page, cfg)
        non_empty = [line.strip() for line in normalized_page.splitlines() if line.strip()]
        if not non_empty:
            continue
        edge_lines = non_empty[:2] + (non_empty[-2:] if len(non_empty) > 2 else [])
        unique_page_edges = {_normalize_for_dedup(line) for line in edge_lines}
        for key in unique_page_edges:
            if 3 <= len(key) <= 100 and key not in _PROTECTED_HEADING_TOKENS:
                counts[key] += 1

    min_occurrences = 2 if len(page_texts) <= 4 else max(2, len(page_texts) // 2)
    return {key for key, count in counts.items() if count >= min_occurrences}


def _repair_wrapped_lines(lines: list[str]) -> list[str]:
    """Join obvious mid-sentence soft line wraps while keeping headings and bullets intact."""
    if not lines:
        return lines

    repaired: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            repaired.append("")
            continue

        if not repaired or not repaired[-1]:
            repaired.append(stripped)
            continue

        prev = repaired[-1]
        is_new_structure = (
            stripped.startswith(("- ", "#"))
            or stripped.endswith(":")
            or "|" in stripped
            or "|" in prev
            or (stripped.isupper() and len(stripped.split()) <= 5)
            or (prev.isupper() and len(prev.split()) <= 5)
        )
        ends_mid_thought = prev[-1] not in ".!?:;)" and stripped[0].islower()

        if ends_mid_thought and not is_new_structure:
            repaired[-1] = f"{prev} {stripped}"
        else:
            repaired.append(stripped)

    return repaired


def _collapse_blank_lines(lines: list[str], max_blank: int) -> list[str]:
    result: list[str] = []
    blank_run = 0
    for line in lines:
        if line == "":
            blank_run += 1
            if blank_run <= max_blank:
                result.append(line)
        else:
            blank_run = 0
            result.append(line)
    return result

#----------------------------------------------------------------------

def clean_text_with_stats(
    text: str,
    *,
    config: CleaningConfig | None = None,
    page_texts: Sequence[str] | None = None,
    strict: bool = True,
) -> CleanedText:
    """Clean extracted resume text and return both the normalized text and stats."""
    if not isinstance(text, str):
        raise TypeError(f"Expected str for text, got {type(text).__name__}.")

    cfg = config or CleaningConfig()
    original_chars = len(text)

    if not text.strip():
        if strict:
            raise CleaningError("Input text is empty or whitespace-only.")
        return CleanedText(
            text="",
            stats=CleaningStats(original_chars, 0, 0, 0),
        )

    cleaned = _normalize_base(text, cfg)

    if cfg.dehyphenate_line_breaks:
        cleaned = _DEHYPHENATE_RE.sub("", cleaned)

    if cfg.normalize_bullets:
        cleaned = _UNICODE_BULLET_RE.sub("- ", cleaned)
        cleaned = _ASCII_BULLET_RE.sub("- ", cleaned)

    repeated_edges = (
        _detect_repeated_edge_lines(page_texts, cfg)
        if cfg.remove_repeated_headers_footers and page_texts
        else set()
    )

    removed_page_numbers = 0
    removed_repeated = 0
    processed_lines: list[str] = []

    for raw_line in cleaned.split("\n"):
        line = _INLINE_WHITESPACE_RE.sub(" ", raw_line).strip()
        if not line:
            processed_lines.append("")
            continue

        if cfg.remove_page_numbers and (
            _PAGE_NUMBER_RE.match(line)
            or (not line.startswith("- ") and _INLINE_PAGE_FOOTER_RE.match(line))
        ):
            removed_page_numbers += 1
            continue

        if _DIVIDER_LINE_RE.match(line):
            continue

        if repeated_edges and _normalize_for_dedup(line) in repeated_edges:
            removed_repeated += 1
            continue

        processed_lines.append(line)

    if cfg.repair_broken_lines:
        processed_lines = _repair_wrapped_lines(processed_lines)

    processed_lines = _collapse_blank_lines(processed_lines, cfg.max_consecutive_blank_lines)
    final_text = "\n".join(processed_lines).strip()

    if cfg.mask_pii and final_text:
        final_text = _EMAIL_RE.sub("[EMAIL]", final_text)
        final_text = _PHONE_RE.sub("[PHONE]", final_text)

    if strict and len(final_text) < cfg.min_output_chars:
        raise CleaningError(
            f"Cleaned text dropped to {len(final_text)} chars (minimum {cfg.min_output_chars})."
        )

    stats = CleaningStats(
        original_chars=original_chars,
        cleaned_chars=len(final_text),
        removed_page_numbers=removed_page_numbers,
        removed_repeated_lines=removed_repeated,
    )
    logger.debug(
        "Cleaned resume text: %d -> %d chars (page_nums=%d, repeated=%d)",
        stats.original_chars,
        stats.cleaned_chars,
        stats.removed_page_numbers,
        stats.removed_repeated_lines,
    )
    return CleanedText(text=final_text, stats=stats)


def clean_text(
    text: str,
    *,
    config: CleaningConfig | None = None,
    page_texts: Sequence[str] | None = None,
    strict: bool = True,
) -> str:
    """Convenience wrapper returning only the cleaned resume text."""
    return clean_text_with_stats(
        text,
        config=config,
        page_texts=page_texts,
        strict=strict,
    ).text


__all__ = [
    "CleanedText",
    "CleaningConfig",
    "CleaningError",
    "CleaningStats",
    "clean_text",
    "clean_text_with_stats",
]