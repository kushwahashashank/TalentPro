from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path
from typing import Literal

_CANDIDATE_ID_NAMESPACE = uuid.UUID("3d1b7d2a-5c8e-4f91-a2b4-9c8d7e6f5a4b")
_WHITESPACE_RE = re.compile(r"\s+")


def sha256_file(path: Path, *, chunk_size: int = 65536) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    normalized = _WHITESPACE_RE.sub(" ", text).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def derive_candidate_id(
    *,
    source_path: Path,
    email: str | None = None,
    name: str | None = None,
    mode: Literal["identity", "file"] = "identity",
) -> tuple[str, str]:
    """Return (deterministic UUIDv5 candidate_id, basis_label)."""
    if mode == "file":
        key = source_path.name.strip().lower()
        return str(uuid.uuid5(_CANDIDATE_ID_NAMESPACE, f"file:{key}")), "file"

    if email and email.strip():
        key = email.strip().lower()
        return str(uuid.uuid5(_CANDIDATE_ID_NAMESPACE, f"email:{key}")), "email"

    if name and name.strip():
        key = _WHITESPACE_RE.sub(" ", name.strip().lower())
        return str(uuid.uuid5(_CANDIDATE_ID_NAMESPACE, f"name:{key}")), "name"

    key = _WHITESPACE_RE.sub(" ", source_path.stem.strip().lower())
    return str(uuid.uuid5(_CANDIDATE_ID_NAMESPACE, f"stem:{key}")), "stem"