from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "configs" / "settings.yaml"


@dataclass(frozen=True)
class EmbeddingsSettings:
    dense_model: str = "Qwen/Qwen3-Embedding-0.6B"
    dense_dimension: int = 1024
    batch_size: int = 16
    enable_hybrid: bool = True


@dataclass(frozen=True)
class ZillizSettings:
    uri: str = ""
    token: str = ""
    collection_name: str = "talent_pro_resumes"
    timeout_seconds: int = 30
    upsert_batch_size: int = 64
    rrf_k: int = 60


@dataclass(frozen=True)
class IngestionSettings:
    raw_resumes_dir: Path = PROJECT_ROOT / "data" / "raw" / "resumes"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    candidate_id_mode: Literal["identity", "file"] = "identity"


@dataclass(frozen=True)
class PipelineSettings:
    embeddings: EmbeddingsSettings = field(default_factory=EmbeddingsSettings)
    zilliz: ZillizSettings = field(default_factory=ZillizSettings)
    chunking: dict[str, Any] = field(default_factory=dict)
    ingestion: IngestionSettings = field(default_factory=IngestionSettings)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _resolve_path(raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else PROJECT_ROOT / p


@lru_cache(maxsize=1)
def get_pipeline_settings(settings_path: Path = DEFAULT_SETTINGS_PATH) -> PipelineSettings:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    data = _load_yaml(settings_path)

    emb_raw = data.get("embeddings", {})
    zil_raw = data.get("zilliz", {})
    ing_raw = data.get("ingestion", {})

    embeddings = EmbeddingsSettings(
        dense_model=os.getenv("DENSE_EMBEDDING_MODEL") or emb_raw.get("dense_model", "Qwen/Qwen3-Embedding-0.6B"),
        dense_dimension=int(os.getenv("DENSE_EMBEDDING_DIM") or emb_raw.get("dense_dimension", 1024)),
        batch_size=int(emb_raw.get("batch_size", 16)),
        enable_hybrid=bool(emb_raw.get("enable_hybrid", True)),
    )

    zilliz = ZillizSettings(
        uri=os.getenv("ZILLIZ_URI", "").strip(),
        token=os.getenv("ZILLIZ_TOKEN", "").strip(),
        collection_name=os.getenv("ZILLIZ_COLLECTION_NAME") or zil_raw.get("collection_name", "talent_pro_resumes"),
        timeout_seconds=int(zil_raw.get("timeout_seconds", 30)),
        upsert_batch_size=int(zil_raw.get("upsert_batch_size", 64)),
        rrf_k=int(zil_raw.get("rrf_k", 60)),
    )

    mode = ing_raw.get("candidate_id_mode", "identity")
    if mode not in ("identity", "file"):
        raise ValueError(f"Invalid ingestion.candidate_id_mode: {mode!r}")

    ingestion = IngestionSettings(
        raw_resumes_dir=_resolve_path(ing_raw.get("raw_resumes_dir", "data/raw/resumes")),
        processed_dir=_resolve_path(ing_raw.get("processed_dir", "data/processed")),
        candidate_id_mode=mode,
    )

    return PipelineSettings(
        embeddings=embeddings,
        zilliz=zilliz,
        chunking=dict(data.get("chunking", {})),
        ingestion=ingestion,
    )