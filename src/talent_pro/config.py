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
    provider: Literal["local", "gemini"] = "gemini"
    dense_model: str = "gemini-embedding-001"
    dense_dimension: int = 1024
    batch_size: int = 32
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
class SupabaseSettings:
    url: str = ""
    service_role_key: str = ""
    storage_bucket: str = "resumes"
    table_name: str = "candidate_resumes"
    signed_url_ttl_seconds: int = 3600

    @property
    def enabled(self) -> bool:
        return bool(self.url and self.service_role_key)


@dataclass(frozen=True)
class PipelineSettings:
    embeddings: EmbeddingsSettings = field(default_factory=EmbeddingsSettings)
    zilliz: ZillizSettings = field(default_factory=ZillizSettings)
    chunking: dict[str, Any] = field(default_factory=dict)
    ingestion: IngestionSettings = field(default_factory=IngestionSettings)
    supabase: SupabaseSettings = field(default_factory=SupabaseSettings)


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

    env_model = os.getenv("DENSE_EMBEDDING_MODEL")
    raw_provider = (
        os.getenv("EMBEDDING_PROVIDER")
        or ("gemini" if env_model and "gemini" in env_model.lower() else None)
        or emb_raw.get("provider", "gemini")
    ).strip().lower()
    if raw_provider not in ("local", "gemini"):
        raise ValueError(f"Invalid embeddings.provider: {raw_provider!r}")

    default_model = "gemini-embedding-001" if raw_provider == "gemini" else "Qwen/Qwen3-Embedding-0.6B"
    yaml_model = emb_raw.get("dense_model")
    if env_model:
        resolved_model = env_model
    elif yaml_model and (
        (raw_provider == "gemini" and "gemini" in str(yaml_model).lower())
        or (raw_provider == "local" and "gemini" not in str(yaml_model).lower())
    ):
        resolved_model = str(yaml_model)
    else:
        resolved_model = default_model

    embeddings = EmbeddingsSettings(
        provider=raw_provider,  # type: ignore[arg-type]
        dense_model=resolved_model,
        dense_dimension=int(os.getenv("DENSE_EMBEDDING_DIM") or emb_raw.get("dense_dimension", 1024)),
        batch_size=int(emb_raw.get("batch_size", 32 if raw_provider == "gemini" else 16)),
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

    supabase = SupabaseSettings(
        url=os.getenv("SUPABASE_URL", "").strip().rstrip("/"),
        service_role_key=os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip(),
        storage_bucket=os.getenv("SUPABASE_STORAGE_BUCKET", "").strip() or "resumes",
        table_name=os.getenv("SUPABASE_TABLE_NAME", "").strip() or "candidate_resumes",
        signed_url_ttl_seconds=int(os.getenv("SUPABASE_SIGNED_URL_TTL") or 3600),
    )

    return PipelineSettings(
        embeddings=embeddings,
        zilliz=zilliz,
        chunking=dict(data.get("chunking", {})),
        ingestion=ingestion,
        supabase=supabase,
    )