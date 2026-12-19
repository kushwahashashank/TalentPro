from __future__ import annotations

from pymilvus import MilvusClient

from talent_pro.config import ZillizSettings, get_pipeline_settings


def create_zilliz_client(settings: ZillizSettings | None = None) -> MilvusClient:
    """Create a MilvusClient connected to Zilliz Cloud (or standalone Milvus)."""
    cfg = settings or get_pipeline_settings().zilliz
    if not cfg.uri or not cfg.token:
        raise ValueError("ZILLIZ_URI and ZILLIZ_TOKEN must be set in .env")

    return MilvusClient(
        uri=cfg.uri,
        token=cfg.token,
        timeout=cfg.timeout_seconds,
    )