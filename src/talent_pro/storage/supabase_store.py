"""Supabase Storage + Postgres client for storing and retrieving raw resume files."""

from __future__ import annotations

import logging
import mimetypes
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from talent_pro.config import SupabaseSettings

logger = logging.getLogger(__name__)

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_EXTENSION_MIME_TYPES: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".md": "text/markdown; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}


class SupabaseStorageError(RuntimeError):
    """Raised when Supabase Storage or PostgREST returns an unexpected error."""


@dataclass(frozen=True)
class StoredResumeRecord:
    candidate_id: str
    candidate_name: str | None
    source_file: str
    storage_bucket: str
    storage_path: str
    mime_type: str | None
    size_bytes: int | None
    file_hash: str
    content_hash: str


def guess_mime_type(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext in _EXTENSION_MIME_TYPES:
        return _EXTENSION_MIME_TYPES[ext]
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


def _sanitize_filename(filename: str) -> str:
    name = Path(filename).name.strip() or "resume"
    cleaned = _SAFE_FILENAME_RE.sub("_", name).strip("._")
    return cleaned or "resume"


def _encode_path(path: str) -> str:
    return "/".join(quote(part, safe="") for part in path.split("/") if part)


class SupabaseResumeStore:
    """Stores raw resume files in a private Supabase Storage bucket and indexes references in Postgres."""

    def __init__(
        self,
        settings: SupabaseSettings,
        *,
        timeout_seconds: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not settings.enabled:
            raise ValueError("SupabaseSettings requires both url and service_role_key.")
        self._url = settings.url.rstrip("/")
        self._key = settings.service_role_key
        self._bucket = settings.storage_bucket
        self._table = settings.table_name
        self._signed_url_ttl = max(60, int(settings.signed_url_ttl_seconds))
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout_seconds)

    @property
    def bucket(self) -> str:
        return self._bucket

    @property
    def table(self) -> str:
        return self._table

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> SupabaseResumeStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _auth_headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = {
            "apikey": self._key,
            "Authorization": f"Bearer {self._key}",
        }
        if extra:
            headers.update(extra)
        return headers

    def _raise_for_status(self, response: httpx.Response, action: str) -> None:
        if 200 <= response.status_code < 300:
            return
        detail = response.text.strip()[:300]
        raise SupabaseStorageError(
            f"Supabase {action} failed (HTTP {response.status_code}): {detail}"
        )

    def _delete_object(self, storage_path: str) -> None:
        encoded = _encode_path(storage_path)
        if not encoded:
            return
        resp = self._client.delete(
            f"{self._url}/storage/v1/object/{quote(self._bucket, safe='')}/{encoded}",
            headers=self._auth_headers(),
        )
        if resp.status_code not in (200, 204, 400, 404):
            self._raise_for_status(resp, f"delete object '{storage_path}'")

    def get_resume_record(self, candidate_id: str) -> StoredResumeRecord | None:
        resp = self._client.get(
            f"{self._url}/rest/v1/{quote(self._table, safe='')}",
            params={
                "candidate_id": f"eq.{candidate_id}",
                "select": "candidate_id,candidate_name,source_file,storage_bucket,storage_path,mime_type,size_bytes,file_hash,content_hash",
                "limit": "1",
            },
            headers=self._auth_headers(),
        )
        self._raise_for_status(resp, "query candidate_resumes")
        rows = resp.json()
        if not isinstance(rows, list) or not rows:
            return None
        row = rows[0]
        return StoredResumeRecord(
            candidate_id=str(row["candidate_id"]),
            candidate_name=row.get("candidate_name"),
            source_file=str(row["source_file"]),
            storage_bucket=str(row.get("storage_bucket") or self._bucket),
            storage_path=str(row["storage_path"]),
            mime_type=row.get("mime_type"),
            size_bytes=int(row["size_bytes"]) if row.get("size_bytes") is not None else None,
            file_hash=str(row.get("file_hash") or ""),
            content_hash=str(row.get("content_hash") or ""),
        )

    def list_stored_candidate_ids(self, candidate_ids: Sequence[str] | None = None) -> set[str]:
        params: dict[str, str] = {"select": "candidate_id"}
        if candidate_ids is not None:
            cleaned = [cid.strip() for cid in candidate_ids if cid and cid.strip()]
            if not cleaned:
                return set()
            quoted_ids = ",".join(f'"{cid}"' for cid in cleaned)
            params["candidate_id"] = f"in.({quoted_ids})"

        resp = self._client.get(
            f"{self._url}/rest/v1/{quote(self._table, safe='')}",
            params=params,
            headers=self._auth_headers(),
        )
        self._raise_for_status(resp, "list stored candidate_ids")
        rows = resp.json()
        if not isinstance(rows, list):
            return set()
        return {str(row["candidate_id"]) for row in rows if row.get("candidate_id")}

    def upload_resume(
        self,
        *,
        candidate_id: str,
        source_file: str,
        file_bytes: bytes,
        file_hash: str,
        content_hash: str,
        candidate_name: str | None = None,
        mime_type: str | None = None,
    ) -> StoredResumeRecord:
        if not candidate_id.strip():
            raise ValueError("candidate_id must not be empty.")
        if not file_bytes:
            raise ValueError("file_bytes must not be empty.")

        resolved_mime = mime_type or guess_mime_type(source_file)
        safe_name = _sanitize_filename(source_file)
        storage_path = f"{candidate_id}/{file_hash[:12]}_{safe_name}"

        existing = self.get_resume_record(candidate_id)

        encoded_path = _encode_path(storage_path)
        upload_resp = self._client.post(
            f"{self._url}/storage/v1/object/{quote(self._bucket, safe='')}/{encoded_path}",
            content=file_bytes,
            headers=self._auth_headers(
                {
                    "Content-Type": resolved_mime,
                    "x-upsert": "true",
                }
            ),
        )
        self._raise_for_status(upload_resp, f"upload '{storage_path}'")

        payload: dict[str, Any] = {
            "candidate_id": candidate_id,
            "candidate_name": candidate_name,
            "source_file": Path(source_file).name or safe_name,
            "storage_bucket": self._bucket,
            "storage_path": storage_path,
            "mime_type": resolved_mime,
            "size_bytes": len(file_bytes),
            "file_hash": file_hash,
            "content_hash": content_hash,
        }
        upsert_resp = self._client.post(
            f"{self._url}/rest/v1/{quote(self._table, safe='')}",
            params={"on_conflict": "candidate_id"},
            json=payload,
            headers=self._auth_headers(
                {
                    "Content-Type": "application/json",
                    "Prefer": "resolution=merge-duplicates,return=minimal",
                }
            ),
        )
        self._raise_for_status(upsert_resp, f"upsert candidate_resumes '{candidate_id}'")

        if existing and existing.storage_path and existing.storage_path != storage_path:
            try:
                self._delete_object(existing.storage_path)
            except Exception as exc:
                logger.warning("Failed to clean up replaced resume object %s: %s", existing.storage_path, exc)

        return StoredResumeRecord(
            candidate_id=candidate_id,
            candidate_name=candidate_name,
            source_file=payload["source_file"],
            storage_bucket=self._bucket,
            storage_path=storage_path,
            mime_type=resolved_mime,
            size_bytes=len(file_bytes),
            file_hash=file_hash,
            content_hash=content_hash,
        )

    def create_signed_url(
        self,
        candidate_id: str,
        *,
        expires_in: int | None = None,
        download: bool = False,
    ) -> tuple[StoredResumeRecord, str] | None:
        record = self.get_resume_record(candidate_id)
        if record is None:
            return None

        ttl = max(60, int(expires_in or self._signed_url_ttl))
        encoded_path = _encode_path(record.storage_path)
        resp = self._client.post(
            f"{self._url}/storage/v1/object/sign/{quote(record.storage_bucket, safe='')}/{encoded_path}",
            json={"expiresIn": ttl},
            headers=self._auth_headers({"Content-Type": "application/json"}),
        )
        self._raise_for_status(resp, f"sign url '{record.storage_path}'")
        data = resp.json()
        raw_signed = str(data.get("signedURL") or data.get("signedUrl") or "").strip()
        if not raw_signed:
            raise SupabaseStorageError("Supabase sign response did not contain signedURL.")

        if raw_signed.startswith(("http://", "https://")):
            signed_url = raw_signed
        elif raw_signed.startswith("/storage/v1/"):
            signed_url = f"{self._url}{raw_signed}"
        elif raw_signed.startswith("/"):
            signed_url = f"{self._url}/storage/v1{raw_signed}"
        else:
            signed_url = f"{self._url}/storage/v1/{raw_signed}"

        if download:
            sep = "&" if "?" in signed_url else "?"
            signed_url = f"{signed_url}{sep}download={quote(record.source_file)}"

        return record, signed_url

    def download_resume_bytes(self, candidate_id: str) -> tuple[StoredResumeRecord, bytes] | None:
        record = self.get_resume_record(candidate_id)
        if record is None:
            return None
        encoded_path = _encode_path(record.storage_path)
        resp = self._client.get(
            f"{self._url}/storage/v1/object/{quote(record.storage_bucket, safe='')}/{encoded_path}",
            headers=self._auth_headers(),
        )
        self._raise_for_status(resp, f"download '{record.storage_path}'")
        return record, resp.content

    def delete_resume(self, candidate_id: str) -> bool:
        record = self.get_resume_record(candidate_id)
        if record is None:
            return False

        if record.storage_path:
            encoded_path = _encode_path(record.storage_path)
            obj_resp = self._client.delete(
                f"{self._url}/storage/v1/object/{quote(record.storage_bucket, safe='')}/{encoded_path}",
                headers=self._auth_headers(),
            )
            if obj_resp.status_code not in (200, 204, 400, 404):
                self._raise_for_status(obj_resp, f"delete object '{record.storage_path}'")

        row_resp = self._client.delete(
            f"{self._url}/rest/v1/{quote(self._table, safe='')}",
            params={"candidate_id": f"eq.{candidate_id}"},
            headers=self._auth_headers(),
        )
        self._raise_for_status(row_resp, f"delete row '{candidate_id}'")
        return True
