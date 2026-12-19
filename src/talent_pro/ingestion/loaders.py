"""Fault-tolerant document loaders for resume files (.pdf, .docx, .txt, .md)."""

from __future__ import annotations

import logging
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from docx import Document as DocxDocument
from docx.opc.exceptions import PackageNotFoundError
from docx.table import Table
from docx.text.hyperlink import Hyperlink
from docx.text.paragraph import Paragraph
from pypdf import PasswordType, PdfReader
from pypdf.errors import (
    DependencyError,
    EmptyFileError,
    FileNotDecryptedError,
    LimitReachedError,
    ParseError,
    PdfReadError,
    PdfStreamError,
    PyPdfError,
    WrongPasswordError,
)

logger = logging.getLogger(__name__)

#----------------------------------------------------------------------

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt", ".md"})
DEFAULT_MAX_FILE_SIZE_MB: float = 15.0
DEFAULT_MIN_TEXT_CHARS: int = 30
_DOCX_MAX_TABLE_DEPTH: int = 3
_TEXT_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "utf-8", "cp1252", "latin-1")

#----------------------------------------------------------------------

class DocumentLoadError(Exception):
    """Base error raised when a resume file cannot be loaded."""

    def __init__(self, message: str, path: Path | None = None) -> None:
        self.path = path
        prefix = f"{path}: " if path is not None else ""
        super().__init__(f"{prefix}{message}")


class UnsupportedFileTypeError(DocumentLoadError):
    """Raised when the file extension is not supported."""


class FileTooLargeError(DocumentLoadError):
    """Raised when a file exceeds the configured byte limit."""


class EncryptedDocumentError(DocumentLoadError):
    """Raised when a PDF is password-protected or lacks crypto support."""


class EmptyDocumentError(DocumentLoadError):
    """Raised when a file is empty or contains no extractable text."""


class ScannedPDFError(EmptyDocumentError):
    """Raised when a PDF likely contains scanned images without a text layer."""


class CorruptedDocumentError(DocumentLoadError):
    """Raised when a file is malformed, truncated, or mislabeled."""

#----------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class LoadedDocument:
    """Normalized output returned by a resume loader."""

    source_path: Path
    file_name: str
    file_type: str
    text: str
    page_count: int
    char_count: int
    page_texts: tuple[str, ...] = ()
    extraction_warnings: tuple[str, ...] = ()
    doc_metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BatchLoadFailure:
    """Captures a single failed file without halting batch ingestion."""

    path: Path
    error_type: str
    message: str


@dataclass(frozen=True, slots=True)
class BatchLoadResult:
    """Summary returned by load_directory()."""

    documents: list[LoadedDocument]
    failures: list[BatchLoadFailure]
    skipped_files: list[Path]

#----------------------------------------------------------------------

def _should_skip_file(path: Path) -> bool:
    """Ignore macOS metadata files and temporary Word lock files."""
    name = path.name
    return name.startswith(".") or name.startswith("~$")


def _validate_file(path: Path, max_file_size_mb: float) -> tuple[Path, str]:
    resolved = path.expanduser().resolve(strict=False)

    if not resolved.exists():
        raise DocumentLoadError("File does not exist.", resolved)
    if not resolved.is_file():
        raise DocumentLoadError("Path is not a regular file.", resolved)

    suffix = resolved.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported extension '{suffix or '<none>'}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}.",
            resolved,
        )

    try:
        size_bytes = resolved.stat().st_size
    except OSError as exc:
        raise DocumentLoadError(f"Could not inspect file size: {exc}", resolved) from exc

    if size_bytes == 0:
        raise EmptyDocumentError("File is 0 bytes.", resolved)

    max_bytes = int(max_file_size_mb * 1024 * 1024)
    if size_bytes > max_bytes:
        size_mb = size_bytes / (1024 * 1024)
        raise FileTooLargeError(
            f"File is {size_mb:.2f} MB, exceeding limit of {max_file_size_mb:.2f} MB.",
            resolved,
        )

    return resolved, suffix

#----------------------------------------------------------------------

def _load_pdf(
    path: Path,
    *,
    password: str | None = None,
    extraction_mode: Literal["plain", "layout"] = "plain",
    min_text_chars: int = DEFAULT_MIN_TEXT_CHARS,
    strict_pages: bool = False,
) -> LoadedDocument:
    warnings: list[str] = []

    try:
        reader = PdfReader(str(path), strict=False)
    except DependencyError as exc:
        raise EncryptedDocumentError(
            "PDF uses AES encryption; install 'pypdf[crypto]' to decrypt it.",
            path,
        ) from exc
    except EmptyFileError as exc:
        raise EmptyDocumentError("PDF file is empty or unreadable.", path) from exc
    except (WrongPasswordError, FileNotDecryptedError) as exc:
        raise EncryptedDocumentError("PDF is encrypted and could not be decrypted.", path) from exc
    except (PdfStreamError, ParseError, PdfReadError, LimitReachedError, PyPdfError) as exc:
        raise CorruptedDocumentError(f"Invalid or corrupted PDF: {exc}", path) from exc
    except OSError as exc:
        raise DocumentLoadError(f"I/O error while opening PDF: {exc}", path) from exc

    if reader.is_encrypted:
        try:
            decrypt_status = reader.decrypt(password or "")
        except DependencyError as exc:
            raise EncryptedDocumentError(
                "PDF uses AES encryption; install 'pypdf[crypto]' to decrypt it.",
                path,
            ) from exc
        except (WrongPasswordError, FileNotDecryptedError, PyPdfError) as exc:
            raise EncryptedDocumentError("Failed to decrypt PDF.", path) from exc

        if decrypt_status == PasswordType.NOT_DECRYPTED:
            raise EncryptedDocumentError(
                "PDF is password-protected; provide a valid password.",
                path,
            )
        warnings.append("PDF was encrypted and decrypted before text extraction.")

    try:
        pages = list(reader.pages)
    except (PyPdfError, KeyError, ValueError, TypeError) as exc:
        raise CorruptedDocumentError(f"Could not enumerate PDF pages: {exc}", path) from exc

    if not pages:
        raise EmptyDocumentError("PDF contains 0 pages.", path)

    page_texts: list[str] = []
    failed_pages = 0

    for page_num, page in enumerate(pages, start=1):
        extracted = ""
        try:
            if extraction_mode == "layout":
                extracted = page.extract_text(extraction_mode="layout") or ""
            else:
                extracted = page.extract_text() or ""
        except Exception as exc:
            if extraction_mode == "layout":
                try:
                    extracted = page.extract_text() or ""
                    warnings.append(
                        f"Page {page_num}: layout mode failed ({type(exc).__name__}); "
                        "fell back to plain mode."
                    )
                except Exception as fallback_exc:
                    failed_pages += 1
                    msg = f"Page {page_num}: text extraction failed ({fallback_exc})."
                    if strict_pages:
                        raise CorruptedDocumentError(msg, path) from fallback_exc
                    warnings.append(msg)
                    logger.warning("%s — %s", path.name, msg)
            else:
                failed_pages += 1
                msg = f"Page {page_num}: text extraction failed ({exc})."
                if strict_pages:
                    raise CorruptedDocumentError(msg, path) from exc
                warnings.append(msg)
                logger.warning("%s — %s", path.name, msg)

        page_texts.append(extracted.strip())

    combined = "\n\n".join(text for text in page_texts if text).strip()

    if failed_pages == len(pages):
        raise CorruptedDocumentError("Text extraction failed on every PDF page.", path)

    if len(combined) < min_text_chars:
        raise ScannedPDFError(
            f"Extracted only {len(combined)} characters across {len(pages)} page(s); "
            "PDF is likely scanned/image-only and requires OCR.",
            path,
        )

    doc_metadata: dict[str, str] = {}
    try:
        meta = reader.metadata
        if meta is not None:
            for key in ("title", "author", "subject", "creator", "producer"):
                value = getattr(meta, key, None)
                if value and str(value).strip():
                    doc_metadata[key] = str(value).strip()
    except Exception:
        warnings.append("PDF metadata dictionary could not be parsed cleanly.")

    return LoadedDocument(
        source_path=path,
        file_name=path.name,
        file_type="pdf",
        text=combined,
        page_count=len(pages),
        char_count=len(combined),
        page_texts=tuple(page_texts),
        extraction_warnings=tuple(warnings),
        doc_metadata=doc_metadata,
    )

#----------------------------------------------------------------------

def _extract_paragraph_text(paragraph: Paragraph) -> str:
    """Extract paragraph text while keeping external hyperlink URLs intact."""
    parts: list[str] = []
    seen_urls: set[str] = set()

    try:
        for item in paragraph.iter_inner_content():
            if isinstance(item, Hyperlink):
                label = "".join(run.text for run in item.runs)
                parts.append(label)
                address = (item.address or "").strip()
                if (
                    address
                    and address.startswith(("http://", "https://", "mailto:"))
                    and address not in label
                    and address not in seen_urls
                ):
                    seen_urls.add(address)
                    clean_url = address.removeprefix("mailto:")
                    if clean_url not in label:
                        parts.append(f" ({clean_url})")
            else:
                parts.append(item.text)
    except Exception:
        return paragraph.text or ""

    return "".join(parts).strip()


def _extract_table_text(table: Table, *, depth: int = 0) -> str:
    """Extract DOCX table rows, deduplicating merged cells and bounding recursion."""
    if depth > _DOCX_MAX_TABLE_DEPTH:
        return ""

    row_lines: list[str] = []
    for row in table.rows:
        cell_texts: list[str] = []
        seen_tc: set[int] = set()
        for cell in row.cells:
            tc_obj = getattr(cell, "_tc", cell)
            tc_id = id(tc_obj)
            if tc_id in seen_tc:
                continue
            seen_tc.add(tc_id)

            chunks: list[str] = []
            for p in cell.paragraphs:
                p_text = _extract_paragraph_text(p)
                if p_text:
                    chunks.append(p_text)
            for nested in cell.tables:
                nested_text = _extract_table_text(nested, depth=depth + 1)
                if nested_text:
                    chunks.append(nested_text)

            joined = " ".join(chunks).strip()
            if joined:
                cell_texts.append(joined)

        if cell_texts:
            row_lines.append(" | ".join(cell_texts))

    return "\n".join(row_lines).strip()


def _load_docx(
    path: Path,
    *,
    min_text_chars: int = DEFAULT_MIN_TEXT_CHARS,
) -> LoadedDocument:
    warnings: list[str] = []

    if not zipfile.is_zipfile(path):
        raise CorruptedDocumentError(
            "File is not a valid DOCX archive (possibly a renamed legacy .doc or corrupted file).",
            path,
        )

    try:
        document = DocxDocument(str(path))
    except (PackageNotFoundError, zipfile.BadZipFile, KeyError, ValueError, OSError) as exc:
        raise CorruptedDocumentError(f"Could not open DOCX archive: {exc}", path) from exc
    except Exception as exc:
        raise CorruptedDocumentError(
            f"Unexpected error opening DOCX ({type(exc).__name__}): {exc}",
            path,
        ) from exc

    blocks: list[str] = []
    seen_header_footer: set[str] = set()

    # Many resumes store candidate name and contact details inside the header.
    try:
        for section in document.sections:
            for hf in (section.header, section.footer):
                hf_lines: list[str] = []
                for p in hf.paragraphs:
                    text = _extract_paragraph_text(p)
                    if text:
                        hf_lines.append(text)
                for table in hf.tables:
                    t_text = _extract_table_text(table)
                    if t_text:
                        hf_lines.append(t_text)
                hf_block = "\n".join(hf_lines).strip()
                if hf_block and hf_block not in seen_header_footer:
                    seen_header_footer.add(hf_block)
                    blocks.append(hf_block)
    except Exception:
        warnings.append("One or more DOCX headers/footers could not be extracted.")

    # iter_inner_content() preserves interleaved paragraph and table order.
    try:
        for item in document.iter_inner_content():
            if isinstance(item, Paragraph):
                p_text = _extract_paragraph_text(item)
                if p_text:
                    blocks.append(p_text)
            elif isinstance(item, Table):
                t_text = _extract_table_text(item)
                if t_text:
                    blocks.append(t_text)
    except Exception as exc:
        raise CorruptedDocumentError(f"Failed while reading DOCX body: {exc}", path) from exc

    combined = "\n".join(blocks).strip()
    if len(combined) < min_text_chars:
        raise EmptyDocumentError(
            f"DOCX yielded only {len(combined)} characters (minimum {min_text_chars}).",
            path,
        )

    doc_metadata: dict[str, str] = {}
    try:
        props = document.core_properties
        for key in ("title", "author", "subject"):
            val = getattr(props, key, None)
            if val and str(val).strip():
                doc_metadata[key] = str(val).strip()
    except Exception:
        warnings.append("DOCX core properties could not be parsed.")

    return LoadedDocument(
        source_path=path,
        file_name=path.name,
        file_type="docx",
        text=combined,
        page_count=1,
        char_count=len(combined),
        page_texts=(combined,),
        extraction_warnings=tuple(warnings),
        doc_metadata=doc_metadata,
    )

#----------------------------------------------------------------------

def _load_text(
    path: Path,
    file_type: str,
    *,
    min_text_chars: int = DEFAULT_MIN_TEXT_CHARS,
) -> LoadedDocument:
    warnings: list[str] = []
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise DocumentLoadError(f"I/O error while reading text file: {exc}", path) from exc

    if b"\x00" in raw_bytes:
        raise CorruptedDocumentError("File contains null bytes and appears to be binary.", path)

    text: str | None = None
    for encoding in _TEXT_ENCODINGS:
        try:
            text = raw_bytes.decode(encoding)
            if encoding not in ("utf-8-sig", "utf-8"):
                warnings.append(f"Decoded using fallback encoding '{encoding}'.")
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        text = raw_bytes.decode("utf-8", errors="replace")
        warnings.append("Decoded with UTF-8 replacement characters due to encoding errors.")

    cleaned = text.strip()
    if len(cleaned) < min_text_chars:
        raise EmptyDocumentError(
            f"Text file yielded only {len(cleaned)} characters (minimum {min_text_chars}).",
            path,
        )

    return LoadedDocument(
        source_path=path,
        file_name=path.name,
        file_type=file_type,
        text=cleaned,
        page_count=1,
        char_count=len(cleaned),
        page_texts=(cleaned,),
        extraction_warnings=tuple(warnings),
    )

#----------------------------------------------------------------------

def load_resume(
    path: str | Path,
    *,
    max_file_size_mb: float = DEFAULT_MAX_FILE_SIZE_MB,
    min_text_chars: int = DEFAULT_MIN_TEXT_CHARS,
    pdf_password: str | None = None,
    pdf_extraction_mode: Literal["plain", "layout"] = "plain",
    strict_pdf_pages: bool = False,
) -> LoadedDocument:
    """Load a single resume file and return normalized extracted text."""
    resolved, suffix = _validate_file(Path(path), max_file_size_mb)

    if suffix == ".pdf":
        doc = _load_pdf(
            resolved,
            password=pdf_password,
            extraction_mode=pdf_extraction_mode,
            min_text_chars=min_text_chars,
            strict_pages=strict_pdf_pages,
        )
    elif suffix == ".docx":
        doc = _load_docx(resolved, min_text_chars=min_text_chars)
    else:
        doc = _load_text(resolved, suffix.lstrip("."), min_text_chars=min_text_chars)

    logger.info(
        "Loaded %s (%s, %d page(s), %d chars, %d warning(s))",
        doc.file_name,
        doc.file_type,
        doc.page_count,
        doc.char_count,
        len(doc.extraction_warnings),
    )
    return doc


def load_directory(
    directory: str | Path,
    *,
    recursive: bool = False,
    max_file_size_mb: float = DEFAULT_MAX_FILE_SIZE_MB,
    min_text_chars: int = DEFAULT_MIN_TEXT_CHARS,
    pdf_extraction_mode: Literal["plain", "layout"] = "plain",
) -> BatchLoadResult:
    """Load all supported resume files in a directory, isolating per-file errors."""
    root = Path(directory).expanduser().resolve(strict=False)
    if not root.exists() or not root.is_dir():
        raise DocumentLoadError("Resume directory does not exist or is not a directory.", root)

    iterator = root.rglob("*") if recursive else root.iterdir()
    documents: list[LoadedDocument] = []
    failures: list[BatchLoadFailure] = []
    skipped: list[Path] = []

    for entry in sorted(iterator):
        if not entry.is_file():
            continue
        if _should_skip_file(entry) or entry.suffix.lower() not in SUPPORTED_EXTENSIONS:
            skipped.append(entry)
            continue

        try:
            documents.append(
                load_resume(
                    entry,
                    max_file_size_mb=max_file_size_mb,
                    min_text_chars=min_text_chars,
                    pdf_extraction_mode=pdf_extraction_mode,
                )
            )
        except DocumentLoadError as exc:
            logger.warning("Skipping failed resume %s: %s", entry.name, exc)
            failures.append(
                BatchLoadFailure(
                    path=entry,
                    error_type=type(exc).__name__,
                    message=str(exc),
                )
            )

    logger.info(
        "Batch load finished: %d loaded, %d failed, %d skipped in %s",
        len(documents),
        len(failures),
        len(skipped),
        root.name,
    )
    return BatchLoadResult(documents=documents, failures=failures, skipped_files=skipped)

#----------------------------------------------------------------------

__all__ = [
    "BatchLoadFailure",
    "BatchLoadResult",
    "CorruptedDocumentError",
    "DocumentLoadError",
    "EmptyDocumentError",
    "EncryptedDocumentError",
    "FileTooLargeError",
    "LoadedDocument",
    "SUPPORTED_EXTENSIONS",
    "ScannedPDFError",
    "UnsupportedFileTypeError",
    "load_directory",
    "load_resume",
]