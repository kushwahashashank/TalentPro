"""Render non-downloadable original resume views for in-page modal preview."""

from __future__ import annotations

import base64
import html
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from docx import Document as DocxDocument
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.table import Table
from docx.text.hyperlink import Hyperlink
from docx.text.paragraph import Paragraph
from docx.text.run import Run

_TEXT_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "utf-8", "cp1252", "latin-1")


class OriginalPreviewError(Exception):
    """Raised when an original resume file cannot be rendered for preview."""


@dataclass(frozen=True, slots=True)
class OriginalPreviewResult:
    """Rendered representation of the uploaded original resume."""

    render_mode: Literal["pdf_images", "html", "text"]
    pages: list[str] = field(default_factory=list)
    html: str | None = None
    text: str | None = None
    page_count: int = 1
    truncated: bool = False


def infer_resume_suffix(source_file: str | None, mime_type: str | None) -> str:
    """Infer normalized file extension from filename or MIME type."""
    suffix = Path(source_file or "").suffix.lower()
    if suffix in {".pdf", ".docx", ".md", ".txt"}:
        return suffix
    mime = (mime_type or "").lower()
    if "pdf" in mime:
        return ".pdf"
    if "wordprocessingml" in mime or "msword" in mime:
        return ".docx"
    if "markdown" in mime:
        return ".md"
    return ".txt"


def _decode_bytes(raw_bytes: bytes) -> str:
    for encoding in _TEXT_ENCODINGS:
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def render_pdf_to_data_urls(
    content: bytes,
    *,
    max_pages: int = 12,
    scale: float = 1.75,
) -> tuple[list[str], int, bool]:
    """Render PDF pages to PNG data URLs without exposing raw PDF bytes to the client."""
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise OriginalPreviewError(
            "PDF original preview renderer (pypdfium2) is not installed."
        ) from exc

    pdf = None
    pages_out: list[str] = []
    try:
        pdf = pdfium.PdfDocument(content)
        total_pages = len(pdf)
        if total_pages == 0:
            raise OriginalPreviewError("PDF contains 0 pages.")

        render_count = min(total_pages, max_pages)
        for idx in range(render_count):
            page = pdf[idx]
            bitmap = None
            try:
                # pypdfium2 defaults scale=1 without a float annotation, though float scales are supported.
                bitmap = page.render(scale=scale)  # type: ignore[arg-type]
                pil_image = bitmap.to_pil()
                buf = io.BytesIO()
                pil_image.save(buf, format="PNG", optimize=True)
                encoded = base64.b64encode(buf.getvalue()).decode("ascii")
                pages_out.append(f"data:image/png;base64,{encoded}")
            finally:
                if bitmap is not None:
                    bitmap.close()
                page.close()

        return pages_out, total_pages, total_pages > render_count
    except OriginalPreviewError:
        raise
    except Exception as exc:
        raise OriginalPreviewError(f"Could not render PDF pages: {exc}") from exc
    finally:
        if pdf is not None:
            pdf.close()


def _format_docx_run(run: Run) -> str:
    text = run.text
    if not text:
        return ""
    escaped = html.escape(text).replace("\n", "<br />")
    if run.underline:
        escaped = f"<u>{escaped}</u>"
    if run.italic:
        escaped = f"<em>{escaped}</em>"
    if run.bold:
        escaped = f"<strong>{escaped}</strong>"
    return escaped


def _render_docx_paragraph_inner(paragraph: Paragraph) -> str:
    parts: list[str] = []
    for item in paragraph.iter_inner_content():
        if isinstance(item, Run):
            parts.append(_format_docx_run(item))
        elif isinstance(item, Hyperlink):
            link_parts = [_format_docx_run(run) for run in item.runs]
            inner = "".join(link_parts)
            if inner:
                parts.append(f'<span class="rp-link">{inner}</span>')
    joined = "".join(parts)
    if not joined.strip() and paragraph.text.strip():
        return html.escape(paragraph.text)
    return joined


def _docx_alignment_attr(paragraph: Paragraph) -> str:
    align = paragraph.alignment
    if align == WD_ALIGN_PARAGRAPH.CENTER:
        return ' style="text-align:center"'
    if align == WD_ALIGN_PARAGRAPH.RIGHT:
        return ' style="text-align:right"'
    if align == WD_ALIGN_PARAGRAPH.JUSTIFY:
        return ' style="text-align:justify"'
    return ""


def _docx_list_kind(paragraph: Paragraph) -> str | None:
    style_name = (paragraph.style.name if paragraph.style else "") or ""
    lowered = style_name.lower()
    if "list number" in lowered:
        return "ol"
    if "list bullet" in lowered or "list" in lowered:
        return "ul"
    p_pr = paragraph._p.pPr
    if p_pr is not None and p_pr.numPr is not None:
        return "ul"
    return None


def _render_docx_to_html(content: bytes) -> str:
    """Convert DOCX paragraphs, styles, lists, and tables into escaped document HTML."""
    try:
        doc = DocxDocument(io.BytesIO(content))
    except Exception as exc:
        raise OriginalPreviewError(f"Could not read DOCX file: {exc}") from exc

    blocks: list[str] = []
    open_list: str | None = None

    def close_list() -> None:
        nonlocal open_list
        if open_list is not None:
            blocks.append(f"</{open_list}>")
            open_list = None

    for child in doc.element.body:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, doc)
            inner = _render_docx_paragraph_inner(para)
            if not inner.strip():
                close_list()
                blocks.append('<div class="rp-spacer"></div>')
                continue

            list_kind = _docx_list_kind(para)
            align_attr = _docx_alignment_attr(para)
            if list_kind is not None:
                if open_list != list_kind:
                    close_list()
                    blocks.append(f"<{list_kind}>")
                    open_list = list_kind
                blocks.append(f"<li{align_attr}>{inner}</li>")
                continue

            close_list()
            style_name = ((para.style.name if para.style else "") or "").lower()
            if style_name == "title":
                blocks.append(f'<h1 class="rp-title"{align_attr}>{inner}</h1>')
            elif style_name == "subtitle":
                blocks.append(f'<p class="rp-subtitle"{align_attr}>{inner}</p>')
            elif style_name.startswith("heading 1"):
                blocks.append(f"<h1{align_attr}>{inner}</h1>")
            elif style_name.startswith("heading 2"):
                blocks.append(f"<h2{align_attr}>{inner}</h2>")
            elif style_name.startswith("heading 3"):
                blocks.append(f"<h3{align_attr}>{inner}</h3>")
            else:
                blocks.append(f"<p{align_attr}>{inner}</p>")

        elif tag == "tbl":
            close_list()
            table = Table(child, doc)
            rows_html: list[str] = []
            for row in table.rows:
                cells_html: list[str] = []
                for cell in row.cells:
                    cell_paras = [
                        _render_docx_paragraph_inner(p)
                        for p in cell.paragraphs
                        if _render_docx_paragraph_inner(p).strip()
                    ]
                    cells_html.append(f"<td>{'<br />'.join(cell_paras)}</td>")
                rows_html.append(f"<tr>{''.join(cells_html)}</tr>")
            blocks.append(f'<table class="rp-table"><tbody>{"".join(rows_html)}</tbody></table>')

    close_list()
    body_html = "\n".join(blocks).strip()
    if not body_html:
        raise OriginalPreviewError("DOCX file contained no renderable content.")
    return f'<div class="rp-doc">{body_html}</div>'


_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_MD_CODE_RE = re.compile(r"`([^`]+)`")
_MD_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*|__([^_]+)__")
_MD_ITALIC_RE = re.compile(r"(?<!\*)\*([^*]+)\*(?!\*)|(?<!_)_([^_]+)_(?!_)")
_MD_OL_RE = re.compile(r"^\d+[.)]\s+(.+)$")


def _format_markdown_inline(raw_line: str) -> str:
    escaped = html.escape(raw_line, quote=False)
    escaped = _MD_LINK_RE.sub(
        lambda m: f'<span class="rp-link">{m.group(1)}</span>',
        escaped,
    )
    escaped = _MD_CODE_RE.sub(lambda m: f"<code>{m.group(1)}</code>", escaped)
    escaped = _MD_BOLD_RE.sub(
        lambda m: f"<strong>{m.group(1) or m.group(2)}</strong>",
        escaped,
    )
    escaped = _MD_ITALIC_RE.sub(
        lambda m: f"<em>{m.group(1) or m.group(2)}</em>",
        escaped,
    )
    return escaped


def _render_markdown_to_html(content: bytes) -> str:
    """Convert Markdown text into escaped, document-styled HTML."""
    raw = _decode_bytes(content)
    lines = raw.splitlines()
    blocks: list[str] = []
    open_list: str | None = None

    def close_list() -> None:
        nonlocal open_list
        if open_list is not None:
            blocks.append(f"</{open_list}>")
            open_list = None

    for line in lines:
        stripped = line.strip()
        if not stripped:
            close_list()
            continue

        if stripped in {"---", "***", "___"}:
            close_list()
            blocks.append("<hr />")
            continue

        if stripped.startswith("#### "):
            close_list()
            blocks.append(f"<h4>{_format_markdown_inline(stripped[5:])}</h4>")
        elif stripped.startswith("### "):
            close_list()
            blocks.append(f"<h3>{_format_markdown_inline(stripped[4:])}</h3>")
        elif stripped.startswith("## "):
            close_list()
            blocks.append(f"<h2>{_format_markdown_inline(stripped[3:])}</h2>")
        elif stripped.startswith("# "):
            close_list()
            blocks.append(f"<h1>{_format_markdown_inline(stripped[2:])}</h1>")
        elif stripped.startswith("> "):
            close_list()
            blocks.append(f"<blockquote>{_format_markdown_inline(stripped[2:])}</blockquote>")
        elif stripped.startswith(("- ", "* ", "+ ")):
            if open_list != "ul":
                close_list()
                blocks.append("<ul>")
                open_list = "ul"
            blocks.append(f"<li>{_format_markdown_inline(stripped[2:])}</li>")
        else:
            ol_match = _MD_OL_RE.match(stripped)
            if ol_match:
                if open_list != "ol":
                    close_list()
                    blocks.append("<ol>")
                    open_list = "ol"
                blocks.append(f"<li>{_format_markdown_inline(ol_match.group(1))}</li>")
            else:
                close_list()
                blocks.append(f"<p>{_format_markdown_inline(stripped)}</p>")

    close_list()
    body_html = "\n".join(blocks).strip()
    if not body_html:
        raise OriginalPreviewError("Markdown file contained no renderable content.")
    return f'<div class="rp-doc">{body_html}</div>'


def render_original_preview(
    content: bytes,
    *,
    source_file: str | None,
    mime_type: str | None,
    max_pdf_pages: int = 12,
) -> OriginalPreviewResult:
    """Render an uploaded resume file into a non-downloadable in-page preview payload."""
    suffix = infer_resume_suffix(source_file, mime_type)

    if suffix == ".pdf":
        pages, total_pages, truncated = render_pdf_to_data_urls(
            content, max_pages=max_pdf_pages
        )
        return OriginalPreviewResult(
            render_mode="pdf_images",
            pages=pages,
            page_count=total_pages,
            truncated=truncated,
        )

    if suffix == ".docx":
        return OriginalPreviewResult(
            render_mode="html",
            html=_render_docx_to_html(content),
            page_count=1,
        )

    if suffix == ".md":
        return OriginalPreviewResult(
            render_mode="html",
            html=_render_markdown_to_html(content),
            page_count=1,
        )

    decoded = _decode_bytes(content).strip()
    if not decoded:
        raise OriginalPreviewError("Text file is empty.")
    return OriginalPreviewResult(
        render_mode="text",
        text=decoded,
        page_count=1,
    )
