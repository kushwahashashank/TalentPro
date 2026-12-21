"use client";

import { useEffect, useState } from "react";
import {
  AlertCircle,
  Eye,
  FileCode2,
  FileText,
  Loader2,
  Lock,
  X,
} from "lucide-react";

import {
  getCandidateResumeOriginalPreview,
  getCandidateResumePreview,
} from "@/lib/api";
import type {
  ResumeOriginalPreviewResponse,
  ResumePreviewResponse,
} from "@/lib/types";

interface ResumePreviewModalProps {
  candidateId: string | null;
  candidateName?: string | null;
  sourceFile?: string | null;
  onClose: () => void;
}

type PreviewMode = "text" | "original";

function formatBytes(bytes: number | null | undefined): string | null {
  if (!bytes || bytes <= 0) return null;
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  return `${(kb / 1024).toFixed(2)} MB`;
}

export function ResumePreviewModal(props: ResumePreviewModalProps) {
  if (!props.candidateId) return null;
  return (
    <ResumePreviewDialog
      key={props.candidateId}
      candidateId={props.candidateId}
      candidateName={props.candidateName}
      sourceFile={props.sourceFile}
      onClose={props.onClose}
    />
  );
}

function ResumePreviewDialog({
  candidateId,
  candidateName,
  sourceFile,
  onClose,
}: {
  candidateId: string;
  candidateName?: string | null;
  sourceFile?: string | null;
  onClose: () => void;
}) {
  const [viewMode, setViewMode] = useState<PreviewMode>("text");

  const [textState, setTextState] = useState<{
    preview: ResumePreviewResponse | null;
    error: string | null;
  } | null>(null);

  const [originalState, setOriginalState] = useState<{
    data: ResumeOriginalPreviewResponse | null;
    error: string | null;
  } | null>(null);

  useEffect(() => {
    let cancelled = false;
    getCandidateResumePreview(candidateId)
      .then((res) => {
        if (!cancelled) {
          setTextState({ preview: res, error: null });
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setTextState({
            preview: null,
            error:
              err instanceof Error
                ? err.message
                : "Could not load resume preview.",
          });
        }
      });

    return () => {
      cancelled = true;
    };
  }, [candidateId]);

  useEffect(() => {
    if (viewMode !== "original" || originalState !== null) return;

    let cancelled = false;
    getCandidateResumeOriginalPreview(candidateId)
      .then((res) => {
        if (!cancelled) {
          setOriginalState({ data: res, error: null });
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setOriginalState({
            data: null,
            error:
              err instanceof Error
                ? err.message
                : "Could not load original resume view.",
          });
        }
      });

    return () => {
      cancelled = true;
    };
  }, [candidateId, viewMode, originalState]);

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
      }
    };
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    window.addEventListener("keydown", handleKeyDown);

    return () => {
      document.body.style.overflow = previousOverflow;
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [onClose]);

  const textLoading = textState === null;
  const preview = textState?.preview ?? null;
  const textError = textState?.error ?? null;

  const originalLoading = viewMode === "original" && originalState === null;
  const originalData = originalState?.data ?? null;
  const originalError = originalState?.error ?? null;

  const displayName =
    candidateName || preview?.candidate_name || preview?.source_file || candidateId;
  const displayFile =
    originalData?.source_file || preview?.source_file || sourceFile || null;
  const formattedSize = formatBytes(
    originalData?.size_bytes ?? preview?.size_bytes,
  );

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-xs"
      role="dialog"
      aria-modal="true"
      aria-label={`Resume preview for ${displayName}`}
      onClick={onClose}
    >
      <div
        className="flex max-h-[90vh] w-full max-w-4xl flex-col overflow-hidden rounded-lg border border-zinc-800 bg-zinc-950 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-zinc-800 px-5 py-4">
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2">
              <FileText className="h-4 w-4 shrink-0 text-zinc-400" />
              <h3 className="truncate text-base font-medium text-zinc-100">
                {displayName}
              </h3>
              <span className="inline-flex items-center gap-1 rounded border border-zinc-800 bg-zinc-900 px-2 py-0.5 font-mono text-[10px] text-zinc-400">
                <Lock className="h-2.5 w-2.5" />
                View-only
              </span>
            </div>
            {(displayFile || formattedSize || preview?.source) && (
              <div className="mt-1 flex flex-wrap items-center gap-2 font-mono text-xs text-zinc-500">
                {displayFile && <span className="truncate">{displayFile}</span>}
                {formattedSize && <span>· {formattedSize}</span>}
                {viewMode === "text" && preview?.source === "vectorstore_chunks" && (
                  <span>· indexed resume text</span>
                )}
                {viewMode === "original" && originalData && (
                  <span>
                    · {originalData.page_count}{" "}
                    {originalData.page_count === 1 ? "page" : "pages"}
                  </span>
                )}
              </div>
            )}
          </div>

          <div className="flex items-center gap-2">
            {/* Mode Switch */}
            <div
              className="inline-flex rounded-md border border-zinc-800 bg-zinc-900 p-0.5 font-mono text-[11px]"
              role="tablist"
              aria-label="Resume preview format"
            >
              <button
                type="button"
                role="tab"
                aria-selected={viewMode === "text"}
                onClick={() => setViewMode("text")}
                className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 transition-colors ${
                  viewMode === "text"
                    ? "bg-zinc-100 font-medium text-zinc-950"
                    : "text-zinc-400 hover:text-zinc-100"
                }`}
              >
                <FileCode2 className="h-3 w-3" />
                Extracted Text
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={viewMode === "original"}
                onClick={() => setViewMode("original")}
                className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 transition-colors ${
                  viewMode === "original"
                    ? "bg-zinc-100 font-medium text-zinc-950"
                    : "text-zinc-400 hover:text-zinc-100"
                }`}
              >
                <Eye className="h-3 w-3" />
                View as Original
              </button>
            </div>

            <button
              type="button"
              onClick={onClose}
              className="rounded border border-zinc-800 bg-zinc-900 p-1.5 text-zinc-400 transition-colors hover:border-zinc-600 hover:text-zinc-100"
              aria-label="Close resume preview"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Body */}
        <div
          className="flex-1 overflow-y-auto px-5 py-4"
          onContextMenu={(e) => e.preventDefault()}
        >
          {viewMode === "text" && (
            <>
              {textLoading && (
                <div className="flex items-center justify-center gap-2 py-16 font-mono text-xs text-zinc-400">
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Loading resume preview…
                </div>
              )}

              {!textLoading && textError && (
                <div className="flex items-start gap-2 rounded-md border border-red-900/60 bg-red-950/30 p-3 text-xs text-red-300">
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>{textError}</span>
                </div>
              )}

              {!textLoading && !textError && preview && (
                <pre className="select-none whitespace-pre-wrap break-words font-sans text-[13px] leading-relaxed text-zinc-200">
                  {preview.text}
                </pre>
              )}
            </>
          )}

          {viewMode === "original" && (
            <>
              {originalLoading && (
                <div className="flex items-center justify-center gap-2 py-16 font-mono text-xs text-zinc-400">
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Rendering original resume…
                </div>
              )}

              {!originalLoading && originalError && (
                <div className="flex flex-col items-start gap-3 rounded-md border border-amber-900/60 bg-amber-950/30 p-4 text-xs text-amber-200">
                  <div className="flex items-start gap-2">
                    <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                    <span>{originalError}</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setViewMode("text")}
                    className="rounded border border-zinc-700 bg-zinc-900 px-3 py-1 font-mono text-[11px] text-zinc-200 transition-colors hover:border-zinc-500 hover:text-white"
                  >
                    Switch to Extracted Text
                  </button>
                </div>
              )}

              {!originalLoading && !originalError && originalData && (
                <div className="select-none space-y-4 rounded-md bg-zinc-900/80 p-4 sm:p-6">
                  {originalData.render_mode === "pdf_images" && (
                    <div className="space-y-4">
                      {originalData.pages.map((pageUrl, idx) => (
                        <div
                          key={idx}
                          className="mx-auto max-w-[760px] overflow-hidden rounded-sm border border-zinc-800 bg-white shadow-2xl"
                        >
                          {/* eslint-disable-next-line @next/next/no-img-element */}
                          <img
                            src={pageUrl}
                            alt={`Resume page ${idx + 1}`}
                            draggable={false}
                            className="pointer-events-none block w-full select-none"
                          />
                        </div>
                      ))}
                      {originalData.truncated && (
                        <p className="text-center font-mono text-[11px] text-zinc-400">
                          Showing first {originalData.pages.length} of{" "}
                          {originalData.page_count} pages in preview.
                        </p>
                      )}
                    </div>
                  )}

                  {originalData.render_mode === "html" && originalData.html && (
                    <div className="mx-auto max-w-[780px] rounded-sm bg-white p-7 text-zinc-900 shadow-2xl sm:p-10">
                      <style>{`
                        .rp-doc { font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; color: #18181b; font-size: 13.5px; line-height: 1.55; }
                        .rp-doc h1, .rp-doc .rp-title { font-size: 20px; font-weight: 700; color: #09090b; margin: 0 0 6px; letter-spacing: -0.01em; }
                        .rp-doc .rp-subtitle { font-size: 13.5px; color: #52525b; margin: 0 0 10px; }
                        .rp-doc h2 { font-size: 14px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: #18181b; border-bottom: 1px solid #e4e4e7; padding-bottom: 3px; margin: 16px 0 8px; }
                        .rp-doc h3 { font-size: 13.5px; font-weight: 600; color: #18181b; margin: 12px 0 4px; }
                        .rp-doc h4 { font-size: 13px; font-weight: 600; color: #27272a; margin: 10px 0 4px; }
                        .rp-doc p { margin: 0 0 6px; }
                        .rp-doc ul { list-style-type: disc; padding-left: 20px; margin: 4px 0 8px; }
                        .rp-doc ol { list-style-type: decimal; padding-left: 20px; margin: 4px 0 8px; }
                        .rp-doc li { margin: 2px 0; }
                        .rp-doc hr { border: 0; border-top: 1px solid #e4e4e7; margin: 12px 0; }
                        .rp-doc blockquote { border-left: 3px solid #d4d4d8; padding-left: 10px; color: #52525b; margin: 8px 0; }
                        .rp-doc code { font-family: ui-monospace, SFMono-Regular, monospace; font-size: 12px; background: #f4f4f5; padding: 1px 4px; border-radius: 3px; }
                        .rp-doc .rp-link { color: #2563eb; text-decoration: underline; text-underline-offset: 2px; }
                        .rp-doc .rp-spacer { height: 6px; }
                        .rp-doc .rp-table { width: 100%; border-collapse: collapse; margin: 8px 0; font-size: 12.5px; }
                        .rp-doc .rp-table td { border: 1px solid #e4e4e7; padding: 6px 8px; vertical-align: top; }
                      `}</style>
                      <div
                        dangerouslySetInnerHTML={{ __html: originalData.html }}
                      />
                    </div>
                  )}

                  {originalData.render_mode === "text" && originalData.text && (
                    <div className="mx-auto max-w-[780px] rounded-sm bg-white p-7 text-zinc-900 shadow-2xl sm:p-10">
                      <pre className="whitespace-pre-wrap break-words font-mono text-[12.5px] leading-relaxed text-zinc-900">
                        {originalData.text}
                      </pre>
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
