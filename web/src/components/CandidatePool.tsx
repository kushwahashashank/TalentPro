"use client";

import { useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Download,
  FileText,
  Lock,
  RefreshCw,
  Search,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import {
  AVAILABLE_PROVIDERS,
  DEMO_READONLY,
  DISABLE_UPLOAD,
  deleteCandidate,
  getCandidateResumeLink,
  ingestResume,
  listCandidates,
} from "@/lib/api";
import { ResumePreviewModal } from "./ResumePreviewModal";
import type {
  CandidatesListResponse,
  IngestResult,
  ProviderName,
} from "@/lib/types";

const MAX_UPLOAD_MB = 2.5;
const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;

interface CandidatePoolProps {
  onPoolChanged: () => void;
}

export function CandidatePool({ onPoolChanged }: CandidatePoolProps) {
  const [data, setData] = useState<CandidatesListResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState<string>("");

  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadProvider, setUploadProvider] = useState<ProviderName>("groq");
  const [forceIngest, setForceIngest] = useState<boolean>(false);
  const [uploading, setUploading] = useState<boolean>(false);
  const [ingestOutcome, setIngestOutcome] = useState<IngestResult | null>(null);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [previewTarget, setPreviewTarget] = useState<{
    candidateId: string;
    candidateName: string;
    sourceFile: string | null;
  } | null>(null);

  const fetchCandidates = useCallback(async (): Promise<{
    data: CandidatesListResponse | null;
    error: string | null;
  }> => {
    try {
      const res = await listCandidates();
      return { data: res, error: null };
    } catch (err) {
      return {
        data: null,
        error:
          err instanceof Error ? err.message : "Failed to load candidates.",
      };
    }
  }, []);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    const result = await fetchCandidates();
    if (result.data !== null) {
      setData(result.data);
    }
    setError(result.error);
    setLoading(false);
  }, [fetchCandidates]);

  useEffect(() => {
    let cancelled = false;

    void fetchCandidates().then((result) => {
      if (!cancelled) {
        if (result.data !== null) {
          setData(result.data);
        }
        setError(result.error);
        setLoading(false);
      }
    });

    return () => {
      cancelled = true;
    };
  }, [fetchCandidates]);

  async function handleDelete(candidateId: string, name: string) {
    if (!window.confirm(`Delete "${name}" from Zilliz Cloud?`)) return;
    try {
      await deleteCandidate(candidateId);
      await load();
      onPoolChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed.");
    }
  }

  function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const selected = e.target.files?.[0] ?? null;
    setUploadNotice(null);
    setIngestOutcome(null);
    setError(null);
    if (selected && selected.size > MAX_UPLOAD_BYTES) {
      const sizeMb = (selected.size / (1024 * 1024)).toFixed(2);
      setUploadNotice(
        `"${selected.name}" is ${sizeMb} MB, which exceeds the ${MAX_UPLOAD_MB} MB upload limit.`,
      );
      setUploadFile(null);
      e.target.value = "";
      return;
    }
    setUploadFile(selected);
  }

  async function handleUpload() {
    if (!uploadFile) return;
    if (uploadFile.size > MAX_UPLOAD_BYTES) {
      const sizeMb = (uploadFile.size / (1024 * 1024)).toFixed(2);
      setUploadNotice(
        `"${uploadFile.name}" is ${sizeMb} MB, which exceeds the ${MAX_UPLOAD_MB} MB upload limit.`,
      );
      return;
    }
    setUploading(true);
    setIngestOutcome(null);
    setUploadNotice(null);
    setError(null);
    try {
      const res = await ingestResume(uploadFile, {
        force: forceIngest,
        provider: uploadProvider,
      });
      setIngestOutcome(res);
      setUploadFile(null);
      await load();
      onPoolChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  }

  async function handleDownloadResume(
    candidateId: string,
    sourceFile: string | null,
  ) {
    if (DEMO_READONLY) return;
    try {
      const res = await getCandidateResumeLink(candidateId, { download: true });
      const anchor = document.createElement("a");
      anchor.href = res.download_url;
      anchor.download = res.source_file || sourceFile || "resume";
      anchor.rel = "noopener noreferrer";
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Could not download resume.",
      );
    }
  }

  const filtered = (data?.candidates ?? []).filter((cand) => {
    const q = query.trim().toLowerCase();
    if (!q) return true;
    return [
      cand.candidate_name,
      cand.source_file,
      cand.location_display,
      ...(cand.skills_display.length > 0 ? cand.skills_display : cand.skills),
    ]
      .filter(Boolean)
      .some((field) => String(field).toLowerCase().includes(q));
  });

  return (
    <div className="space-y-6">
      {DEMO_READONLY && (
        <div className="flex items-center gap-2 rounded-lg border border-zinc-800 bg-zinc-900 px-4 py-2.5 text-xs text-zinc-300">
          <Lock className="h-3.5 w-3.5 shrink-0 text-zinc-400" />
          <span>
            Public demo mode — delete and resume download actions are disabled;
            resume uploads are enabled.
          </span>
        </div>
      )}

      {!DISABLE_UPLOAD && (
        <section className="rounded-lg border border-zinc-800 bg-zinc-900 p-5">
          <div className="mb-3 font-mono text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
            Upload &amp; Ingest Resume (.pdf, .docx, .md, .txt · max 2.5 MB)
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <input
              type="file"
              accept=".pdf,.docx,.md,.txt"
              onChange={handleFileChange}
              className="text-xs text-zinc-300 file:mr-3 file:rounded file:border file:border-zinc-700 file:bg-zinc-950 file:px-3 file:py-1.5 file:font-mono file:text-xs file:text-zinc-100 hover:file:bg-zinc-800"
            />
            <select
              value={uploadProvider}
              onChange={(e) =>
                setUploadProvider(e.target.value as ProviderName)
              }
              className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 font-mono text-xs text-zinc-100 outline-none focus:border-zinc-300"
            >
              {AVAILABLE_PROVIDERS.map((name) => (
                <option
                  key={name}
                  value={name}
                  className="bg-zinc-950 text-zinc-100"
                >
                  {name}
                </option>
              ))}
            </select>
            <label className="flex cursor-pointer items-center gap-1.5 text-xs text-zinc-200">
              <input
                type="checkbox"
                checked={forceIngest}
                onChange={(e) => setForceIngest(e.target.checked)}
                className="accent-zinc-100"
              />
              <span>Force re-ingest</span>
            </label>
            <button
              type="button"
              onClick={handleUpload}
              disabled={!uploadFile || uploading}
              className="inline-flex items-center gap-1.5 rounded-md bg-zinc-100 px-3.5 py-1.5 text-xs font-medium text-zinc-950 transition-colors hover:bg-white disabled:opacity-50"
            >
              <Upload className="h-3.5 w-3.5" />
              {uploading ? "Ingesting..." : "Ingest"}
            </button>
          </div>
          {uploadNotice && (
            <div
              role="alert"
              className="mt-3 flex items-start justify-between gap-2 rounded border border-amber-500/40 bg-amber-500/15 px-3 py-2 text-xs text-amber-200"
            >
              <div className="flex items-start gap-2">
                <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span>{uploadNotice}</span>
              </div>
              <button
                type="button"
                onClick={() => setUploadNotice(null)}
                aria-label="Dismiss upload notice"
                className="shrink-0 rounded p-0.5 text-amber-200/80 transition-colors hover:bg-amber-500/20 hover:text-amber-100"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
          {ingestOutcome && (
            <div
              className={`mt-3 flex items-start justify-between gap-2 rounded border px-3 py-2 text-xs ${
                ingestOutcome.status === "failed" ||
                ingestOutcome.status === "rejected"
                  ? "border-rose-500/40 bg-rose-500/15 text-rose-200"
                  : "border-emerald-500/40 bg-emerald-500/15 text-emerald-200"
              }`}
            >
              <div className="flex items-start gap-2">
                {ingestOutcome.status === "failed" ||
                ingestOutcome.status === "rejected" ? (
                  <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                ) : (
                  <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                )}
                <span>
                  <strong>{ingestOutcome.source_file}</strong> →{" "}
                  {ingestOutcome.status} ({ingestOutcome.chunk_count} chunks)
                  {ingestOutcome.error ? ` — ${ingestOutcome.error}` : ""}
                </span>
              </div>
              <button
                type="button"
                onClick={() => setIngestOutcome(null)}
                aria-label="Dismiss ingestion status"
                className="shrink-0 rounded p-0.5 opacity-80 transition-colors hover:bg-white/10 hover:opacity-100"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
        </section>
      )}

      {error && (
        <div
          role="alert"
          className="flex items-start justify-between gap-2 rounded-lg border border-rose-500/40 bg-rose-500/15 px-4 py-3 text-sm text-rose-200"
        >
          <div className="flex items-start gap-2">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
          <button
            type="button"
            onClick={() => setError(null)}
            aria-label="Dismiss warning"
            className="shrink-0 rounded p-0.5 text-rose-200/80 transition-colors hover:bg-rose-500/20 hover:text-rose-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      )}

      <section className="rounded-lg border border-zinc-800 bg-zinc-900">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 px-4 py-3">
          <div className="font-mono text-xs text-zinc-300">
            {data
              ? `${data.total_candidates} candidates · ${data.total_chunks} chunks`
              : "Indexed candidates"}
          </div>
          <div className="flex items-center gap-2">
            <div className="relative">
              <Search className="absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-400" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Filter name, city, skill..."
                className="rounded border border-zinc-700 bg-zinc-950 py-1 pl-8 pr-2.5 text-xs text-zinc-100 placeholder:text-zinc-500 outline-none focus:border-zinc-300"
              />
            </div>
            <button
              type="button"
              onClick={() => void load()}
              className="rounded border border-zinc-700 bg-zinc-950 p-1.5 text-zinc-300 transition-colors hover:border-zinc-400 hover:text-white"
              aria-label="Refresh candidate list"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`}
              />
            </button>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-zinc-800 bg-zinc-950/70 font-mono text-[10px] uppercase tracking-wider text-zinc-400">
              <tr>
                <th className="px-4 py-2.5">Candidate</th>
                <th className="px-4 py-2.5">Seniority</th>
                <th className="px-4 py-2.5">Years</th>
                <th className="px-4 py-2.5">Location</th>
                <th className="px-4 py-2.5">Chunks</th>
                <th className="px-4 py-2.5">Top Skills</th>
                <th className="px-4 py-2.5 text-right">
                  {DEMO_READONLY ? "Resume" : "Actions"}
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800">
              {filtered.map((cand) => {
                const name =
                  cand.candidate_name ||
                  cand.source_file ||
                  cand.candidate_id.slice(0, 8);
                const skills =
                  cand.skills_display.length > 0
                    ? cand.skills_display
                    : cand.skills;

                return (
                  <tr
                    key={cand.candidate_id}
                    className="transition-colors hover:bg-zinc-800/60"
                  >
                    <td className="px-4 py-3">
                      <div className="font-medium text-zinc-50">{name}</div>
                      <div className="font-mono text-[10px] text-zinc-400">
                        {cand.source_file}
                      </div>
                    </td>
                    <td className="px-4 py-3 capitalize text-zinc-200">
                      {cand.seniority_level}
                    </td>
                    <td className="px-4 py-3 font-mono text-zinc-200">
                      {cand.years_experience !== null
                        ? cand.years_experience.toFixed(1)
                        : "—"}
                    </td>
                    <td className="px-4 py-3 text-zinc-200">
                      {cand.location_display || "—"}
                    </td>
                    <td className="px-4 py-3 font-mono text-zinc-200">
                      {cand.chunk_count}
                    </td>
                    <td className="px-4 py-3 text-zinc-300">
                      {skills.slice(0, 6).join(", ")}
                    </td>
                    <td className="px-4 py-3 text-right">
                      <div className="inline-flex items-center justify-end gap-1.5">
                        <button
                          type="button"
                          onClick={() =>
                            setPreviewTarget({
                              candidateId: cand.candidate_id,
                              candidateName: name,
                              sourceFile: cand.source_file,
                            })
                          }
                          className="inline-flex items-center gap-1 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-[11px] text-zinc-200 transition-colors hover:border-zinc-400 hover:text-white"
                          aria-label={`View resume for ${name}`}
                        >
                          <FileText className="h-3 w-3" />
                          View
                        </button>
                        {cand.has_resume_file && (
                          <button
                            type="button"
                            disabled={DEMO_READONLY}
                            onClick={() =>
                              void handleDownloadResume(
                                cand.candidate_id,
                                cand.source_file,
                              )
                            }
                            title={
                              DEMO_READONLY
                                ? "Resume download is disabled in public demo"
                                : `Download ${cand.source_file || "resume"}`
                            }
                            className="inline-flex items-center gap-1 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-[11px] text-zinc-200 transition-colors hover:border-zinc-400 hover:text-white disabled:cursor-not-allowed disabled:opacity-40 disabled:hover:border-zinc-700 disabled:hover:text-zinc-200"
                            aria-label={`Download resume for ${name}`}
                          >
                            <Download className="h-3 w-3" />
                            Download
                          </button>
                        )}
                        {!DEMO_READONLY && (
                          <button
                            type="button"
                            onClick={() => handleDelete(cand.candidate_id, name)}
                            className="rounded border border-zinc-700 p-1.5 text-zinc-300 transition-colors hover:border-rose-500/50 hover:bg-rose-500/15 hover:text-rose-300"
                            aria-label={`Delete ${name}`}
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                );
              })}
              {!loading && filtered.length === 0 && (
                <tr>
                  <td
                    colSpan={7}
                    className="px-4 py-8 text-center text-zinc-400"
                  >
                    No candidates found.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      <ResumePreviewModal
        candidateId={previewTarget?.candidateId ?? null}
        candidateName={previewTarget?.candidateName}
        sourceFile={previewTarget?.sourceFile}
        onClose={() => setPreviewTarget(null)}
      />
    </div>
  );
}
