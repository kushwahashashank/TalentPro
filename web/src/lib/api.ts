import type {
  CandidatesListResponse,
  IngestResult,
  MatchRequest,
  MatchResponse,
  ProviderName,
  ReadyResponse,
  ResumeDownloadResponse,
} from "./types";

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

export const DEMO_READONLY = process.env.NEXT_PUBLIC_DEMO_READONLY === "true";
export const DISABLE_UPLOAD = process.env.NEXT_PUBLIC_DISABLE_UPLOAD === "true";
export const DISABLE_OLLAMA =
  DEMO_READONLY || process.env.NEXT_PUBLIC_DISABLE_OLLAMA === "true";
export const AVAILABLE_PROVIDERS: readonly ProviderName[] = DISABLE_OLLAMA
  ? ["groq", "gemini", "heuristic"]
  : ["groq", "gemini", "ollama", "heuristic"];

async function parseError(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (body && typeof body.detail === "string") {
      return `HTTP ${res.status}: ${body.detail}`;
    }
  } catch {
    // Fall through to plain text.
  }
  const text = await res.text().catch(() => "");
  return text ? `HTTP ${res.status}: ${text}` : `HTTP ${res.status}`;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    cache: "no-store",
  });
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return (await res.json()) as T;
}

export function getReady(): Promise<ReadyResponse> {
  return requestJson<ReadyResponse>("/ready");
}

export function matchCandidates(payload: MatchRequest): Promise<MatchResponse> {
  return requestJson<MatchResponse>("/match", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function listCandidates(): Promise<CandidatesListResponse> {
  return requestJson<CandidatesListResponse>("/candidates");
}

export function deleteCandidate(
  candidateId: string,
): Promise<{ candidate_id: string; deleted: boolean }> {
  return requestJson(`/candidates/${encodeURIComponent(candidateId)}`, {
    method: "DELETE",
  });
}

export function getCandidateResumeLink(
  candidateId: string,
  options?: { download?: boolean },
): Promise<ResumeDownloadResponse> {
  const suffix = options?.download ? "?download=true" : "";
  return requestJson<ResumeDownloadResponse>(
    `/candidates/${encodeURIComponent(candidateId)}/resume${suffix}`,
  );
}

export function getCandidateResumePreview(
  candidateId: string,
): Promise<import("./types").ResumePreviewResponse> {
  return requestJson<import("./types").ResumePreviewResponse>(
    `/candidates/${encodeURIComponent(candidateId)}/resume/preview`,
  );
}

export function getCandidateResumeOriginalPreview(
  candidateId: string,
): Promise<import("./types").ResumeOriginalPreviewResponse> {
  return requestJson<import("./types").ResumeOriginalPreviewResponse>(
    `/candidates/${encodeURIComponent(candidateId)}/resume/original`,
  );
}

export function ingestResume(
  file: File,
  options: { force: boolean; provider: ProviderName },
): Promise<IngestResult> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("force", String(options.force));
  formData.append("provider", options.provider);
  // Leave Content-Type unset so the browser attaches the multipart boundary.
  return requestJson<IngestResult>("/ingest", {
    method: "POST",
    body: formData,
  });
}
