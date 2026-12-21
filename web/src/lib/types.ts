export type ProviderName = "groq" | "gemini" | "ollama" | "heuristic";
export type Verdict = "strong_fit" | "good_fit" | "partial_fit" | "weak_fit";

export interface ReadyResponse {
  status: "ready" | "not_ready";
  embedding_model: string;
  collection: string;
  indexed_chunks: number;
  error?: string | null;
}

export interface EvidenceCitation {
  chunk_id: string;
  section_type: string;
  quote: string;
  relevance: string;
}

export interface CandidateEvaluation {
  candidate_id: string;
  candidate_name: string | null;
  source_file: string | null;
  fit_score: number;
  verdict: Verdict;
  match_score: number;
  retrieval_score: number;
  years_experience: number | null;
  seniority_level: string;
  location_display: string | null;
  matched_required: string[];
  missing_required: string[];
  matched_nice_to_have: string[];
  summary: string;
  strengths: string[];
  gaps: string[];
  evidence: EvidenceCitation[];
  explanation_source: string;
  has_resume_file?: boolean;
}

export interface ParsedJobSummary {
  role_title: string | null;
  required_skills: string[];
  nice_to_have_skills: string[];
  seniority_levels: string[];
  min_years_experience: number | null;
  max_years_experience: number | null;
  location_display: string | null;
  remote_allowed: boolean;
  parse_source: string;
}

export interface MatchRequest {
  jd_text: string;
  top_k: number;
  allow_relaxation: boolean;
  provider: ProviderName;
  heuristic_only: boolean;
}

export interface MatchResponse {
  parsed_jd: ParsedJobSummary;
  applied_stage: string;
  relaxed_fields: string[];
  explanation_source: string;
  evaluations: CandidateEvaluation[];
  warnings: string[];
  latency_ms: number;
  in_scope?: boolean;
  scope_message?: string | null;
  capabilities?: string[];
}

export interface CandidateSummary {
  candidate_id: string;
  candidate_name: string | null;
  source_file: string | null;
  email: string | null;
  location_display: string | null;
  seniority_level: string;
  years_experience: number | null;
  has_years_experience: boolean;
  skills: string[];
  skills_display: string[];
  extraction_source: string | null;
  chunk_count: number;
  has_resume_file?: boolean;
}

export interface CandidatesListResponse {
  total_candidates: number;
  total_chunks: number;
  candidates: CandidateSummary[];
}

export interface IngestResult {
  source_file: string;
  status: string;
  candidate_id: string | null;
  candidate_id_basis: string | null;
  extraction_source: string | null;
  chunk_count: number;
  dropped_sections: string[];
  warnings: string[];
  reason: string | null;
  error: string | null;
  resume_stored?: boolean;
}

export interface ResumeDownloadResponse {
  candidate_id: string;
  source_file: string;
  mime_type: string | null;
  download_url: string;
  expires_in: number;
}

export interface ResumePreviewResponse {
  candidate_id: string;
  candidate_name: string | null;
  source_file: string | null;
  mime_type: string | null;
  size_bytes: number | null;
  text: string;
  source: "supabase" | "vectorstore_chunks" | string;
}

export interface ResumeOriginalPreviewResponse {
  candidate_id: string;
  source_file: string | null;
  mime_type: string | null;
  size_bytes: number | null;
  render_mode: "pdf_images" | "html" | "text" | string;
  pages: string[];
  html: string | null;
  text: string | null;
  page_count: number;
  truncated: boolean;
}
