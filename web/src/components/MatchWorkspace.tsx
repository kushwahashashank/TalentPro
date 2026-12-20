"use client";

import { useState } from "react";
import {
  AlertCircle,
  ChevronDown,
  ChevronUp,
  Code2,
  Loader2,
  Quote,
  Search,
} from "lucide-react";
import { matchCandidates } from "@/lib/api";
import { SAMPLE_JDS } from "@/lib/samples";
import type {
  CandidateEvaluation,
  EvidenceCitation,
  MatchResponse,
  ProviderName,
} from "@/lib/types";
import { CandidateCard } from "./CandidateCard";
import { FilterLadder } from "./FilterLadder";

interface ActiveCitation {
  candidateName: string;
  sourceFile: string | null;
  citation: EvidenceCitation;
}

export function MatchWorkspace() {
  const [jdText, setJdText] = useState<string>(SAMPLE_JDS[0].text);
  const [provider, setProvider] = useState<ProviderName>("groq");
  const [topK, setTopK] = useState<number>(5);
  const [heuristicOnly, setHeuristicOnly] = useState<boolean>(false);
  const [allowRelaxation, setAllowRelaxation] = useState<boolean>(true);

  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<MatchResponse | null>(null);
  const [activeCite, setActiveCite] = useState<ActiveCitation | null>(null);
  const [showRawJson, setShowRawJson] = useState<boolean>(false);

  async function handleRunMatch() {
    if (jdText.trim().length < 2) return;
    setLoading(true);
    setError(null);
    try {
      const data = await matchCandidates({
        jd_text: jdText,
        top_k: topK,
        allow_relaxation: allowRelaxation,
        provider,
        heuristic_only: heuristicOnly,
      });
      setResult(data);
      const firstEv = data.evaluations[0];
      const firstCite = firstEv?.evidence[0];
      setActiveCite(
        firstEv && firstCite
          ? {
              candidateName:
                firstEv.candidate_name ||
                firstEv.source_file ||
                firstEv.candidate_id.slice(0, 8),
              sourceFile: firstEv.source_file,
              citation: firstCite,
            }
          : null,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run match.");
    } finally {
      setLoading(false);
    }
  }

  function handleSelectCitation(
    ev: CandidateEvaluation,
    citation: EvidenceCitation,
  ) {
    setActiveCite({
      candidateName:
        ev.candidate_name || ev.source_file || ev.candidate_id.slice(0, 8),
      sourceFile: ev.source_file,
      citation,
    });
  }

  return (
    <div className="space-y-6">
      {/* JD composer */}
      <section className="rounded-lg border border-zinc-800 bg-zinc-900 p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <label
            htmlFor="jd-input"
            className="font-mono text-[11px] font-semibold uppercase tracking-wider text-zinc-400"
          >
            Job Description
          </label>
          <div className="flex flex-wrap gap-1.5">
            {SAMPLE_JDS.map((sample) => (
              <button
                key={sample.label}
                type="button"
                onClick={() => setJdText(sample.text)}
                className="rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-xs text-zinc-200 transition-colors hover:border-zinc-400 hover:text-white"
              >
                <span>{sample.label}</span>
                <span className="ml-1.5 font-mono text-[10px] text-zinc-400">
                  {sample.tag}
                </span>
              </button>
            ))}
          </div>
        </div>

        <textarea
          id="jd-input"
          value={jdText}
          onChange={(e) => setJdText(e.target.value)}
          rows={6}
          placeholder="Paste a job description here..."
          className="w-full rounded-md border border-zinc-700 bg-zinc-950 p-3 font-mono text-xs leading-relaxed text-zinc-100 placeholder:text-zinc-500 outline-none transition-colors focus:border-zinc-300"
        />

        <div className="mt-4 flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-4 text-xs text-zinc-200">
            <label className="flex items-center gap-2">
              <span className="font-mono text-[11px] text-zinc-400">
                Provider
              </span>
              <select
                value={provider}
                onChange={(e) => setProvider(e.target.value as ProviderName)}
                disabled={heuristicOnly}
                className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-xs text-zinc-100 outline-none focus:border-zinc-300 disabled:opacity-50"
              >
                <option value="groq" className="bg-zinc-950 text-zinc-100">
                  groq
                </option>
                <option value="gemini" className="bg-zinc-950 text-zinc-100">
                  gemini
                </option>
                <option value="ollama" className="bg-zinc-950 text-zinc-100">
                  ollama
                </option>
                <option value="heuristic" className="bg-zinc-950 text-zinc-100">
                  heuristic
                </option>
              </select>
            </label>

            <label className="flex items-center gap-2">
              <span className="font-mono text-[11px] text-zinc-400">Top K</span>
              <input
                type="number"
                min={1}
                max={20}
                value={topK}
                onChange={(e) =>
                  setTopK(
                    Math.max(1, Math.min(20, Number(e.target.value) || 5)),
                  )
                }
                className="w-16 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-xs text-zinc-100 outline-none focus:border-zinc-300"
              />
            </label>

            <label className="flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={allowRelaxation}
                onChange={(e) => setAllowRelaxation(e.target.checked)}
                className="accent-zinc-100"
              />
              <span>Progressive relaxation</span>
            </label>

            <label className="flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={heuristicOnly}
                onChange={(e) => setHeuristicOnly(e.target.checked)}
                className="accent-zinc-100"
              />
              <span>Heuristic only (fast)</span>
            </label>
          </div>

          <button
            type="button"
            onClick={handleRunMatch}
            disabled={loading || jdText.trim().length < 2}
            className="inline-flex items-center gap-2 rounded-md bg-zinc-100 px-4 py-2 text-sm font-medium text-zinc-950 transition-colors hover:bg-white disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Matching...
              </>
            ) : (
              <>
                <Search className="h-4 w-4" />
                Run Hybrid Match
              </>
            )}
          </button>
        </div>
      </section>

      {error && (
        <div className="flex items-start gap-2 rounded-lg border border-rose-500/40 bg-rose-500/15 px-4 py-3 text-sm text-rose-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {loading && (
        <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_360px]">
          <div className="space-y-4">
            {[0, 1].map((idx) => (
              <div
                key={idx}
                className="h-44 animate-pulse rounded-lg border border-zinc-800 bg-zinc-900"
              />
            ))}
          </div>
          <div className="h-64 animate-pulse rounded-lg border border-zinc-800 bg-zinc-900" />
        </div>
      )}

      {!loading && result && result.in_scope === false && (
        <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 p-5 text-sm text-amber-100">
          <div className="flex items-start gap-2.5">
            <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-amber-300" />
            <div className="space-y-3">
              <div>
                <h3 className="font-semibold text-amber-200">
                  Outside Project Scope
                </h3>
                <p className="mt-1 text-zinc-200">
                  {result.scope_message ||
                    "This request is outside the scope of TalentPro."}
                </p>
              </div>
              {result.capabilities && result.capabilities.length > 0 && (
                <div>
                  <div className="font-mono text-[11px] uppercase tracking-wider text-amber-300">
                    What TalentPro Can Do
                  </div>
                  <ul className="mt-1.5 list-disc space-y-1 pl-5 text-xs text-zinc-200">
                    {result.capabilities.map((cap, idx) => (
                      <li key={idx}>{cap}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {!loading && result && result.in_scope !== false && (
        <div className="space-y-5">
          {/* Telemetry strip */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="rounded-lg border border-zinc-800 bg-zinc-900 px-4 py-3">
              <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                Role
              </div>
              <div className="mt-1 truncate text-sm font-semibold text-zinc-50">
                {result.parsed_jd.role_title || "Untitled"}
              </div>
            </div>
            <div className="rounded-lg border border-zinc-800 bg-zinc-900 px-4 py-3">
              <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                Latency
              </div>
              <div className="mt-1 font-mono text-sm font-semibold text-zinc-50">
                {result.latency_ms.toFixed(0)} ms
              </div>
            </div>
            <div className="rounded-lg border border-zinc-800 bg-zinc-900 px-4 py-3">
              <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                Parse / Explain
              </div>
              <div className="mt-1 font-mono text-xs font-semibold text-zinc-50">
                {result.parsed_jd.parse_source} / {result.explanation_source}
              </div>
            </div>
            <div className="rounded-lg border border-zinc-800 bg-zinc-900 px-4 py-3">
              <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                Matches Returned
              </div>
              <div className="mt-1 font-mono text-sm font-semibold text-zinc-50">
                {result.evaluations.length}
              </div>
            </div>
          </div>

          <FilterLadder
            appliedStage={result.applied_stage}
            relaxedFields={result.relaxed_fields}
          />

          {result.warnings.length > 0 && (
            <div className="space-y-1.5 rounded-lg border border-amber-500/40 bg-amber-500/15 px-4 py-3 text-xs text-amber-200">
              {result.warnings.map((w, idx) => (
                <p key={idx}>{w}</p>
              ))}
            </div>
          )}

          {/* Split-pane ranking + citation inspector */}
          <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_360px]">
            <div className="space-y-4">
              {result.evaluations.length === 0 ? (
                <div className="rounded-lg border border-dashed border-zinc-700 bg-zinc-900 p-8 text-center text-sm text-zinc-300">
                  No candidates matched the active filter criteria.
                </div>
              ) : (
                result.evaluations.map((ev, idx) => (
                  <CandidateCard
                    key={ev.candidate_id}
                    rank={idx + 1}
                    evaluation={ev}
                    selectedChunkId={activeCite?.citation.chunk_id ?? null}
                    onSelectCitation={handleSelectCitation}
                  />
                ))
              )}
            </div>

            <aside className="space-y-4 lg:sticky lg:top-6">
              <div className="rounded-lg border border-zinc-600 bg-zinc-900 p-4">
                <div className="mb-3 flex items-center gap-2 font-mono text-[11px] font-semibold uppercase tracking-wider text-zinc-100">
                  <Quote className="h-3.5 w-3.5" />
                  Citation Inspector
                </div>

                {activeCite ? (
                  <div className="space-y-3">
                    <div>
                      <div className="text-sm font-semibold text-zinc-50">
                        {activeCite.candidateName}
                      </div>
                      <div className="font-mono text-[11px] text-zinc-400">
                        {activeCite.citation.section_type} ·{" "}
                        {activeCite.citation.chunk_id}
                      </div>
                    </div>

                    <blockquote className="border-l-2 border-zinc-200 bg-zinc-950 py-2.5 pl-3 pr-2 text-xs leading-relaxed text-zinc-100">
                      &ldquo;{activeCite.citation.quote}&rdquo;
                    </blockquote>

                    {activeCite.citation.relevance && (
                      <p className="text-xs leading-relaxed text-zinc-300">
                        <span className="font-medium text-zinc-50">
                          Why it matched:
                        </span>{" "}
                        {activeCite.citation.relevance}
                      </p>
                    )}

                    {activeCite.sourceFile && (
                      <div className="border-t border-zinc-800 pt-2 font-mono text-[10px] text-zinc-400">
                        source: {activeCite.sourceFile}
                      </div>
                    )}
                  </div>
                ) : (
                  <p className="text-xs text-zinc-400">
                    Click any citation chip on a candidate card to inspect the
                    exact chunk excerpt here.
                  </p>
                )}
              </div>

              <div className="rounded-lg border border-zinc-800 bg-zinc-900 p-4">
                <div className="mb-2.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                  Parsed JD Constraints
                </div>
                <dl className="space-y-2 text-xs">
                  <div>
                    <dt className="font-mono text-[10px] uppercase text-zinc-400">
                      Required skills
                    </dt>
                    <dd className="mt-1 flex flex-wrap gap-1">
                      {result.parsed_jd.required_skills.length > 0 ? (
                        result.parsed_jd.required_skills.map((s) => (
                          <span
                            key={s}
                            className="rounded border border-zinc-700 bg-zinc-950 px-1.5 py-0.5 font-mono text-[11px] text-zinc-200"
                          >
                            {s}
                          </span>
                        ))
                      ) : (
                        <span className="text-zinc-400">None parsed</span>
                      )}
                    </dd>
                  </div>
                  <div className="grid grid-cols-2 gap-2 pt-1">
                    <div>
                      <dt className="font-mono text-[10px] uppercase text-zinc-400">
                        Min years
                      </dt>
                      <dd className="mt-0.5 font-mono text-zinc-200">
                        {result.parsed_jd.min_years_experience ?? "Any"}
                      </dd>
                    </div>
                    <div>
                      <dt className="font-mono text-[10px] uppercase text-zinc-400">
                        Remote allowed
                      </dt>
                      <dd className="mt-0.5 font-mono text-zinc-200">
                        {String(result.parsed_jd.remote_allowed)}
                      </dd>
                    </div>
                  </div>
                  <div>
                    <dt className="font-mono text-[10px] uppercase text-zinc-400">
                      Location
                    </dt>
                    <dd className="mt-0.5 text-zinc-200">
                      {result.parsed_jd.location_display || "Not specified"}
                    </dd>
                  </div>
                </dl>
              </div>
            </aside>
          </div>

          {/* Raw API response drawer */}
          <div className="rounded-lg border border-zinc-800 bg-zinc-900">
            <button
              type="button"
              onClick={() => setShowRawJson((prev) => !prev)}
              className="flex w-full items-center justify-between px-4 py-3 text-left font-mono text-xs text-zinc-300 hover:text-white"
            >
              <span className="inline-flex items-center gap-2">
                <Code2 className="h-3.5 w-3.5" />
                Inspect raw /match JSON response
              </span>
              {showRawJson ? (
                <ChevronUp className="h-4 w-4" />
              ) : (
                <ChevronDown className="h-4 w-4" />
              )}
            </button>
            {showRawJson && (
              <pre className="max-h-96 overflow-auto border-t border-zinc-800 bg-black p-4 font-mono text-[11px] leading-relaxed text-zinc-100">
                {JSON.stringify(result, null, 2)}
              </pre>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
