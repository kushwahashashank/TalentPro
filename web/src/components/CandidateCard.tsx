"use client";

import { useState } from "react";
import { Check, Clock, FileText, MapPin, Plus, Quote, X } from "lucide-react";
import { getCandidateResumeLink } from "@/lib/api";
import type { CandidateEvaluation, EvidenceCitation } from "@/lib/types";

const VERDICT_STYLES: Record<string, string> = {
  strong_fit: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
  good_fit: "border-zinc-100 bg-zinc-100 text-zinc-950",
  partial_fit: "border-amber-500/40 bg-amber-500/15 text-amber-300",
  weak_fit: "border-rose-500/40 bg-rose-500/15 text-rose-300",
};

interface CandidateCardProps {
  rank: number;
  evaluation: CandidateEvaluation;
  selectedChunkId: string | null;
  onSelectCitation: (
    evaluation: CandidateEvaluation,
    citation: EvidenceCitation,
  ) => void;
}

export function CandidateCard({
  rank,
  evaluation: ev,
  selectedChunkId,
  onSelectCitation,
}: CandidateCardProps) {
  const displayName =
    ev.candidate_name || ev.source_file || ev.candidate_id.slice(0, 8);
  const verdictStyle =
    VERDICT_STYLES[ev.verdict] || "border-zinc-600 bg-zinc-800 text-zinc-200";

  const [openingResume, setOpeningResume] = useState(false);

  async function handleOpenResume() {
    setOpeningResume(true);
    const popup = window.open("about:blank", "_blank");
    if (popup) popup.opener = null;
    try {
      const res = await getCandidateResumeLink(ev.candidate_id);
      if (popup) {
        popup.location.href = res.download_url;
      } else {
        window.open(res.download_url, "_blank", "noopener,noreferrer");
      }
    } catch {
      popup?.close();
    } finally {
      setOpeningResume(false);
    }
  }

  return (
    <article className="rounded-lg border border-zinc-800 bg-zinc-900 p-5 transition-colors hover:border-zinc-600">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-mono text-xs text-zinc-400">
              #{String(rank).padStart(2, "0")}
            </span>
            <h3 className="truncate text-lg font-semibold tracking-tight text-zinc-50">
              {displayName}
            </h3>
            <span
              className={`rounded-full border px-2.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wide ${verdictStyle}`}
            >
              {ev.verdict.replace("_", " ")}
            </span>
          </div>

          <div className="mt-1.5 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-zinc-300">
            <span className="capitalize">{ev.seniority_level}</span>
            <span className="inline-flex items-center gap-1">
              <Clock className="h-3.5 w-3.5 text-zinc-400" />
              {ev.years_experience !== null
                ? `${ev.years_experience.toFixed(1)} yrs`
                : "Years unconfirmed"}
            </span>
            <span className="inline-flex items-center gap-1">
              <MapPin className="h-3.5 w-3.5 text-zinc-400" />
              {ev.location_display || "Location unknown"}
            </span>
            <span className="font-mono text-[11px] text-zinc-400">
              {ev.explanation_source}
            </span>
            {ev.has_resume_file && (
              <button
                type="button"
                onClick={() => void handleOpenResume()}
                disabled={openingResume}
                className="inline-flex items-center gap-1 rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 font-mono text-[11px] text-zinc-200 transition-colors hover:border-zinc-400 hover:text-white disabled:opacity-50"
              >
                <FileText className="h-3 w-3" />
                {openingResume ? "Opening..." : "View Resume"}
              </button>
            )}
          </div>
        </div>

        <div className="flex shrink-0 items-baseline gap-3 rounded-md border border-zinc-700 bg-zinc-950 px-3.5 py-2 text-right">
          <div>
            <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
              LLM Fit
            </div>
            <div className="font-mono text-2xl font-bold leading-none text-zinc-50">
              {ev.fit_score}
            </div>
          </div>
          <div className="h-7 w-px bg-zinc-800" />
          <div>
            <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
              Det. Score
            </div>
            <div className="font-mono text-sm font-semibold text-zinc-200">
              {ev.match_score.toFixed(2)}
            </div>
          </div>
        </div>
      </div>

      {/* Skill overlap chips */}
      {(ev.matched_required.length > 0 ||
        ev.missing_required.length > 0 ||
        ev.matched_nice_to_have.length > 0) && (
        <div className="mt-4 flex flex-wrap gap-1.5">
          {ev.matched_required.map((skill) => (
            <span
              key={`m-${skill}`}
              className="inline-flex items-center gap-1 rounded border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 font-mono text-[11px] text-emerald-300"
            >
              <Check className="h-3 w-3" />
              {skill}
            </span>
          ))}
          {ev.missing_required.map((skill) => (
            <span
              key={`x-${skill}`}
              className="inline-flex items-center gap-1 rounded border border-rose-500/40 bg-rose-500/15 px-2 py-0.5 font-mono text-[11px] text-rose-300"
            >
              <X className="h-3 w-3" />
              {skill}
            </span>
          ))}
          {ev.matched_nice_to_have.map((skill) => (
            <span
              key={`n-${skill}`}
              className="inline-flex items-center gap-1 rounded border border-zinc-700 bg-zinc-800 px-2 py-0.5 font-mono text-[11px] text-zinc-200"
            >
              <Plus className="h-3 w-3" />
              {skill}
            </span>
          ))}
        </div>
      )}

      <p className="mt-4 text-sm leading-relaxed text-zinc-200">{ev.summary}</p>

      {(ev.strengths.length > 0 || ev.gaps.length > 0) && (
        <div className="mt-4 grid gap-4 border-t border-zinc-800 pt-4 sm:grid-cols-2">
          <div>
            <div className="mb-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
              Strengths
            </div>
            <ul className="space-y-1 text-xs leading-relaxed text-zinc-200">
              {ev.strengths.map((item, idx) => (
                <li key={idx} className="flex gap-2">
                  <span className="text-emerald-400">+</span>
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          </div>
          <div>
            <div className="mb-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
              Gaps &amp; Trade-offs
            </div>
            {ev.gaps.length > 0 ? (
              <ul className="space-y-1 text-xs leading-relaxed text-zinc-200">
                {ev.gaps.map((item, idx) => (
                  <li key={idx} className="flex gap-2">
                    <span className="text-amber-400">-</span>
                    <span>{item}</span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="text-xs text-zinc-400">No gaps flagged.</p>
            )}
          </div>
        </div>
      )}

      {/* Clickable citation selectors */}
      {ev.evidence.length > 0 && (
        <div className="mt-4 border-t border-zinc-800 pt-3">
          <div className="mb-2 font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
            Verified Citations ({ev.evidence.length}) — click to inspect
          </div>
          <div className="flex flex-wrap gap-1.5">
            {ev.evidence.map((cite) => {
              const isSelected = selectedChunkId === cite.chunk_id;
              return (
                <button
                  key={cite.chunk_id}
                  type="button"
                  onClick={() => onSelectCitation(ev, cite)}
                  className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1 font-mono text-[11px] transition-colors ${
                    isSelected
                      ? "border-zinc-100 bg-zinc-100 text-zinc-950"
                      : "border-zinc-700 bg-zinc-950 text-zinc-200 hover:border-zinc-500 hover:bg-zinc-800"
                  }`}
                >
                  <Quote className="h-3 w-3" />
                  <span>{cite.section_type}</span>
                  <span
                    className={isSelected ? "text-zinc-600" : "text-zinc-400"}
                  >
                    {cite.chunk_id.slice(-6)}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </article>
  );
}
