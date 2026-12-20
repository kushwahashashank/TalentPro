"use client";

import { ChevronRight } from "lucide-react";

const LADDER_STAGES: { key: string; label: string }[] = [
  { key: "strict", label: "strict" },
  { key: "relaxed_location", label: "location" },
  { key: "relaxed_seniority", label: "seniority" },
  { key: "relaxed_years_include_unknown", label: "years (incl. unknown)" },
  { key: "relaxed_years", label: "years" },
  { key: "relaxed_skills_any", label: "skills (any)" },
  { key: "unfiltered_hybrid", label: "unfiltered hybrid" },
];

interface FilterLadderProps {
  appliedStage: string;
  relaxedFields: string[];
}

export function FilterLadder({
  appliedStage,
  relaxedFields,
}: FilterLadderProps) {
  const activeIdx = LADDER_STAGES.findIndex((s) => s.key === appliedStage);

  return (
    <div className="rounded-lg border border-zinc-800 bg-zinc-900 p-4">
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <span className="font-mono text-[11px] font-medium uppercase tracking-wider text-zinc-400">
          Retrieval Filter Ladder
        </span>
        {relaxedFields.length > 0 ? (
          <span className="rounded-full border border-amber-500/40 bg-amber-500/15 px-2.5 py-0.5 font-mono text-[11px] font-medium text-amber-300">
            relaxed: {relaxedFields.join(", ")}
          </span>
        ) : (
          <span className="rounded-full border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-0.5 font-mono text-[11px] font-medium text-emerald-300">
            matched at strict stage
          </span>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-1">
        {LADDER_STAGES.map((stage, idx) => {
          const isCurrent = stage.key === appliedStage;
          const isPassed = activeIdx !== -1 && idx < activeIdx;

          const pillClass = isCurrent
            ? stage.key === "strict"
              ? "border-zinc-100 bg-zinc-100 font-semibold text-zinc-950"
              : "border-amber-400 bg-amber-500/20 font-semibold text-amber-200"
            : isPassed
              ? "border-zinc-800 bg-zinc-950/60 text-zinc-400 line-through"
              : "border-zinc-800 bg-zinc-950 text-zinc-400";

          return (
            <div key={stage.key} className="flex items-center gap-1">
              <span
                className={`rounded border px-2 py-0.5 font-mono text-[11px] transition-colors ${pillClass}`}
              >
                {stage.label}
              </span>
              {idx < LADDER_STAGES.length - 1 && (
                <ChevronRight className="h-3 w-3 text-zinc-600" />
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
