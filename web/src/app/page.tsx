"use client";

import { useCallback, useEffect, useState } from "react";
import { Activity, Users } from "lucide-react";
import { CandidatePool } from "@/components/CandidatePool";
import { MatchWorkspace } from "@/components/MatchWorkspace";
import { getReady } from "@/lib/api";
import type { ReadyResponse } from "@/lib/types";

type Tab = "match" | "candidates";

export default function HomePage() {
  const [tab, setTab] = useState<Tab>("match");
  const [ready, setReady] = useState<ReadyResponse | null>(null);
  const [readyError, setReadyError] = useState<boolean>(false);

  const fetchReadyStatus = useCallback(async (): Promise<{
    info: ReadyResponse | null;
    error: boolean;
  }> => {
    try {
      const info = await getReady();
      return { info, error: info.status !== "ready" };
    } catch {
      return { info: null, error: true };
    }
  }, []);

  const checkReady = useCallback(async () => {
    const result = await fetchReadyStatus();
    setReady(result.info);
    setReadyError(result.error);
  }, [fetchReadyStatus]);

  useEffect(() => {
    let cancelled = false;

    void fetchReadyStatus().then((result) => {
      if (!cancelled) {
        setReady(result.info);
        setReadyError(result.error);
      }
    });

    return () => {
      cancelled = true;
    };
  }, [fetchReadyStatus]);

  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
      <header className="mb-6 flex flex-wrap items-end justify-between gap-4 border-b border-zinc-800 pb-5">
        <div>
          <div className="font-mono text-[11px] font-semibold uppercase tracking-[0.2em] text-zinc-400">
            TalentPro · Hybrid RAG
          </div>
          <h1 className="mt-1 text-2xl font-bold tracking-tight text-zinc-50 sm:text-3xl">
            Grounded Resume Matching
          </h1>
          <p className="mt-1 text-sm text-zinc-300">
            Dense + sparse retrieval over Zilliz Cloud, progressive filter
            relaxation, and verbatim chunk citations.
          </p>
        </div>

        <button
          type="button"
          onClick={() => void checkReady()}
          className="inline-flex items-center gap-2 rounded-full border border-zinc-700 bg-zinc-900 px-3 py-1.5 font-mono text-xs text-zinc-200 transition-colors hover:border-zinc-500 hover:text-white"
        >
          <span
            className={`h-2 w-2 rounded-full ${
              ready && !readyError
                ? "bg-emerald-400"
                : readyError
                  ? "bg-rose-400"
                  : "bg-amber-400"
            }`}
          />
          {ready && !readyError
            ? `${ready.indexed_chunks} chunks · ${ready.collection}`
            : readyError
              ? "API offline"
              : "Connecting..."}
        </button>
      </header>

      <nav
        aria-label="Workspace navigation"
        className="mb-6 inline-flex flex-wrap gap-1 rounded-lg border border-zinc-800 bg-zinc-900 p-1"
      >
        <button
          type="button"
          onClick={() => setTab("match")}
          aria-pressed={tab === "match"}
          className={`inline-flex items-center gap-2 rounded-md px-4 py-2 text-sm font-medium transition-colors ${
            tab === "match"
              ? "bg-zinc-100 text-zinc-950 shadow-sm"
              : "bg-transparent text-zinc-300 hover:bg-zinc-800 hover:text-white"
          }`}
        >
          <Activity className="h-4 w-4" />
          Match Workspace
        </button>
        <button
          type="button"
          onClick={() => setTab("candidates")}
          aria-pressed={tab === "candidates"}
          className={`inline-flex items-center gap-2 rounded-md px-4 py-2 text-sm font-medium transition-colors ${
            tab === "candidates"
              ? "bg-zinc-100 text-zinc-950 shadow-sm"
              : "bg-transparent text-zinc-300 hover:bg-zinc-800 hover:text-white"
          }`}
        >
          <Users className="h-4 w-4" />
          Candidate Pool
        </button>
      </nav>

      <main>
        {tab === "match" ? (
          <MatchWorkspace />
        ) : (
          <CandidatePool onPoolChanged={() => void checkReady()} />
        )}
      </main>
    </div>
  );
}
