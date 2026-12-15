import React, { useEffect, useState } from "react";
import { ArrowLeftRight, Pause, Play, RotateCcw, SkipForward } from "lucide-react";
import { apiRequest } from "../../lib/api";
import { useMatchTimer } from "../../hooks/useMatchTimer";
import type { MatchStateSnapshot } from "../../types/api";

interface MatchHeroPanelProps {
  state: MatchStateSnapshot;
  onStateChange: (s: MatchStateSnapshot) => void;
  onNotify: (msg: string, isError?: boolean) => void;
}

export const MatchHeroPanel: React.FC<MatchHeroPanelProps> = ({ state, onStateChange, onNotify }) => {
  const computed = useMatchTimer(state.timer, false);
  const [confirmReset, setConfirmReset] = useState(false);
  const [customMinutes, setCustomMinutes] = useState(() => String(Math.floor((state.timer.duration || 150) / 60)));
  const [customSeconds, setCustomSeconds] = useState(() => String((state.timer.duration || 150) % 60).padStart(2, "0"));

  useEffect(() => {
    setCustomMinutes(String(Math.floor((state.timer.duration || 150) / 60)));
    setCustomSeconds(String((state.timer.duration || 150) % 60).padStart(2, "0"));
  }, [state.timer.duration]);

  useEffect(() => {
    if (!confirmReset) return;
    const id = window.setTimeout(() => setConfirmReset(false), 3000);
    return () => window.clearTimeout(id);
  }, [confirmReset]);

  const runAction = async (fn: () => Promise<MatchStateSnapshot>) => {
    try {
      const next = await fn();
      onStateChange(next);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Action failed", true);
    }
  };

  const handleReset = () => {
    if (computed.isRunning && !confirmReset) {
      setConfirmReset(true);
      return;
    }
    setConfirmReset(false);
    runAction(() => apiRequest<MatchStateSnapshot>("/api/timer/reset", { method: "POST" }));
  };

  const applyCustomDuration = () => {
    const mins = Math.max(0, parseInt(customMinutes || "0", 10) || 0);
    const secs = Math.max(0, Math.min(59, parseInt(customSeconds || "0", 10) || 0));
    const total = Math.max(10, Math.min(900, mins * 60 + secs));
    runAction(() =>
      apiRequest<MatchStateSnapshot>("/api/timer/settings", {
        method: "POST",
        body: JSON.stringify({ duration: total })
      })
    );
  };

  const isTimerActive = state.timer.status === "running" || state.timer.status === "paused";

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
      <div className="grid grid-cols-1 items-center gap-4 lg:grid-cols-12">
        {/* Live Matchup Banner */}
        <div className="flex flex-col gap-2 lg:col-span-5">
          <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
            <span>Active Matchup</span>
            {state.branding.round_label && (
              <span className="rounded bg-amber-500/15 px-2 py-0.5 text-[11px] font-bold text-amber-600 dark:text-amber-300">
                {state.branding.round_label}
              </span>
            )}
          </div>
          <div className="flex items-center gap-2">
            <div className="flex-1 rounded-xl border border-red-500/30 bg-red-500/10 px-3 py-2.5">
              <div className="text-[10px] font-bold uppercase tracking-wider text-red-600 dark:text-red-400">
                Red Table
              </div>
              <div className="truncate text-base font-bold text-slate-900 dark:text-white">
                {state.teams.red}
              </div>
            </div>

            <button
              type="button"
              onClick={() => runAction(() => apiRequest<MatchStateSnapshot>("/api/teams/swap", { method: "POST" }))}
              title="Swap Red and Blue teams"
              className="rounded-lg border border-slate-200 bg-slate-50 p-2 text-slate-600 transition hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700"
            >
              <ArrowLeftRight className="h-4 w-4" />
            </button>

            <div className="flex-1 rounded-xl border border-blue-500/30 bg-blue-500/10 px-3 py-2.5">
              <div className="text-[10px] font-bold uppercase tracking-wider text-blue-600 dark:text-blue-400">
                Blue Table
              </div>
              <div className="truncate text-base font-bold text-slate-900 dark:text-white">
                {state.teams.blue}
              </div>
            </div>
          </div>
        </div>

        {/* Digital Timer Display + Primary Controls */}
        <div className="flex flex-wrap items-center justify-center gap-4 lg:col-span-4">
          <div className="flex flex-col items-center rounded-xl bg-slate-950 px-5 py-2 text-white shadow-inner">
            <span className="text-[10px] font-bold uppercase tracking-widest text-slate-400">
              {state.timer.status === "idle"
                ? "Ready"
                : state.timer.status === "paused"
                ? "Paused"
                : state.timer.status === "finished"
                ? "Match Complete"
                : computed.phase === "pre"
                ? "Pre-Countdown"
                : "Match Live"}
            </span>
            <span
              className={`font-digital text-5xl leading-none tracking-wider ${
                computed.isWarningRed ? "text-red-400" : "text-white"
              }`}
            >
              {computed.minutes}:{String(computed.seconds).padStart(2, "0")}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {state.timer.status === "running" ? (
              <button
                type="button"
                onClick={() => runAction(() => apiRequest<MatchStateSnapshot>("/api/timer/pause", { method: "POST" }))}
                className="inline-flex items-center gap-1.5 rounded-xl bg-amber-500 px-4 py-2.5 text-sm font-bold text-slate-950 shadow transition hover:bg-amber-400"
              >
                <Pause className="h-4 w-4" />
                Pause
              </button>
            ) : state.timer.status === "paused" ? (
              <button
                type="button"
                onClick={() => runAction(() => apiRequest<MatchStateSnapshot>("/api/timer/resume", { method: "POST" }))}
                className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-500 px-4 py-2.5 text-sm font-bold text-slate-950 shadow transition hover:bg-emerald-400"
              >
                <Play className="h-4 w-4" />
                Resume
              </button>
            ) : (
              <button
                type="button"
                onClick={() =>
                  runAction(() =>
                    apiRequest<MatchStateSnapshot>("/api/timer/start", {
                      method: "POST",
                      body: JSON.stringify({ preCountEnabled: state.timer.preCountEnabled })
                    })
                  )
                }
                className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-500 px-4 py-2.5 text-sm font-bold text-slate-950 shadow transition hover:bg-emerald-400"
              >
                <Play className="h-4 w-4" />
                Start Match
              </button>
            )}

            <button
              type="button"
              onClick={handleReset}
              className={`inline-flex items-center gap-1.5 rounded-xl border px-3.5 py-2.5 text-sm font-semibold transition ${
                confirmReset
                  ? "border-rose-500 bg-rose-600 text-white"
                  : "border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
              }`}
            >
              <RotateCcw className="h-4 w-4" />
              {confirmReset ? "Confirm Reset" : "Reset"}
            </button>

            <button
              type="button"
              disabled={state.matchQueue.length === 0}
              onClick={() =>
                runAction(async () => {
                  const res = await apiRequest<MatchStateSnapshot>("/api/matches/next", { method: "POST" });
                  onNotify("Loaded next match from queue");
                  return res;
                })
              }
              title="Advance to next match in queue"
              className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-500/30 bg-indigo-500/10 px-3.5 py-2.5 text-sm font-semibold text-indigo-700 transition hover:bg-indigo-500/20 disabled:cursor-not-allowed disabled:opacity-40 dark:text-indigo-300"
            >
              <SkipForward className="h-4 w-4" />
              Next Match
            </button>
          </div>
        </div>

        {/* Fine Adjustments, Duration Presets & Pre-Count */}
        <div className="flex flex-wrap items-center justify-end gap-2 lg:col-span-3">
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() =>
                runAction(() =>
                  apiRequest<MatchStateSnapshot>("/api/timer/adjust", {
                    method: "POST",
                    body: JSON.stringify({ deltaSeconds: -10 })
                  })
                )
              }
              className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-bold text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              -10s
            </button>
            <button
              type="button"
              onClick={() =>
                runAction(() =>
                  apiRequest<MatchStateSnapshot>("/api/timer/adjust", {
                    method: "POST",
                    body: JSON.stringify({ deltaSeconds: 10 })
                  })
                )
              }
              className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-bold text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              +10s
            </button>
          </div>

          <label className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200">
            <input
              type="checkbox"
              disabled={isTimerActive}
              checked={state.timer.preCountEnabled}
              onChange={(e) =>
                runAction(() =>
                  apiRequest<MatchStateSnapshot>("/api/timer/settings", {
                    method: "POST",
                    body: JSON.stringify({ preCountEnabled: e.target.checked })
                  })
                )
              }
              className="accent-amber-500"
            />
            10s Pre-Count
          </label>

          <div className="flex items-center gap-1 text-xs">
            <button
              type="button"
              disabled={isTimerActive}
              onClick={() =>
                runAction(() =>
                  apiRequest<MatchStateSnapshot>("/api/timer/settings", {
                    method: "POST",
                    body: JSON.stringify({ duration: 150 })
                  })
                )
              }
              className="rounded-md bg-slate-100 px-2 py-1 font-semibold text-slate-700 hover:bg-slate-200 disabled:opacity-40 dark:bg-slate-800 dark:text-slate-200"
            >
              2:30
            </button>
            <input
              type="number"
              min={0}
              max={15}
              disabled={isTimerActive}
              value={customMinutes}
              onChange={(e) => setCustomMinutes(e.target.value)}
              className="w-10 rounded border border-slate-200 bg-white px-1.5 py-1 text-center text-xs dark:border-slate-700 dark:bg-slate-800"
            />
            <span>:</span>
            <input
              type="number"
              min={0}
              max={59}
              disabled={isTimerActive}
              value={customSeconds}
              onChange={(e) => setCustomSeconds(e.target.value)}
              className="w-11 rounded border border-slate-200 bg-white px-1.5 py-1 text-center text-xs dark:border-slate-700 dark:bg-slate-800"
            />
            <button
              type="button"
              disabled={isTimerActive}
              onClick={applyCustomDuration}
              className="rounded-md bg-slate-800 px-2 py-1 font-semibold text-white hover:bg-slate-700 disabled:opacity-40 dark:bg-slate-700"
            >
              Set
            </button>
          </div>
        </div>
      </div>
    </section>
  );
};
