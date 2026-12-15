import React from "react";
import { Activity, Cpu, ExternalLink, LogOut, Moon, Radio, Sun } from "lucide-react";
import type { TelemetrySnapshot } from "../../types/api";

interface TelemetryBarProps {
  telemetry: TelemetrySnapshot | null;
  wsConnected: boolean;
  dark: boolean;
  onToggleTheme: () => void;
  authDisabled: boolean;
  onLogout: () => void;
}

export const TelemetryBar: React.FC<TelemetryBarProps> = ({
  telemetry,
  wsConnected,
  dark,
  onToggleTheme,
  authDisabled,
  onLogout
}) => {
  const statusPill = (label: string, status: string, conf: number | null, accent: "red" | "blue") => {
    const color =
      accent === "red"
        ? "border-red-500/40 bg-red-500/10 text-red-600 dark:text-red-300"
        : "border-blue-500/40 bg-blue-500/10 text-blue-600 dark:text-blue-300";
    const dot =
      status === "tracking"
        ? "bg-emerald-500 animate-pulse"
        : status === "holding" || status === "focus"
        ? "bg-amber-500"
        : "bg-slate-400";
    return (
      <div className={`flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-semibold ${color}`}>
        <span className={`h-2 w-2 rounded-full ${dot}`} />
        <span>{label}:</span>
        <span className="uppercase">{status}</span>
        {conf !== null && <span className="opacity-80">({Math.round(conf * 100)}%)</span>}
      </div>
    );
  };

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/90 backdrop-blur dark:border-slate-800 dark:bg-slate-950/90">
      <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-3 px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2">
            <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-amber-500 to-orange-600 text-sm font-black text-white shadow-sm">
              RT
            </span>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-sm font-bold tracking-tight text-slate-900 dark:text-white">
                  RoboTracki v2 Studio
                </h1>
                <span
                  className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${
                    wsConnected
                      ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                      : "bg-rose-500/15 text-rose-700 dark:text-rose-300"
                  }`}
                >
                  <Radio className="h-3 w-3" />
                  {wsConnected ? "Live" : "Reconnecting"}
                </span>
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                FLL Vision Tracker & Broadcast Control
              </p>
            </div>
          </div>

          <div className="hidden h-6 w-px bg-slate-200 dark:bg-slate-800 lg:block" />

          {telemetry && (
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="inline-flex items-center gap-1.5 rounded-md bg-slate-100 px-2.5 py-1 font-medium text-slate-700 dark:bg-slate-800 dark:text-slate-200">
                <Cpu className="h-3.5 w-3.5 text-amber-500" />
                {telemetry.backend} · {telemetry.device} · {telemetry.model_name}
              </span>
              <span className="inline-flex items-center gap-1.5 rounded-md bg-slate-100 px-2.5 py-1 font-mono text-slate-700 dark:bg-slate-800 dark:text-slate-200">
                <Activity className="h-3.5 w-3.5 text-sky-500" />
                {telemetry.capture_fps.toFixed(0)} cap · {telemetry.inference_ms.toFixed(1)} ms ·{" "}
                {telemetry.render_fps.toFixed(0)} out FPS
              </span>
              {statusPill("RED", telemetry.red_status, telemetry.red_conf, "red")}
              {statusPill("BLUE", telemetry.blue_status, telemetry.blue_conf, "blue")}
            </div>
          )}
        </div>

        <div className="flex items-center gap-2">
          <a
            href="/wall"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
          >
            <ExternalLink className="h-3.5 w-3.5" />
            Video Wall
          </a>

          <button
            type="button"
            onClick={onToggleTheme}
            title="Toggle Dark / Light theme"
            className="rounded-lg border border-slate-200 bg-slate-50 p-1.5 text-slate-700 transition hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
          >
            {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>

          {!authDisabled && (
            <button
              type="button"
              onClick={onLogout}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-rose-50 hover:text-rose-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-rose-950/50 dark:hover:text-rose-300"
            >
              <LogOut className="h-3.5 w-3.5" />
              Logout
            </button>
          )}
        </div>
      </div>
    </header>
  );
};
