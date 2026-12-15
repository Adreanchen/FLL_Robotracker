import React, { useCallback, useEffect, useState } from "react";
import { Circle, Download, Film, RefreshCw, Square, Trash2 } from "lucide-react";
import { apiRequest } from "../../lib/api";
import type { MatchStateSnapshot, RecordingConfig, RecordingFileItem, RecordingStatus } from "../../types/api";

interface RecordingPanelProps {
  state: MatchStateSnapshot;
  onStateChange: (s: MatchStateSnapshot) => void;
  onNotify: (msg: string, isError?: boolean) => void;
}

export const RecordingPanel: React.FC<RecordingPanelProps> = ({
  state,
  onStateChange,
  onNotify
}) => {
  const [config, setConfig] = useState<RecordingConfig>(state.recordingConfig);
  const [status, setStatus] = useState<RecordingStatus | null>(state.recording || null);
  const [files, setFiles] = useState<RecordingFileItem[]>([]);

  useEffect(() => {
    setConfig(state.recordingConfig);
    if (state.recording) setStatus(state.recording);
  }, [state.recordingConfig, state.recording]);

  const refreshRecordings = useCallback(async () => {
    try {
      const res = await apiRequest<{
        status: RecordingStatus;
        config: RecordingConfig;
        files: RecordingFileItem[];
      }>("/api/recordings");
      setStatus(res.status);
      setConfig(res.config);
      setFiles(res.files);
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    refreshRecordings();
    const id = window.setInterval(refreshRecordings, 3000);
    return () => window.clearInterval(id);
  }, [refreshRecordings]);

  const updateConfig = async (next: RecordingConfig) => {
    setConfig(next);
    try {
      const snap = await apiRequest<MatchStateSnapshot>("/api/recordings/config", {
        method: "POST",
        body: JSON.stringify(next)
      });
      onStateChange(snap);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Failed saving recording config", true);
    }
  };

  const toggleRecording = async () => {
    try {
      if (status?.recording) {
        const res = await apiRequest<RecordingStatus>("/api/recordings/stop", { method: "POST" });
        setStatus(res);
        onNotify("Stopped recording");
      } else {
        const res = await apiRequest<RecordingStatus>("/api/recordings/start", {
          method: "POST",
          body: JSON.stringify({})
        });
        setStatus(res);
        onNotify("Started recording");
      }
      await refreshRecordings();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Recording toggle failed", true);
    }
  };

  const deleteFile = async (filename: string) => {
    try {
      const res = await apiRequest<{ ok: boolean; files: RecordingFileItem[] }>(
        `/api/recordings/${encodeURIComponent(filename)}`,
        { method: "DELETE" }
      );
      setFiles(res.files);
      onNotify(`Deleted ${filename}`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Delete failed", true);
    }
  };

  return (
    <div className="space-y-4 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Film className="h-4 w-4 text-amber-500" />
          <h2 className="text-sm font-bold text-slate-900 dark:text-white">
            Multi-Stream Recording & Match Auto-Sync
          </h2>
        </div>

        <button
          type="button"
          onClick={toggleRecording}
          className={`inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-bold shadow transition ${
            status?.recording
              ? "bg-rose-600 text-white hover:bg-rose-500"
              : "bg-emerald-500 text-slate-950 hover:bg-emerald-400"
          }`}
        >
          {status?.recording ? <Square className="h-3.5 w-3.5 fill-current" /> : <Circle className="h-3.5 w-3.5 fill-current" />}
          {status?.recording ? "Stop Recording" : "Start Manual Recording"}
        </button>
      </div>

      {/* Channels + Auto-Record Toggle */}
      <div className="flex flex-wrap items-center gap-4 rounded-xl border border-slate-200 bg-slate-50/70 p-3 text-xs dark:border-slate-800 dark:bg-slate-950/50">
        <label className="flex cursor-pointer items-center gap-2 font-bold text-amber-600 dark:text-amber-400">
          <input
            type="checkbox"
            checked={config.auto_record_on_match}
            onChange={(e) => updateConfig({ ...config, auto_record_on_match: e.target.checked })}
            className="accent-amber-500"
          />
          Auto-Record Synced to Match Timer
        </label>

        <div className="h-4 w-px bg-slate-300 dark:bg-slate-700" />

        <label className="flex cursor-pointer items-center gap-1.5 font-semibold">
          <input
            type="checkbox"
            checked={config.record_raw}
            onChange={(e) => updateConfig({ ...config, record_raw: e.target.checked })}
            className="accent-amber-500"
          />
          Raw Full Camera (Default)
        </label>

        <label className="flex cursor-pointer items-center gap-1.5 font-semibold">
          <input
            type="checkbox"
            checked={config.record_red}
            onChange={(e) => updateConfig({ ...config, record_red: e.target.checked })}
            className="accent-red-500"
          />
          Red Broadcast Clip
        </label>

        <label className="flex cursor-pointer items-center gap-1.5 font-semibold">
          <input
            type="checkbox"
            checked={config.record_blue}
            onChange={(e) => updateConfig({ ...config, record_blue: e.target.checked })}
            className="accent-blue-500"
          />
          Blue Broadcast Clip
        </label>
      </div>

      {status?.recording && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-700 dark:text-rose-300">
          <div className="flex items-center gap-2 font-semibold">
            <span className="h-2.5 w-2.5 animate-pulse rounded-full bg-rose-500" />
            Recording [{status.activeChannels.join(", ").toUpperCase()}]
            {status.matchSynced && <span className="rounded bg-rose-500/20 px-1.5 py-0.5 text-[10px]">MATCH-SYNCED</span>}
          </div>
          <div className="font-mono">
            {status.durationSeconds.toFixed(1)}s · {status.framesWritten} frames · {status.droppedFrames} dropped
          </div>
        </div>
      )}

      {/* Recordings Table */}
      <div className="space-y-2">
        <div className="flex items-center justify-between text-xs font-semibold text-slate-600 dark:text-slate-300">
          <span>Saved Recordings ({files.length})</span>
          <button
            type="button"
            onClick={refreshRecordings}
            className="inline-flex items-center gap-1 text-slate-500 hover:text-slate-800 dark:hover:text-slate-200"
          >
            <RefreshCw className="h-3 w-3" /> Refresh
          </button>
        </div>

        <div className="max-h-60 divide-y divide-slate-100 overflow-y-auto rounded-xl border border-slate-200 dark:divide-slate-800 dark:border-slate-800">
          {files.length === 0 ? (
            <div className="p-4 text-center text-xs text-slate-500">No recordings saved yet.</div>
          ) : (
            files.map((f) => (
              <div key={f.filename} className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 text-xs">
                <div className="min-w-0">
                  <div className="truncate font-mono font-semibold text-slate-800 dark:text-slate-100">
                    {f.filename}
                  </div>
                  <div className="text-[11px] text-slate-500">
                    {f.sizeMb.toFixed(2)} MB · {f.modifiedAt}
                  </div>
                </div>
                <div className="flex items-center gap-1.5">
                  <a
                    href={`/api/recordings/${encodeURIComponent(f.filename)}/download`}
                    className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-2.5 py-1 font-semibold text-slate-700 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-200"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Download
                  </a>
                  <button
                    type="button"
                    onClick={() => deleteFile(f.filename)}
                    className="rounded-md p-1.5 text-rose-500 hover:bg-rose-500/15"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
};
