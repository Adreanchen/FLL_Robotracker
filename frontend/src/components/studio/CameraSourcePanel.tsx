import React, { useCallback, useEffect, useState } from "react";
import { Camera, RefreshCw, Video } from "lucide-react";
import { apiRequest } from "../../lib/api";
import type { SourcesResponse } from "../../types/api";

interface CameraSourcePanelProps {
  onNotify: (msg: string, isError?: boolean) => void;
  onTopologyChanged?: () => void;
}

export const CameraSourcePanel: React.FC<CameraSourcePanelProps> = ({
  onNotify,
  onTopologyChanged
}) => {
  const [data, setData] = useState<SourcesResponse | null>(null);
  const [topology, setTopology] = useState<"single" | "dual">("single");
  const [primarySource, setPrimarySource] = useState("0");
  const [secondarySource, setSecondarySource] = useState("");
  const [scanning, setScanning] = useState(false);
  const [applying, setApplying] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  const loadSources = useCallback(
    async (probeCameras = true) => {
      setScanning(true);
      setLoadError(null);
      try {
        const res = await apiRequest<SourcesResponse>(
          `/api/sources?probe=${probeCameras ? "1" : "0"}`
        );
        setData(res);
        setTopology(res.active.topology);
        if (res.active.primary.id) setPrimarySource(res.active.primary.id);
        if (res.active.secondary.id) setSecondarySource(res.active.secondary.id);
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Failed scanning sources";
        setLoadError(msg);
        onNotify(msg, true);
      } finally {
        setScanning(false);
      }
    },
    [onNotify]
  );

  useEffect(() => {
    loadSources(false);
  }, [loadSources]);

  const applySources = async () => {
    setApplying(true);
    try {
      await apiRequest("/api/sources/select", {
        method: "POST",
        body: JSON.stringify({
          topology,
          primarySource,
          secondarySource: topology === "dual" ? secondarySource : null
        })
      });
      await loadSources();
      onTopologyChanged?.();
      onNotify(`Switched to ${topology === "dual" ? "Dual-Camera" : "Single-Camera"} source`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Could not switch source", true);
    } finally {
      setApplying(false);
    }
  };

  const renderPicker = (
    label: string,
    value: string,
    onChange: (v: string) => void
  ) => (
    <div className="space-y-2 rounded-xl border border-slate-200 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-950/50">
      <div className="text-xs font-bold uppercase tracking-wider text-slate-600 dark:text-slate-300">
        {label}
      </div>

      {data && (data.cameras.length > 0 || data.videos.length > 0) && (
        <select
          value={
            [...data.cameras, ...data.videos].some((item) => item.id === value) ? value : ""
          }
          onChange={(e) => {
            if (e.target.value) onChange(e.target.value);
          }}
          className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs dark:border-slate-700 dark:bg-slate-800"
        >
          <option value="">-- Select Detected Camera or Video --</option>
          {data.cameras.length > 0 && (
            <optgroup label="USB / V4L2 Cameras">
              {data.cameras.map((cam) => (
                <option key={cam.id} value={cam.id}>
                  {cam.label} {cam.resolution ? `(${cam.resolution})` : ""} {cam.active ? "[Active]" : ""}
                </option>
              ))}
            </optgroup>
          )}
          {data.videos.length > 0 && (
            <optgroup label="Local Videos (videos/)">
              {data.videos.map((vid) => (
                <option key={vid.id} value={vid.id}>
                  {vid.label} ({vid.sizeMb} MB)
                </option>
              ))}
            </optgroup>
          )}
        </select>
      )}

      <input
        type="text"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder="Camera index (0), /dev/video0, videos/videobombe.mp4, or rtsp://..."
        className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-800"
      />
    </div>
  );

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Camera className="h-4 w-4 text-amber-500" />
          <h2 className="text-sm font-bold text-slate-900 dark:text-white">
            Camera & Video Input Topology
          </h2>
        </div>

        <button
          type="button"
          onClick={() => loadSources(true)}
          disabled={scanning}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${scanning ? "animate-spin" : ""}`} />
          Scan Cameras
        </button>
      </div>

      {/* Topology Toggle */}
      <div className="mb-4 flex flex-wrap gap-2">
        <button
          type="button"
          onClick={() => setTopology("single")}
          className={`flex-1 rounded-xl border px-3 py-2 text-xs font-bold transition ${
            topology === "single"
              ? "border-amber-500 bg-amber-500/15 text-amber-700 dark:text-amber-300"
              : "border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-800 dark:bg-slate-950/40 dark:text-slate-400"
          }`}
        >
          Single Camera (Split Red & Blue Tables)
        </button>
        <button
          type="button"
          onClick={() => setTopology("dual")}
          className={`flex-1 rounded-xl border px-3 py-2 text-xs font-bold transition ${
            topology === "dual"
              ? "border-amber-500 bg-amber-500/15 text-amber-700 dark:text-amber-300"
              : "border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-800 dark:bg-slate-950/40 dark:text-slate-400"
          }`}
        >
          Dual Camera (Dedicated Red + Dedicated Blue)
        </button>
      </div>

      <div className={`grid grid-cols-1 gap-3 ${topology === "dual" ? "md:grid-cols-2" : ""}`}>
        {renderPicker(
          topology === "dual" ? "Primary Camera (Red Table)" : "Primary Camera / Video",
          primarySource,
          setPrimarySource
        )}
        {topology === "dual" &&
          renderPicker("Secondary Camera (Blue Table)", secondarySource, setSecondarySource)}
      </div>

      {loadError && (
        <div className="mt-3 rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs font-medium text-rose-600 dark:text-rose-300">
          {loadError}
        </div>
      )}

      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex flex-wrap items-center gap-2 text-slate-500 dark:text-slate-400">
          {data && (
            <>
              <Video className="h-3.5 w-3.5" />
              <span>
                Active: <strong>{data.active.primary.label}</strong>{" "}
                {data.active.primary.resolution ? `(${data.active.primary.resolution.join("x")})` : ""}
              </span>
              {data.active.topology === "dual" && data.active.secondary.label !== "None" && (
                <span>
                  + <strong>{data.active.secondary.label}</strong>
                </span>
              )}
            </>
          )}
        </div>

        <button
          type="button"
          disabled={applying}
          onClick={applySources}
          className="rounded-xl bg-amber-500 px-4 py-2 text-xs font-bold text-slate-950 shadow hover:bg-amber-400 disabled:opacity-50"
        >
          {applying ? "Switching..." : "Apply Video Source"}
        </button>
      </div>
    </div>
  );
};
