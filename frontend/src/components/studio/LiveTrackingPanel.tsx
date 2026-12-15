import React, { useEffect, useState } from "react";
import { Crosshair, Maximize2, RefreshCw, Sliders, Sparkles } from "lucide-react";
import { apiRequest } from "../../lib/api";
import { MjpegStreamPane } from "../MjpegStreamPane";
import type {
  MatchStateSnapshot,
  ModelItem,
  TableControlMode,
  TableModeType,
  TrackingSettings
} from "../../types/api";

interface LiveTrackingPanelProps {
  state: MatchStateSnapshot;
  onStateChange: (s: MatchStateSnapshot) => void;
  onNotify: (msg: string, isError?: boolean) => void;
}

export const LiveTrackingPanel: React.FC<LiveTrackingPanelProps> = ({
  state,
  onStateChange,
  onNotify
}) => {
  const [settings, setSettings] = useState<TrackingSettings>(state.trackingSettings);
  const [models, setModels] = useState<ModelItem[]>([]);
  const [activeEngineLabel, setActiveEngineLabel] = useState<string>("");

  useEffect(() => {
    setSettings(state.trackingSettings);
  }, [state.trackingSettings]);

  useEffect(() => {
    apiRequest<{ models: ModelItem[]; active: { backend: string; model_name: string } }>("/api/models")
      .then((res) => {
        setModels(res.models);
        setActiveEngineLabel(`${res.active.backend} (${res.active.model_name})`);
      })
      .catch(() => {});
  }, []);

  const pushSettings = async (next: TrackingSettings) => {
    setSettings(next);
    try {
      const res = await apiRequest<{ state: MatchStateSnapshot; engine: { backend: string; model_name: string } }>(
        "/api/tracking/settings",
        {
          method: "POST",
          body: JSON.stringify(next)
        }
      );
      onStateChange(res.state);
      setActiveEngineLabel(`${res.engine.backend} (${res.engine.model_name})`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Failed updating tracking settings", true);
    }
  };

  const setTableMode = async (side: "red" | "blue", payload: TableControlMode) => {
    try {
      const next = await apiRequest<MatchStateSnapshot>(`/api/tracking/mode/${side}`, {
        method: "POST",
        body: JSON.stringify(payload)
      });
      onStateChange(next);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Failed changing table mode", true);
    }
  };

  const resetTableZoom = async (side: "red" | "blue") => {
    try {
      await apiRequest(`/api/tracking/reset?side=${side}`, { method: "POST" });
      await setTableMode(side, { mode: "auto", focus_point: null });
      onNotify(`Reset ${side.toUpperCase()} tracking`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Reset failed", true);
    }
  };

  const handleClickToFocus = (side: "red" | "blue", e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    setTableMode(side, { mode: "focus", focus_point: { x, y } });
  };

  const renderMonitor = (side: "red" | "blue") => {
    const isRed = side === "red";
    const modeCfg = state.tableModes[side] || { mode: "auto" };
    const modeButtons: { id: TableModeType; label: string; icon: React.ReactNode }[] = [
      { id: "auto", label: "Auto-Track", icon: <Sparkles className="h-3.5 w-3.5" /> },
      { id: "full", label: "Full Table", icon: <Maximize2 className="h-3.5 w-3.5" /> },
      { id: "focus", label: "Click Focus", icon: <Crosshair className="h-3.5 w-3.5" /> }
    ];

    return (
      <div className="flex flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-3.5 py-2.5 dark:border-slate-800">
          <div className="flex items-center gap-2">
            <span className={`h-2.5 w-2.5 rounded-full ${isRed ? "bg-[#ed1c24]" : "bg-[#0066b3]"}`} />
            <span className="text-xs font-bold uppercase tracking-wider text-slate-800 dark:text-slate-100">
              {isRed ? "Red Diagnostic" : "Blue Diagnostic"}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-1">
            {modeButtons.map((b) => {
              const active = modeCfg.mode === b.id;
              return (
                <button
                  key={b.id}
                  type="button"
                  onClick={() =>
                    setTableMode(side, {
                      mode: b.id,
                      focus_point: b.id === "focus" ? modeCfg.focus_point || { x: 0.5, y: 0.5 } : null
                    })
                  }
                  className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-semibold transition ${
                    active
                      ? "bg-amber-500 text-slate-950"
                      : "bg-slate-100 text-slate-600 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700"
                  }`}
                >
                  {b.icon}
                  {b.label}
                </button>
              );
            })}
            <button
              type="button"
              onClick={() => resetTableZoom(side)}
              title="Reset zoom & Kalman filter"
              className="inline-flex items-center gap-1 rounded-lg bg-slate-100 px-2 py-1 text-[11px] font-semibold text-slate-600 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700"
            >
              <RefreshCw className="h-3 w-3" />
              Reset
            </button>
          </div>
        </div>

        <MjpegStreamPane
          src={isRed ? "/stream/red/control" : "/stream/blue/control"}
          alt={`${side} diagnostic stream`}
          accentColor={side}
          framingMode="fit"
          onClick={(e) => handleClickToFocus(side, e)}
          className="aspect-[4/3] w-full cursor-crosshair"
        >
          <span className="pointer-events-none absolute bottom-2 right-2 z-20 rounded bg-black/70 px-2 py-0.5 text-[10px] font-medium text-slate-200">
            Click anywhere to focus camera
          </span>
        </MjpegStreamPane>
      </div>
    );
  };

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {renderMonitor("red")}
        {renderMonitor("blue")}
      </div>

      {/* Live Tuning Sliders */}
      <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Sliders className="h-4 w-4 text-amber-500" />
            <h2 className="text-sm font-bold text-slate-900 dark:text-white">
              Live Tracking & Vision Tuning
            </h2>
          </div>
          {activeEngineLabel && (
            <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600 dark:bg-slate-800 dark:text-slate-300">
              Engine: {activeEngineLabel}
            </span>
          )}
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <label className="space-y-1 text-xs">
            <div className="flex justify-between font-semibold">
              <span>Confidence Threshold</span>
              <span className="font-mono text-amber-600 dark:text-amber-400">
                {settings.conf_threshold.toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min={0.15}
              max={0.95}
              step={0.05}
              value={settings.conf_threshold}
              onChange={(e) => pushSettings({ ...settings, conf_threshold: Number(e.target.value) })}
              className="w-full accent-amber-500"
            />
          </label>

          <label className="space-y-1 text-xs">
            <div className="flex justify-between font-semibold">
              <span>Zoom Level (Window)</span>
              <span className="font-mono text-amber-600 dark:text-amber-400">
                {Math.round(settings.zoom_level * 100)}%
              </span>
            </div>
            <input
              type="range"
              min={0.3}
              max={1.0}
              step={0.02}
              value={settings.zoom_level}
              onChange={(e) => pushSettings({ ...settings, zoom_level: Number(e.target.value) })}
              className="w-full accent-amber-500"
            />
          </label>

          <label className="space-y-1 text-xs">
            <div className="flex justify-between font-semibold">
              <span>Pan Smoothness</span>
              <span className="font-mono text-amber-600 dark:text-amber-400">
                {settings.smoothness.toFixed(1)}x
              </span>
            </div>
            <input
              type="range"
              min={0.3}
              max={2.5}
              step={0.1}
              value={settings.smoothness}
              onChange={(e) => pushSettings({ ...settings, smoothness: Number(e.target.value) })}
              className="w-full accent-amber-500"
            />
          </label>

          <label className="space-y-1 text-xs">
            <div className="flex justify-between font-semibold">
              <span>Velocity Look-Ahead</span>
              <span className="font-mono text-amber-600 dark:text-amber-400">
                {settings.lead_sec.toFixed(2)}s
              </span>
            </div>
            <input
              type="range"
              min={0.0}
              max={0.8}
              step={0.04}
              value={settings.lead_sec}
              onChange={(e) => pushSettings({ ...settings, lead_sec: Number(e.target.value) })}
              className="w-full accent-amber-500"
            />
          </label>

          <label className="space-y-1 text-xs">
            <div className="flex justify-between font-semibold">
              <span>Hold Time on Stop</span>
              <span className="font-mono text-amber-600 dark:text-amber-400">
                {settings.hold_sec.toFixed(0)}s
              </span>
            </div>
            <input
              type="range"
              min={2}
              max={30}
              step={1}
              value={settings.hold_sec}
              onChange={(e) => pushSettings({ ...settings, hold_sec: Number(e.target.value) })}
              className="w-full accent-amber-500"
            />
          </label>

          <label className="space-y-1 text-xs">
            <div className="flex justify-between font-semibold">
              <span>Detection FPS</span>
              <span className="font-mono text-amber-600 dark:text-amber-400">
                {settings.detection_fps} FPS
              </span>
            </div>
            <input
              type="range"
              min={5}
              max={60}
              step={5}
              value={settings.detection_fps}
              onChange={(e) => pushSettings({ ...settings, detection_fps: Number(e.target.value) })}
              className="w-full accent-amber-500"
            />
          </label>

          <label className="space-y-1 text-xs">
            <span className="block font-semibold">Active Model</span>
            <select
              value={settings.active_model}
              onChange={(e) => pushSettings({ ...settings, active_model: e.target.value })}
              className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="auto">Auto (TRT → CUDA → ONNX → DNN)</option>
              {models.map((m) => (
                <option key={m.name} value={m.name}>
                  {m.name} ({m.format.toUpperCase()}, {m.sizeMb} MB)
                </option>
              ))}
            </select>
          </label>

          <div className="flex flex-col justify-center gap-2 text-xs">
            <label className="flex cursor-pointer items-center gap-2 font-semibold">
              <input
                type="checkbox"
                checked={settings.adaptive_zoom}
                onChange={(e) => pushSettings({ ...settings, adaptive_zoom: e.target.checked })}
                className="accent-amber-500"
              />
              Adaptive Zoom (Hysteresis)
            </label>
            <label className="flex cursor-pointer items-center gap-2 font-semibold">
              <input
                type="checkbox"
                checked={settings.auto_enhance}
                onChange={(e) => pushSettings({ ...settings, auto_enhance: e.target.checked })}
                className="accent-amber-500"
              />
              Auto-Enhance (Polygon-Sampled)
            </label>
          </div>
        </div>
      </div>
    </div>
  );
};
