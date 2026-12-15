import React, { useEffect, useState } from "react";
import { Copy, ImagePlus, Palette, Trash2 } from "lucide-react";
import { apiRequest } from "../../lib/api";
import type { BrandingConfig, FramingMode, MatchStateSnapshot } from "../../types/api";

interface BrandingPanelProps {
  state: MatchStateSnapshot;
  onStateChange: (s: MatchStateSnapshot) => void;
  onNotify: (msg: string, isError?: boolean) => void;
}

export const BrandingPanel: React.FC<BrandingPanelProps> = ({
  state,
  onStateChange,
  onNotify
}) => {
  const [branding, setBranding] = useState<BrandingConfig>(state.branding);

  useEffect(() => {
    setBranding(state.branding);
  }, [state.branding]);

  const saveBranding = async (next: BrandingConfig) => {
    setBranding(next);
    try {
      const snap = await apiRequest<MatchStateSnapshot>("/api/branding", {
        method: "POST",
        body: JSON.stringify(next)
      });
      onStateChange(snap);
      onNotify("Updated broadcast branding");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Failed saving branding", true);
    }
  };

  const handleLogoSelect = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = async () => {
      try {
        const dataUrl = String(reader.result || "");
        const snap = await apiRequest<MatchStateSnapshot>("/api/branding/logo", {
          method: "POST",
          body: JSON.stringify({ dataUrl, filename: file.name })
        });
        onStateChange(snap);
        onNotify("Uploaded event logo");
      } catch (err) {
        onNotify(err instanceof Error ? err.message : "Logo upload failed", true);
      }
    };
    reader.readAsDataURL(file);
  };

  const removeLogo = async () => {
    try {
      const snap = await apiRequest<MatchStateSnapshot>("/api/branding/logo", { method: "DELETE" });
      onStateChange(snap);
      onNotify("Removed custom logo");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Failed removing logo", true);
    }
  };

  const copyObsUrl = (path: string) => {
    const url = `${window.location.origin}${path}`;
    navigator.clipboard?.writeText(url);
    onNotify(`Copied ${url}`);
  };

  const framingModes: { id: FramingMode; label: string; desc: string }[] = [
    { id: "ambient", label: "Ambient Fill", desc: "Blurred color-matched backdrop" },
    { id: "fit", label: "Fit (Contain)", desc: "Show entire crop without clipping" },
    { id: "cover", label: "Cover (Fill)", desc: "Edge-to-edge full bleed" }
  ];

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
      <div className="space-y-4 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="flex items-center gap-2">
          <Palette className="h-4 w-4 text-amber-500" />
          <h2 className="text-sm font-bold text-slate-900 dark:text-white">
            Broadcast Branding & Video Wall Framing
          </h2>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
          <label className="block">
            <span className="font-semibold text-slate-600 dark:text-slate-300">Event Title</span>
            <input
              type="text"
              value={branding.event_title}
              onChange={(e) => setBranding({ ...branding, event_title: e.target.value })}
              className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-2 dark:border-slate-700 dark:bg-slate-800"
            />
          </label>
          <label className="block">
            <span className="font-semibold text-slate-600 dark:text-slate-300">Round / Match Badge</span>
            <input
              type="text"
              value={branding.round_label}
              onChange={(e) => setBranding({ ...branding, round_label: e.target.value })}
              placeholder="e.g. Qualifier 1"
              className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-2 dark:border-slate-700 dark:bg-slate-800"
            />
          </label>
        </div>

        <button
          type="button"
          onClick={() => saveBranding(branding)}
          className="rounded-lg bg-amber-500 px-4 py-1.5 text-xs font-bold text-slate-950 hover:bg-amber-400"
        >
          Save Title & Badge
        </button>

        {/* Framing Switcher */}
        <div className="space-y-2 border-t border-slate-200 pt-3 dark:border-slate-800">
          <div className="text-xs font-semibold text-slate-600 dark:text-slate-300">Video Wall Framing</div>
          <div className="grid grid-cols-3 gap-2">
            {framingModes.map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => saveBranding({ ...branding, framing_mode: m.id })}
                className={`rounded-xl border p-2 text-left text-xs transition ${
                  branding.framing_mode === m.id
                    ? "border-amber-500 bg-amber-500/15 text-amber-700 dark:text-amber-300"
                    : "border-slate-200 bg-slate-50 text-slate-700 dark:border-slate-800 dark:bg-slate-950/40 dark:text-slate-300"
                }`}
              >
                <div className="font-bold">{m.label}</div>
                <div className="text-[10px] opacity-75">{m.desc}</div>
              </button>
            ))}
          </div>
        </div>

        {/* Logo Upload */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 pt-3 text-xs dark:border-slate-800">
          <div className="flex items-center gap-3">
            {branding.logo_url ? (
              <img
                src={branding.logo_url}
                alt="Uploaded Event Logo"
                className="h-10 w-10 rounded-lg border border-slate-200 bg-white object-contain p-1 dark:border-slate-700"
              />
            ) : (
              <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-dashed border-slate-300 text-slate-400 dark:border-slate-700">
                <ImagePlus className="h-4 w-4" />
              </div>
            )}
            <div>
              <div className="font-semibold">Event Logo</div>
              <div className="text-[11px] text-slate-500">PNG / JPEG / WEBP (max 5 MB)</div>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <label className="cursor-pointer rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 font-semibold hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800">
              Upload Logo
              <input type="file" accept="image/*" onChange={handleLogoSelect} className="hidden" />
            </label>
            {branding.logo_url && (
              <button
                type="button"
                onClick={removeLogo}
                className="rounded-lg p-1.5 text-rose-500 hover:bg-rose-500/15"
              >
                <Trash2 className="h-4 w-4" />
              </button>
            )}
          </div>
        </div>
      </div>

      {/* OBS Browser Source Quick Copy */}
      <div className="space-y-3 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h2 className="text-sm font-bold text-slate-900 dark:text-white">OBS Browser Source URLs</h2>
        <p className="text-xs text-slate-500 dark:text-slate-400">
          Add any of these clean read-only URLs directly as an OBS Browser Source (1920×1080) or raw MJPEG Media Source.
        </p>

        <div className="space-y-2 text-xs">
          {[
            { label: "Full Dual Video Wall", path: "/wall" },
            { label: "Solo Red Table Wall", path: "/wall/red" },
            { label: "Solo Blue Table Wall", path: "/wall/blue" },
            { label: "Raw Red MJPEG Stream", path: "/stream/red" },
            { label: "Raw Blue MJPEG Stream", path: "/stream/blue" }
          ].map((item) => (
            <div
              key={item.path}
              className="flex items-center justify-between gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 dark:border-slate-800 dark:bg-slate-950/50"
            >
              <div>
                <div className="font-semibold text-slate-800 dark:text-slate-100">{item.label}</div>
                <div className="font-mono text-[11px] text-slate-500">{item.path}</div>
              </div>
              <button
                type="button"
                onClick={() => copyObsUrl(item.path)}
                className="inline-flex items-center gap-1 rounded-lg bg-slate-200 px-2.5 py-1 font-semibold text-slate-800 hover:bg-slate-300 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
              >
                <Copy className="h-3.5 w-3.5" />
                Copy URL
              </button>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
