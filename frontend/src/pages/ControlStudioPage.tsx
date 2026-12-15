import React, { useCallback, useEffect, useState } from "react";
import {
  Camera,
  Crosshair,
  Film,
  ListOrdered,
  Lock,
  Palette,
  Shapes
} from "lucide-react";
import { ApiError, apiRequest, setCsrfToken } from "../lib/api";
import { useAppSocket } from "../hooks/useAppSocket";
import type { AuthState } from "../types/api";
import { TelemetryBar } from "../components/studio/TelemetryBar";
import { MatchHeroPanel } from "../components/studio/MatchHeroPanel";
import { LiveTrackingPanel } from "../components/studio/LiveTrackingPanel";
import { PolygonCanvasEditor } from "../components/studio/PolygonCanvasEditor";
import { CameraSourcePanel } from "../components/studio/CameraSourcePanel";
import { MatchQueuePanel } from "../components/studio/MatchQueuePanel";
import { RecordingPanel } from "../components/studio/RecordingPanel";
import { BrandingPanel } from "../components/studio/BrandingPanel";

type StudioTab = "tracking" | "calibration" | "cameras" | "queue" | "recording" | "branding";

export const ControlStudioPage: React.FC = () => {
  const { state, setState, telemetry, connected } = useAppSocket();
  const [auth, setAuth] = useState<AuthState | null>(null);
  const [password, setPassword] = useState("");
  const [loginError, setLoginError] = useState<string | null>(null);
  const [loggingIn, setLoggingIn] = useState(false);

  const [tab, setTab] = useState<StudioTab>("tracking");
  const [toast, setToast] = useState<{ msg: string; isError: boolean } | null>(null);
  const [dark, setDark] = useState<boolean>(() => {
    const saved = localStorage.getItem("robotracki_theme");
    return saved ? saved === "dark" : true;
  });

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    localStorage.setItem("robotracki_theme", dark ? "dark" : "light");
  }, [dark]);

  const notify = useCallback((msg: string, isError = false) => {
    setToast({ msg, isError });
  }, []);

  useEffect(() => {
    if (!toast) return;
    const id = window.setTimeout(() => setToast(null), 3500);
    return () => window.clearTimeout(id);
  }, [toast]);

  useEffect(() => {
    apiRequest<AuthState>("/api/auth/me")
      .then((res) => {
        setAuth(res);
        setCsrfToken(res.csrfToken);
      })
      .catch(() => {
        setAuth({ authenticated: false, authDisabled: false });
      });
  }, []);

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoggingIn(true);
    setLoginError(null);
    try {
      const res = await apiRequest<AuthState>("/api/auth/login", {
        method: "POST",
        body: JSON.stringify({ password })
      });
      setAuth(res);
      setCsrfToken(res.csrfToken);
      setPassword("");
    } catch (err) {
      if (err instanceof ApiError) {
        setLoginError(err.message);
      } else {
        setLoginError("Login failed");
      }
    } finally {
      setLoggingIn(false);
    }
  };

  const handleLogout = async () => {
    await apiRequest("/api/auth/logout", { method: "POST" }).catch(() => {});
    setCsrfToken("");
    setAuth({ authenticated: false, authDisabled: false });
  };

  if (auth === null) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-100 text-slate-700 dark:bg-slate-950 dark:text-slate-300">
        Loading Control Studio...
      </div>
    );
  }

  if (!auth.authenticated) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-100 px-4 dark:bg-slate-950">
        <form
          onSubmit={handleLogin}
          className="w-full max-w-sm space-y-4 rounded-2xl border border-slate-200 bg-white p-6 shadow-xl dark:border-slate-800 dark:bg-slate-900"
        >
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-amber-500 text-slate-950">
              <Lock className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-bold text-slate-900 dark:text-white">
                RoboTracki Control Studio
              </h1>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Enter operator password from .env or startup log
              </p>
            </div>
          </div>

          {loginError && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs font-medium text-rose-600 dark:text-rose-300">
              {loginError}
            </div>
          )}

          <input
            type="password"
            autoFocus
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="Control Studio Password"
            className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-sm text-slate-900 outline-none focus:border-amber-500 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
          />

          <button
            type="submit"
            disabled={loggingIn || !password}
            className="w-full rounded-xl bg-amber-500 py-2.5 text-sm font-bold text-slate-950 shadow transition hover:bg-amber-400 disabled:opacity-50"
          >
            {loggingIn ? "Signing in..." : "Unlock Studio"}
          </button>
        </form>
      </div>
    );
  }

  const tabs: { id: StudioTab; label: string; icon: React.ReactNode }[] = [
    { id: "tracking", label: "Live Tracking", icon: <Crosshair className="h-4 w-4" /> },
    { id: "calibration", label: "Polygon Calibration", icon: <Shapes className="h-4 w-4" /> },
    { id: "cameras", label: "Cameras & Sources", icon: <Camera className="h-4 w-4" /> },
    { id: "queue", label: "Match Queue", icon: <ListOrdered className="h-4 w-4" /> },
    { id: "recording", label: "Recording", icon: <Film className="h-4 w-4" /> },
    { id: "branding", label: "Branding & OBS", icon: <Palette className="h-4 w-4" /> }
  ];

  return (
    <div className="min-h-screen bg-slate-100 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      <TelemetryBar
        telemetry={telemetry}
        wsConnected={connected}
        dark={dark}
        onToggleTheme={() => setDark((d) => !d)}
        authDisabled={auth.authDisabled}
        onLogout={handleLogout}
      />

      {toast && (
        <div
          className={`fixed bottom-4 right-4 z-50 rounded-xl border px-4 py-2.5 text-xs font-semibold shadow-lg ${
            toast.isError
              ? "border-rose-500/40 bg-rose-600 text-white"
              : "border-emerald-500/40 bg-slate-900 text-white dark:bg-emerald-600"
          }`}
        >
          {toast.msg}
        </div>
      )}

      <main className="mx-auto max-w-[1600px] space-y-4 p-4">
        {state ? (
          <>
            <MatchHeroPanel state={state} onStateChange={setState} onNotify={notify} />

            {/* Studio Navigation Tabs */}
            <nav className="flex flex-wrap gap-1.5 rounded-2xl border border-slate-200 bg-white p-1.5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
              {tabs.map((t) => {
                const active = tab === t.id;
                return (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setTab(t.id)}
                    className={`inline-flex items-center gap-2 rounded-xl px-3.5 py-2 text-xs font-bold transition ${
                      active
                        ? "bg-amber-500 text-slate-950 shadow-sm"
                        : "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
                    }`}
                  >
                    {t.icon}
                    {t.label}
                  </button>
                );
              })}
            </nav>

            {tab === "tracking" && (
              <LiveTrackingPanel state={state} onStateChange={setState} onNotify={notify} />
            )}
            {tab === "calibration" && (
              <PolygonCanvasEditor state={state} onStateChange={setState} onNotify={notify} />
            )}
            {tab === "cameras" && (
              <CameraSourcePanel onNotify={notify} />
            )}
            {tab === "queue" && (
              <MatchQueuePanel state={state} onStateChange={setState} onNotify={notify} />
            )}
            {tab === "recording" && (
              <RecordingPanel state={state} onStateChange={setState} onNotify={notify} />
            )}
            {tab === "branding" && (
              <BrandingPanel state={state} onStateChange={setState} onNotify={notify} />
            )}
          </>
        ) : (
          <div className="rounded-2xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500 dark:border-slate-800 dark:bg-slate-900">
            Connecting to RoboTracki state server...
          </div>
        )}
      </main>
    </div>
  );
};
