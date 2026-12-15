import { useCallback, useEffect, useRef, useState } from "react";
import { apiRequest } from "../lib/api";
import type { MatchStateSnapshot, TelemetrySnapshot } from "../types/api";

export function useAppSocket() {
  const [state, setState] = useState<MatchStateSnapshot | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetrySnapshot | null>(null);
  const [connected, setConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);

  const fetchInitial = useCallback(async () => {
    try {
      const [s, t] = await Promise.all([
        apiRequest<MatchStateSnapshot>("/api/state"),
        apiRequest<TelemetrySnapshot>("/api/telemetry")
      ]);
      setState(s);
      setTelemetry(t);
    } catch {
      // retry via websocket or next poll
    }
  }, []);

  useEffect(() => {
    let disposed = false;
    fetchInitial();

    const connect = () => {
      if (disposed) return;
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const ws = new WebSocket(`${proto}//${window.location.host}/ws`);
      wsRef.current = ws;

      ws.onopen = () => {
        if (!disposed) setConnected(true);
      };

      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data);
          if (msg?.type === "state" && msg.data) {
            setState(msg.data as MatchStateSnapshot);
          } else if (msg?.type === "telemetry" && msg.data) {
            setTelemetry(msg.data as TelemetrySnapshot);
          } else if (msg?.version !== undefined) {
            setState(msg as MatchStateSnapshot);
          }
        } catch {
          // ignore malformed payload
        }
      };

      ws.onclose = () => {
        if (disposed) return;
        setConnected(false);
        reconnectTimerRef.current = window.setTimeout(connect, 1500);
      };

      ws.onerror = () => {
        ws.close();
      };
    };

    connect();

    return () => {
      disposed = true;
      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
      }
      wsRef.current?.close();
    };
  }, [fetchInitial]);

  return { state, setState, telemetry, connected, refreshState: fetchInitial };
}
