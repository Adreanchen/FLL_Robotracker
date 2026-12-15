import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import beepSfx from "../assets/audio/beep.mp3";
import buzzSfx from "../assets/audio/buzz.mp3";
import highSfx from "../assets/audio/high.mp3";
import lowSfx from "../assets/audio/low.mp3";
import type { TimerState } from "../types/api";

export interface ComputedTimer {
  phase: "pre" | "main" | "finished";
  remainingSeconds: number;
  minutes: number;
  seconds: number;
  isWarningRed: boolean;
  isPaused: boolean;
  isRunning: boolean;
  audioBlocked: boolean;
  unlockAudio: () => void;
}

export function useMatchTimer(timer: TimerState | undefined, playAudio: boolean): ComputedTimer {
  const [tickNow, setTickNow] = useState<number>(() => performance.now());
  const [audioBlocked, setAudioBlocked] = useState(false);

  const syncedAtRef = useRef<{ actionId: number; status: string; elapsed: number; perfNow: number }>({
    actionId: -1,
    status: "idle",
    elapsed: 0,
    perfNow: performance.now()
  });

  const lastSoundKeyRef = useRef<string>("");
  const audioMapRef = useRef<Record<string, HTMLAudioElement> | null>(null);

  useEffect(() => {
    if (!playAudio) return;
    audioMapRef.current = {
      low: new Audio(lowSfx),
      high: new Audio(highSfx),
      beep: new Audio(beepSfx),
      buzz: new Audio(buzzSfx)
    };
    return () => {
      if (audioMapRef.current) {
        Object.values(audioMapRef.current).forEach((a) => {
          a.pause();
          a.currentTime = 0;
        });
      }
    };
  }, [playAudio]);

  useEffect(() => {
    if (!timer) return;
    syncedAtRef.current = {
      actionId: timer.actionId,
      status: timer.status,
      elapsed: timer.elapsed,
      perfNow: performance.now()
    };
    setTickNow(performance.now());
  }, [timer?.actionId, timer?.status, timer?.elapsed, timer?.duration, timer?.preCountEnabled]);

  useEffect(() => {
    if (!timer || timer.status !== "running") return;
    const id = window.setInterval(() => {
      setTickNow(performance.now());
    }, 80);
    return () => window.clearInterval(id);
  }, [timer?.status]);

  const computed = useMemo(() => {
    const duration = timer?.duration ?? 150;
    const preEnabled = timer?.preCountEnabled ?? true;
    const preDur = preEnabled ? (timer?.preCountDuration ?? 10) : 0;
    const status = timer?.status ?? "idle";

    let currentElapsed = timer?.elapsed ?? 0;
    if (status === "running") {
      currentElapsed = syncedAtRef.current.elapsed + Math.max(0, (tickNow - syncedAtRef.current.perfNow) / 1000);
    }

    let phase: "pre" | "main" | "finished" = "main";
    let remaining = duration;

    if (status === "idle") {
      phase = preEnabled ? "pre" : "main";
      remaining = duration;
    } else if (status === "finished" || currentElapsed >= preDur + duration) {
      phase = "finished";
      remaining = 0;
    } else if (preEnabled && currentElapsed < preDur) {
      phase = "pre";
      remaining = Math.max(0, Math.ceil(preDur - currentElapsed));
    } else {
      phase = "main";
      const mainElapsed = currentElapsed - preDur;
      remaining = Math.max(0, Math.ceil(duration - mainElapsed));
    }

    const minutes = Math.floor(remaining / 60);
    const seconds = remaining % 60;
    const isWarningRed =
      status === "running" &&
      (phase === "pre" || (phase === "main" && remaining <= 10) || phase === "finished");

    return {
      phase,
      remainingSeconds: remaining,
      minutes,
      seconds,
      isWarningRed,
      isPaused: status === "paused",
      isRunning: status === "running"
    };
  }, [timer, tickNow]);

  const playSound = useCallback((name: "low" | "high" | "beep" | "buzz") => {
    if (!playAudio || !audioMapRef.current) return;
    const el = audioMapRef.current[name];
    if (!el) return;
    el.currentTime = 0;
    el.play().then(() => {
      setAudioBlocked(false);
    }).catch(() => {
      setAudioBlocked(true);
    });
  }, [playAudio]);

  const unlockAudio = useCallback(() => {
    if (!audioMapRef.current) return;
    const first = audioMapRef.current.beep;
    if (!first) return;
    first.muted = true;
    first.play().then(() => {
      first.pause();
      first.currentTime = 0;
      first.muted = false;
      setAudioBlocked(false);
    }).catch(() => {});
  }, []);

  useEffect(() => {
    if (!playAudio || !timer || timer.status !== "running") {
      if (timer?.status === "idle") {
        lastSoundKeyRef.current = "";
      }
      return;
    }

    const key = `${timer.actionId}:${computed.phase}:${computed.remainingSeconds}`;
    if (lastSoundKeyRef.current === key) return;

    const duration = timer.duration ?? 150;
    if (computed.phase === "pre" && computed.remainingSeconds <= 3 && computed.remainingSeconds > 0) {
      lastSoundKeyRef.current = key;
      playSound("low");
    } else if (computed.phase === "main" && computed.remainingSeconds === duration) {
      lastSoundKeyRef.current = key;
      playSound("high");
    } else if (computed.phase === "main" && computed.remainingSeconds <= 5 && computed.remainingSeconds > 0) {
      lastSoundKeyRef.current = key;
      playSound("beep");
    } else if (computed.phase === "finished" && computed.remainingSeconds === 0) {
      lastSoundKeyRef.current = key;
      playSound("buzz");
    }
  }, [playAudio, timer, computed.phase, computed.remainingSeconds, playSound]);

  return {
    ...computed,
    audioBlocked,
    unlockAudio
  };
}
