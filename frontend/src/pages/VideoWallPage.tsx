import React, { useEffect, useRef, useState } from "react";
import { Volume2 } from "lucide-react";
import defaultFllLogo from "../assets/images/fll-logo.png";
import { MjpegStreamPane } from "../components/MjpegStreamPane";
import { useAppSocket } from "../hooks/useAppSocket";
import { useMatchTimer } from "../hooks/useMatchTimer";

interface VideoWallPageProps {
  mode: "dual" | "red" | "blue";
}

function TeamBanner({ name, side }: { name: string; side: "red" | "blue" }) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const textRef = useRef<HTMLDivElement | null>(null);
  const [marquee, setMarquee] = useState(false);

  useEffect(() => {
    const check = () => {
      if (!wrapRef.current || !textRef.current) return;
      setMarquee(textRef.current.scrollWidth > wrapRef.current.clientWidth - 28);
    };
    check();
    window.addEventListener("resize", check);
    return () => window.removeEventListener("resize", check);
  }, [name]);

  const isRed = side === "red";
  return (
    <div
      ref={wrapRef}
      style={{
        backgroundColor: isRed ? "var(--fll-red)" : "var(--fll-blue)",
        clipPath: isRed
          ? "polygon(0 0, 100% 0, calc(100% - 34px) 100%, 0 100%)"
          : "polygon(34px 0, 100% 0, 100% 100%, 0 100%)"
      }}
      className={`flex h-full min-w-0 flex-1 items-center justify-center overflow-hidden px-10 ${
        isRed ? "pr-14" : "pl-14"
      }`}
    >
      <div
        ref={textRef}
        className={`font-cardot font-bold tracking-wide text-white drop-shadow-sm ${
          marquee ? "animate-wall-marquee" : "truncate"
        } text-[clamp(18px,2.2vw,40px)]`}
      >
        {name}
      </div>
    </div>
  );
}

export const VideoWallPage: React.FC<VideoWallPageProps> = ({ mode }) => {
  const { state } = useAppSocket();
  const computed = useMatchTimer(state?.timer, true);

  const redTeam = state?.teams.red || "Red Team";
  const blueTeam = state?.teams.blue || "Blue Team";
  const framing = state?.branding?.framing_mode || state?.videoWallFraming || "ambient";
  const eventTitle = state?.branding?.event_title || "FIRST LEGO League";
  const roundLabel = state?.branding?.round_label || "";
  const logoSrc = state?.branding?.logo_url || defaultFllLogo;

  const isPre = computed.isRunning && computed.phase === "pre";
  const minDigit = isPre ? "\u00A0" : String(computed.minutes);
  const secTens = isPre && computed.seconds < 10 ? "\u00A0" : String(Math.floor(computed.seconds / 10));
  const secOnes = String(computed.seconds % 10);

  if (mode === "red" || mode === "blue") {
    const isRed = mode === "red";
    const teamName = isRed ? redTeam : blueTeam;
    const streamUrl = isRed ? "/stream/red" : "/stream/blue";
    const borderHex = isRed ? "border-[#ed1c24]" : "border-[#0066b3]";
    const bgHex = isRed ? "bg-[#ed1c24]" : "bg-[#0066b3]";

    return (
      <div className={`flex h-screen w-screen flex-col overflow-hidden bg-neutral-950 border-[6px] ${borderHex}`}>
        <header className="flex h-14 shrink-0 items-center justify-between bg-[#f39100] px-4 text-white">
          <div className="flex items-center gap-3 min-w-0">
            <img src={logoSrc} alt="Event Logo" className="h-9 w-9 shrink-0 rounded bg-white/95 object-contain p-0.5" />
            <div className={`font-cardot truncate rounded px-4 py-1 text-xl font-bold uppercase tracking-wide ${bgHex}`}>
              {teamName}
            </div>
            {roundLabel && (
              <span className="hidden sm:inline-block rounded bg-black/25 px-2.5 py-0.5 text-xs font-bold uppercase tracking-wider">
                {roundLabel}
              </span>
            )}
          </div>
          <div className="relative flex items-center gap-3">
            {computed.isPaused && (
              <span className="rounded bg-amber-950/80 px-2 py-0.5 text-xs font-bold uppercase tracking-widest text-amber-200">
                PAUSED
              </span>
            )}
            <div className="font-digital relative text-4xl leading-none tracking-wider">
              <span className="opacity-20">8:88</span>
              <span className={`absolute inset-0 ${computed.isWarningRed ? "text-[#b80000]" : "text-white"}`}>
                {minDigit}:{secTens}
                {secOnes}
              </span>
            </div>
          </div>
        </header>

        <MjpegStreamPane
          src={streamUrl}
          alt={`${teamName} Broadcast Stream`}
          accentColor={mode}
          framingMode={framing}
          className="flex-1"
        />
      </div>
    );
  }

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-neutral-950 text-white select-none">
      {/* Top Broadcast Banner */}
      <header className="relative flex h-[92px] shrink-0 items-stretch border-y-[5px] border-[#f39100] bg-[#f39100]">
        <TeamBanner name={redTeam} side="red" />

        {/* Center Brand + Digital Timer */}
        <div className="relative flex shrink-0 flex-col items-center justify-center px-5 sm:px-7">
          <div className="flex items-center gap-2 text-[11px] font-bold uppercase tracking-widest text-white/95">
            <img src={logoSrc} alt="Event Logo" className="h-5 w-5 rounded-sm bg-white/95 object-contain p-0.5" />
            <span className="max-w-[180px] truncate">{eventTitle}</span>
            {roundLabel && (
              <span className="rounded bg-black/25 px-1.5 py-0.5 text-[10px] font-extrabold">
                {roundLabel}
              </span>
            )}
          </div>

          <div className="font-digital relative mt-0.5 text-[clamp(36px,4vw,64px)] leading-none tracking-wider">
            <span className="opacity-15">8:88</span>
            <span
              className={`absolute inset-0 transition-colors ${
                computed.isWarningRed ? "text-[#a80000]" : "text-white"
              }`}
            >
              {minDigit}:{secTens}
              {secOnes}
            </span>
          </div>

          {computed.isPaused && (
            <span className="absolute -bottom-1 rounded bg-neutral-950 px-2 py-0.5 text-[10px] font-bold uppercase tracking-widest text-amber-300 shadow">
              PAUSED
            </span>
          )}
        </div>

        <TeamBanner name={blueTeam} side="blue" />

        {computed.audioBlocked && (
          <button
            type="button"
            onClick={computed.unlockAudio}
            title="Click to enable match timer sound effects"
            className="absolute right-3 top-2 z-30 flex items-center gap-1.5 rounded-full bg-black/75 px-3 py-1 text-xs font-semibold text-amber-300 shadow hover:bg-black"
          >
            <Volume2 className="h-3.5 w-3.5" />
            Enable Audio
          </button>
        )}
      </header>

      {/* Dual Red & Blue Live Broadcast Streams */}
      <main className="grid flex-1 grid-cols-1 md:grid-cols-2 min-h-0">
        <div className="h-full w-full border-[5px] border-[#ed1c24] min-h-0">
          <MjpegStreamPane
            src="/stream/red"
            alt="Red Table Broadcast"
            accentColor="red"
            framingMode={framing}
            className="h-full w-full"
          />
        </div>
        <div className="h-full w-full border-[5px] border-[#0066b3] min-h-0">
          <MjpegStreamPane
            src="/stream/blue"
            alt="Blue Table Broadcast"
            accentColor="blue"
            framingMode={framing}
            className="h-full w-full"
          />
        </div>
      </main>
    </div>
  );
};
