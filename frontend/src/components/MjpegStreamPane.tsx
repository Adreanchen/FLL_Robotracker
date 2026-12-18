import React, { useEffect, useRef, useState } from "react";
import type { FramingMode } from "../types/api";

interface MjpegStreamPaneProps {
  src: string;
  alt: string;
  accentColor: "red" | "blue";
  framingMode?: FramingMode;
  className?: string;
  onClick?: (e: React.MouseEvent<HTMLDivElement>) => void;
  children?: React.ReactNode;
}

export const MjpegStreamPane: React.FC<MjpegStreamPaneProps> = ({
  src,
  alt,
  accentColor,
  framingMode = "ambient",
  className = "",
  onClick,
  children
}) => {
  const [loaded, setLoaded] = useState(false);
  const [retryCount, setRetryCount] = useState(0);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const ambientCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    setLoaded(false);
    return () => {
      const img = imgRef.current;
      if (img) {
        img.src = "";
        img.removeAttribute("src");
      }
    };
  }, [src]);

  useEffect(() => {
    if (loaded) return;
    const id = window.setInterval(() => {
      if (imgRef.current && imgRef.current.naturalWidth > 0) {
        setLoaded(true);
      }
    }, 120);
    return () => window.clearInterval(id);
  }, [loaded]);

  useEffect(() => {
    if (!loaded || framingMode !== "ambient") return;
    const drawAmbient = () => {
      const img = imgRef.current;
      const canvas = ambientCanvasRef.current;
      if (!img || !canvas || img.naturalWidth <= 0 || img.naturalHeight <= 0) return;
      const ctx = canvas.getContext("2d", { alpha: false });
      if (!ctx) return;
      try {
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      } catch {
        // ignore
      }
    };
    drawAmbient();
    const id = window.setInterval(drawAmbient, 160);
    return () => window.clearInterval(id);
  }, [loaded, framingMode]);

  const handleError = () => {
    setLoaded(false);
    window.setTimeout(() => {
      setRetryCount((c) => c + 1);
    }, 1500);
  };

  const sep = src.includes("?") ? "&" : "?";
  const effectiveSrc = retryCount > 0 ? `${src}${sep}retry=${retryCount}` : src;
  const fitClass = framingMode === "cover" ? "object-cover" : "object-contain";

  return (
    <div
      onClick={onClick}
      className={`relative flex items-center justify-center overflow-hidden bg-neutral-950 ${className}`}
    >
      {framingMode === "ambient" && loaded && (
        <canvas
          ref={ambientCanvasRef}
          width={48}
          height={48}
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 h-full w-full scale-125 object-cover opacity-80 blur-2xl saturate-125 brightness-50"
        />
      )}

      <img
        ref={imgRef}
        src={effectiveSrc}
        alt={alt}
        onLoad={() => setLoaded(true)}
        onError={handleError}
        className={`relative z-10 h-full w-full select-none ${fitClass} ${
          loaded ? "opacity-100" : "opacity-0"
        }`}
      />

      {!loaded && (
        <div className="absolute inset-0 z-20 flex flex-col items-center justify-center gap-3 bg-neutral-950/90 text-slate-300">
          <div
            className={`h-12 w-12 animate-spin rounded-full border-4 border-t-transparent ${
              accentColor === "red" ? "border-[#ed1c24]" : "border-[#0066b3]"
            }`}
          />
          <span className="text-xs font-semibold uppercase tracking-widest text-slate-400">
            Connecting {accentColor} feed...
          </span>
        </div>
      )}

      {children}
    </div>
  );
};
