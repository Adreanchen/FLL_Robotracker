import React, { useEffect, useRef, useState } from "react";
import {
  Check,
  Eraser,
  Pause,
  Play,
  Plus,
  Redo2,
  RotateCcw,
  Sparkles,
  Trash2,
  Undo2
} from "lucide-react";
import { apiRequest } from "../../lib/api";
import type { ExclusionZone, MatchStateSnapshot, Point2D, TableZoneConfig } from "../../types/api";

interface PolygonCanvasEditorProps {
  state: MatchStateSnapshot;
  onStateChange: (s: MatchStateSnapshot) => void;
  onNotify: (msg: string, isError?: boolean) => void;
}

type ToolMode =
  | "edit_red"
  | "edit_blue"
  | "draw_red"
  | "draw_blue"
  | "draw_excl_red"
  | "draw_excl_blue";

type DragState =
  | { type: "vertex"; side: "red" | "blue"; exclId: string | null; idx: number }
  | {
      type: "body";
      side: "red" | "blue";
      exclId: string | null;
      startMouse: Point2D;
      startPoints: Point2D[];
    };

function cloneZones(z: TableZoneConfig): TableZoneConfig {
  return JSON.parse(JSON.stringify(z)) as TableZoneConfig;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, Number(v.toFixed(5))));
}

export const PolygonCanvasEditor: React.FC<PolygonCanvasEditorProps> = ({
  state,
  onStateChange,
  onNotify
}) => {
  const [zones, setZones] = useState<TableZoneConfig>(() => cloneZones(state.zones));
  const [undoStack, setUndoStack] = useState<TableZoneConfig[]>([]);
  const [redoStack, setRedoStack] = useState<TableZoneConfig[]>([]);
  const [tool, setTool] = useState<ToolMode>("edit_red");
  const [draftPoints, setDraftPoints] = useState<Point2D[]>([]);
  const [frozenUrl, setFrozenUrl] = useState<string | null>(null);
  const [channel, setChannel] = useState<"primary" | "secondary">("primary");
  const [saving, setSaving] = useState(false);

  const imgRef = useRef<HTMLImageElement | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const dragRef = useRef<DragState | null>(null);
  const preDragSnapshotRef = useRef<TableZoneConfig | null>(null);

  useEffect(() => {
    setZones(cloneZones(state.zones));
  }, [state.zones]);

  useEffect(() => {
    return () => {
      if (frozenUrl) URL.revokeObjectURL(frozenUrl);
    };
  }, [frozenUrl]);

  useEffect(() => {
    return () => {
      const img = imgRef.current;
      if (img) {
        img.src = "";
        img.removeAttribute("src");
      }
    };
  }, []);

  const commitChange = (next: TableZoneConfig) => {
    setUndoStack((u) => [...u.slice(-19), cloneZones(zones)]);
    setRedoStack([]);
    setZones(next);
  };

  const handleUndo = () => {
    if (undoStack.length === 0) return;
    const prev = undoStack[undoStack.length - 1];
    setUndoStack((u) => u.slice(0, -1));
    setRedoStack((r) => [...r, cloneZones(zones)]);
    setZones(prev);
  };

  const handleRedo = () => {
    if (redoStack.length === 0) return;
    const next = redoStack[redoStack.length - 1];
    setRedoStack((r) => r.slice(0, -1));
    setUndoStack((u) => [...u, cloneZones(zones)]);
    setZones(next);
  };

  const getNormPos = (clientX: number, clientY: number): Point2D => {
    const svg = svgRef.current;
    if (!svg) return { x: 0.5, y: 0.5 };
    const rect = svg.getBoundingClientRect();
    return {
      x: clamp01((clientX - rect.left) / Math.max(1, rect.width)),
      y: clamp01((clientY - rect.top) / Math.max(1, rect.height))
    };
  };

  const toggleFreeze = async () => {
    if (frozenUrl) {
      URL.revokeObjectURL(frozenUrl);
      setFrozenUrl(null);
      return;
    }
    try {
      const res = await fetch(`/api/raw-frame?channel=${channel}`, { credentials: "include" });
      if (!res.ok) throw new Error("Failed capturing frame");
      const blob = await res.blob();
      setFrozenUrl(URL.createObjectURL(blob));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Could not freeze frame", true);
    }
  };

  const finishDraft = () => {
    if (draftPoints.length < 3) {
      setDraftPoints([]);
      return;
    }
    const next = cloneZones(zones);
    if (tool === "draw_red") {
      next.red.points = draftPoints;
      setTool("edit_red");
    } else if (tool === "draw_blue") {
      next.blue.points = draftPoints;
      setTool("edit_blue");
    } else if (tool === "draw_excl_red") {
      const excl: ExclusionZone = {
        id: `excl_${Date.now().toString(36)}`,
        label: `Red Excl ${next.red.exclusions.length + 1}`,
        points: draftPoints
      };
      next.red.exclusions.push(excl);
      setTool("edit_red");
    } else if (tool === "draw_excl_blue") {
      const excl: ExclusionZone = {
        id: `excl_${Date.now().toString(36)}`,
        label: `Blue Excl ${next.blue.exclusions.length + 1}`,
        points: draftPoints
      };
      next.blue.exclusions.push(excl);
      setTool("edit_blue");
    }
    next.calibrated = true;
    commitChange(next);
    setDraftPoints([]);
  };

  const handleSvgClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!tool.startsWith("draw_")) return;
    const pt = getNormPos(e.clientX, e.clientY);
    if (draftPoints.length >= 3) {
      const first = draftPoints[0];
      if (Math.hypot(pt.x - first.x, pt.y - first.y) < 0.025) {
        finishDraft();
        return;
      }
    }
    setDraftPoints((prev) => [...prev, pt]);
  };

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const drag = dragRef.current;
    if (!drag) return;
    const pt = getNormPos(e.clientX, e.clientY);

    setZones((prev) => {
      const next = cloneZones(prev);
      const targetPoly = drag.side === "red" ? next.red : next.blue;
      const points = drag.exclId
        ? targetPoly.exclusions.find((ex) => ex.id === drag.exclId)?.points
        : targetPoly.points;
      if (!points) return prev;

      if (drag.type === "vertex") {
        points[drag.idx] = pt;
      } else if (drag.type === "body") {
        const dx = pt.x - drag.startMouse.x;
        const dy = pt.y - drag.startMouse.y;
        const minX = Math.min(...drag.startPoints.map((p) => p.x));
        const maxX = Math.max(...drag.startPoints.map((p) => p.x));
        const minY = Math.min(...drag.startPoints.map((p) => p.y));
        const maxY = Math.max(...drag.startPoints.map((p) => p.y));
        const cdx = Math.max(-minX, Math.min(1 - maxX, dx));
        const cdy = Math.max(-minY, Math.min(1 - maxY, dy));
        drag.startPoints.forEach((orig, i) => {
          points[i] = { x: clamp01(orig.x + cdx), y: clamp01(orig.y + cdy) };
        });
      }
      next.calibrated = true;
      return next;
    });
  };

  const handlePointerUp = () => {
    if (dragRef.current && preDragSnapshotRef.current) {
      setUndoStack((u) => [...u.slice(-19), preDragSnapshotRef.current!]);
      setRedoStack([]);
    }
    dragRef.current = null;
    preDragSnapshotRef.current = null;
  };

  const insertEdgePoint = (
    side: "red" | "blue",
    exclId: string | null,
    afterIdx: number,
    mid: Point2D
  ) => {
    const next = cloneZones(zones);
    const poly = side === "red" ? next.red : next.blue;
    const pts = exclId ? poly.exclusions.find((ex) => ex.id === exclId)?.points : poly.points;
    if (!pts) return;
    pts.splice(afterIdx + 1, 0, mid);
    next.calibrated = true;
    commitChange(next);
  };

  const deleteVertex = (side: "red" | "blue", exclId: string | null, idx: number) => {
    const next = cloneZones(zones);
    const poly = side === "red" ? next.red : next.blue;
    const pts = exclId ? poly.exclusions.find((ex) => ex.id === exclId)?.points : poly.points;
    if (!pts || pts.length <= 3) {
      onNotify("Polygon requires at least 3 vertices", true);
      return;
    }
    pts.splice(idx, 1);
    next.calibrated = true;
    commitChange(next);
  };

  const deleteExclusion = (side: "red" | "blue", exclId: string) => {
    const next = cloneZones(zones);
    const poly = side === "red" ? next.red : next.blue;
    poly.exclusions = poly.exclusions.filter((ex) => ex.id !== exclId);
    commitChange(next);
  };

  const saveZones = async () => {
    setSaving(true);
    try {
      const payload = { ...zones, calibrated: true };
      const next = await apiRequest<MatchStateSnapshot>("/api/zones", {
        method: "POST",
        body: JSON.stringify(payload)
      });
      onStateChange(next);
      onNotify("Saved table polygons & exclusion zones");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Failed saving zones", true);
    } finally {
      setSaving(false);
    }
  };

  const autoDetect = async () => {
    try {
      const next = await apiRequest<MatchStateSnapshot>("/api/zones/auto-detect", { method: "POST" });
      onStateChange(next);
      onNotify("Auto-detected table boundaries");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Auto-detect failed", true);
    }
  };

  const resetZones = async () => {
    try {
      const next = await apiRequest<MatchStateSnapshot>("/api/zones/reset", { method: "POST" });
      onStateChange(next);
      onNotify("Reset zones to default rectangles");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Reset failed", true);
    }
  };

  const renderPolygonLayer = (
    side: "red" | "blue",
    points: Point2D[],
    exclId: string | null,
    isActive: boolean,
    stroke: string,
    fill: string
  ) => {
    const ptsAttr = points.map((p) => `${p.x * 1000},${p.y * 562.5}`).join(" ");
    return (
      <g key={`${side}-${exclId || "main"}`}>
        <polygon
          points={ptsAttr}
          fill={fill}
          stroke={stroke}
          strokeWidth={isActive ? 3 : 2}
          strokeDasharray={exclId ? "6 4" : undefined}
          className={isActive && !tool.startsWith("draw_") ? "cursor-move" : "pointer-events-none"}
          onPointerDown={(e) => {
            if (!isActive || tool.startsWith("draw_")) return;
            e.stopPropagation();
            preDragSnapshotRef.current = cloneZones(zones);
            dragRef.current = {
              type: "body",
              side,
              exclId,
              startMouse: getNormPos(e.clientX, e.clientY),
              startPoints: points.map((p) => ({ ...p }))
            };
          }}
        />

        {/* Edge midpoint handles to insert new vertices */}
        {isActive &&
          !tool.startsWith("draw_") &&
          points.map((p1, idx) => {
            const p2 = points[(idx + 1) % points.length];
            const mid = { x: (p1.x + p2.x) * 0.5, y: (p1.y + p2.y) * 0.5 };
            return (
              <circle
                key={`mid-${idx}`}
                cx={mid.x * 1000}
                cy={mid.y * 562.5}
                r={5}
                fill="#0f172a"
                stroke="#ffffff"
                strokeWidth={1.5}
                className="cursor-copy opacity-75 hover:opacity-100"
                onPointerDown={(e) => {
                  e.stopPropagation();
                  insertEdgePoint(side, exclId, idx, mid);
                }}
              />
            );
          })}

        {/* Draggable vertices (Right-click or Alt-click to delete) */}
        {isActive &&
          !tool.startsWith("draw_") &&
          points.map((p, idx) => (
            <circle
              key={`v-${idx}`}
              cx={p.x * 1000}
              cy={p.y * 562.5}
              r={7.5}
              fill={stroke}
              stroke="#ffffff"
              strokeWidth={2}
              className="cursor-grab active:cursor-grabbing"
              onContextMenu={(e) => {
                e.preventDefault();
                e.stopPropagation();
                deleteVertex(side, exclId, idx);
              }}
              onPointerDown={(e) => {
                e.stopPropagation();
                if (e.altKey) {
                  deleteVertex(side, exclId, idx);
                  return;
                }
                preDragSnapshotRef.current = cloneZones(zones);
                dragRef.current = { type: "vertex", side, exclId, idx };
              }}
            />
          ))}
      </g>
    );
  };

  const liveStreamUrl = channel === "secondary" ? "/stream/raw-secondary/control" : "/stream/raw/control";

  const toolButtons: { id: ToolMode; label: string; color: string }[] = [
    { id: "edit_red", label: "Edit Red", color: "bg-[#ed1c24] text-white" },
    { id: "edit_blue", label: "Edit Blue", color: "bg-[#0066b3] text-white" },
    { id: "draw_red", label: "Draw Red Poly", color: "bg-red-600 text-white" },
    { id: "draw_blue", label: "Draw Blue Poly", color: "bg-blue-600 text-white" },
    { id: "draw_excl_red", label: "+ Red Exclusion", color: "bg-amber-500 text-slate-950" },
    { id: "draw_excl_blue", label: "+ Blue Exclusion", color: "bg-amber-500 text-slate-950" }
  ];

  return (
    <div className="space-y-4">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-200 bg-white p-3.5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center gap-1.5">
          {toolButtons.map((b) => (
            <button
              key={b.id}
              type="button"
              onClick={() => {
                setDraftPoints([]);
                setTool(b.id);
              }}
              className={`rounded-lg px-2.5 py-1.5 text-xs font-semibold transition ${
                tool === b.id
                  ? b.color
                  : "bg-slate-100 text-slate-700 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
              }`}
            >
              {b.label}
            </button>
          ))}

          {tool.startsWith("draw_") && (
            <div className="ml-2 flex items-center gap-1.5">
              <button
                type="button"
                disabled={draftPoints.length < 3}
                onClick={finishDraft}
                className="inline-flex items-center gap-1 rounded-lg bg-emerald-500 px-2.5 py-1.5 text-xs font-bold text-slate-950 disabled:opacity-40"
              >
                <Check className="h-3.5 w-3.5" />
                Finish ({draftPoints.length} pts)
              </button>
              <button
                type="button"
                onClick={() => {
                  setDraftPoints([]);
                  setTool("edit_red");
                }}
                className="inline-flex items-center gap-1 rounded-lg bg-slate-200 px-2 py-1.5 text-xs font-semibold text-slate-800 dark:bg-slate-700 dark:text-slate-100"
              >
                <Eraser className="h-3.5 w-3.5" />
                Cancel
              </button>
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {state.cameraConfig.topology === "dual" && (
            <select
              value={channel}
              onChange={(e) => {
                setFrozenUrl(null);
                setChannel(e.target.value as "primary" | "secondary");
              }}
              className="rounded-lg border border-slate-200 bg-slate-50 px-2 py-1.5 text-xs font-semibold dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="primary">Primary Cam (Red)</option>
              <option value="secondary">Secondary Cam (Blue)</option>
            </select>
          )}

          <button
            type="button"
            onClick={toggleFreeze}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
          >
            {frozenUrl ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}
            {frozenUrl ? "Unfreeze" : "Freeze Frame"}
          </button>

          <button
            type="button"
            onClick={handleUndo}
            disabled={undoStack.length === 0}
            title="Undo"
            className="rounded-lg border border-slate-200 bg-slate-50 p-1.5 text-slate-700 disabled:opacity-40 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
          >
            <Undo2 className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={handleRedo}
            disabled={redoStack.length === 0}
            title="Redo"
            className="rounded-lg border border-slate-200 bg-slate-50 p-1.5 text-slate-700 disabled:opacity-40 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
          >
            <Redo2 className="h-4 w-4" />
          </button>

          <button
            type="button"
            onClick={autoDetect}
            className="inline-flex items-center gap-1 rounded-lg bg-indigo-500/15 px-2.5 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-500/25 dark:text-indigo-300"
          >
            <Sparkles className="h-3.5 w-3.5" />
            Auto-Detect
          </button>

          <button
            type="button"
            onClick={resetZones}
            className="inline-flex items-center gap-1 rounded-lg bg-slate-100 px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-200"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset Rects
          </button>

          <button
            type="button"
            disabled={saving}
            onClick={saveZones}
            className="inline-flex items-center gap-1 rounded-lg bg-emerald-500 px-3.5 py-1.5 text-xs font-bold text-slate-950 shadow hover:bg-emerald-400 disabled:opacity-50"
          >
            <Check className="h-3.5 w-3.5" />
            {saving ? "Saving..." : "Save Zones"}
          </button>
        </div>
      </div>

      {/* Interactive SVG Calibration Canvas */}
      <div className="relative overflow-hidden rounded-2xl border border-slate-200 bg-neutral-950 shadow-sm dark:border-slate-800">
        <div className="relative aspect-video w-full">
          <img
            ref={imgRef}
            src={frozenUrl || liveStreamUrl}
            alt="Calibration Raw Feed"
            className="h-full w-full select-none object-fill"
          />

          <svg
            ref={svgRef}
            viewBox="0 0 1000 562.5"
            preserveAspectRatio="none"
            onClick={handleSvgClick}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerLeave={handlePointerUp}
            className={`absolute inset-0 h-full w-full ${tool.startsWith("draw_") ? "cursor-crosshair" : ""}`}
          >
            <defs>
              <pattern id="exclHatch" width="12" height="12" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">
                <rect width="12" height="12" fill="rgba(245, 158, 11, 0.16)" />
                <line x1="0" y1="0" x2="0" y2="12" stroke="rgba(245, 158, 11, 0.7)" strokeWidth="3" />
              </pattern>
            </defs>

            {renderPolygonLayer(
              "red",
              zones.red.points,
              null,
              tool === "edit_red",
              "#ed1c24",
              "rgba(237, 28, 36, 0.14)"
            )}
            {zones.red.exclusions.map((ex) =>
              renderPolygonLayer("red", ex.points, ex.id, tool === "edit_red", "#f59e0b", "url(#exclHatch)")
            )}

            {renderPolygonLayer(
              "blue",
              zones.blue.points,
              null,
              tool === "edit_blue",
              "#0066b3",
              "rgba(0, 102, 179, 0.14)"
            )}
            {zones.blue.exclusions.map((ex) =>
              renderPolygonLayer("blue", ex.points, ex.id, tool === "edit_blue", "#f59e0b", "url(#exclHatch)")
            )}

            {/* Active drawing polyline */}
            {draftPoints.length > 0 && (
              <g>
                <polyline
                  points={draftPoints.map((p) => `${p.x * 1000},${p.y * 562.5}`).join(" ")}
                  fill="none"
                  stroke="#fbbf24"
                  strokeWidth={2.5}
                  strokeDasharray="6 4"
                />
                {draftPoints.map((p, idx) => (
                  <circle
                    key={idx}
                    cx={p.x * 1000}
                    cy={p.y * 562.5}
                    r={idx === 0 && draftPoints.length >= 3 ? 8 : 5.5}
                    fill={idx === 0 ? "#10b981" : "#fbbf24"}
                    stroke="#ffffff"
                    strokeWidth={1.5}
                  />
                ))}
              </g>
            )}
          </svg>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 bg-slate-950/90 px-4 py-2 text-xs text-slate-300">
          <span>
            Tip: Drag colored corners to reshape, click small white midpoint dots to add corners, Right-Click or Alt+Click a corner to remove it.
          </span>
          <div className="flex flex-wrap items-center gap-2">
            {zones.red.exclusions.map((ex) => (
              <button
                key={ex.id}
                type="button"
                onClick={() => deleteExclusion("red", ex.id)}
                className="inline-flex items-center gap-1 rounded bg-amber-500/20 px-2 py-0.5 text-[11px] font-semibold text-amber-300 hover:bg-rose-500/30 hover:text-rose-200"
              >
                <Trash2 className="h-3 w-3" />
                {ex.label}
              </button>
            ))}
            {zones.blue.exclusions.map((ex) => (
              <button
                key={ex.id}
                type="button"
                onClick={() => deleteExclusion("blue", ex.id)}
                className="inline-flex items-center gap-1 rounded bg-amber-500/20 px-2 py-0.5 text-[11px] font-semibold text-amber-300 hover:bg-rose-500/30 hover:text-rose-200"
              >
                <Trash2 className="h-3 w-3" />
                {ex.label}
              </button>
            ))}
            {zones.red.exclusions.length === 0 && zones.blue.exclusions.length === 0 && (
              <span className="inline-flex items-center gap-1 text-slate-400">
                <Plus className="h-3 w-3" /> Use "+ Exclusion" to mask referee/bin zones
              </span>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
