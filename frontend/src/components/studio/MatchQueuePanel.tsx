import React, { useEffect, useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  ListOrdered,
  Play,
  Plus,
  Trash2,
  Upload,
  Users
} from "lucide-react";
import { apiRequest } from "../../lib/api";
import type { MatchQueueItem, MatchStateSnapshot } from "../../types/api";

interface MatchQueuePanelProps {
  state: MatchStateSnapshot;
  onStateChange: (s: MatchStateSnapshot) => void;
  onNotify: (msg: string, isError?: boolean) => void;
}

export const MatchQueuePanel: React.FC<MatchQueuePanelProps> = ({
  state,
  onStateChange,
  onNotify
}) => {
  const [quickRed, setQuickRed] = useState(state.teams.red);
  const [quickBlue, setQuickBlue] = useState(state.teams.blue);
  const [rosterText, setRosterText] = useState(() => state.teamList.join("\n"));

  const [newRed, setNewRed] = useState(state.teamList[0] || "Red Team");
  const [newBlue, setNewBlue] = useState(state.teamList[1] || "Blue Team");
  const [newRound, setNewRound] = useState("");
  const [importText, setImportText] = useState("");
  const [showImport, setShowImport] = useState(false);

  useEffect(() => {
    setQuickRed(state.teams.red);
    setQuickBlue(state.teams.blue);
  }, [state.teams.red, state.teams.blue]);

  useEffect(() => {
    setRosterText(state.teamList.join("\n"));
  }, [state.teamList]);

  const applyQuickTeams = async () => {
    try {
      const next = await apiRequest<MatchStateSnapshot>("/api/teams", {
        method: "POST",
        body: JSON.stringify({ red: quickRed, blue: quickBlue })
      });
      onStateChange(next);
      onNotify("Updated active teams");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Failed updating teams", true);
    }
  };

  const saveRoster = async () => {
    try {
      const next = await apiRequest<MatchStateSnapshot>("/api/team-list", {
        method: "POST",
        body: JSON.stringify({ text: rosterText })
      });
      onStateChange(next);
      onNotify("Saved team roster (teams.txt)");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Failed saving roster", true);
    }
  };

  const addMatch = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      const next = await apiRequest<MatchStateSnapshot>("/api/matches", {
        method: "POST",
        body: JSON.stringify({ red: newRed, blue: newBlue, round_label: newRound, notes: "" })
      });
      onStateChange(next);
      setNewRound("");
      onNotify("Added match to queue");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Failed adding match", true);
    }
  };

  const moveMatch = async (idx: number, dir: -1 | 1) => {
    const target = idx + dir;
    if (target < 0 || target >= state.matchQueue.length) return;
    const ids = state.matchQueue.map((m) => m.id);
    [ids[idx], ids[target]] = [ids[target], ids[idx]];
    try {
      const next = await apiRequest<MatchStateSnapshot>("/api/matches/reorder", {
        method: "POST",
        body: JSON.stringify({ ids })
      });
      onStateChange(next);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Failed reordering", true);
    }
  };

  const loadMatch = async (match: MatchQueueItem) => {
    try {
      const next = await apiRequest<MatchStateSnapshot>(`/api/matches/${match.id}/load`, {
        method: "POST"
      });
      onStateChange(next);
      onNotify(`Loaded ${match.red} vs ${match.blue}`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Failed loading match", true);
    }
  };

  const deleteMatch = async (id: string) => {
    try {
      const next = await apiRequest<MatchStateSnapshot>(`/api/matches/${id}`, {
        method: "DELETE"
      });
      onStateChange(next);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Failed deleting match", true);
    }
  };

  const handleImport = async (replace: boolean) => {
    try {
      const next = await apiRequest<MatchStateSnapshot>("/api/matches/import", {
        method: "POST",
        body: JSON.stringify({ text: importText, replace })
      });
      onStateChange(next);
      setImportText("");
      setShowImport(false);
      onNotify("Imported match schedule");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Import failed", true);
    }
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    file.text().then((txt) => setImportText(txt));
  };

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
      {/* Match Queue */}
      <div className="space-y-4 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900 lg:col-span-8">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <ListOrdered className="h-4 w-4 text-amber-500" />
            <h2 className="text-sm font-bold text-slate-900 dark:text-white">
              Match Queue & Schedule ({state.matchQueue.length})
            </h2>
          </div>

          <button
            type="button"
            onClick={() => setShowImport((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
          >
            <Upload className="h-3.5 w-3.5" />
            Import CSV / TXT
          </button>
        </div>

        {showImport && (
          <div className="space-y-2 rounded-xl border border-amber-500/30 bg-amber-500/5 p-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-slate-700 dark:text-slate-200">
                Paste lines (<code>Red, Blue, Round</code> or <code>Red vs Blue</code>) or upload .csv / .txt:
              </span>
              <input type="file" accept=".csv,.txt" onChange={handleFileUpload} className="text-[11px]" />
            </div>
            <textarea
              rows={4}
              value={importText}
              onChange={(e) => setImportText(e.target.value)}
              placeholder={"RoboKnights, CyberHawks, Round 1\nTechnoTitans vs BrickBuilders"}
              className="w-full rounded-lg border border-slate-200 bg-white p-2 font-mono text-xs dark:border-slate-700 dark:bg-slate-950"
            />
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => handleImport(false)}
                className="rounded-lg bg-amber-500 px-3 py-1.5 font-bold text-slate-950"
              >
                Append to Queue
              </button>
              <button
                type="button"
                onClick={() => handleImport(true)}
                className="rounded-lg bg-rose-600 px-3 py-1.5 font-bold text-white"
              >
                Replace Queue
              </button>
            </div>
          </div>
        )}

        <form onSubmit={addMatch} className="grid grid-cols-1 gap-2 sm:grid-cols-12">
          <input
            type="text"
            list="team-roster-options"
            value={newRed}
            onChange={(e) => setNewRed(e.target.value)}
            placeholder="Red Team"
            className="rounded-lg border border-red-500/30 bg-slate-50 px-2.5 py-1.5 text-xs dark:bg-slate-800 sm:col-span-4"
          />
          <input
            type="text"
            list="team-roster-options"
            value={newBlue}
            onChange={(e) => setNewBlue(e.target.value)}
            placeholder="Blue Team"
            className="rounded-lg border border-blue-500/30 bg-slate-50 px-2.5 py-1.5 text-xs dark:bg-slate-800 sm:col-span-4"
          />
          <input
            type="text"
            value={newRound}
            onChange={(e) => setNewRound(e.target.value)}
            placeholder="Round (e.g. R1 M2)"
            className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-800 sm:col-span-2"
          />
          <button
            type="submit"
            className="inline-flex items-center justify-center gap-1 rounded-lg bg-amber-500 px-3 py-1.5 text-xs font-bold text-slate-950 hover:bg-amber-400 sm:col-span-2"
          >
            <Plus className="h-3.5 w-3.5" />
            Add
          </button>
        </form>

        <datalist id="team-roster-options">
          {state.teamList.map((t) => (
            <option key={t} value={t} />
          ))}
        </datalist>

        <div className="max-h-[340px] divide-y divide-slate-100 overflow-y-auto rounded-xl border border-slate-200 dark:divide-slate-800 dark:border-slate-800">
          {state.matchQueue.length === 0 ? (
            <div className="p-6 text-center text-xs text-slate-500 dark:text-slate-400">
              No scheduled matches yet. Add a matchup above or import a CSV/TXT schedule.
            </div>
          ) : (
            state.matchQueue.map((m, idx) => {
              const isActive = state.activeMatchId === m.id;
              return (
                <div
                  key={m.id}
                  className={`flex flex-wrap items-center justify-between gap-2 px-3 py-2 text-xs ${
                    isActive ? "bg-amber-500/10" : "hover:bg-slate-50 dark:hover:bg-slate-800/40"
                  }`}
                >
                  <div className="flex min-w-0 items-center gap-2">
                    <span className="font-mono text-[11px] text-slate-400">#{idx + 1}</span>
                    {m.round_label && (
                      <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-bold uppercase dark:bg-slate-800">
                        {m.round_label}
                      </span>
                    )}
                    <span className="truncate font-bold text-red-600 dark:text-red-400">{m.red}</span>
                    <span className="text-slate-400">vs</span>
                    <span className="truncate font-bold text-blue-600 dark:text-blue-400">{m.blue}</span>
                  </div>

                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() => moveMatch(idx, -1)}
                      disabled={idx === 0}
                      className="rounded p-1 text-slate-500 hover:bg-slate-200 disabled:opacity-30 dark:hover:bg-slate-700"
                    >
                      <ArrowUp className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => moveMatch(idx, 1)}
                      disabled={idx === state.matchQueue.length - 1}
                      className="rounded p-1 text-slate-500 hover:bg-slate-200 disabled:opacity-30 dark:hover:bg-slate-700"
                    >
                      <ArrowDown className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => loadMatch(m)}
                      className="inline-flex items-center gap-1 rounded-md bg-emerald-500/15 px-2 py-1 font-semibold text-emerald-700 hover:bg-emerald-500/25 dark:text-emerald-300"
                    >
                      <Play className="h-3 w-3" />
                      Load
                    </button>
                    <button
                      type="button"
                      onClick={() => deleteMatch(m.id)}
                      className="rounded p-1 text-rose-500 hover:bg-rose-500/15"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              );
            })
          )}
        </div>
      </div>

      {/* Quick Team Picker + Roster Editor */}
      <div className="space-y-4 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900 lg:col-span-4">
        <div className="flex items-center gap-2">
          <Users className="h-4 w-4 text-amber-500" />
          <h2 className="text-sm font-bold text-slate-900 dark:text-white">
            Quick Teams & Roster
          </h2>
        </div>

        <div className="space-y-2 text-xs">
          <label className="block">
            <span className="font-semibold text-red-600 dark:text-red-400">Red Team</span>
            <input
              type="text"
              list="team-roster-options"
              value={quickRed}
              onChange={(e) => setQuickRed(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 dark:border-slate-700 dark:bg-slate-800"
            />
          </label>
          <label className="block">
            <span className="font-semibold text-blue-600 dark:text-blue-400">Blue Team</span>
            <input
              type="text"
              list="team-roster-options"
              value={quickBlue}
              onChange={(e) => setQuickBlue(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 dark:border-slate-700 dark:bg-slate-800"
            />
          </label>
          <button
            type="button"
            onClick={applyQuickTeams}
            className="w-full rounded-lg bg-slate-900 py-2 text-xs font-bold text-white hover:bg-slate-800 dark:bg-slate-100 dark:text-slate-950"
          >
            Set Active Teams
          </button>
        </div>

        <div className="border-t border-slate-200 pt-3 dark:border-slate-800">
          <label className="block text-xs">
            <span className="font-semibold text-slate-700 dark:text-slate-200">
              Team Roster (<code>teams.txt</code>, one per line)
            </span>
            <textarea
              rows={6}
              value={rosterText}
              onChange={(e) => setRosterText(e.target.value)}
              className="mt-1.5 w-full rounded-lg border border-slate-200 bg-slate-50 p-2 font-mono text-xs dark:border-slate-700 dark:bg-slate-950"
            />
          </label>
          <button
            type="button"
            onClick={saveRoster}
            className="mt-2 w-full rounded-lg border border-slate-200 bg-slate-50 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
          >
            Save Roster
          </button>
        </div>
      </div>
    </div>
  );
};
