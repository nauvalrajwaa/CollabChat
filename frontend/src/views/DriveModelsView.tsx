import React, { useMemo, useState } from "react";
import {
  Download,
  HardDrive,
  Loader2,
  Play,
  RefreshCw,
  Trash2,
  XCircle,
} from "lucide-react";
import type {
  ColabSessionInfo,
  DownloadJob,
  DriveModelsResponse,
  GpuTier,
} from "../types/api";
import {
  cancelDriveDownload,
  deleteDriveModel,
  downloadToDrive,
  mountSessionDrive,
  syncDriveModels,
} from "../lib/api";
import {
  formatBytes,
  formatRelativeTime,
  getFitBadgeStyle,
} from "../lib/format";
import type { LoadModelPrefill } from "../components/LoadModelModal";

interface DriveModelsViewProps {
  driveModels: DriveModelsResponse | null;
  downloads: DownloadJob[];
  sessions: ColabSessionInfo[];
  activeSessionName: string | null;
  selectedGpu: GpuTier;
  onRefreshDrive: () => Promise<void>;
  onOpenLoadModal: (prefill: LoadModelPrefill) => void;
}

export const DriveModelsView: React.FC<DriveModelsViewProps> = ({
  driveModels,
  downloads,
  sessions,
  activeSessionName,
  selectedGpu,
  onRefreshDrive,
  onOpenLoadModal,
}) => {
  const [formatFilter, setFormatFilter] = useState<"all" | "gguf" | "safetensors">("all");
  const [quickRepo, setQuickRepo] = useState("");
  const [quickFilename, setQuickFilename] = useState("");
  const [useCpuVm, setUseCpuVm] = useState(true);
  const [autoStopCpu, setAutoStopCpu] = useState(true);
  const [syncing, setSyncing] = useState(false);
  const [mounting, setMounting] = useState(false);
  const [quickSubmitting, setQuickSubmitting] = useState(false);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const activeSession = useMemo(
    () => sessions.find((s) => s.name === activeSessionName) ?? sessions[0] ?? null,
    [sessions, activeSessionName]
  );

  const handleSync = async () => {
    setSyncing(true);
    setError(null);
    try {
      await syncDriveModels(activeSession?.name);
      await onRefreshDrive();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSyncing(false);
    }
  };

  const handleMount = async () => {
    if (!activeSession) return;
    setMounting(true);
    setError(null);
    try {
      await mountSessionDrive(activeSession.name);
      await onRefreshDrive();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setMounting(false);
    }
  };

  const handleQuickDownload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!quickRepo.trim()) return;
    setQuickSubmitting(true);
    setError(null);
    try {
      await downloadToDrive({
        repo_id: quickRepo.trim(),
        filename: quickFilename.trim() || null,
        engine_hint: quickFilename.trim().toLowerCase().endsWith(".gguf")
          ? "llama.cpp"
          : "vllm",
        use_cheap_cpu_vm: useCpuVm,
        auto_stop_cpu_vm: autoStopCpu,
      });
      setQuickRepo("");
      setQuickFilename("");
      await onRefreshDrive();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setQuickSubmitting(false);
    }
  };

  const handleDeleteModel = async (id: string) => {
    setError(null);
    try {
      await deleteDriveModel(id);
      setConfirmDeleteId(null);
      await onRefreshDrive();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const models = useMemo(() => {
    const all = driveModels?.models ?? [];
    if (formatFilter === "all") return all;
    return all.filter((m) => m.format === formatFilter);
  }, [driveModels, formatFilter]);

  return (
    <div className="h-full overflow-y-auto p-5 space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold flex items-center gap-2 text-[var(--color-foreground)]">
            <HardDrive className="w-5 h-5 text-emerald-400" />
            My Google Drive Models
          </h1>
          <div className="flex flex-wrap items-center gap-2 text-xs text-[var(--color-muted-foreground)] mt-1 font-mono-tech">
            <span>{driveModels?.drive_root ?? "/content/drive/MyDrive/CollabChat/models"}</span>
            <span>·</span>
            <span>{formatBytes(driveModels?.total_size_bytes)} stored</span>
            <span>·</span>
            <span>Synced {formatRelativeTime(driveModels?.last_synced_at)}</span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span
            className={`px-2.5 py-1 rounded-full text-xs font-mono-tech border ${
              driveModels?.drive_mounted
                ? "bg-emerald-500/15 text-emerald-400 border-emerald-500/35"
                : "bg-[var(--color-muted)] text-[var(--color-muted-foreground)] border-[var(--color-border)]"
            }`}
          >
            {driveModels?.drive_mounted
              ? "Drive Mounted"
              : "Cached locally · mount Drive to refresh"}
          </span>

          {activeSession && !driveModels?.drive_mounted && (
            <button
              type="button"
              onClick={() => void handleMount()}
              disabled={mounting}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-amber-500/45 bg-amber-500/10 text-amber-300 text-xs font-medium hover:bg-amber-500/20 cursor-pointer"
            >
              {mounting ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <HardDrive className="w-3.5 h-3.5" />
              )}
              Mount Drive
            </button>
          )}

          <button
            type="button"
            onClick={() => void handleSync()}
            disabled={syncing}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-emerald-500 text-slate-950 hover:bg-emerald-400 disabled:opacity-60 cursor-pointer"
          >
            {syncing ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <RefreshCw className="w-3.5 h-3.5" />
            )}
            Sync from Drive
          </button>
        </div>
      </div>

      {/* Quick Download HF Repo to Drive */}
      <form
        onSubmit={handleQuickDownload}
        className="rounded-xl border p-4 space-y-3"
        style={{
          backgroundColor: "var(--color-card)",
          borderColor: "var(--color-border)",
        }}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-xs font-semibold text-[var(--color-foreground)]">
            Quick Download HF Repo to Google Drive
          </div>
          <div className="flex flex-wrap items-center gap-4 text-xs text-[var(--color-muted-foreground)]">
            <label className="flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={useCpuVm}
                onChange={(e) => setUseCpuVm(e.target.checked)}
                className="accent-emerald-500"
              />
              Use Cheap CPU VM (~0.10 CU/hr)
            </label>
            <label className="flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={autoStopCpu}
                onChange={(e) => setAutoStopCpu(e.target.checked)}
                disabled={!useCpuVm}
                className="accent-emerald-500"
              />
              Auto-stop CPU VM
            </label>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-12 gap-2.5">
          <input
            type="text"
            value={quickRepo}
            onChange={(e) => setQuickRepo(e.target.value)}
            placeholder="Repo ID (e.g. unsloth/Qwen3-14B-GGUF)"
            className="md:col-span-5 px-3 py-2 rounded-lg border text-xs font-mono-tech"
            style={{
              backgroundColor: "var(--color-background)",
              borderColor: "var(--color-border)",
              color: "var(--color-foreground)",
            }}
          />
          <input
            type="text"
            value={quickFilename}
            onChange={(e) => setQuickFilename(e.target.value)}
            placeholder="Filename (e.g. Qwen3-14B-UD-Q4_K_XL.gguf, optional)"
            className="md:col-span-5 px-3 py-2 rounded-lg border text-xs font-mono-tech"
            style={{
              backgroundColor: "var(--color-background)",
              borderColor: "var(--color-border)",
              color: "var(--color-foreground)",
            }}
          />
          <button
            type="submit"
            disabled={quickSubmitting || !quickRepo.trim()}
            className="md:col-span-2 flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg text-xs font-semibold bg-emerald-500 text-slate-950 hover:bg-emerald-400 disabled:opacity-50 cursor-pointer"
          >
            {quickSubmitting ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Download className="w-3.5 h-3.5" />
            )}
            Download
          </button>
        </div>
      </form>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-300">
          {error}
        </div>
      )}

      {/* Active Downloads Queue */}
      {downloads.length > 0 && (
        <section className="space-y-2.5">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--color-muted-foreground)]">
            Download Queue ({downloads.length})
          </h2>
          <div className="space-y-2">
            {downloads.map((job) => {
              const isActive =
                job.status === "queued" ||
                job.status === "provisioning" ||
                job.status === "mounting_drive" ||
                job.status === "downloading";
              return (
                <div
                  key={job.id}
                  className="rounded-xl border p-3.5 space-y-2"
                  style={{
                    backgroundColor: "var(--color-card)",
                    borderColor: "var(--color-border)",
                  }}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="text-xs font-mono-tech font-semibold text-[var(--color-foreground)] truncate">
                          {job.filename || job.repo_id}
                        </span>
                        {job.used_cpu_vm && (
                          <span className="px-1.5 py-0.5 rounded text-[10px] font-mono-tech bg-emerald-500/15 text-emerald-400">
                            CPU VM
                          </span>
                        )}
                        <span
                          className={`px-1.5 py-0.5 rounded text-[10px] font-mono-tech uppercase ${
                            job.status === "completed"
                              ? "bg-emerald-500/15 text-emerald-400"
                              : job.status === "failed"
                                ? "bg-rose-500/15 text-rose-400"
                                : job.status === "cancelled"
                                  ? "bg-slate-500/20 text-slate-400"
                                  : "bg-amber-500/15 text-amber-300"
                          }`}
                        >
                          {job.status}
                        </span>
                      </div>
                      <div className="text-[11px] font-mono-tech text-[var(--color-muted-foreground)] mt-0.5">
                        {job.message || job.target_drive_path}
                      </div>
                    </div>

                    <div className="flex items-center gap-3">
                      <div className="text-right font-mono-tech text-xs">
                        <div className="text-[var(--color-foreground)]">
                          {job.progress_pct.toFixed(1)}% ·{" "}
                          {job.speed_mbps > 0 ? `${job.speed_mbps.toFixed(1)} MB/s` : "—"}
                        </div>
                        <div className="text-[10px] text-[var(--color-muted-foreground)]">
                          {formatBytes(job.downloaded_bytes)} /{" "}
                          {formatBytes(job.total_bytes)}
                        </div>
                      </div>
                      {isActive && (
                        <button
                          type="button"
                          onClick={() => void cancelDriveDownload(job.id)}
                          className="p-1.5 rounded-lg text-rose-400 hover:bg-rose-500/15 cursor-pointer"
                          title="Cancel download"
                        >
                          <XCircle className="w-4 h-4" />
                        </button>
                      )}
                    </div>
                  </div>

                  <div className="w-full h-1.5 rounded-full bg-[var(--color-muted)] overflow-hidden">
                    <div
                      className={`h-full rounded-full transition-all duration-300 ${
                        job.status === "failed" ? "bg-rose-500" : "bg-emerald-500"
                      }`}
                      style={{ width: `${Math.min(100, job.progress_pct)}%` }}
                    />
                  </div>
                  {job.error && (
                    <div className="text-xs text-rose-300">{job.error}</div>
                  )}
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Cached / Synced Drive Models Table */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--color-muted-foreground)]">
            Stored Models ({models.length})
          </h2>
          <div className="flex items-center gap-1.5">
            {(["all", "gguf", "safetensors"] as const).map((f) => (
              <button
                key={f}
                type="button"
                onClick={() => setFormatFilter(f)}
                className={`px-2.5 py-1 rounded-md text-xs font-mono-tech transition-colors cursor-pointer ${
                  formatFilter === f
                    ? "bg-emerald-500/15 text-emerald-400 border border-emerald-500/35"
                    : "text-[var(--color-muted-foreground)] border border-[var(--color-border)]"
                }`}
              >
                {f === "all" ? "All" : f === "gguf" ? "GGUF" : "vLLM Safetensors"}
              </button>
            ))}
          </div>
        </div>

        {models.length === 0 ? (
          <div
            className="rounded-xl border border-dashed p-10 text-center text-xs text-[var(--color-muted-foreground)]"
            style={{ borderColor: "var(--color-border)" }}
          >
            No models cached from Google Drive yet. Download one from Discover or click &quot;Sync from Drive&quot;.
          </div>
        ) : (
          <div
            className="rounded-xl border overflow-hidden"
            style={{
              backgroundColor: "var(--color-card)",
              borderColor: "var(--color-border)",
            }}
          >
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr
                    className="border-b text-[11px] uppercase tracking-wider text-[var(--color-muted-foreground)]"
                    style={{
                      borderColor: "var(--color-border)",
                      backgroundColor: "var(--color-surface-elevated)",
                    }}
                  >
                    <th className="py-2.5 px-4">Model</th>
                    <th className="py-2.5 px-3">Quant / Engine</th>
                    <th className="py-2.5 px-3">Size</th>
                    <th className="py-2.5 px-3">VRAM Fit (T4 / L4 / A100)</th>
                    <th className="py-2.5 px-4 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--color-border)]/60">
                  {models.map((m) => (
                    <tr
                      key={m.id}
                      className="hover:bg-[var(--color-muted)]/30 transition-colors"
                    >
                      <td className="py-3 px-4">
                        <div className="font-semibold text-[var(--color-foreground)]">
                          {m.name}
                        </div>
                        <div className="text-[11px] font-mono-tech text-[var(--color-muted-foreground)] truncate max-w-xs">
                          {m.drive_path}
                        </div>
                      </td>
                      <td className="py-3 px-3 font-mono-tech">
                        <span className="px-1.5 py-0.5 rounded bg-[var(--color-muted)] text-[var(--color-foreground)] mr-1.5">
                          {m.quantization}
                        </span>
                        <span className="text-[var(--color-muted-foreground)]">
                          {m.engine_hint}
                        </span>
                      </td>
                      <td className="py-3 px-3 font-mono-tech text-[var(--color-foreground)]">
                        {formatBytes(m.size_bytes)}
                      </td>
                      <td className="py-3 px-3">
                        <div className="flex flex-wrap gap-1">
                          {(["T4", "L4", "A100"] as const).map((tier) => {
                            const fit = m.fit_by_gpu[tier];
                            if (!fit) return null;
                            const st = getFitBadgeStyle(fit.fit);
                            return (
                              <span
                                key={tier}
                                className={`px-1.5 py-0.5 rounded text-[10px] font-mono-tech ${st.className}`}
                                title={fit.label}
                              >
                                {tier}: {st.shortLabel}
                              </span>
                            );
                          })}
                        </div>
                      </td>
                      <td className="py-3 px-4 text-right">
                        <div className="inline-flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() =>
                              onOpenLoadModal({
                                source: "drive",
                                driveModelId: m.id,
                                engine: m.engine_hint,
                                gpu: selectedGpu === "CPU" ? "L4" : selectedGpu,
                                sizeGb: m.size_bytes / 1024 ** 3,
                              })
                            }
                            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-emerald-500 text-slate-950 hover:bg-emerald-400 cursor-pointer"
                          >
                            <Play className="w-3 h-3 fill-current" />
                            Load on GPU
                          </button>
                          {confirmDeleteId === m.id ? (
                            <div className="inline-flex items-center gap-1">
                              <button
                                type="button"
                                onClick={() => void handleDeleteModel(m.id)}
                                className="px-2 py-1 rounded bg-rose-500 text-white text-[11px] font-semibold cursor-pointer"
                              >
                                Confirm
                              </button>
                              <button
                                type="button"
                                onClick={() => setConfirmDeleteId(null)}
                                className="px-2 py-1 rounded border border-[var(--color-border)] text-[11px] cursor-pointer"
                              >
                                Cancel
                              </button>
                            </div>
                          ) : (
                            <button
                              type="button"
                              onClick={() => setConfirmDeleteId(m.id)}
                              className="p-1.5 rounded-lg text-[var(--color-muted-foreground)] hover:text-rose-400 hover:bg-rose-500/10 cursor-pointer"
                              title="Delete model from Drive"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>
    </div>
  );
};
