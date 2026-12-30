import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  Cpu,
  ExternalLink,
  HardDrive,
  Loader2,
  Play,
  PowerOff,
  RefreshCw,
  ShieldAlert,
  Terminal,
  Trash2,
  Zap,
} from "lucide-react";
import type {
  ColabSessionInfo,
  EngineLogEntry,
  EngineStatus,
  GpuSpec,
  GpuTelemetry,
  GpuTier,
  UsageInfo,
} from "../types/api";
import {
  createColabSession,
  deleteColabSession,
  getColabSessionUrl,
  mountSessionDrive,
  reconnectEngineTunnel,
  unloadEngineModel,
  updateIdlePolicy,
} from "../lib/api";
import { formatCu, formatRelativeTime, formatVram } from "../lib/format";

interface StudioViewProps {
  gpus: GpuSpec[];
  usage: UsageInfo | null;
  sessions: ColabSessionInfo[];
  activeSessionName: string | null;
  engineStatus: EngineStatus | null;
  telemetry: GpuTelemetry | null;
  logs: EngineLogEntry[];
  onRefreshAll: () => Promise<void>;
  onRefreshTelemetry: () => Promise<void>;
  onClearLogs: () => void;
}

export const StudioView: React.FC<StudioViewProps> = ({
  gpus,
  usage,
  sessions,
  activeSessionName,
  engineStatus,
  telemetry,
  logs,
  onRefreshAll,
  onRefreshTelemetry,
  onClearLogs,
}) => {
  const [provGpu, setProvGpu] = useState<GpuTier>("L4");
  const [highMem, setHighMem] = useState(false);
  const [autoMountDrive, setAutoMountDrive] = useState(true);
  const [allocating, setAllocating] = useState(false);
  const [busySession, setBusySession] = useState<string | null>(null);
  const [logLevelFilter, setLogLevelFilter] = useState<"all" | "info" | "warn" | "error">("all");
  const [autoScroll, setAutoScroll] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const logsEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (autoScroll) {
      logsEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [logs.length, autoScroll]);

  const selectedSpec = useMemo(
    () => gpus.find((g) => g.id === provGpu) ?? null,
    [gpus, provGpu]
  );

  const filteredLogs = useMemo(() => {
    if (logLevelFilter === "all") return logs;
    return logs.filter((l) => l.level === logLevelFilter);
  }, [logs, logLevelFilter]);

  const handleAllocate = async () => {
    setAllocating(true);
    setError(null);
    try {
      await createColabSession({
        gpu: provGpu,
        high_mem: selectedSpec?.supports_high_mem ? highMem : false,
        auto_mount_drive: autoMountDrive,
      });
      await onRefreshAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setAllocating(false);
    }
  };

  const handleMount = async (name: string) => {
    setBusySession(name);
    setError(null);
    try {
      await mountSessionDrive(name);
      await onRefreshAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusySession(null);
    }
  };

  const handleOpenColabWeb = async (name: string) => {
    setError(null);
    try {
      const { url } = await getColabSessionUrl(name);
      if (window.collabChatDesktop?.openExternal) {
        await window.collabChatDesktop.openExternal(url);
      } else {
        window.open(url, "_blank", "noopener,noreferrer");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleStopSession = async (name: string) => {
    setBusySession(name);
    setError(null);
    try {
      await deleteColabSession(name);
      await onRefreshAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusySession(null);
    }
  };

  const vramPct =
    telemetry && telemetry.available && telemetry.vram_total_mb > 0
      ? Math.min(100, Math.round((telemetry.vram_used_mb / telemetry.vram_total_mb) * 100))
      : 0;

  return (
    <div className="h-full overflow-y-auto p-5 space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold flex items-center gap-2 text-[var(--color-foreground)]">
            <Cpu className="w-5 h-5 text-emerald-400" />
            GPU &amp; Colab Runtime Studio
          </h1>
          <p className="text-xs text-[var(--color-muted-foreground)] mt-0.5">
            Allocate Google Colab VMs, monitor live nvidia-smi VRAM telemetry, and manage SSH tunnels
          </p>
        </div>

        <button
          type="button"
          onClick={() => void onRefreshAll()}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[var(--color-border)] text-xs font-medium hover:bg-[var(--color-muted)] cursor-pointer"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          Refresh Studio
        </button>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-300">
          {error}
        </div>
      )}

      {/* Quick Provision Bar */}
      <section
        className="rounded-xl border p-4 space-y-3.5"
        style={{
          backgroundColor: "var(--color-card)",
          borderColor: "var(--color-border)",
        }}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-xs font-semibold uppercase tracking-wider text-[var(--color-muted-foreground)]">
            Quick Provision Colab Runtime
          </div>
          {usage && (
            <div className="text-xs font-mono-tech text-[var(--color-muted-foreground)] flex items-center gap-1.5">
              <Zap className="w-3.5 h-3.5 text-amber-400" />
              Balance: <span className="text-[var(--color-foreground)] font-semibold">{formatCu(usage.balance)}</span>
            </div>
          )}
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
          {gpus.map((g) => {
            const active = provGpu === g.id;
            const hoursLeft =
              usage && g.est_cu_per_hour > 0
                ? usage.balance / g.est_cu_per_hour
                : null;
            return (
              <button
                key={g.id}
                type="button"
                onClick={() => setProvGpu(g.id)}
                className={`p-3 rounded-lg border text-left transition-all duration-150 cursor-pointer ${
                  active
                    ? "bg-emerald-500/15 border-emerald-500/55 ring-1 ring-emerald-500/40"
                    : "border-[var(--color-border)] hover:border-[var(--color-border-strong)]"
                }`}
                style={{ backgroundColor: active ? undefined : "var(--color-background)" }}
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-mono-tech font-bold text-[var(--color-foreground)]">
                    {g.id}
                  </span>
                  <span className="text-[11px] font-mono-tech text-emerald-400">
                    {g.vram_gb > 0 ? `${g.vram_gb}GB` : "CPU"}
                  </span>
                </div>
                <div className="text-[10px] font-mono-tech text-[var(--color-muted-foreground)] mt-1">
                  RAM {g.system_ram_gb}GB · {g.est_cu_range}
                </div>
                {hoursLeft !== null && (
                  <div className="text-[10px] font-mono-tech text-amber-300 mt-0.5">
                    ~{hoursLeft.toFixed(0)}h est.
                  </div>
                )}
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <div className="flex flex-wrap items-center gap-4 text-xs">
            {selectedSpec?.supports_high_mem && (
              <label className="flex items-center gap-1.5 text-[var(--color-foreground)] cursor-pointer">
                <input
                  type="checkbox"
                  checked={highMem}
                  onChange={(e) => setHighMem(e.target.checked)}
                  className="accent-emerald-500"
                />
                High-RAM ({selectedSpec.high_mem_ram_gb} GB)
              </label>
            )}
            <label className="flex items-center gap-1.5 text-[var(--color-foreground)] cursor-pointer">
              <input
                type="checkbox"
                checked={autoMountDrive}
                onChange={(e) => setAutoMountDrive(e.target.checked)}
                className="accent-emerald-500"
              />
              Auto-mount Google Drive
            </label>
          </div>

          <button
            type="button"
            onClick={() => void handleAllocate()}
            disabled={allocating}
            className="flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold bg-emerald-500 text-slate-950 hover:bg-emerald-400 disabled:opacity-60 cursor-pointer"
          >
            {allocating ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Play className="w-3.5 h-3.5 fill-current" />
            )}
            Allocate Runtime ({provGpu})
          </button>
        </div>
      </section>

      {/* Telemetry + Engine/Tunnel Control Grid */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {/* Live GPU Telemetry Cards */}
        <section
          className="xl:col-span-7 rounded-xl border p-4 space-y-4"
          style={{
            backgroundColor: "var(--color-card)",
            borderColor: "var(--color-border)",
          }}
        >
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[var(--color-muted-foreground)]">
              <Activity className="w-4 h-4 text-emerald-400" />
              Live GPU Telemetry (nvidia-smi)
            </div>
            <button
              type="button"
              onClick={() => void onRefreshTelemetry()}
              className="flex items-center gap-1 px-2.5 py-1 rounded-md border border-[var(--color-border)] text-[11px] hover:bg-[var(--color-muted)] cursor-pointer"
            >
              <RefreshCw className="w-3 h-3" />
              Sample
            </button>
          </div>

          <div className="space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-mono-tech font-semibold text-[var(--color-foreground)]">
                {telemetry?.available ? telemetry.gpu_name : "No active GPU attached"}
              </span>
              <span className="font-mono-tech text-[var(--color-muted-foreground)]">
                {telemetry?.available
                  ? `${formatVram(telemetry.vram_used_mb)} / ${formatVram(telemetry.vram_total_mb)} (${vramPct}%)`
                  : "0.0 / 0.0 GB"}
              </span>
            </div>
            <div className="w-full h-2.5 rounded-full bg-[var(--color-muted)] overflow-hidden">
              <div
                className={`h-full rounded-full transition-all duration-300 ${
                  vramPct > 90
                    ? "bg-rose-500"
                    : vramPct > 75
                      ? "bg-amber-400"
                      : "bg-emerald-500"
                }`}
                style={{ width: `${vramPct}%` }}
              />
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 font-mono-tech">
            <MetricTile
              label="GPU Util"
              value={telemetry?.available ? `${telemetry.gpu_util_pct.toFixed(0)}%` : "—"}
            />
            <MetricTile
              label="Temp"
              value={telemetry?.available ? `${telemetry.temp_c.toFixed(0)}°C` : "—"}
            />
            <MetricTile
              label="Power Draw"
              value={
                telemetry?.available
                  ? `${telemetry.power_w.toFixed(0)} / ${telemetry.power_limit_w.toFixed(0)}W`
                  : "—"
              }
            />
            <MetricTile
              label="System RAM"
              value={
                telemetry?.available
                  ? `${telemetry.ram_used_gb.toFixed(1)} / ${telemetry.ram_total_gb.toFixed(1)} GB`
                  : "—"
              }
            />
            <MetricTile
              label="VM NVMe Free"
              value={
                telemetry?.available ? `${telemetry.disk_free_gb.toFixed(1)} GB` : "—"
              }
            />
            <MetricTile
              label="Drive Free"
              value={
                telemetry?.available && telemetry.drive_free_gb !== null
                  ? `${telemetry.drive_free_gb.toFixed(1)} GB`
                  : "—"
              }
            />
            <MetricTile
              label="Session"
              value={telemetry?.session_name ?? activeSessionName ?? "None"}
            />
            <MetricTile
              label="Sampled"
              value={formatRelativeTime(telemetry?.sampled_at)}
            />
          </div>
        </section>

        {/* Engine & SSH Tunnel + CU Idle Guard */}
        <section
          className="xl:col-span-5 rounded-xl border p-4 space-y-4"
          style={{
            backgroundColor: "var(--color-card)",
            borderColor: "var(--color-border)",
          }}
        >
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-muted-foreground)]">
              Engine &amp; SSH Tunnel Control
            </span>
            <span
              className={`px-2 py-0.5 rounded-full text-[11px] font-mono-tech ${
                engineStatus?.state === "running"
                  ? "bg-emerald-500/15 text-emerald-400"
                  : "bg-[var(--color-muted)] text-[var(--color-muted-foreground)]"
              }`}
            >
              {engineStatus?.state ?? "idle"}
            </span>
          </div>

          <div
            className="rounded-lg border p-3 space-y-1.5 text-xs font-mono-tech"
            style={{
              backgroundColor: "var(--color-background)",
              borderColor: "var(--color-border)",
            }}
          >
            <div className="flex justify-between">
              <span className="text-[var(--color-muted-foreground)]">Engine / Mode</span>
              <span>
                {engineStatus?.engine ?? "—"} · {engineStatus?.storage_mode ?? "stage_nvme"}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--color-muted-foreground)]">SSH Tunnel</span>
              <span
                className={
                  engineStatus?.tunnel_connected ? "text-emerald-400" : "text-amber-300"
                }
              >
                {engineStatus?.tunnel_connected
                  ? `127.0.0.1:${engineStatus.tunnel_local_port} → VM:${engineStatus.remote_port}`
                  : "Disconnected"}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--color-muted-foreground)]">Context / KV</span>
              <span>
                {engineStatus?.context_length ?? 8192} · {engineStatus?.kv_cache_quant ?? "q8_0"}
              </span>
            </div>
          </div>

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => void reconnectEngineTunnel().then(onRefreshAll)}
              className="flex-1 px-3 py-1.5 rounded-lg border border-[var(--color-border-strong)] text-xs font-medium hover:bg-[var(--color-muted)] cursor-pointer"
            >
              Reconnect Tunnel
            </button>
            <button
              type="button"
              onClick={() => void unloadEngineModel(false).then(onRefreshAll)}
              className="flex-1 px-3 py-1.5 rounded-lg border border-[var(--color-border-strong)] text-xs font-medium hover:bg-[var(--color-muted)] cursor-pointer"
            >
              Unload Engine
            </button>
            <button
              type="button"
              onClick={() => void unloadEngineModel(true).then(onRefreshAll)}
              className="px-3 py-1.5 rounded-lg bg-rose-500/15 text-rose-400 border border-rose-500/40 text-xs font-medium hover:bg-rose-500/25 cursor-pointer"
            >
              Stop VM
            </button>
          </div>

          {/* Auto-Idle CU Guard */}
          <div
            className="rounded-lg border p-3 space-y-2"
            style={{
              backgroundColor: "var(--color-background)",
              borderColor: "var(--color-border)",
            }}
          >
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold flex items-center gap-1.5 text-[var(--color-foreground)]">
                <ShieldAlert className="w-3.5 h-3.5 text-amber-400" />
                Auto-Idle CU Guard
              </span>
              <select
                value={engineStatus?.idle_timeout_min ?? 45}
                onChange={(e) =>
                  void updateIdlePolicy(
                    Number(e.target.value),
                    engineStatus?.stop_vm_on_idle ?? true
                  ).then(onRefreshAll)
                }
                className="px-2 py-1 rounded border text-xs font-mono-tech"
                style={{
                  backgroundColor: "var(--color-card)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-foreground)",
                }}
              >
                <option value={0}>Off</option>
                <option value={15}>15m</option>
                <option value={30}>30m</option>
                <option value={45}>45m</option>
                <option value={60}>60m</option>
                <option value={120}>120m</option>
              </select>
            </div>
            <label className="flex items-center gap-2 text-xs text-[var(--color-muted-foreground)] cursor-pointer">
              <input
                type="checkbox"
                checked={engineStatus?.stop_vm_on_idle ?? true}
                onChange={(e) =>
                  void updateIdlePolicy(
                    engineStatus?.idle_timeout_min ?? 45,
                    e.target.checked
                  ).then(onRefreshAll)
                }
                className="accent-emerald-500"
              />
              Stop Colab VM on idle timeout (prevents CU waste)
            </label>
          </div>
        </section>
      </div>

      {/* Active Sessions Table */}
      <section
        className="rounded-xl border overflow-hidden"
        style={{
          backgroundColor: "var(--color-card)",
          borderColor: "var(--color-border)",
        }}
      >
        <div
          className="px-4 py-3 border-b flex items-center justify-between"
          style={{ borderColor: "var(--color-border)" }}
        >
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-muted-foreground)]">
            Active Colab Sessions ({sessions.length})
          </span>
        </div>

        {sessions.length === 0 ? (
          <div className="p-6 text-center text-xs text-[var(--color-muted-foreground)]">
            No running Colab sessions. Allocate a runtime above or load a model.
          </div>
        ) : (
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
                  <th className="py-2.5 px-4">Session</th>
                  <th className="py-2.5 px-3">Hardware / Shape</th>
                  <th className="py-2.5 px-3">Status</th>
                  <th className="py-2.5 px-3">Drive</th>
                  <th className="py-2.5 px-3">Proxy Token</th>
                  <th className="py-2.5 px-4 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--color-border)]/60 font-mono-tech">
                {sessions.map((s) => (
                  <tr key={s.name} className="hover:bg-[var(--color-muted)]/30">
                    <td className="py-2.5 px-4">
                      <div className="font-semibold text-[var(--color-foreground)]">
                        {s.name}
                      </div>
                      <div className="text-[10px] text-[var(--color-muted-foreground)]">
                        {s.endpoint}
                      </div>
                    </td>
                    <td className="py-2.5 px-3">
                      {s.accelerator || s.variant} · {s.machine_shape}
                    </td>
                    <td className="py-2.5 px-3">
                      <span className="px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-400">
                        {s.status}
                      </span>
                    </td>
                    <td className="py-2.5 px-3">
                      {s.drive_mounted ? (
                        <span className="text-emerald-400">Mounted</span>
                      ) : (
                        <span className="text-amber-300">Unmounted</span>
                      )}
                    </td>
                    <td className="py-2.5 px-3 text-[var(--color-muted-foreground)]">
                      {formatRelativeTime(s.token_expires_at)}
                    </td>
                    <td className="py-2.5 px-4 text-right">
                      <div className="inline-flex items-center gap-1.5 font-sans">
                        {!s.drive_mounted && (
                          <button
                            type="button"
                            onClick={() => void handleMount(s.name)}
                            disabled={busySession === s.name}
                            className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-[var(--color-border)] hover:bg-[var(--color-muted)] cursor-pointer"
                          >
                            <HardDrive className="w-3 h-3" />
                            Mount Drive
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => void handleOpenColabWeb(s.name)}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-[var(--color-border)] hover:bg-[var(--color-muted)] cursor-pointer"
                        >
                          <ExternalLink className="w-3 h-3" />
                          Colab Web
                        </button>
                        <button
                          type="button"
                          onClick={() => void handleStopSession(s.name)}
                          disabled={busySession === s.name}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-rose-500/15 text-rose-400 border border-rose-500/40 hover:bg-rose-500/25 cursor-pointer"
                        >
                          <PowerOff className="w-3 h-3" />
                          Stop
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Live Console & Engine Logs */}
      <section
        className="rounded-xl border overflow-hidden"
        style={{
          backgroundColor: "var(--color-card)",
          borderColor: "var(--color-border)",
        }}
      >
        <div
          className="px-4 py-2.5 border-b flex flex-wrap items-center justify-between gap-2"
          style={{ borderColor: "var(--color-border)" }}
        >
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[var(--color-muted-foreground)]">
            <Terminal className="w-4 h-4 text-emerald-400" />
            Engine &amp; Tunnel Console Logs
          </div>

          <div className="flex items-center gap-2">
            <select
              value={logLevelFilter}
              onChange={(e) =>
                setLogLevelFilter(e.target.value as "all" | "info" | "warn" | "error")
              }
              className="px-2 py-1 rounded border text-xs font-mono-tech"
              style={{
                backgroundColor: "var(--color-background)",
                borderColor: "var(--color-border)",
                color: "var(--color-foreground)",
              }}
            >
              <option value="all">All Levels</option>
              <option value="info">Info</option>
              <option value="warn">Warn</option>
              <option value="error">Error</option>
            </select>
            <label className="flex items-center gap-1 text-xs text-[var(--color-muted-foreground)] cursor-pointer">
              <input
                type="checkbox"
                checked={autoScroll}
                onChange={(e) => setAutoScroll(e.target.checked)}
                className="accent-emerald-500"
              />
              Auto-scroll
            </label>
            <button
              type="button"
              onClick={onClearLogs}
              className="p-1.5 rounded hover:bg-[var(--color-muted)] text-[var(--color-muted-foreground)] cursor-pointer"
              title="Clear logs view"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        <div
          className="h-60 overflow-y-auto p-3 font-mono-tech text-[11px] leading-relaxed space-y-1"
          style={{ backgroundColor: "var(--hljs-bg)" }}
        >
          {filteredLogs.length === 0 ? (
            <div className="text-[var(--color-muted-foreground)]">
              No engine logs recorded yet.
            </div>
          ) : (
            filteredLogs.map((entry, idx) => (
              <div key={`${entry.timestamp}-${idx}`} className="flex gap-2">
                <span className="text-[var(--color-muted-foreground)] shrink-0">
                  {entry.timestamp.slice(11, 19)}
                </span>
                <span
                  className={`uppercase shrink-0 w-12 ${
                    entry.level === "error"
                      ? "text-rose-400"
                      : entry.level === "warn"
                        ? "text-amber-300"
                        : "text-emerald-400"
                  }`}
                >
                  [{entry.level}]
                </span>
                <span className="text-sky-400 shrink-0">[{entry.source}]</span>
                <span className="text-[var(--color-foreground)] break-all">
                  {entry.message}
                </span>
              </div>
            ))
          )}
          <div ref={logsEndRef} />
        </div>
      </section>
    </div>
  );
};

const MetricTile: React.FC<{ label: string; value: string }> = ({
  label,
  value,
}) => (
  <div
    className="rounded-lg border px-3 py-2"
    style={{
      backgroundColor: "var(--color-background)",
      borderColor: "var(--color-border)",
    }}
  >
    <div className="text-[10px] uppercase tracking-wider text-[var(--color-muted-foreground)]">
      {label}
    </div>
    <div className="text-xs font-semibold text-[var(--color-foreground)] mt-0.5 truncate">
      {value}
    </div>
  </div>
);
