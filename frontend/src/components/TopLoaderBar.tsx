import React from "react";
import {
  Activity,
  ArrowUpFromLine,
  ChevronDown,
  Cpu,
  Loader2,
  PowerOff,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Zap,
} from "lucide-react";
import type {
  AuthVerificationReport,
  EngineStatus,
  GpuSpec,
  GpuTelemetry,
  GpuTier,
  UsageInfo,
} from "../types/api";
import { formatCu, formatVram } from "../lib/format";

export type NavTab =
  | "chat"
  | "discover"
  | "drive"
  | "studio"
  | "developer"
  | "auth";

interface TopLoaderBarProps {
  selectedGpu: GpuTier;
  onSelectGpu: (gpu: GpuTier) => void;
  gpus: GpuSpec[];
  engineStatus: EngineStatus | null;
  telemetry: GpuTelemetry | null;
  usage: UsageInfo | null;
  authReport: AuthVerificationReport | null;
  sseConnected: boolean;
  onOpenLoadModal: () => void;
  onUnloadModel: () => void;
  onEmergencyStopAll: () => void;
  onNavigate: (tab: NavTab) => void;
  unloading: boolean;
  stoppingAll: boolean;
}

export const TopLoaderBar: React.FC<TopLoaderBarProps> = ({
  selectedGpu,
  onSelectGpu,
  gpus,
  engineStatus,
  telemetry,
  usage,
  authReport,
  sseConnected,
  onOpenLoadModal,
  onUnloadModel,
  onEmergencyStopAll,
  onNavigate,
  unloading,
  stoppingAll,
}) => {
  const isElectron =
    typeof window !== "undefined" && Boolean(window.collabChatDesktop?.isElectron);

  const engineState = engineStatus?.state ?? "idle";
  const isBusy =
    engineState === "provisioning" ||
    engineState === "mounting_drive" ||
    engineState === "staging" ||
    engineState === "starting";
  const isRunning = engineState === "running";
  const isError = engineState === "error";

  const vramPct =
    telemetry && telemetry.available && telemetry.vram_total_mb > 0
      ? Math.min(
          100,
          Math.round((telemetry.vram_used_mb / telemetry.vram_total_mb) * 100)
        )
      : 0;

  const activeAssignments = usage?.active_assignments ?? 0;
  const burnRate = usage?.rate_hourly ?? 0;

  const authStatus = authReport?.overall_status ?? "attention";
  const authDotColor =
    authStatus === "ready"
      ? "bg-emerald-500"
      : authStatus === "attention"
        ? "bg-amber-400"
        : "bg-rose-500";

  return (
    <header
      className={`h-12 shrink-0 flex items-center justify-between gap-3 px-3 border-b select-none app-drag transition-colors duration-150 ${
        isElectron ? "pl-20" : ""
      }`}
      style={{
        backgroundColor: "var(--color-surface-elevated)",
        borderColor: "var(--color-border)",
      }}
    >
      {/* Left: Brand + Target GPU Selector */}
      <div className="flex items-center gap-2.5 app-no-drag shrink-0">
        <button
          type="button"
          onClick={() => onNavigate("chat")}
          className="flex items-center gap-2 px-2 py-1 rounded-md hover:bg-[var(--color-muted)] transition-colors duration-150 cursor-pointer"
          title="CollabChat Studio"
        >
          <span className="w-6 h-6 rounded-md bg-emerald-500/15 border border-emerald-500/40 flex items-center justify-center text-emerald-400">
            <Sparkles className="w-3.5 h-3.5" />
          </span>
          <span className="font-semibold text-sm tracking-tight text-[var(--color-foreground)]">
            CollabChat
          </span>
          <span
            className={`w-1.5 h-1.5 rounded-full ${
              sseConnected ? "bg-emerald-400" : "bg-amber-400 animate-pulse"
            }`}
            title={
              sseConnected
                ? "Realtime backend stream connected"
                : "Reconnecting to backend..."
            }
          />
        </button>

        <div className="h-4 w-px bg-[var(--color-border)] hidden sm:block" />

        <div className="relative hidden md:flex items-center">
          <Cpu className="w-3.5 h-3.5 text-[var(--color-muted-foreground)] absolute left-2.5 pointer-events-none" />
          <select
            aria-label="Target Colab GPU"
            value={selectedGpu}
            onChange={(e) => onSelectGpu(e.target.value as GpuTier)}
            className="appearance-none pl-7 pr-7 py-1 rounded-md text-xs font-mono-tech font-medium border transition-colors duration-150 cursor-pointer"
            style={{
              backgroundColor: "var(--color-card)",
              borderColor: "var(--color-border)",
              color: "var(--color-foreground)",
            }}
          >
            {(gpus.length > 0
              ? gpus
              : [
                  { id: "T4" as GpuTier, vram_gb: 15, est_cu_per_hour: 1.96 },
                  { id: "L4" as GpuTier, vram_gb: 22.5, est_cu_per_hour: 4.82 },
                  { id: "A100" as GpuTier, vram_gb: 40, est_cu_per_hour: 11.77 },
                  { id: "H100" as GpuTier, vram_gb: 80, est_cu_per_hour: 24 },
                  { id: "CPU" as GpuTier, vram_gb: 0, est_cu_per_hour: 0.1 },
                ]
            ).map((g) => (
              <option key={g.id} value={g.id}>
                {g.id === "CPU"
                  ? "CPU (~0.10 CU/h)"
                  : `${g.id} ${Math.round(g.vram_gb)}GB (~${g.est_cu_per_hour.toFixed(1)} CU/h)`}
              </option>
            ))}
          </select>
          <ChevronDown className="w-3.5 h-3.5 text-[var(--color-muted-foreground)] absolute right-2 pointer-events-none" />
        </div>
      </div>

      {/* Center: LM Studio-style Model Loader Pill */}
      <div className="flex items-center justify-center flex-1 min-w-0 max-w-xl app-no-drag">
        <div
          className="flex items-center w-full rounded-lg border overflow-hidden transition-colors duration-150"
          style={{
            backgroundColor: "var(--color-card)",
            borderColor: isRunning
              ? "rgba(34, 197, 94, 0.45)"
              : isError
                ? "rgba(239, 68, 68, 0.5)"
                : "var(--color-border)",
          }}
        >
          <button
            type="button"
            onClick={onOpenLoadModal}
            className="flex-1 min-w-0 flex items-center gap-2.5 px-3 py-1.5 text-left hover:bg-[var(--color-muted)]/60 transition-colors duration-150 cursor-pointer"
            title="Configure & Load Model onto Colab GPU"
          >
            {isBusy ? (
              <Loader2 className="w-3.5 h-3.5 text-amber-400 animate-spin shrink-0" />
            ) : (
              <span
                className={`w-2 h-2 rounded-full shrink-0 ${
                  isRunning
                    ? "bg-emerald-400 shadow-[0_0_8px_rgba(34,197,94,0.8)]"
                    : isError
                      ? "bg-rose-500"
                      : "bg-slate-500"
                }`}
              />
            )}

            <div className="flex-1 min-w-0 flex items-center gap-2">
              {engineStatus?.model_name ? (
                <>
                  <span className="text-xs font-medium truncate text-[var(--color-foreground)]">
                    {engineStatus.model_name}
                  </span>
                  {engineStatus.engine && (
                    <span className="hidden sm:inline-flex px-1.5 py-0.5 rounded text-[10px] font-mono-tech uppercase bg-emerald-500/15 text-emerald-400 border border-emerald-500/30 shrink-0">
                      {engineStatus.engine}
                    </span>
                  )}
                  {engineStatus.gpu && (
                    <span className="hidden lg:inline-flex px-1.5 py-0.5 rounded text-[10px] font-mono-tech bg-[var(--color-muted)] text-[var(--color-muted-foreground)] shrink-0">
                      {engineStatus.gpu}
                    </span>
                  )}
                  {isBusy && engineStatus.progress_message && (
                    <span className="text-[11px] text-amber-300 truncate font-mono-tech">
                      {engineStatus.progress_message}
                    </span>
                  )}
                </>
              ) : (
                <span className="text-xs text-[var(--color-muted-foreground)] truncate">
                  {isBusy
                    ? engineStatus?.progress_message || "Provisioning Colab GPU..."
                    : isError
                      ? engineStatus?.error_message || "Engine error — click to retry"
                      : "Select a model to load on Colab GPU..."}
                </span>
              )}
            </div>

            {telemetry?.available && telemetry.vram_total_mb > 0 && (
              <div
                className="hidden sm:flex items-center gap-1.5 shrink-0"
                title={`VRAM ${formatVram(telemetry.vram_used_mb)} / ${formatVram(telemetry.vram_total_mb)}`}
              >
                <div className="w-14 h-1.5 rounded-full bg-[var(--color-muted)] overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${
                      vramPct > 92
                        ? "bg-rose-500"
                        : vramPct > 78
                          ? "bg-amber-400"
                          : "bg-emerald-500"
                    }`}
                    style={{ width: `${vramPct}%` }}
                  />
                </div>
                <span className="text-[10px] font-mono-tech text-[var(--color-muted-foreground)]">
                  {formatVram(telemetry.vram_used_mb)}
                </span>
              </div>
            )}
          </button>

          {(isRunning || isBusy) && (
            <button
              type="button"
              onClick={onUnloadModel}
              disabled={unloading}
              className="px-2.5 py-1.5 border-l text-xs text-[var(--color-muted-foreground)] hover:text-rose-400 hover:bg-rose-500/10 transition-colors duration-150 cursor-pointer flex items-center gap-1 shrink-0"
              style={{ borderColor: "var(--color-border)" }}
              title="Eject / Unload Model (keeps VM unless stopped)"
            >
              {unloading ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <ArrowUpFromLine className="w-3.5 h-3.5" />
              )}
              <span className="hidden xl:inline text-[11px]">Eject</span>
            </button>
          )}
        </div>
      </div>

      {/* Right: CU Meter + Auth Pill + Emergency Stop */}
      <div className="flex items-center gap-2 app-no-drag shrink-0">
        <button
          type="button"
          onClick={() => onNavigate("studio")}
          className="flex items-center gap-1.5 px-2.5 py-1 rounded-md border text-xs font-mono-tech transition-colors duration-150 cursor-pointer hover:bg-[var(--color-muted)]"
          style={{
            backgroundColor: "var(--color-card)",
            borderColor:
              activeAssignments > 0
                ? "rgba(245, 158, 11, 0.45)"
                : "var(--color-border)",
          }}
          title={`Colab Compute Units balance & burn rate (${activeAssignments} active VM)`}
        >
          <Zap
            className={`w-3.5 h-3.5 ${
              activeAssignments > 0
                ? "text-amber-400 animate-pulse"
                : "text-emerald-400"
            }`}
          />
          <span className="font-semibold text-[var(--color-foreground)]">
            {usage ? formatCu(usage.balance) : "— CU"}
          </span>
          <span
            className={`hidden lg:inline text-[11px] ${
              burnRate > 0
                ? "text-amber-400"
                : "text-[var(--color-muted-foreground)]"
            }`}
          >
            {burnRate.toFixed(2)}/hr
          </span>
        </button>

        <button
          type="button"
          onClick={() => onNavigate("auth")}
          className="flex items-center gap-1.5 px-2 py-1 rounded-md border text-xs transition-colors duration-150 cursor-pointer hover:bg-[var(--color-muted)]"
          style={{
            backgroundColor: "var(--color-card)",
            borderColor: "var(--color-border)",
          }}
          title={
            authReport?.email
              ? `Signed in as ${authReport.email} (${authStatus})`
              : "Verify Google Auth, Drive & SSH permissions"
          }
        >
          <span className={`w-2 h-2 rounded-full ${authDotColor}`} />
          {authStatus === "ready" ? (
            <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
          ) : (
            <ShieldAlert className="w-3.5 h-3.5 text-amber-400" />
          )}
          <span className="hidden xl:inline text-[11px] text-[var(--color-muted-foreground)]">
            {authStatus === "ready" ? "Ready" : "Perms"}
          </span>
        </button>

        {activeAssignments > 0 && (
          <button
            type="button"
            onClick={onEmergencyStopAll}
            disabled={stoppingAll}
            className="flex items-center gap-1 px-2.5 py-1 rounded-md text-xs font-medium bg-rose-500/15 text-rose-400 border border-rose-500/40 hover:bg-rose-500/25 transition-colors duration-150 cursor-pointer"
            title="Stop all active Colab VMs immediately to stop Compute Unit burn"
          >
            {stoppingAll ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <PowerOff className="w-3.5 h-3.5" />
            )}
            <span className="hidden sm:inline">Stop VMs ({activeAssignments})</span>
          </button>
        )}

        {engineStatus?.tunnel_connected && (
          <span
            className="hidden 2xl:flex items-center gap-1 text-[11px] font-mono-tech text-emerald-400 px-1.5"
            title={`SSH Tunnel 127.0.0.1:${engineStatus.tunnel_local_port} -> VM:${engineStatus.remote_port}`}
          >
            <Activity className="w-3 h-3" />
            :{engineStatus.tunnel_local_port}
          </span>
        )}
      </div>
    </header>
  );
};
