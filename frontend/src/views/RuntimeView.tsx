import React, { useEffect, useRef, useState } from "react";
import type { GpuTier } from "../types/api";
import {
  clearEngineLogs,
  createColabSession,
  deleteColabSession,
  getColabSessionUrl,
  updateSettings,
} from "../lib/api";
import { openExternal } from "../lib/format";
import type { AppState } from "../lib/useAppState";
import { Button, Empty, Meter, PageHeader, Row, Section, Select, Toggle, useFeedback } from "../components/ui";

const IDLE_CHOICES = [0, 10, 15, 30, 45, 60, 120, 240];

export const RuntimeView: React.FC<{ app: AppState }> = ({ app }) => {
  const { attempt, confirm, notify } = useFeedback();
  const [starting, setStarting] = useState<GpuTier | null>(null);
  const [stopping, setStopping] = useState<string | null>(null);
  const { sessions, telemetry, usage, settings, engine, logs } = app;
  const balance = usage && !usage.error ? usage.balance : null;

  const logBox = useRef<HTMLDivElement>(null);
  const followLog = useRef(true);
  useEffect(() => {
    if (logBox.current && followLog.current) logBox.current.scrollTop = logBox.current.scrollHeight;
  }, [logs]);

  const start = async (gpu: GpuTier) => {
    setStarting(gpu);
    const created = await attempt(() => createColabSession({ gpu, auto_mount_drive: false }));
    setStarting(null);
    if (created) notify(`${created.accelerator} VM is running.`, "ok");
  };

  const stop = async (name: string, hasEngine: boolean) => {
    const ok = await confirm({
      title: `Stop ${name}?`,
      body: hasEngine
        ? "The loaded model will be unloaded. Models in Google Drive are kept."
        : "Everything on the VM's own disk is deleted. Files in Google Drive are kept.",
      action: "Stop VM",
      danger: true,
    });
    if (!ok) return;
    setStopping(name);
    await attempt(() => deleteColabSession(name));
    setStopping(null);
  };

  const saveIdle = async (patch: { idle_timeout_min?: number; stop_vm_on_idle?: boolean }) => {
    const next = await attempt(() => updateSettings(patch));
    if (next) app.setSettings(next);
  };

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-4xl space-y-6 p-6">
        <PageHeader
          title="GPUs"
          subtitle={
            balance === null
              ? "Compute unit balance is not available."
              : `${balance.toFixed(1)} compute units left${
                  usage && usage.rate_hourly > 0
                    ? `, enough for about ${Math.floor(balance / usage.rate_hourly)} hours at the current rate`
                    : ""
                }`
          }
        />

        <Section title="Running VMs">
          {sessions.length === 0 && (
            <Empty title="No VM is running">
              <p className="text-dim">Loading a model starts one for you, so nothing is used until then.</p>
            </Empty>
          )}
          {sessions.map((s) => {
            const hasEngine = engine?.session_name === s.name;
            const target = s.is_orphan ? s.endpoint : s.name;
            return (
              <Row
                key={s.endpoint}
                label={
                  <span className="font-medium">
                    {s.accelerator} <span className="font-normal text-dim">{s.name}</span>
                  </span>
                }
                help={
                  s.is_orphan
                    ? "Started outside CollabChat"
                    : [hasEngine && engine?.model_name, s.drive_mounted && "Google Drive connected"]
                        .filter(Boolean)
                        .join(" · ") || "No model loaded"
                }
              >
                {!s.is_orphan && (
                  <Button
                    onClick={() =>
                      void attempt(async () => openExternal((await getColabSessionUrl(s.name)).url))
                    }
                  >
                    Open in Colab
                  </Button>
                )}
                <Button kind="danger" busy={stopping === target} onClick={() => void stop(target, hasEngine)}>
                  Stop
                </Button>
              </Row>
            );
          })}
          {telemetry?.available && (
            <div className="grid grid-cols-2 gap-x-8 gap-y-4 px-4 py-3.5">
              <Meter label="GPU memory" used={telemetry.vram_used_mb / 1024} total={telemetry.vram_total_mb / 1024} unit="GB" />
              <Meter label={`GPU load, ${Math.round(telemetry.temp_c)}°C`} used={telemetry.gpu_util_pct} total={100} unit="%" />
              <Meter label="System memory" used={telemetry.ram_used_gb} total={telemetry.ram_total_gb} unit="GB" />
              <div className="flex items-end justify-between text-xs">
                <span className="text-dim">Free VM disk</span>
                <span className="tabular-nums">{telemetry.disk_free_gb.toFixed(0)} GB</span>
              </div>
            </div>
          )}
        </Section>

        <Section title="Saving compute units">
          <Row label="Unload when idle" help="Counts from the last message, API request or load.">
            <Select
              aria-label="Unload when idle"
              value={settings?.idle_timeout_min ?? 45}
              onChange={(e) => void saveIdle({ idle_timeout_min: Number(e.target.value) })}
              className="!w-40"
            >
              {[...new Set([...IDLE_CHOICES, settings?.idle_timeout_min ?? 45])]
                .sort((a, b) => a - b)
                .map((m) => (
                  <option key={m} value={m}>
                    {m === 0 ? "Never" : `After ${m} minutes`}
                  </option>
                ))}
            </Select>
          </Row>
          <Row label="Also stop the VM" help="A VM uses compute units even with no model loaded.">
            <Toggle
              label="Also stop the VM"
              checked={settings?.stop_vm_on_idle ?? true}
              onChange={(on) => void saveIdle({ stop_vm_on_idle: on })}
            />
          </Row>
        </Section>

        <Section title="Available GPUs">
          {app.gpus
            .filter((g) => g.id !== "CPU")
            .map((g) => (
              <Row
                key={g.id}
                label={
                  <span className="font-medium">
                    {g.id} <span className="font-normal text-dim">{Math.round(g.vram_gb)} GB</span>
                  </span>
                }
                help={g.recommended_params}
              >
                <span className="text-right text-xs tabular-nums text-dim">
                  about {g.est_cu_per_hour.toFixed(1)} units per hour
                  {balance !== null && (
                    <span className="block">{Math.floor(balance / g.est_cu_per_hour)} hours left</span>
                  )}
                </span>
                <Button busy={starting === g.id} disabled={starting !== null} onClick={() => void start(g.id)}>
                  Start VM
                </Button>
              </Row>
            ))}
        </Section>
        <p className="text-xs text-dim">
          Rates are estimates; Colab changes them. The status bar shows the actual rate while a VM runs. Which GPUs you
          can get depends on your Colab plan and current demand.
        </p>

        <Section
          title="Log"
          action={
            <Button
              kind="ghost"
              disabled={logs.length === 0}
              onClick={() => void attempt(clearEngineLogs).then((ok) => ok && app.clearLogs())}
            >
              Clear
            </Button>
          }
        >
          <div
            ref={logBox}
            onScroll={(e) => {
              const el = e.currentTarget;
              followLog.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
            }}
            className="selectable h-72 overflow-y-auto px-4 py-3 font-mono text-[11px] leading-relaxed"
          >
            {logs.length === 0 && <span className="text-dim">Nothing logged yet.</span>}
            {logs.map((l, i) => (
              <div key={`${l.timestamp}-${i}`} className="whitespace-pre-wrap break-all">
                <span className="text-dim">
                  {new Date(l.timestamp).toLocaleTimeString("en-GB")} {l.source}{" "}
                </span>
                <span className={l.level === "error" ? "text-bad" : l.level === "warn" ? "text-warn" : ""}>
                  {l.message}
                </span>
              </div>
            ))}
          </div>
        </Section>
      </div>
    </div>
  );
};
