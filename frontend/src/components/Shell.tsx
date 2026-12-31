import React from "react";
import {
  Bot,
  ChevronDown,
  Cpu,
  FolderHeart,
  MessageSquare,
  Search,
  Settings,
  Square,
  SquareTerminal,
  Unplug,
} from "lucide-react";
import { isLoading, type AppState } from "../lib/useAppState";
import type { ActiveModel } from "../lib/activeModel";
import { formatVram } from "../lib/format";
import { Badge, Button, Dot, IconButton } from "./ui";

export type View = "chat" | "developer" | "models" | "discover" | "runtime" | "agents" | "settings";

const NAV: { id: View; label: string; icon: typeof Cpu }[] = [
  { id: "chat", label: "Chat", icon: MessageSquare },
  { id: "developer", label: "Developer", icon: SquareTerminal },
  { id: "models", label: "Models", icon: FolderHeart },
  { id: "discover", label: "Discover", icon: Search },
  { id: "runtime", label: "GPUs", icon: Cpu },
  { id: "agents", label: "Agents", icon: Bot },
];

export const TitleBar: React.FC<{
  app: AppState;
  active: ActiveModel;
  onPickModel: () => void;
  onEject: () => void;
  ejecting: boolean;
}> = ({ app, active, onPickModel, onEject, ejecting }) => {
  const { engine } = app;
  const loading = isLoading(engine);
  const running = engine?.state === "running";
  const pct = engine?.progress_pct;
  const online = active.provider !== null;

  return (
    <header className="app-drag flex h-11 shrink-0 items-center justify-center gap-1.5 border-b border-line bg-sidebar px-24">
      <button
        type="button"
        onClick={onPickModel}
        title="Choose a model (⌘L)"
        className="app-no-drag flex h-7 w-full max-w-lg items-center gap-2.5 rounded-md border border-line-strong bg-bg px-3 transition-colors hover:bg-hover"
      >
        <Dot
          tone={online || running ? "ok" : loading ? "accent" : engine?.state === "error" ? "bad" : "neutral"}
          pulse={loading && !online}
        />
        <span className="min-w-0 flex-1 truncate text-left">
          {online ? (
            <span className="font-medium">{active.name}</span>
          ) : running || loading ? (
            <>
              <span className="font-medium">{engine?.model_name}</span>
              {loading && (
                <span className="text-dim">
                  {"  "}
                  {engine?.progress_message}
                  {typeof pct === "number" && ` ${Math.round(pct)}%`}
                </span>
              )}
            </>
          ) : (
            <span className="text-dim">
              {engine?.state === "error" ? "Model failed to load" : "Select a model to load"}
            </span>
          )}
        </span>
        {(online || running) && <Badge>{active.place}</Badge>}
        <ChevronDown className="size-3.5 text-dim" />
      </button>
      {(running || loading) && (
        <Button
          className="app-no-drag"
          onClick={onEject}
          busy={ejecting}
          title={`${loading ? "Stop loading" : "Unload"} ${engine?.model_name} on the ${engine?.gpu} GPU`}
        >
          {loading ? "Cancel" : "Eject"}
        </Button>
      )}
    </header>
  );
};

export const NavRail: React.FC<{
  view: View;
  onChange: (view: View) => void;
  activeDownloads: number;
  agentsWaiting: boolean;
  needsAttention: boolean;
}> = ({ view, onChange, activeDownloads, agentsWaiting, needsAttention }) => {
  const item = (id: View, label: string, Icon: typeof Cpu, mark: React.ReactNode) => (
    <button
      key={id}
      type="button"
      onClick={() => onChange(id)}
      aria-current={view === id ? "page" : undefined}
      className={`relative flex w-14 flex-col items-center gap-1 rounded-lg py-2 text-[10px] font-medium transition-colors ${view === id ? "bg-hover text-fg" : "text-dim hover:text-fg"}`}
    >
      <Icon className="size-[18px]" strokeWidth={1.75} />
      {label}
      {mark && <span className="absolute right-2 top-1.5">{mark}</span>}
    </button>
  );
  const marks: Partial<Record<View, React.ReactNode>> = {
    models: activeDownloads > 0 && <Dot tone="accent" pulse />,
    agents: agentsWaiting && <Dot tone="warn" />,
  };
  return (
    <nav className="flex w-[72px] shrink-0 flex-col items-center gap-1 border-r border-line bg-sidebar py-2.5">
      {NAV.map((n) => item(n.id, n.label, n.icon, marks[n.id]))}
      <div className="flex-1" />
      {item("settings", "Settings", Settings, needsAttention ? <Dot tone="warn" /> : null)}
    </nav>
  );
};

export const StatusBar: React.FC<{
  app: AppState;
  onReconnect: () => void;
  onStopAll: () => void;
  stopping: boolean;
  onOpenRuntime: () => void;
}> = ({ app, onReconnect, onStopAll, stopping, onOpenRuntime }) => {
  const { connected, engine, sessions, telemetry, usage } = app;
  const tunnelDown = engine?.state === "running" && !engine.tunnel_connected;

  return (
    <footer className="flex h-7 shrink-0 items-center gap-4 border-t border-line bg-sidebar px-3 text-xs text-dim">
      {!connected && (
        <span className="flex items-center gap-1.5">
          <Dot tone="bad" pulse /> Connecting to the CollabChat service
        </span>
      )}
      {connected && (
        <button type="button" onClick={onOpenRuntime} className="flex items-center gap-1.5 hover:text-fg">
          <Dot tone={sessions.length > 0 ? "ok" : "neutral"} />
          {sessions.length === 0
            ? "No Colab VM running"
            : sessions.map((s) => s.accelerator).join(" + ") +
              (sessions.length === 1 ? " VM running" : " VMs running")}
        </button>
      )}
      {telemetry?.available && telemetry.vram_total_mb > 0 && (
        <span className="tabular-nums">
          VRAM {formatVram(telemetry.vram_used_mb)} of {formatVram(telemetry.vram_total_mb)}
        </span>
      )}
      {tunnelDown && (
        <span className="flex items-center gap-1 text-warn">
          <Unplug className="size-3.5" /> Connection to the VM lost
          <button type="button" onClick={onReconnect} className="ml-1 underline">
            Reconnect
          </button>
        </span>
      )}
      <div className="flex-1" />
      {usage && !usage.error && (
        <span className="tabular-nums" title="Colab compute units">
          {usage.balance.toFixed(1)} units left
          {usage.rate_hourly > 0 && `, using ${usage.rate_hourly.toFixed(2)} per hour`}
        </span>
      )}
      {sessions.length > 0 && (
        <IconButton
          label={sessions.length === 1 ? "Stop the VM" : "Stop all VMs"}
          onClick={onStopAll}
          disabled={stopping}
          className="!h-5 !w-auto gap-1.5 px-2 text-bad hover:text-bad"
        >
          <Square className="size-3 fill-current" />
          {stopping ? "Stopping" : sessions.length === 1 ? "Stop VM" : "Stop VMs"}
        </IconButton>
      )}
    </footer>
  );
};
