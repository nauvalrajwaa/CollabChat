import React, { useCallback, useEffect, useState } from "react";
import type { GpuTier, LoadModelRequest, ProviderModel } from "./types/api";
import {
  cancelDriveConsent,
  confirmDriveConsent,
  loadEngineModel,
  reconnectEngineTunnel,
  stopAllColabSessions,
  unloadEngineModel,
} from "./lib/api";
import { useActiveModel } from "./lib/activeModel";
import { isActiveDownload, isLoading, useAppState } from "./lib/useAppState";
import { NavRail, StatusBar, TitleBar, type View } from "./components/Shell";
import { AgentApproval } from "./components/AgentApproval";
import { DriveConsentModal } from "./components/DriveConsentModal";
import { LoadDialog, type HubPick } from "./components/LoadDialog";
import { OnlineModels } from "./components/OnlineModels";
import { Button, FeedbackProvider, Segmented, useFeedback } from "./components/ui";
import { AgentsView } from "./views/AgentsView";
import { ChatView } from "./views/ChatView";
import { DeveloperView } from "./views/DeveloperView";
import { DiscoverView } from "./views/DiscoverView";
import type { HubFilter } from "./lib/api";
import { ModelsView } from "./views/ModelsView";
import { RuntimeView } from "./views/RuntimeView";
import { SettingsView } from "./views/SettingsView";

const THEME_KEY = "collabchat.theme";

/** What the load dialog opens with; null while it is closed. */
type LoadTarget = { driveId: string | null; hub: HubPick | null; unavailableGpu?: GpuTier };
type ModelPlace = "colab" | "online";

const Workspace: React.FC = () => {
  const app = useAppState();
  const { attempt, confirm, notify } = useFeedback();
  const [view, setView] = useState<View>("chat");
  const [discoverFilter, setDiscoverFilter] = useState<HubFilter>("all");
  const { active, chooseOnline } = useActiveModel(app);
  const [target, setTarget] = useState<LoadTarget | null>(null);
  const [place, setPlace] = useState<ModelPlace>("colab");
  const openDiscover = (filter: HubFilter = "all") => {
    setDiscoverFilter(filter);
    setView("discover");
  };
  // The last load, to repeat it as it was or on another GPU.
  const [lastLoad, setLastLoad] = useState<{ req: LoadModelRequest; hub: HubPick | null } | null>(null);
  const [ejecting, setEjecting] = useState(false);
  const [stopping, setStopping] = useState(false);
  // Requests the user closed without an answer; they stay in the Agents view.
  const [postponed, setPostponed] = useState<string[]>([]);
  // Oldest first, because agents wait in that order.
  const waiting = app.agentCalls.filter((c) => c.status === "waiting_approval").reverse();
  const asked = waiting.filter((c) => !postponed.includes(c.id));

  // The saved theme arrives after first paint, so start from the last one used.
  const theme = app.settings?.theme ?? localStorage.getItem(THEME_KEY) ?? "dark";
  useEffect(() => {
    document.documentElement.classList.toggle("theme-light", theme === "light");
    localStorage.setItem(THEME_KEY, theme);
  }, [theme]);

  const online = active.provider !== null;
  const pickModel = useCallback(
    (from?: ModelPlace) => {
      setPlace(from ?? (online ? "online" : "colab"));
      setTarget({ driveId: null, hub: null });
    },
    [online]
  );
  const openSettings = () => {
    setTarget(null);
    setView("settings");
  };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey && e.key.toLowerCase() === "l") {
        e.preventDefault();
        pickModel();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [pickModel]);

  useEffect(() => window.collabChatDesktop?.onOpenSettings(() => setView("settings")), []);

  const load = async (req: LoadModelRequest, hub: HubPick | null): Promise<boolean> => {
    const next = await attempt(() => loadEngineModel(req));
    if (!next) return false;
    setLastLoad({ req, hub });
    app.setEngine(next);
    chooseOnline(null);
    setView("chat");
    return true;
  };

  const failedGpu = app.engine?.state === "error" ? app.engine.unavailable_gpu : null;
  // An agent may have asked for the failed load, and then this app does not know its details.
  const retry = failedGpu !== null && lastLoad?.req.gpu === failedGpu ? lastLoad : null;
  const pickOtherGpu = () => {
    setPlace("colab");
    setTarget({
      driveId: retry?.req.drive_model_id ?? null,
      hub: retry?.hub ?? null,
      unavailableGpu: failedGpu ?? undefined,
    });
  };

  const eject = async () => {
    setEjecting(true);
    const next = await attempt(() => unloadEngineModel(false));
    if (next) app.setEngine(next);
    setEjecting(false);
    if (next && app.sessions.length > 0) {
      const minutes = next.idle_timeout_min;
      notify(
        next.stop_vm_on_idle && minutes > 0
          ? `The VM stays on for your next model and stops after ${minutes} idle minutes.`
          : "The VM is still running and using compute units."
      );
    }
  };

  const stopAll = async () => {
    const downloads = app.downloads.filter(isActiveDownload).length;
    const ok = await confirm({
      title: app.sessions.length === 1 ? "Stop the Colab VM?" : "Stop all Colab VMs?",
      body: `This unloads the model${downloads > 0 ? ` and cancels ${downloads} download(s)` : ""}. Models saved in Google Drive are kept.${
        app.sessions.some((s) => s.is_orphan || !s.name.startsWith("collabchat"))
          ? " It includes VMs that were not started by CollabChat."
          : ""
      }`,
      action: "Stop",
      danger: true,
    });
    if (!ok) return;
    setStopping(true);
    await attempt(stopAllColabSessions);
    await app.refresh();
    setStopping(false);
  };

  const pickOnline = (providerId: string, model: ProviderModel) => {
    chooseOnline({ providerId, model });
    setTarget(null);
    setView("chat");
  };

  const placeTabs = (
    <div className="flex items-center justify-between gap-4">
      <Segmented
        label="Where the model runs"
        value={place}
        options={[
          { value: "colab", label: "Colab GPU" },
          { value: "online", label: "Online" },
        ]}
        onChange={setPlace}
      />
      {place === "colab" && online && app.engine?.state === "running" && (
        <Button
          onClick={() => {
            chooseOnline(null);
            setTarget(null);
          }}
        >
          Use {app.engine.model_name} on {app.engine.gpu}
        </Button>
      )}
    </div>
  );

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-bg text-fg">
      <TitleBar
        app={app}
        active={active}
        onPickModel={() => pickModel()}
        onEject={() => void eject()}
        ejecting={ejecting}
      />
      <div className="flex min-h-0 flex-1">
        <NavRail
          view={view}
          onChange={(next) => (next === "discover" ? openDiscover() : setView(next))}
          agentsWaiting={waiting.length > 0}
          activeDownloads={app.downloads.filter(isActiveDownload).length}
          needsAttention={app.auth !== null && app.auth.overall_status !== "ready"}
        />
        <main className="min-w-0 flex-1">
          {/* Kept mounted so a reply keeps streaming while another view is open. */}
          <div className={view === "chat" ? "h-full" : "hidden"}>
            <ChatView
              app={app}
              model={active}
              onPickModel={pickModel}
              onRetryLoad={retry && (() => void load(retry.req, retry.hub))}
              onPickOtherGpu={pickOtherGpu}
              onBrowse={() => openDiscover()}
              onBrowseImages={() => openDiscover("images")}
              onCancelLoad={() => void eject()}
              onOpenSettings={openSettings}
            />
          </div>
          {view === "developer" && <DeveloperView app={app} />}
          {view === "models" && (
            <ModelsView
              app={app}
              onLoad={(driveId) => {
                setPlace("colab");
                setTarget({ driveId, hub: null });
              }}
              onBrowse={() => openDiscover()}
            />
          )}
          {view === "discover" && (
            <DiscoverView
              initialFilter={discoverFilter}
              app={app}
              onRun={(hub) => setTarget({ driveId: null, hub })}
              onShowDownloads={() => setView("models")}
            />
          )}
          {view === "runtime" && <RuntimeView app={app} />}
          {view === "agents" && (
            <AgentsView
              app={app}
              onReview={(call) => setPostponed((prev) => prev.filter((id) => id !== call.id))}
            />
          )}
          {view === "settings" && <SettingsView app={app} />}
        </main>
      </div>
      <StatusBar
        app={app}
        onReconnect={() => void attempt(reconnectEngineTunnel).then((s) => s && app.setEngine(s))}
        onStopAll={() => void stopAll()}
        stopping={stopping}
        onOpenRuntime={() => setView("runtime")}
      />

      {target && !target.hub && place === "online" && (
        <OnlineModels
          providers={app.providers ?? []}
          current={
            active.provider && active.providerModelId
              ? { providerId: active.provider.id, modelId: active.providerModelId }
              : null
          }
          tabs={placeTabs}
          onChoose={pickOnline}
          onOpenSettings={openSettings}
          onClose={() => setTarget(null)}
        />
      )}
      {target && (target.hub || place === "colab") && (
        <LoadDialog
          tabs={placeTabs}
          drive={app.drive?.models ?? []}
          initialDriveId={target.driveId}
          hub={target.hub}
          unavailableGpu={target.unavailableGpu ?? null}
          gpus={app.gpus}
          usage={app.usage}
          settings={app.settings}
          runningGpus={app.sessions.filter((s) => !s.is_orphan).map((s) => s.accelerator)}
          onClose={() => setTarget(null)}
          onBrowse={() => {
            setTarget(null);
            openDiscover();
          }}
          onLoad={async (req) => {
            const busy = isLoading(app.engine) || app.engine?.state === "running";
            if (busy) {
              const ok = await confirm({
                title: "Replace the current model?",
                body: `${app.engine?.model_name} will be unloaded first.`,
                action: "Replace",
              });
              if (!ok) return false;
            }
            return load(req, target.hub);
          }}
        />
      )}
      {asked.length > 0 && (
        <AgentApproval
          key={asked[0].id}
          call={asked[0]}
          others={asked.length - 1}
          onDecided={() => void app.refreshAgentCalls()}
          onLater={() => setPostponed((prev) => [...prev, asked[0].id])}
        />
      )}
      {app.consent && (
        <DriveConsentModal
          key={app.consent.request_id}
          prompt={app.consent}
          onConfirm={async (id) => {
            const res = await confirmDriveConsent(id);
            if (res.status === "failed") throw new Error(res.message || "Google Drive did not connect.");
            app.setConsent(res.status === "mounted" ? null : res);
          }}
          onCancel={async (id) => {
            await cancelDriveConsent(id);
            app.setConsent(null);
          }}
        />
      )}
    </div>
  );
};

export const App: React.FC = () => (
  <FeedbackProvider>
    <Workspace />
  </FeedbackProvider>
);
