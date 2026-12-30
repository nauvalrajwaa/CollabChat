import React, { useCallback, useEffect, useState } from "react";
import type { LoadModelRequest } from "./types/api";
import {
  cancelDriveConsent,
  confirmDriveConsent,
  loadEngineModel,
  reconnectEngineTunnel,
  stopAllColabSessions,
  unloadEngineModel,
} from "./lib/api";
import { isActiveDownload, isLoading, useAppState } from "./lib/useAppState";
import { NavRail, StatusBar, TitleBar, type View } from "./components/Shell";
import { DriveConsentModal } from "./components/DriveConsentModal";
import { LoadDialog, type HubPick } from "./components/LoadDialog";
import { FeedbackProvider, useFeedback } from "./components/ui";
import { ChatView } from "./views/ChatView";
import { DeveloperView } from "./views/DeveloperView";
import { DiscoverView } from "./views/DiscoverView";
import { ModelsView } from "./views/ModelsView";
import { RuntimeView } from "./views/RuntimeView";
import { SettingsView } from "./views/SettingsView";

const THEME_KEY = "collabchat.theme";

/** What the load dialog opens with; null while it is closed. */
type LoadTarget = { driveId: string | null; hub: HubPick | null };

const Workspace: React.FC = () => {
  const app = useAppState();
  const { attempt, confirm, notify } = useFeedback();
  const [view, setView] = useState<View>("chat");
  const [target, setTarget] = useState<LoadTarget | null>(null);
  const [ejecting, setEjecting] = useState(false);
  const [stopping, setStopping] = useState(false);

  // The saved theme arrives after first paint, so start from the last one used.
  const theme = app.settings?.theme ?? localStorage.getItem(THEME_KEY) ?? "dark";
  useEffect(() => {
    document.documentElement.classList.toggle("theme-light", theme === "light");
    localStorage.setItem(THEME_KEY, theme);
  }, [theme]);

  const pickModel = useCallback(() => setTarget({ driveId: null, hub: null }), []);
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

  const load = async (req: LoadModelRequest): Promise<boolean> => {
    const next = await attempt(() => loadEngineModel(req));
    if (!next) return false;
    app.setEngine(next);
    setView("chat");
    return true;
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

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-bg text-fg">
      <TitleBar app={app} onPickModel={pickModel} onEject={() => void eject()} ejecting={ejecting} />
      <div className="flex min-h-0 flex-1">
        <NavRail
          view={view}
          onChange={setView}
          activeDownloads={app.downloads.filter(isActiveDownload).length}
          needsAttention={app.auth !== null && app.auth.overall_status !== "ready"}
        />
        <main className="min-w-0 flex-1">
          {/* Kept mounted so a reply keeps streaming while another view is open. */}
          <div className={view === "chat" ? "h-full" : "hidden"}>
            <ChatView
              app={app}
              onPickModel={pickModel}
              onBrowse={() => setView("discover")}
              onCancelLoad={() => void eject()}
              onOpenSettings={() => setView("settings")}
            />
          </div>
          {view === "developer" && <DeveloperView app={app} />}
          {view === "models" && (
            <ModelsView
              app={app}
              onLoad={(driveId) => setTarget({ driveId, hub: null })}
              onBrowse={() => setView("discover")}
            />
          )}
          {view === "discover" && (
            <DiscoverView
              app={app}
              onRun={(hub) => setTarget({ driveId: null, hub })}
              onShowDownloads={() => setView("models")}
            />
          )}
          {view === "runtime" && <RuntimeView app={app} />}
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

      {target && (
        <LoadDialog
          drive={app.drive?.models ?? []}
          initialDriveId={target.driveId}
          hub={target.hub}
          gpus={app.gpus}
          usage={app.usage}
          settings={app.settings}
          runningGpus={app.sessions.filter((s) => !s.is_orphan).map((s) => s.accelerator)}
          onClose={() => setTarget(null)}
          onBrowse={() => {
            setTarget(null);
            setView("discover");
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
            return load(req);
          }}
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
