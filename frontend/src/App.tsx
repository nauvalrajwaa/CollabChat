import React, { useCallback, useEffect, useState } from "react";
import type {
  ApiRequestLog,
  AppSettingsModel,
  AuthVerificationReport,
  ColabSessionInfo,
  DownloadJob,
  DriveConsentPrompt,
  DriveModelsResponse,
  EngineLogEntry,
  EngineStatus,
  GpuSpec,
  GpuTelemetry,
  GpuTier,
  LoadModelRequest,
  OpenAIServerStatus,
  UsageInfo,
} from "./types/api";
import {
  cancelDriveConsent,
  confirmDriveConsent,
  connectEventStream,
  getColabGpus,
  getColabSessions,
  getColabUsage,
  getDriveDownloads,
  getDriveModels,
  getEngineLogs,
  getEngineStatus,
  getEngineTelemetry,
  getOpenAIServerLogs,
  getOpenAIServerStatus,
  getPendingDriveConsents,
  getSettings,
  loadEngineModel,
  stopAllColabSessions,
  unloadEngineModel,
  updateSettings,
  verifyAuth,
} from "./lib/api";
import { TopLoaderBar, type NavTab } from "./components/TopLoaderBar";
import { SidebarRail } from "./components/SidebarRail";
import { DriveConsentModal } from "./components/DriveConsentModal";
import {
  LoadModelModal,
  type LoadModelPrefill,
} from "./components/LoadModelModal";
import { ChatView } from "./views/ChatView";
import { DiscoverView } from "./views/DiscoverView";
import { DriveModelsView } from "./views/DriveModelsView";
import { StudioView } from "./views/StudioView";
import { DeveloperView } from "./views/DeveloperView";
import { AuthPermissionsView } from "./views/AuthPermissionsView";

const THEME_STORAGE_KEY = "collabchat.theme";

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<NavTab>("chat");
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    const saved = localStorage.getItem(THEME_STORAGE_KEY);
    return saved === "light" ? "light" : "dark";
  });

  const [selectedGpu, setSelectedGpu] = useState<GpuTier>("L4");
  const [gpus, setGpus] = useState<GpuSpec[]>([]);
  const [usage, setUsage] = useState<UsageInfo | null>(null);
  const [sessions, setSessions] = useState<ColabSessionInfo[]>([]);
  const [activeSessionName, setActiveSessionName] = useState<string | null>(null);
  const [engineStatus, setEngineStatus] = useState<EngineStatus | null>(null);
  const [telemetry, setTelemetry] = useState<GpuTelemetry | null>(null);
  const [logs, setLogs] = useState<EngineLogEntry[]>([]);
  const [driveModels, setDriveModels] = useState<DriveModelsResponse | null>(null);
  const [downloads, setDownloads] = useState<DownloadJob[]>([]);
  const [authReport, setAuthReport] = useState<AuthVerificationReport | null>(null);
  const [openAiStatus, setOpenAiStatus] = useState<OpenAIServerStatus | null>(null);
  const [requestLogs, setRequestLogs] = useState<ApiRequestLog[]>([]);
  const [settings, setSettings] = useState<AppSettingsModel | null>(null);
  const [pendingConsent, setPendingConsent] = useState<DriveConsentPrompt | null>(
    null
  );
  const [sseConnected, setSseConnected] = useState(false);

  const [loadModalOpen, setLoadModalOpen] = useState(false);
  const [loadModalPrefill, setLoadModalPrefill] =
    useState<LoadModelPrefill | null>(null);
  const [unloading, setUnloading] = useState(false);
  const [stoppingAll, setStoppingAll] = useState(false);

  // Sync theme class on document root
  useEffect(() => {
    const root = document.documentElement;
    if (theme === "light") {
      root.classList.add("theme-light");
      root.classList.remove("dark");
    } else {
      root.classList.remove("theme-light");
      root.classList.add("dark");
    }
    localStorage.setItem(THEME_STORAGE_KEY, theme);
  }, [theme]);

  const refreshCore = useCallback(async () => {
    const [
      gpuRes,
      usageRes,
      sessRes,
      engRes,
      driveRes,
      dlRes,
      srvRes,
      srvLogsRes,
      engLogsRes,
      settingsRes,
      pendingRes,
    ] = await Promise.allSettled([
      getColabGpus(),
      getColabUsage(),
      getColabSessions(),
      getEngineStatus(),
      getDriveModels(),
      getDriveDownloads(),
      getOpenAIServerStatus(),
      getOpenAIServerLogs(150),
      getEngineLogs(200),
      getSettings(),
      getPendingDriveConsents(),
    ]);

    if (gpuRes.status === "fulfilled") setGpus(gpuRes.value);
    if (usageRes.status === "fulfilled") setUsage(usageRes.value);
    if (sessRes.status === "fulfilled") {
      setSessions(sessRes.value.sessions);
      setActiveSessionName(sessRes.value.active_session_name);
    }
    if (engRes.status === "fulfilled") setEngineStatus(engRes.value);
    if (driveRes.status === "fulfilled") setDriveModels(driveRes.value);
    if (dlRes.status === "fulfilled") setDownloads(dlRes.value);
    if (srvRes.status === "fulfilled") setOpenAiStatus(srvRes.value);
    if (srvLogsRes.status === "fulfilled") setRequestLogs(srvLogsRes.value);
    if (engLogsRes.status === "fulfilled") setLogs(engLogsRes.value);
    if (settingsRes.status === "fulfilled") {
      setSettings(settingsRes.value);
      setSelectedGpu(settingsRes.value.default_gpu);
      if (
        settingsRes.value.theme === "light" ||
        settingsRes.value.theme === "dark"
      ) {
        setTheme(settingsRes.value.theme);
      }
    }
    if (pendingRes.status === "fulfilled" && pendingRes.value.length > 0) {
      const waiting = pendingRes.value.find(
        (p) => p.status === "waiting" || p.status === "completing"
      );
      if (waiting) setPendingConsent(waiting);
    }
  }, []);

  const refreshAuth = useCallback(async () => {
    try {
      const report = await verifyAuth();
      setAuthReport(report);
    } catch (err) {
      console.error("Auth verify failed:", err);
    }
  }, []);

  const refreshTelemetry = useCallback(async () => {
    try {
      const data = await getEngineTelemetry(
        engineStatus?.session_name ?? activeSessionName
      );
      setTelemetry(data);
    } catch {
      // Ignore transient telemetry errors
    }
  }, [engineStatus?.session_name, activeSessionName]);

  const refreshDrive = useCallback(async () => {
    const [driveRes, dlRes] = await Promise.allSettled([
      getDriveModels(),
      getDriveDownloads(),
    ]);
    if (driveRes.status === "fulfilled") setDriveModels(driveRes.value);
    if (dlRes.status === "fulfilled") setDownloads(dlRes.value);
  }, []);

  const refreshDeveloper = useCallback(async () => {
    const [srvRes, logsRes] = await Promise.allSettled([
      getOpenAIServerStatus(),
      getOpenAIServerLogs(150),
    ]);
    if (srvRes.status === "fulfilled") setOpenAiStatus(srvRes.value);
    if (logsRes.status === "fulfilled") setRequestLogs(logsRes.value);
  }, []);

  useEffect(() => {
    void refreshCore();
    void refreshAuth();
  }, [refreshCore, refreshAuth]);

  // Realtime SSE subscription
  useEffect(() => {
    const disconnect = connectEventStream(
      (ev) => {
        if (ev.type === "engine_status" && ev.data) {
          setEngineStatus(ev.data as EngineStatus);
        } else if (ev.type === "usage_updated" && ev.data) {
          setUsage(ev.data as UsageInfo);
        } else if (ev.type === "sessions_updated" && ev.data) {
          const payload = ev.data as {
            sessions?: ColabSessionInfo[];
            active_session_name?: string | null;
          };
          if (payload.sessions) setSessions(payload.sessions);
          if (payload.active_session_name !== undefined) {
            setActiveSessionName(payload.active_session_name);
          }
        } else if (ev.type === "drive_consent_required" && ev.data) {
          setPendingConsent(ev.data as DriveConsentPrompt);
        } else if (
          (ev.type === "drive_consent_resolved" ||
            ev.type === "drive_consent_updated") &&
          ev.data
        ) {
          const prompt = ev.data as DriveConsentPrompt;
          if (
            prompt.status === "mounted" ||
            prompt.status === "cancelled" ||
            prompt.status === "failed"
          ) {
            setPendingConsent((prev) =>
              prev?.request_id === prompt.request_id ? null : prev
            );
            void refreshDrive();
          } else {
            setPendingConsent(prompt);
          }
        } else if (ev.type === "drive_models_updated" && ev.data) {
          setDriveModels(ev.data as DriveModelsResponse);
        } else if (ev.type === "download_progress" && ev.data) {
          const job = ev.data as DownloadJob;
          setDownloads((prev) => {
            const idx = prev.findIndex((j) => j.id === job.id);
            if (idx === -1) return [job, ...prev];
            const copy = [...prev];
            copy[idx] = job;
            return copy;
          });
          if (job.status === "completed") {
            void refreshDrive();
          }
        } else if ((ev.type === "engine_log" || ev.type === "log") && ev.data) {
          const entry = ev.data as EngineLogEntry;
          setLogs((prev) => [...prev.slice(-249), entry]);
        } else if (ev.type === "openai_server" && ev.data) {
          setOpenAiStatus(ev.data as OpenAIServerStatus);
        } else if (
          (ev.type === "api_request_log" || ev.type === "api_request") &&
          ev.data
        ) {
          const reqLog = ev.data as ApiRequestLog;
          setRequestLogs((prev) => [reqLog, ...prev].slice(0, 200));
        }
      },
      (connected) => setSseConnected(connected)
    );
    return disconnect;
  }, [refreshDrive]);

  // Periodic telemetry + CU polling
  useEffect(() => {
    const hasSession =
      sessions.length > 0 || engineStatus?.state === "running";
    if (hasSession) {
      void refreshTelemetry();
    }
    const telemetryTimer = setInterval(() => {
      if (sessions.length > 0 || engineStatus?.state === "running") {
        void refreshTelemetry();
      }
    }, 6000);
    const usageTimer = setInterval(() => {
      void getColabUsage()
        .then(setUsage)
        .catch(() => {});
    }, 30000);
    return () => {
      clearInterval(telemetryTimer);
      clearInterval(usageTimer);
    };
  }, [sessions.length, engineStatus?.state, refreshTelemetry]);

  const handleToggleTheme = async () => {
    const next = theme === "dark" ? "light" : "dark";
    setTheme(next);
    try {
      const updated = await updateSettings({ theme: next });
      setSettings(updated);
    } catch {
      // Theme still persisted in localStorage
    }
  };

  const handleOpenLoadModal = (prefill?: LoadModelPrefill) => {
    setLoadModalPrefill(prefill ?? null);
    setLoadModalOpen(true);
  };

  const handleLoadModel = async (req: LoadModelRequest) => {
    const nextStatus = await loadEngineModel(req);
    setEngineStatus(nextStatus);
    void refreshCore();
  };

  const handleUnloadModel = async () => {
    setUnloading(true);
    try {
      const nextStatus = await unloadEngineModel(false);
      setEngineStatus(nextStatus);
    } finally {
      setUnloading(false);
    }
  };

  const handleEmergencyStopAll = async () => {
    setStoppingAll(true);
    try {
      await stopAllColabSessions();
      await refreshCore();
    } finally {
      setStoppingAll(false);
    }
  };

  const handleConfirmConsent = async (requestId: string) => {
    const res = await confirmDriveConsent(requestId);
    if (res.status === "mounted") {
      setPendingConsent(null);
      await refreshCore();
    } else if (res.status === "failed") {
      throw new Error(res.message || "Google Drive mount failed");
    } else {
      setPendingConsent(res);
    }
  };

  const handleCancelConsent = async (requestId: string) => {
    await cancelDriveConsent(requestId);
    setPendingConsent(null);
  };

  const activeDownloadsCount = downloads.filter(
    (d) =>
      d.status === "queued" ||
      d.status === "provisioning" ||
      d.status === "mounting_drive" ||
      d.status === "downloading"
  ).length;

  return (
    <div
      className="h-screen w-screen flex flex-col overflow-hidden"
      style={{
        backgroundColor: "var(--color-background)",
        color: "var(--color-foreground)",
      }}
    >
      <TopLoaderBar
        selectedGpu={selectedGpu}
        onSelectGpu={setSelectedGpu}
        gpus={gpus}
        engineStatus={engineStatus}
        telemetry={telemetry}
        usage={usage}
        authReport={authReport}
        sseConnected={sseConnected}
        onOpenLoadModal={() => handleOpenLoadModal()}
        onUnloadModel={() => void handleUnloadModel()}
        onEmergencyStopAll={() => void handleEmergencyStopAll()}
        onNavigate={setActiveTab}
        unloading={unloading}
        stoppingAll={stoppingAll}
      />

      <div className="flex-1 flex min-h-0 overflow-hidden">
        <SidebarRail
          activeTab={activeTab}
          onSelectTab={setActiveTab}
          activeDownloadsCount={activeDownloadsCount}
          authNeedsAttention={authReport?.overall_status !== "ready"}
          openAiRunning={Boolean(openAiStatus?.running)}
          theme={theme}
          onToggleTheme={() => void handleToggleTheme()}
        />

        <main className="flex-1 min-w-0 min-h-0 overflow-hidden">
          {activeTab === "chat" && (
            <ChatView
              engineStatus={engineStatus}
              onOpenLoadModal={() => handleOpenLoadModal()}
              onNavigateDiscover={() => setActiveTab("discover")}
            />
          )}

          {activeTab === "discover" && (
            <DiscoverView
              selectedGpu={selectedGpu}
              onSelectGpu={setSelectedGpu}
              onOpenLoadModal={(prefill) => handleOpenLoadModal(prefill)}
              onNavigateDrive={() => setActiveTab("drive")}
            />
          )}

          {activeTab === "drive" && (
            <DriveModelsView
              driveModels={driveModels}
              downloads={downloads}
              sessions={sessions}
              activeSessionName={activeSessionName}
              selectedGpu={selectedGpu}
              onRefreshDrive={refreshDrive}
              onOpenLoadModal={(prefill) => handleOpenLoadModal(prefill)}
            />
          )}

          {activeTab === "studio" && (
            <StudioView
              gpus={gpus}
              usage={usage}
              sessions={sessions}
              activeSessionName={activeSessionName}
              engineStatus={engineStatus}
              telemetry={telemetry}
              logs={logs}
              onRefreshAll={refreshCore}
              onRefreshTelemetry={refreshTelemetry}
              onClearLogs={() => setLogs([])}
            />
          )}

          {activeTab === "developer" && (
            <DeveloperView
              serverStatus={openAiStatus}
              requestLogs={requestLogs}
              onRefresh={refreshDeveloper}
            />
          )}

          {activeTab === "auth" && (
            <AuthPermissionsView
              report={authReport}
              settings={settings}
              sessions={sessions}
              onVerifyAll={refreshAuth}
              onRefreshAll={async () => {
                await Promise.all([refreshAuth(), refreshCore()]);
              }}
            />
          )}
        </main>
      </div>

      <LoadModelModal
        open={loadModalOpen}
        onClose={() => setLoadModalOpen(false)}
        prefill={loadModalPrefill}
        driveModels={driveModels?.models ?? []}
        gpus={gpus}
        usage={usage}
        defaultGpu={settings?.default_gpu ?? selectedGpu}
        defaultEngine={settings?.default_engine ?? "llama.cpp"}
        defaultStorageMode={settings?.default_storage_mode ?? "stage_nvme"}
        onSubmit={handleLoadModel}
      />

      <DriveConsentModal
        prompt={pendingConsent}
        onConfirm={handleConfirmConsent}
        onCancel={handleCancelConsent}
      />
    </div>
  );
};
