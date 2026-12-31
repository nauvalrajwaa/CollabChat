import { useCallback, useEffect, useMemo, useState } from "react";
import type {
  AgentCall,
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
  OpenAIServerStatus,
  Provider,
  SessionsListResponse,
  UsageInfo,
} from "../types/api";
import {
  connectEventStream,
  getAgentCalls,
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
  getProviders,
  getSettings,
  verifyAuth,
} from "./api";

const LOADING_STATES = ["provisioning", "mounting_drive", "staging", "starting"];
const FINISHED_DOWNLOADS = ["completed", "failed", "cancelled"];

export const isLoading = (engine: EngineStatus | null): boolean =>
  engine !== null && LOADING_STATES.includes(engine.state);

export const isActiveDownload = (job: DownloadJob): boolean =>
  !FINISHED_DOWNLOADS.includes(job.status);

export interface AppState {
  connected: boolean;
  gpus: GpuSpec[];
  usage: UsageInfo | null;
  sessions: ColabSessionInfo[];
  engine: EngineStatus | null;
  telemetry: GpuTelemetry | null;
  logs: EngineLogEntry[];
  drive: DriveModelsResponse | null;
  downloads: DownloadJob[];
  auth: AuthVerificationReport | null;
  server: OpenAIServerStatus | null;
  requests: ApiRequestLog[];
  settings: AppSettingsModel | null;
  consent: DriveConsentPrompt | null;
  /** Null until loaded. */
  providers: Provider[] | null;
  /** What agents asked for, newest first. */
  agentCalls: AgentCall[];
  refresh: () => Promise<void>;
  refreshAuth: () => Promise<void>;
  setEngine: (next: EngineStatus) => void;
  setSettings: (next: AppSettingsModel) => void;
  setServer: (next: OpenAIServerStatus) => void;
  setDrive: (next: DriveModelsResponse) => void;
  setConsent: (next: DriveConsentPrompt | null) => void;
  refreshProviders: () => Promise<void>;
  refreshAgentCalls: () => Promise<void>;
  clearLogs: () => void;
  clearRequests: () => void;
}

/** Everything the backend knows, kept current by its event stream. */
export function useAppState(): AppState {
  const [connected, setConnected] = useState(false);
  const [gpus, setGpus] = useState<GpuSpec[]>([]);
  const [usage, setUsage] = useState<UsageInfo | null>(null);
  const [sessions, setSessions] = useState<ColabSessionInfo[]>([]);
  const [engine, setEngine] = useState<EngineStatus | null>(null);
  const [telemetry, setTelemetry] = useState<GpuTelemetry | null>(null);
  const [logs, setLogs] = useState<EngineLogEntry[]>([]);
  const [drive, setDrive] = useState<DriveModelsResponse | null>(null);
  const [downloads, setDownloads] = useState<DownloadJob[]>([]);
  const [auth, setAuth] = useState<AuthVerificationReport | null>(null);
  const [server, setServer] = useState<OpenAIServerStatus | null>(null);
  const [requests, setRequests] = useState<ApiRequestLog[]>([]);
  const [settings, setSettings] = useState<AppSettingsModel | null>(null);
  const [consent, setConsent] = useState<DriveConsentPrompt | null>(null);

  const [providers, setProviders] = useState<Provider[] | null>(null);
  const [agentCalls, setAgentCalls] = useState<AgentCall[]>([]);

  const refreshProviders = useCallback(async () => {
    setProviders(await getProviders());
  }, []);

  const refreshAgentCalls = useCallback(async () => {
    setAgentCalls(await getAgentCalls());
  }, []);

  const refresh = useCallback(async () => {
    // One slow or failing source (Colab, say) must not hold back the local ones.
    const apply = <T,>(load: Promise<T>, set: (value: T) => void): Promise<void> =>
      load.then(set).catch((err: unknown) => console.warn("Refresh failed:", err));
    await Promise.all([
      apply(getColabGpus(), setGpus),
      apply(getColabUsage(), setUsage),
      apply(getColabSessions(), (r) => setSessions(r.sessions)),
      apply(getEngineStatus(), setEngine),
      apply(getDriveModels(), setDrive),
      apply(getDriveDownloads(), setDownloads),
      apply(getOpenAIServerStatus(), setServer),
      apply(getOpenAIServerLogs(150), setRequests),
      apply(getEngineLogs(250), setLogs),
      apply(getSettings(), setSettings),
      apply(getProviders(), setProviders),
      apply(getAgentCalls(), setAgentCalls),
      apply(getPendingDriveConsents(), (list) =>
        setConsent(list.find((p) => p.status === "waiting" || p.status === "completing") ?? null)
      ),
    ]);
  }, []);

  const refreshAuth = useCallback(async () => {
    setAuth(await verifyAuth());
  }, []);

  useEffect(() => {
    refreshAuth().catch((err: unknown) => console.warn("Account check failed:", err));
  }, [refreshAuth]);

  useEffect(() => {
    const handlers: Record<string, (data: unknown) => void> = {
      engine_status: (d) => setEngine(d as EngineStatus),
      usage_updated: (d) => setUsage(d as UsageInfo),
      sessions_updated: (d) => setSessions((d as SessionsListResponse).sessions),
      drive_models_updated: (d) => setDrive(d as DriveModelsResponse),
      openai_server: (d) => setServer(d as OpenAIServerStatus),
      drive_consent_required: (d) => setConsent(d as DriveConsentPrompt),
      engine_log: (d) => setLogs((prev) => [...prev.slice(-499), d as EngineLogEntry]),
      api_request_log: (d) => setRequests((prev) => [d as ApiRequestLog, ...prev].slice(0, 200)),
      agent_call: (d) => {
        const call = d as AgentCall;
        setAgentCalls((prev) =>
          prev.some((c) => c.id === call.id)
            ? prev.map((c) => (c.id === call.id ? call : c))
            : [call, ...prev].slice(0, 60)
        );
      },
      download_progress: (d) => {
        const job = d as DownloadJob;
        setDownloads((prev) =>
          prev.some((j) => j.id === job.id)
            ? prev.map((j) => (j.id === job.id ? job : j))
            : [job, ...prev]
        );
      },
    };
    const onConsentChange = (d: unknown) => {
      const prompt = d as DriveConsentPrompt;
      const open = prompt.status === "waiting" || prompt.status === "completing";
      setConsent((prev) =>
        open ? prompt : prev?.request_id === prompt.request_id ? null : prev
      );
    };
    handlers.drive_consent_resolved = onConsentChange;
    handlers.drive_consent_updated = onConsentChange;
    handlers.api_request = handlers.api_request_log;

    return connectEventStream(handlers, (up) => {
      setConnected(up);
      // Also catches up on whatever happened while the stream was down.
      if (up) void refresh();
    });
  }, [refresh]);

  const sessionCount = sessions.length;
  const engineState = engine?.state;
  useEffect(() => {
    const syncColab = () => {
      void getColabUsage().then(setUsage).catch(() => undefined);
      void getColabSessions()
        .then((r) => setSessions(r.sessions))
        .catch(() => undefined);
    };
    // A new or stopped VM changes the hourly rate right away.
    const soon = setTimeout(syncColab, 1500);
    const timer = setInterval(syncColab, 60_000);
    return () => {
      clearTimeout(soon);
      clearInterval(timer);
    };
  }, [engineState]);

  const watchVm = sessionCount > 0 && connected;
  useEffect(() => {
    if (!watchVm) {
      setTelemetry(null);
      return;
    }
    const sample = () =>
      void getEngineTelemetry()
        .then(setTelemetry)
        .catch(() => undefined);
    sample();
    const timer = setInterval(sample, 8000);
    return () => clearInterval(timer);
  }, [watchVm, engineState]);

  return useMemo(
    () => ({
      connected,
      gpus,
      usage,
      sessions,
      engine,
      telemetry,
      logs,
      drive,
      downloads,
      auth,
      server,
      requests,
      settings,
      consent,
      providers,
      agentCalls,
      refresh,
      refreshAuth,
      setEngine,
      setSettings,
      setServer,
      setDrive,
      setConsent,
      refreshProviders,
      refreshAgentCalls,
      clearLogs: () => setLogs([]),
      clearRequests: () => setRequests([]),
    }),
    [connected, gpus, usage, sessions, engine, telemetry, logs, drive, downloads, auth, server, requests, settings, consent, providers, agentCalls, refresh, refreshAuth, refreshProviders, refreshAgentCalls]
  );
}
