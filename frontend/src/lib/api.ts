import type {
  AgentCall,
  AgentClient,
  AgentDecision,
  AgentPermissions,
  AgentSetup,
  ApiRequestLog,
  AppSettingsModel,
  Attachment,
  AuthVerificationReport,
  ColabSessionInfo,
  ConversationDetail,
  ConversationSummary,
  DownloadJob,
  DriveConsentPrompt,
  DriveDownloadRequest,
  DriveModelsResponse,
  EngineLogEntry,
  EngineStatus,
  GpuSpec,
  GpuTelemetry,
  GpuTier,
  HealthResponse,
  HubModelSummary,
  HubRepoDetail,
  ImageModel,
  InferenceParams,
  LoadModelRequest,
  MessageMetrics,
  ModelPlan,
  MountDriveResponse,
  OAuthStartResponse,
  OpenAIServerStatus,
  Provider,
  ProviderKind,
  ProviderModel,
  ProviderPreset,
  SessionsListResponse,
  SshKeyGenerateResponse,
  UsageInfo,
  ToolStep,
} from "../types/api";

export const API_BASE =
  (typeof window !== "undefined" && window.collabChatDesktop?.backendUrl) ||
  (import.meta.env.DEV ? "" : "http://127.0.0.1:8765");

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${API_BASE}${path}`;
  const res = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });

  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = (await res.json()) as {
        detail?: string | { msg: string }[];
        message?: string;
      };
      // FastAPI reports validation errors as a list.
      detail = Array.isArray(body.detail)
        ? body.detail.map((d) => d.msg).join("; ")
        : body.detail || body.message || detail;
    } catch {
      const text = await res.text().catch(() => "");
      if (text) detail = text;
    }
    throw new ApiError(res.status, detail);
  }

  if (res.status === 204) {
    return {} as T;
  }
  return (await res.json()) as T;
}

// ---------- Health & Realtime Events ----------

export function getHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health");
}

/** Subscribes to exactly the events that have a handler, and reconnects when the stream drops. */
export function connectEventStream(
  handlers: Record<string, (data: unknown) => void>,
  onConnectionChange: (connected: boolean) => void
): () => void {
  let closed = false;
  let source: EventSource | null = null;
  let reconnectTimer: ReturnType<typeof setTimeout> | null = null;

  const connect = () => {
    if (closed) return;
    source = new EventSource(`${API_BASE}/api/events`);
    source.onopen = () => onConnectionChange(true);

    for (const [type, handle] of Object.entries(handlers)) {
      source.addEventListener(type, (ev) => {
        let data: unknown;
        try {
          data = JSON.parse((ev as MessageEvent<string>).data);
        } catch (err) {
          console.error(`Unreadable ${type} event:`, err);
          return;
        }
        if (data) handle(data);
      });
    }

    source.onerror = () => {
      onConnectionChange(false);
      source?.close();
      source = null;
      if (!closed) {
        reconnectTimer = setTimeout(connect, 3000);
      }
    };
  };

  connect();

  return () => {
    closed = true;
    if (reconnectTimer) clearTimeout(reconnectTimer);
    source?.close();
  };
}

// ---------- Auth & Permissions ----------

export function verifyAuth(): Promise<AuthVerificationReport> {
  return requestJson<AuthVerificationReport>("/api/auth/verify");
}

export function startOAuth(): Promise<OAuthStartResponse> {
  return requestJson<OAuthStartResponse>("/api/auth/oauth/start", {
    method: "POST",
  });
}

export function completeOAuth(
  flow_id: string,
  code: string
): Promise<AuthVerificationReport> {
  return requestJson<AuthVerificationReport>("/api/auth/oauth/complete", {
    method: "POST",
    body: JSON.stringify({ flow_id, code }),
  });
}

export function logoutAuth(): Promise<{ ok: boolean; message?: string }> {
  return requestJson("/api/auth/logout", { method: "POST" });
}

export function generateSshKey(
  force = false
): Promise<SshKeyGenerateResponse> {
  return requestJson<SshKeyGenerateResponse>("/api/auth/ssh-key/generate", {
    method: "POST",
    body: JSON.stringify({ force }),
  });
}

// ---------- Colab VMs & Usage ----------

export async function getColabGpus(): Promise<GpuSpec[]> {
  const res = await requestJson<GpuSpec[] | { gpus: GpuSpec[] }>("/api/colab/gpus");
  return Array.isArray(res) ? res : res.gpus;
}

export function getColabUsage(): Promise<UsageInfo> {
  return requestJson<UsageInfo>("/api/colab/usage");
}

export function getColabSessions(): Promise<SessionsListResponse> {
  return requestJson<SessionsListResponse>("/api/colab/sessions");
}

export function createColabSession(payload: {
  name?: string;
  gpu: GpuTier;
  high_mem?: boolean;
  auto_mount_drive?: boolean;
}): Promise<ColabSessionInfo> {
  return requestJson<ColabSessionInfo>("/api/colab/sessions", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function deleteColabSession(
  name: string
): Promise<{ ok: boolean; message?: string }> {
  return requestJson(`/api/colab/sessions/${encodeURIComponent(name)}`, {
    method: "DELETE",
  });
}

export function stopAllColabSessions(): Promise<{
  ok: boolean;
  stopped?: string[];
}> {
  return requestJson("/api/colab/sessions/stop-all", { method: "POST" });
}

export function getColabSessionUrl(name: string): Promise<{ url: string }> {
  return requestJson(`/api/colab/sessions/${encodeURIComponent(name)}/url`);
}

export function mountSessionDrive(
  sessionName: string,
  path = "/content/drive",
  timeoutSec = 300
): Promise<MountDriveResponse> {
  return requestJson<MountDriveResponse>(
    `/api/colab/sessions/${encodeURIComponent(sessionName)}/mount-drive`,
    {
      method: "POST",
      body: JSON.stringify({ path, timeout_sec: timeoutSec }),
    }
  );
}

export async function getPendingDriveConsents(): Promise<DriveConsentPrompt[]> {
  const res = await requestJson<
    DriveConsentPrompt[] | { prompts: DriveConsentPrompt[] }
  >("/api/colab/drive-consent/pending");
  return Array.isArray(res) ? res : res.prompts;
}

export function confirmDriveConsent(
  requestId: string
): Promise<DriveConsentPrompt> {
  return requestJson<DriveConsentPrompt>(
    `/api/colab/drive-consent/${encodeURIComponent(requestId)}/confirm`,
    { method: "POST" }
  );
}

export function cancelDriveConsent(
  requestId: string
): Promise<DriveConsentPrompt> {
  return requestJson<DriveConsentPrompt>(
    `/api/colab/drive-consent/${encodeURIComponent(requestId)}/cancel`,
    { method: "POST" }
  );
}

// ---------- Inference Engine & Telemetry ----------

export function getEngineStatus(): Promise<EngineStatus> {
  return requestJson<EngineStatus>("/api/engine/status");
}

export function loadEngineModel(
  payload: LoadModelRequest
): Promise<EngineStatus> {
  return requestJson<EngineStatus>("/api/engine/load", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function unloadEngineModel(stop_vm = false): Promise<EngineStatus> {
  return requestJson<EngineStatus>("/api/engine/unload", {
    method: "POST",
    body: JSON.stringify({ stop_vm }),
  });
}

export async function reconnectEngineTunnel(): Promise<EngineStatus> {
  const res = await requestJson<EngineStatus | { ok: boolean; status: EngineStatus }>(
    "/api/engine/tunnel/reconnect",
    {
      method: "POST",
    }
  );
  return "status" in res ? res.status : res;
}

export function getEngineTelemetry(
  sessionName?: string | null
): Promise<GpuTelemetry> {
  const qs = sessionName
    ? `?session_name=${encodeURIComponent(sessionName)}`
    : "";
  return requestJson<GpuTelemetry>(`/api/engine/telemetry${qs}`);
}

export async function getEngineLogs(limit = 200): Promise<EngineLogEntry[]> {
  const res = await requestJson<
    EngineLogEntry[] | { logs: EngineLogEntry[] }
  >(`/api/engine/logs?limit=${limit}`);
  return Array.isArray(res) ? res : res.logs;
}

export function clearEngineLogs(): Promise<{ ok: boolean }> {
  return requestJson<{ ok: boolean }>("/api/engine/logs", {
    method: "DELETE",
  });
}

// ---------- Hugging Face & Unsloth Hub ----------

export type HubFilter =
  | "all"
  | "tools"
  | "reasoning"
  | "coding"
  | "vision"
  | "images"
  | "unsloth"
  | "vllm";

export function searchHubModels(
  query: string,
  filter: HubFilter,
  signal?: AbortSignal
): Promise<HubModelSummary[]> {
  const qs = new URLSearchParams({ q: query, filter_tag: filter, limit: "40", image_models: "true" });
  return requestJson<HubModelSummary[]>(`/api/hub/search?${qs.toString()}`, {
    signal,
  });
}

export function getHubRepoDetail(repoId: string): Promise<HubRepoDetail> {
  const safePath = repoId
    .split("/")
    .map((seg) => encodeURIComponent(seg))
    .join("/");
  return requestJson<HubRepoDetail>(`/api/hub/repo/${safePath}`);
}

export function getImageModels(): Promise<ImageModel[]> {
  return requestJson<ImageModel[]>("/api/hub/image-models");
}

/** A Hugging Face repository, or one file of it, or a model saved in Drive. */
export type PlanQuery =
  | { repo_id: string; filename?: string | null; media: boolean }
  | { drive_model_id: string };

export function getModelPlan(query: PlanQuery): Promise<ModelPlan> {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value !== null && value !== undefined) params.set(key, String(value));
  }
  return requestJson<ModelPlan>(`/api/plan?${params}`);
}

// ---------- AI agents ----------

export function getAgentCalls(): Promise<AgentCall[]> {
  return requestJson<AgentCall[]>("/api/agents/calls");
}

export function decideAgentCall(id: string, decision: AgentDecision): Promise<AgentCall> {
  return requestJson<AgentCall>(`/api/agents/calls/${id}/decision`, {
    method: "POST",
    body: JSON.stringify({ decision }),
  });
}

export function cancelAgentCall(id: string): Promise<AgentCall> {
  return requestJson<AgentCall>(`/api/agents/calls/${id}/cancel`, { method: "POST" });
}

export function getAgentSetup(): Promise<AgentSetup> {
  return requestJson<AgentSetup>("/api/agents/setup");
}

export function setAgentClient(id: string, connected: boolean): Promise<AgentClient> {
  return requestJson<AgentClient>(`/api/agents/clients/${id}`, {
    method: connected ? "PUT" : "DELETE",
  });
}

// ---------- Google Drive Model Manager ----------

export function getDriveModels(): Promise<DriveModelsResponse> {
  return requestJson<DriveModelsResponse>("/api/drive/models");
}

/** `allowTempVm` starts a CPU VM for the job when none is running, then stops it. */
export function syncDriveModels(allowTempVm: boolean): Promise<DriveModelsResponse> {
  return requestJson<DriveModelsResponse>(
    `/api/drive/sync?allow_temp_vm=${allowTempVm}`,
    { method: "POST" }
  );
}

export function downloadToDrive(
  payload: DriveDownloadRequest
): Promise<DownloadJob> {
  return requestJson<DownloadJob>("/api/drive/download", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function getDriveDownloads(): Promise<DownloadJob[]> {
  const res = await requestJson<DownloadJob[] | { jobs: DownloadJob[] }>(
    "/api/drive/downloads"
  );
  return Array.isArray(res) ? res : res.jobs;
}

export function cancelDriveDownload(jobId: string): Promise<DownloadJob> {
  return requestJson<DownloadJob>(
    `/api/drive/downloads/${encodeURIComponent(jobId)}/cancel`,
    { method: "POST" }
  );
}

export function deleteDriveModel(
  modelId: string,
  allowTempVm: boolean
): Promise<{ ok: boolean }> {
  return requestJson(
    `/api/drive/models/${encodeURIComponent(modelId)}?allow_temp_vm=${allowTempVm}`,
    { method: "DELETE" }
  );
}

// ---------- Chats & Streaming ----------

export async function listChats(): Promise<ConversationSummary[]> {
  const res = await requestJson<
    ConversationSummary[] | { conversations: ConversationSummary[] }
  >("/api/chats");
  return Array.isArray(res) ? res : res.conversations;
}

export function createChat(payload?: {
  title?: string;
  system_prompt?: string;
  params?: InferenceParams;
}): Promise<ConversationDetail> {
  return requestJson<ConversationDetail>("/api/chats", {
    method: "POST",
    body: JSON.stringify(payload ?? {}),
  });
}

export function getChat(chatId: string): Promise<ConversationDetail> {
  return requestJson<ConversationDetail>(
    `/api/chats/${encodeURIComponent(chatId)}`
  );
}

export function updateChat(
  chatId: string,
  payload: {
    title?: string;
    system_prompt?: string;
    params?: InferenceParams;
  }
): Promise<ConversationDetail> {
  return requestJson<ConversationDetail>(
    `/api/chats/${encodeURIComponent(chatId)}`,
    {
      method: "PATCH",
      body: JSON.stringify(payload),
    }
  );
}

export function deleteChat(chatId: string): Promise<{ ok: boolean }> {
  return requestJson<{ ok: boolean }>(
    `/api/chats/${encodeURIComponent(chatId)}`,
    { method: "DELETE" }
  );
}

export function deleteChatMessage(
  chatId: string,
  messageId: string
): Promise<{ ok: boolean }> {
  return requestJson<{ ok: boolean }>(
    `/api/chats/${encodeURIComponent(chatId)}/messages/${encodeURIComponent(messageId)}`,
    { method: "DELETE" }
  );
}

// ---------- Attachments ----------

export function uploadAttachment(file: File): Promise<Attachment> {
  return requestJson<Attachment>(`/api/attachments?name=${encodeURIComponent(file.name || "pasted.png")}`, {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: file,
  });
}

export const attachmentUrl = (id: string): string => `${API_BASE}/api/attachments/${encodeURIComponent(id)}`;

export async function fetchAttachment(id: string): Promise<Blob> {
  const res = await fetch(attachmentUrl(id));
  if (!res.ok) throw new ApiError(res.status, "This file could not be read.");
  return res.blob();
}

// ---------- Online Providers ----------

export function getProviders(): Promise<Provider[]> {
  return requestJson<Provider[]>("/api/providers");
}

export function getProviderPresets(): Promise<ProviderPreset[]> {
  return requestJson<ProviderPreset[]>("/api/providers/presets");
}

export function addProvider(payload: {
  name: string;
  kind: ProviderKind;
  base_url: string;
  api_key: string;
}): Promise<Provider> {
  return requestJson<Provider>("/api/providers", { method: "POST", body: JSON.stringify(payload) });
}

export function removeProvider(id: string): Promise<{ ok: boolean }> {
  return requestJson(`/api/providers/${encodeURIComponent(id)}`, { method: "DELETE" });
}

export function getProviderModels(id: string): Promise<ProviderModel[]> {
  return requestJson<ProviderModel[]>(`/api/providers/${encodeURIComponent(id)}/models`);
}

// ---------- Chat Streaming ----------

export interface ChatStreamHandlers {
  onUserMessage?: (msg: { id: string; content: string }) => void;
  /** What a slow step is doing, such as creating an image. */
  onStatus: (message: string) => void;
  onDeltaContent: (delta: string) => void;
  onDeltaReasoning: (delta: string) => void;
  /** The model began or finished a search or page. */
  onStep: (index: number, step: ToolStep) => void;
  onMetrics: (metrics: MessageMetrics) => void;
  onDone: (payload?: { message_id?: string; metrics?: MessageMetrics }) => void;
  onError: (errMsg: string) => void;
}

export async function streamChatMessage(
  chatId: string,
  payload: {
    content: string;
    params?: InferenceParams;
    system_prompt?: string;
    regenerate_from_message_id?: string | null;
    attachment_ids?: string[];
    provider_id?: string | null;
    provider_model?: string | null;
    image_size?: string | null;
  },
  handlers: ChatStreamHandlers,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch(
    `${API_BASE}/api/chats/${encodeURIComponent(chatId)}/messages/stream`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    }
  );

  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const json = (await res.json()) as { detail?: string; message?: string };
      detail = json.detail || json.message || detail;
    } catch {
      const txt = await res.text().catch(() => "");
      if (txt) detail = txt;
    }
    throw new ApiError(res.status, detail);
  }

  if (!res.body) {
    throw new Error("Streaming response body is empty");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const processEventBlock = (block: string) => {
    const lines = block.split(/\r?\n/);
    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }

    if (dataLines.length === 0) return;
    const rawData = dataLines.join("\n");
    if (rawData === "[DONE]") {
      handlers.onDone();
      return;
    }

    let parsed: Record<string, unknown> | null = null;
    try {
      parsed = JSON.parse(rawData) as Record<string, unknown>;
    } catch {
      if (eventName === "error") {
        handlers.onError(rawData);
      } else {
        handlers.onDeltaContent(rawData);
      }
      return;
    }

    const type = eventName !== "message" ? eventName : (parsed.type as string | undefined) || eventName;

    if (type === "user_message") {
      const m = (parsed.message ?? parsed) as { id: string; content: string };
      handlers.onUserMessage?.(m);
      return;
    }

    if (type === "status") {
      handlers.onStatus(String(parsed.message ?? ""));
      return;
    }

    if (type === "token" || type === "delta_content") {
      const delta =
        (parsed.delta as string | undefined) ??
        (parsed.content as string | undefined) ??
        "";
      if (delta) handlers.onDeltaContent(delta);
      return;
    }

    if (type === "reasoning" || type === "delta_reasoning") {
      const delta =
        (parsed.delta as string | undefined) ??
        (parsed.reasoning as string | undefined) ??
        "";
      if (delta) handlers.onDeltaReasoning(delta);
      return;
    }

    if (type === "step") {
      const { index, ...step } = parsed as unknown as ToolStep & { index: number };
      handlers.onStep(index, step);
      return;
    }

    if (type === "metrics") {
      const m = (parsed.metrics as MessageMetrics | undefined) ?? (parsed as unknown as MessageMetrics);
      handlers.onMetrics(m);
      return;
    }

    if (type === "done") {
      handlers.onDone({
        message_id: parsed.message_id as string | undefined,
        metrics: parsed.metrics as MessageMetrics | undefined,
      });
      return;
    }

    if (type === "error") {
      const msg =
        (parsed.error as string | undefined) ??
        (parsed.message as string | undefined) ??
        "Unknown inference error";
      handlers.onError(msg);
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      if (part.trim()) processEventBlock(part);
    }
  }

  if (buffer.trim()) {
    processEventBlock(buffer);
  }
}

// ---------- OpenAI Local Server ----------

export function getOpenAIServerStatus(): Promise<OpenAIServerStatus> {
  return requestJson<OpenAIServerStatus>("/api/server/status");
}

export function startOpenAIServer(payload: {
  host: string;
  port: number;
  cors_enabled: boolean;
}): Promise<OpenAIServerStatus> {
  return requestJson<OpenAIServerStatus>("/api/server/start", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function stopOpenAIServer(): Promise<OpenAIServerStatus> {
  return requestJson<OpenAIServerStatus>("/api/server/stop", {
    method: "POST",
  });
}

export async function getOpenAIServerLogs(
  limit = 200
): Promise<ApiRequestLog[]> {
  const res = await requestJson<ApiRequestLog[] | { logs: ApiRequestLog[] }>(
    `/api/server/logs?limit=${limit}`
  );
  return Array.isArray(res) ? res : res.logs;
}

export function clearOpenAIServerLogs(): Promise<{ ok: boolean }> {
  return requestJson<{ ok: boolean }>("/api/server/logs", {
    method: "DELETE",
  });
}

// ---------- Settings ----------

/** Checks the saved Google Cloud project and lists the GPUs it gives access to. Starts no VM. */
export function checkOfficialApi(): Promise<{ gpus: string[] }> {
  return requestJson<{ gpus: string[] }>("/api/colab/official-api");
}

export function getSettings(): Promise<AppSettingsModel> {
  return requestJson<AppSettingsModel>("/api/settings");
}

export function updateSettings(payload: {
  drive_mount_path?: string;
  drive_models_subpath?: string;
  default_gpu?: GpuTier;
  default_engine?: "llama.cpp" | "vllm";
  default_storage_mode?: "stage_nvme" | "direct_drive";
  idle_timeout_min?: number;
  stop_vm_on_idle?: boolean;
  openai_port?: number;
  openai_auto_start?: boolean;
  hf_token?: string;
  theme?: "dark" | "light";
  keep_gpu_code?: boolean;
  cloud_project?: string;
  agent_permissions?: AgentPermissions;
}): Promise<AppSettingsModel> {
  return requestJson<AppSettingsModel>("/api/settings", {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}
