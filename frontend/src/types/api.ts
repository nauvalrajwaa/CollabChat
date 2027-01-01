export type HealthLevel = "ok" | "info" | "warn" | "error";
export type GpuTier = "CPU" | "T4" | "L4" | "G4" | "A100" | "H100";
export type EngineType = "llama.cpp" | "vllm" | "sd.cpp";
/** What a model can take in besides text. */
export type MediaKind = "image" | "audio" | "video";
export type AttachmentKind = MediaKind | "document";
export type StorageMode = "stage_nvme" | "direct_drive";
export type VramFitLevel = "full_gpu" | "tight_fit" | "partial_offload" | "too_large";

export interface HealthResponse {
  status: "ok";
  version: string;
  backend_port: number;
  openai_server_running: boolean;
  openai_server_port: number;
  colab_cli_version: string | null;
}

export interface TokenLifecycleInfo {
  layer: string;
  token_type: string;
  lifetime: string;
  auto_refresh: boolean;
  notes: string;
  remediation: string;
}

export interface PermissionCheckItem {
  id: string;
  label: string;
  status: HealthLevel;
  summary: string;
  detail: string;
  action_label: string | null;
  action_id: string | null;
  metadata: Record<string, unknown>;
}

export interface AuthVerificationReport {
  overall_status: "ready" | "attention" | "action_required";
  checked_at: string;
  email: string | null;
  auth_provider: string;
  colab_cli: PermissionCheckItem;
  oauth2: PermissionCheckItem;
  ssh_key: PermissionCheckItem;
  compute_units: PermissionCheckItem;
  drive_access: PermissionCheckItem;
  expiration_matrix: TokenLifecycleInfo[];
}

export interface OAuthStartResponse {
  flow_id: string;
  auth_url: string;
  redirect_uri: string;
  scopes: string[];
}

export interface SshKeyGenerateResponse {
  ok: boolean;
  pubkey_path: string;
  key_type: string;
  message: string;
}

export interface GpuSpec {
  id: GpuTier;
  name: string;
  vram_gb: number;
  system_ram_gb: number;
  high_mem_ram_gb: number | null;
  est_cu_per_hour: number;
  est_cu_range: string;
  supports_high_mem: boolean;
  recommended_params: string;
  supported_engines: EngineType[];
  best_for: string;
}

export interface UsageInfo {
  balance: number;
  rate_hourly: number;
  active_assignments: number;
  estimated_hours_by_gpu: Record<string, number>;
  /** GPUs in the user's Colab plan; null if unknown. */
  eligible_gpus: string[] | null;
  fetched_at: string;
  error: string | null;
}

export interface ColabSessionInfo {
  name: string;
  endpoint: string;
  accelerator: string;
  variant: string;
  machine_shape: string;
  status: string;
  drive_mounted: boolean;
  drive_mount_path: string;
  is_orphan: boolean;
  token_expires_at: string | null;
}

export interface SessionsListResponse {
  sessions: ColabSessionInfo[];
  active_session_name: string | null;
  drive_mounted: boolean;
  drive_mount_path: string;
}

export interface DriveConsentPrompt {
  request_id: string;
  session_name: string;
  consent_url: string;
  expected_email: string | null;
  mount_path: string;
  created_at: string;
  /** The model loads without it, only slower. */
  optional: boolean;
  status: "waiting" | "completing" | "mounted" | "failed" | "cancelled";
  message: string;
}

export interface MountDriveResponse {
  status: "mounted" | "consent_required" | "error";
  session_name: string;
  mount_path: string;
  request_id: string | null;
  consent_url: string | null;
  expected_email: string | null;
  message: string;
}

export interface EngineStatus {
  state:
    | "idle"
    | "provisioning"
    | "mounting_drive"
    | "staging"
    | "starting"
    | "running"
    | "error";
  engine: EngineType | null;
  session_name: string | null;
  gpu: string | null;
  model_id: string | null;
  model_name: string | null;
  model_path: string | null;
  storage_mode: StorageMode;
  tunnel_connected: boolean;
  tunnel_local_port: number;
  remote_port: number;
  context_length: number;
  gpu_layers: number;
  flash_attention: boolean;
  kv_cache_quant: string;
  inputs: MediaKind[];
  creates_images: boolean;
  /** Set for a model that belongs to an image model but creates no images. */
  image_note: string | null;
  idle_timeout_min: number;
  stop_vm_on_idle: boolean;
  last_activity_at: string | null;
  started_at: string | null;
  progress_message: string;
  progress_pct: number | null;
  error_message: string | null;
  /** The GPU that Google had none of, when that is why the load failed. */
  unavailable_gpu: GpuTier | null;
}

export interface LoadModelRequest {
  session_name?: string | null;
  gpu: GpuTier;
  high_mem?: boolean;
  engine: EngineType;
  model_source: "drive" | "huggingface";
  drive_model_id?: string | null;
  model_path?: string | null;
  hf_repo_id?: string | null;
  hf_filename?: string | null;
  hf_mmproj_filename?: string | null;
  mmproj_path?: string | null;
  storage_mode: StorageMode;
  context_length: number;
  gpu_layers: number;
  flash_attention: boolean;
  kv_cache_quant: string;
  gpu_memory_utilization?: number;
  max_model_len?: number;
  quantization?: string | null;
  extra_args?: string[];
  auto_create_session?: boolean;
  auto_mount_drive?: boolean;
}

export interface GpuTelemetry {
  available: boolean;
  session_name: string | null;
  gpu_name: string;
  vram_used_mb: number;
  vram_total_mb: number;
  gpu_util_pct: number;
  temp_c: number;
  power_w: number;
  power_limit_w: number;
  ram_used_gb: number;
  ram_total_gb: number;
  disk_free_gb: number;
  drive_free_gb: number | null;
  sampled_at: string;
}

export interface EngineLogEntry {
  timestamp: string;
  level: "info" | "warn" | "error" | "debug";
  source: string;
  message: string;
}

export interface VramFitAssessment {
  gpu: GpuTier;
  vram_gb: number;
  estimated_vram_gb: number;
  fit: VramFitLevel;
  label: string;
  est_tok_per_sec: string;
}

export interface HubFileOption {
  filename: string;
  quantization: string;
  size_bytes: number;
  is_mmproj: boolean;
  is_split: boolean;
  recommended_engine: EngineType;
  fit_by_gpu: Record<string, VramFitAssessment>;
}

export interface HubModelSummary {
  repo_id: string;
  name: string;
  author: string;
  description: string;
  tags: string[];
  categories: string[];
  downloads: number;
  likes: number;
  params_b: number | null;
  context_length: number | null;
  is_unsloth: boolean;
  is_gguf: boolean;
  supports_reasoning: boolean;
  supports_vision: boolean;
  /** Null when the model has no chat template to read. */
  supports_tools: boolean | null;
  /** Set for a model that belongs to an image model but creates no images. */
  image_note: string | null;
  /** An image model from Hugging Face, which CollabChat cannot run as it is. */
  creates_images: boolean;
  recommended_engine: EngineType;
  default_quant: string | null;
  default_filename: string | null;
  est_size_gb: number | null;
  fit_by_gpu: Record<string, VramFitAssessment>;
}

export interface HubRepoDetail {
  summary: HubModelSummary;
  files: HubFileOption[];
  mmproj_files: HubFileOption[];
  projector: HubFileOption | null;
  safetensors_total_bytes: number;
  vllm_fit_by_gpu: Record<string, VramFitAssessment>;
}

export type PlanPurpose = "chat" | "agents" | "documents";

/** One version of a model. The records are keyed by context cache precision. */
export interface PlanOption {
  filename: string | null;
  label: string;
  size_bytes: number;
  fixed_bytes: Record<string, number>;
  token_bytes: Record<string, number>;
  gpus: Partial<Record<GpuTier, { max_context: Record<string, number>; tok_per_sec: number }>>;
}

export interface PlanPick {
  purpose: PlanPurpose;
  filename: string | null;
  label: string;
  gpu: GpuTier;
  context_length: number;
  tok_per_sec: number;
  units_per_hour: number;
  meets_target: boolean;
}

export interface ModelPlan {
  repo_id: string | null;
  engine: EngineType;
  max_context: number | null;
  /** False when the numbers go by file size alone. */
  exact: boolean;
  supports_tools: boolean | null;
  options: PlanOption[];
  picks: PlanPick[];
}

export type AgentPermission =
  | "start_vm"
  | "stop_vm"
  | "run_code"
  | "transfer_files"
  | "connect_drive"
  | "load_model";
export type AgentDecision = "allow_once" | "allow_session" | "deny";
export type AgentPermissions = Partial<Record<AgentPermission, "ask" | "allow">>;

export interface AgentCall {
  id: string;
  agent: string;
  permission: AgentPermission;
  title: string;
  reason: string | null;
  facts: { label: string; value: string }[];
  detail: string | null;
  status: "waiting_approval" | "running" | "done" | "denied" | "failed" | "cancelled";
  output: string;
  result: string | null;
  created_at: string;
  finished_at: string | null;
}

export interface AgentClient {
  id: string;
  name: string;
  installed: boolean;
  state: "connected" | "outdated" | "not_connected";
  config_path: string;
  problem: string | null;
}

export interface AgentSetup {
  clients: AgentClient[];
  config_json: string;
  claude_code_command: string;
}

export interface DriveModelRecord {
  id: string;
  name: string;
  repo_id: string | null;
  filename: string;
  drive_path: string;
  format: "gguf" | "safetensors" | "other";
  quantization: string;
  size_bytes: number;
  engine_hint: EngineType;
  mmproj_path: string | null;
  synced_at: string;
  is_staged_nvme: boolean;
  image_note: string | null;
  fit_by_gpu: Record<string, VramFitAssessment>;
}

export interface DriveModelsResponse {
  models: DriveModelRecord[];
  drive_root: string;
  drive_mounted: boolean;
  last_synced_at: string | null;
  total_size_bytes: number;
}

export interface DriveDownloadRequest {
  repo_id: string;
  filename?: string | null;
  quantization?: string | null;
  mmproj_filename?: string | null;
  engine_hint: EngineType;
  use_cheap_cpu_vm: boolean;
  auto_stop_cpu_vm: boolean;
  session_name?: string | null;
  hf_token?: string | null;
}

export interface DownloadJob {
  id: string;
  repo_id: string;
  filename: string;
  mmproj_filename: string | null;
  target_drive_path: string;
  engine_hint: EngineType;
  session_name: string;
  used_cpu_vm: boolean;
  status:
    | "queued"
    | "provisioning"
    | "mounting_drive"
    | "downloading"
    | "finalizing"
    | "completed"
    | "failed"
    | "cancelled";
  progress_pct: number;
  downloaded_bytes: number;
  total_bytes: number;
  speed_mbps: number;
  message: string;
  error: string | null;
  created_at: string;
  updated_at: string;
}

export interface ImageModel {
  id: string;
  name: string;
  author: string;
  license: string;
  description: string;
  can_edit: boolean;
  size_bytes: number;
}

export interface Attachment {
  id: string;
  name: string;
  kind: AttachmentKind;
  mime: string;
  size_bytes: number;
}

export type ProviderKind = "openai" | "anthropic";

export interface Provider {
  id: string;
  name: string;
  kind: ProviderKind;
  base_url: string;
}

export interface ProviderPreset {
  name: string;
  kind: ProviderKind;
  base_url: string;
  key_url: string;
}

export interface ProviderModel {
  id: string;
  name: string;
  inputs: MediaKind[];
  creates_images: boolean;
}

export interface InferenceParams {
  temperature: number;
  top_p: number;
  top_k: number;
  /** Null lets the model write until it is done. */
  max_tokens: number | null;
  repeat_penalty: number;
  seed: number | null;
  stop: string[];
  enable_thinking: boolean;
  web_access: boolean;
}

export interface MessageMetrics {
  tok_per_sec: number | null;
  ttft_ms: number | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_ms: number | null;
  model_id: string | null;
  gpu: string | null;
  /** Why the reply ends too early: the set length, or no context left. */
  cut_off: "limit" | "context" | null;
}

export interface WebSource {
  title: string;
  url: string;
}

/** One thing the model did on the web before it answered. */
export interface ToolStep {
  tool: string;
  input: string;
  sources: WebSource[];
  error: string | null;
  /** Only while the reply is being written. */
  running?: boolean;
}

export interface ChatMessage {
  id: string;
  conversation_id: string;
  role: "system" | "user" | "assistant";
  content: string;
  reasoning: string | null;
  metrics: MessageMetrics | null;
  attachments: Attachment[];
  steps: ToolStep[];
  created_at: string;
}

export interface ConversationSummary {
  id: string;
  title: string;
  model_id: string | null;
  system_prompt: string;
  params: InferenceParams;
  message_count: number;
  created_at: string;
  updated_at: string;
}

export interface ConversationDetail extends ConversationSummary {
  messages: ChatMessage[];
}

export interface OpenAIServerStatus {
  running: boolean;
  host: string;
  port: number;
  base_url: string;
  cors_enabled: boolean;
  active_model: string | null;
  tunnel_ready: boolean;
  request_count: number;
}

export interface ApiRequestLog {
  id: string;
  timestamp: string;
  method: string;
  path: string;
  model: string | null;
  status_code: number;
  duration_ms: number;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  tok_per_sec: number | null;
  stream: boolean;
  client_ip: string;
  error: string | null;
}

export interface AppSettingsModel {
  drive_mount_path: string;
  drive_models_subpath: string;
  default_gpu: GpuTier;
  default_engine: EngineType;
  default_storage_mode: StorageMode;
  idle_timeout_min: number;
  stop_vm_on_idle: boolean;
  openai_port: number;
  openai_auto_start: boolean;
  hf_token_set: boolean;
  theme: "dark" | "light";
  /** Reuse a T4's prepared GPU code through Drive. */
  keep_gpu_code: boolean;
  /** Google Cloud project with the Colab API turned on, or empty. */
  cloud_project: string;
  agent_permissions: AgentPermissions;
}

export interface CollabChatDesktopBridge {
  backendUrl: string;
  openExternal: (url: string) => Promise<void>;
  /** Brings the window forward without taking the keyboard from the app in use. */
  requestAttention: () => Promise<void>;
  /** Calls back when Settings is chosen in the app menu. Returns the unsubscribe function. */
  onOpenSettings: (callback: () => void) => () => void;
}

declare global {
  interface Window {
    collabChatDesktop?: CollabChatDesktopBridge;
  }
}
