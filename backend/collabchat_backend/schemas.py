"""Shared Pydantic v2 schemas for CollabChat API (single source of truth)."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, computed_field

HealthLevel = Literal["ok", "info", "warn", "error"]
GpuTier = Literal["CPU", "T4", "L4", "G4", "A100", "H100"]
EngineType = Literal["llama.cpp", "vllm", "sd.cpp"]
StorageMode = Literal["stage_nvme", "direct_drive"]
VramFitLevel = Literal["full_gpu", "tight_fit", "partial_offload", "too_large"]
AttachmentKind = Literal["image", "audio", "video", "document"]
# What a model can take in besides text. Documents are sent as text, so every chat model reads them.
MediaKind = Literal["image", "audio", "video"]
ProviderKind = Literal["openai", "anthropic"]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    backend_port: int
    openai_server_running: bool
    openai_server_port: int
    colab_cli_version: str | None = None


class TokenLifecycleInfo(BaseModel):
    layer: str
    token_type: str
    lifetime: str
    auto_refresh: bool
    notes: str
    remediation: str


class PermissionCheckItem(BaseModel):
    id: str
    label: str
    status: HealthLevel
    summary: str
    detail: str = ""
    action_label: str | None = None
    action_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AuthVerificationReport(BaseModel):
    overall_status: Literal["ready", "attention", "action_required"]
    checked_at: str
    email: str | None = None
    auth_provider: str = "oauth2"
    colab_cli: PermissionCheckItem
    oauth2: PermissionCheckItem
    ssh_key: PermissionCheckItem
    compute_units: PermissionCheckItem
    drive_access: PermissionCheckItem
    expiration_matrix: list[TokenLifecycleInfo]


class OAuthStartResponse(BaseModel):
    flow_id: str
    auth_url: str
    redirect_uri: str
    scopes: list[str]


class OAuthCompleteRequest(BaseModel):
    flow_id: str
    code: str


class SshKeyGenerateRequest(BaseModel):
    key_path: str | None = None
    force: bool = False


class SshKeyGenerateResponse(BaseModel):
    ok: bool
    pubkey_path: str
    key_type: str
    message: str


class GpuSpec(BaseModel):
    id: GpuTier
    name: str
    vram_gb: float
    system_ram_gb: float
    high_mem_ram_gb: float | None = None
    est_cu_per_hour: float
    est_cu_range: str
    supports_high_mem: bool
    recommended_params: str
    supported_engines: list[EngineType]
    best_for: str


class UsageInfo(BaseModel):
    balance: float
    rate_hourly: float
    active_assignments: int
    estimated_hours_by_gpu: dict[str, float] = Field(default_factory=dict)
    # GPUs in the user's Colab plan; None if unknown.
    eligible_gpus: list[str] | None = None
    fetched_at: str
    error: str | None = None


class ColabSessionInfo(BaseModel):
    name: str
    endpoint: str
    accelerator: str
    variant: str
    machine_shape: str
    status: str = "IDLE"
    drive_mounted: bool = False
    drive_mount_path: str = "/content/drive"
    is_orphan: bool = False
    token_expires_at: str | None = None


class SessionsListResponse(BaseModel):
    sessions: list[ColabSessionInfo]
    active_session_name: str | None = None
    drive_mounted: bool = False
    drive_mount_path: str = "/content/drive"


class CreateSessionRequest(BaseModel):
    name: str | None = None
    gpu: GpuTier = "L4"
    high_mem: bool = False
    auto_mount_drive: bool = True


class MountDriveRequest(BaseModel):
    path: str = "/content/drive"
    timeout_sec: int = 300


class DriveConsentPrompt(BaseModel):
    request_id: str
    session_name: str
    consent_url: str
    expected_email: str | None = None
    mount_path: str
    created_at: str
    # The model loads without it, only slower.
    optional: bool = False
    status: Literal["waiting", "completing", "mounted", "failed", "cancelled"] = "waiting"
    message: str = ""


class MountDriveResponse(BaseModel):
    status: Literal["mounted", "consent_required", "error"]
    session_name: str
    mount_path: str
    request_id: str | None = None
    consent_url: str | None = None
    expected_email: str | None = None
    message: str


class EngineStatus(BaseModel):
    state: Literal[
        "idle", "provisioning", "mounting_drive", "staging", "starting", "running", "error"
    ]
    engine: EngineType | None = None
    session_name: str | None = None
    gpu: str | None = None
    model_id: str | None = None
    model_name: str | None = None
    model_path: str | None = None
    storage_mode: StorageMode = "stage_nvme"
    tunnel_connected: bool = False
    tunnel_local_port: int = 18080
    remote_port: int = 28080
    context_length: int = 8192
    gpu_layers: int = -1
    flash_attention: bool = True
    kv_cache_quant: str = "q8_0"
    # Media the running model accepts, and whether it answers with images instead of text.
    inputs: list[MediaKind] = Field(default_factory=list)
    creates_images: bool = False
    # Set for models that belong to an image model but do not create images.
    image_note: str | None = None
    idle_timeout_min: int = 45
    stop_vm_on_idle: bool = True
    last_activity_at: str | None = None
    started_at: str | None = None
    progress_message: str = ""
    progress_pct: float | None = None
    error_message: str | None = None
    # The GPU that Google had none of, when that is why the load failed.
    unavailable_gpu: GpuTier | None = None


class LoadModelRequest(BaseModel):
    session_name: str | None = None
    gpu: GpuTier = "L4"
    high_mem: bool = False
    engine: EngineType = "llama.cpp"
    model_source: Literal["drive", "huggingface"] = "drive"
    drive_model_id: str | None = None
    model_path: str | None = None
    hf_repo_id: str | None = None
    hf_filename: str | None = None
    hf_mmproj_filename: str | None = None
    mmproj_path: str | None = None
    storage_mode: StorageMode = "stage_nvme"
    context_length: int = 8192
    gpu_layers: int = -1
    flash_attention: bool = True
    kv_cache_quant: str = "q8_0"
    gpu_memory_utilization: float = 0.90
    max_model_len: int = 8192
    quantization: str | None = None
    extra_args: list[str] = Field(default_factory=list)
    auto_create_session: bool = True
    auto_mount_drive: bool = True


class UnloadModelRequest(BaseModel):
    stop_vm: bool = False


class IdlePolicyRequest(BaseModel):
    idle_timeout_min: int = Field(ge=0, le=720)
    stop_vm_on_idle: bool = True


class GpuTelemetry(BaseModel):
    available: bool = False
    session_name: str | None = None
    gpu_name: str = "No GPU attached"
    vram_used_mb: float = 0.0
    vram_total_mb: float = 0.0
    gpu_util_pct: float = 0.0
    temp_c: float = 0.0
    power_w: float = 0.0
    power_limit_w: float = 0.0
    ram_used_gb: float = 0.0
    ram_total_gb: float = 0.0
    disk_free_gb: float = 0.0
    drive_free_gb: float | None = None
    sampled_at: str


class EngineLogEntry(BaseModel):
    timestamp: str
    level: Literal["info", "warn", "error", "debug"] = "info"
    source: str = "system"
    message: str


class VramFitAssessment(BaseModel):
    gpu: GpuTier
    vram_gb: float
    estimated_vram_gb: float
    fit: VramFitLevel
    label: str
    est_tok_per_sec: str


class HubFileOption(BaseModel):
    filename: str
    quantization: str
    size_bytes: int
    is_mmproj: bool = False
    is_split: bool = False
    recommended_engine: EngineType = "llama.cpp"
    fit_by_gpu: dict[str, VramFitAssessment] = Field(default_factory=dict)


class HubModelSummary(BaseModel):
    repo_id: str
    name: str
    author: str
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    downloads: int = 0
    likes: int = 0
    params_b: float | None = None
    context_length: int | None = None
    is_unsloth: bool = False
    is_gguf: bool = True
    supports_reasoning: bool = False
    supports_vision: bool = False
    # Whether the chat template says how to call tools. None when there is no template to read.
    supports_tools: bool | None = None
    # Set for models that belong to an image model but do not create images.
    image_note: str | None = None
    # An image model from Hugging Face. Only the ones in image_models can run here.
    creates_images: bool = False
    recommended_engine: EngineType = "llama.cpp"
    default_quant: str | None = None
    default_filename: str | None = None
    est_size_gb: float | None = None
    fit_by_gpu: dict[str, VramFitAssessment] = Field(default_factory=dict)


class HubRepoDetail(BaseModel):
    summary: HubModelSummary
    files: list[HubFileOption]
    mmproj_files: list[HubFileOption] = Field(default_factory=list)
    # The one of them to use, which lets the model see and hear.
    projector: HubFileOption | None = None
    safetensors_total_bytes: int = 0
    vllm_fit_by_gpu: dict[str, VramFitAssessment] = Field(default_factory=dict)


PlanPurpose = Literal["chat", "agents", "documents"]


class GpuReach(BaseModel):
    """What one version of a model manages on one GPU."""

    # Longest context that fits, by context cache precision. 0 when the model does not fit.
    max_context: dict[str, int]
    tok_per_sec: int


class PlanOption(BaseModel):
    filename: str | None
    label: str
    size_bytes: int
    # GPU memory without any context, and for each token of it, by context cache precision.
    fixed_bytes: dict[str, int]
    token_bytes: dict[str, float]
    gpus: dict[str, GpuReach]


class PlanPick(BaseModel):
    purpose: PlanPurpose
    filename: str | None
    label: str
    gpu: GpuTier
    context_length: int
    tok_per_sec: int
    units_per_hour: float
    # False when no GPU reaches the context this purpose needs, so this is only the closest.
    meets_target: bool


class ModelPlan(BaseModel):
    repo_id: str | None = None
    engine: EngineType
    max_context: int | None = None
    # False when the estimate goes by file size alone.
    exact: bool = True
    supports_tools: bool | None = None
    options: list[PlanOption]
    picks: list[PlanPick]


class DriveModelRecord(BaseModel):
    id: str
    name: str
    repo_id: str | None = None
    filename: str
    drive_path: str
    format: Literal["gguf", "safetensors", "other"] = "gguf"
    quantization: str = "unknown"
    size_bytes: int = 0
    engine_hint: EngineType = "llama.cpp"
    mmproj_path: str | None = None
    synced_at: str
    is_staged_nvme: bool = False
    image_note: str | None = None
    fit_by_gpu: dict[str, VramFitAssessment] = Field(default_factory=dict)


class DriveModelsResponse(BaseModel):
    models: list[DriveModelRecord]
    drive_root: str
    drive_mounted: bool
    last_synced_at: str | None = None
    total_size_bytes: int = 0


class DriveDownloadRequest(BaseModel):
    repo_id: str
    filename: str | None = None
    quantization: str | None = None
    mmproj_filename: str | None = None
    engine_hint: EngineType = "llama.cpp"
    use_cheap_cpu_vm: bool = True
    auto_stop_cpu_vm: bool = True
    session_name: str | None = None
    hf_token: str | None = None


class DownloadJob(BaseModel):
    id: str
    repo_id: str
    filename: str
    mmproj_filename: str | None = None
    target_drive_path: str
    engine_hint: EngineType = "llama.cpp"
    session_name: str
    used_cpu_vm: bool = True
    status: Literal[
        "queued",
        "provisioning",
        "mounting_drive",
        "downloading",
        "finalizing",
        "completed",
        "failed",
        "cancelled",
    ]
    progress_pct: float = 0.0
    downloaded_bytes: int = 0
    total_bytes: int = 0
    speed_mbps: float = 0.0
    message: str = ""
    error: str | None = None
    created_at: str
    updated_at: str


class ImageModelPart(BaseModel):
    """One file of an image model and the sd-server option that takes it."""

    option: str
    repo_id: str
    filename: str
    size_bytes: int


class ImageModel(BaseModel):
    id: str
    name: str
    author: str
    license: str
    description: str
    can_edit: bool
    steps: int
    parts: list[ImageModelPart]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def size_bytes(self) -> int:
        return sum(p.size_bytes for p in self.parts)


class Attachment(BaseModel):
    """A file in a message, stored in `settings.attachments_dir`."""

    id: str
    name: str
    kind: AttachmentKind
    mime: str
    size_bytes: int
    stored_name: str


class Provider(BaseModel):
    """An online model service used with the user's own API key, which stays in the Keychain."""

    id: str
    name: str
    kind: ProviderKind
    base_url: str


class ProviderPreset(BaseModel):
    name: str
    kind: ProviderKind
    base_url: str
    key_url: str


class AddProviderRequest(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    kind: ProviderKind = "openai"
    base_url: str
    api_key: str = ""


class ProviderModel(BaseModel):
    id: str
    name: str
    inputs: list[MediaKind] = Field(default_factory=list)
    creates_images: bool = False
    max_output_tokens: int | None = None
    thinking_modes: list[str] = Field(default_factory=list)


class InferenceParams(BaseModel):
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    # None lets the model write until it is done or its context is full.
    max_tokens: int | None = Field(default=None, ge=1)
    repeat_penalty: float = 1.05
    seed: int | None = None
    stop: list[str] = Field(default_factory=list)
    enable_thinking: bool = True
    # Lets the model search the web and open pages.
    web_access: bool = True


class WebSource(BaseModel):
    title: str
    url: str
    excerpt: str = ""


class ToolStep(BaseModel):
    """One thing the model did on the web before it answered."""

    tool: str
    # The search words or the address.
    input: str = ""
    sources: list[WebSource] = Field(default_factory=list)
    error: str | None = None


class MessageMetrics(BaseModel):
    tok_per_sec: float | None = None
    ttft_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_ms: float | None = None
    model_id: str | None = None
    gpu: str | None = None
    # Why the reply ends too early: the set length, or no context left.
    cut_off: Literal["limit", "context"] | None = None


class ChatMessage(BaseModel):
    id: str
    conversation_id: str
    role: Literal["system", "user", "assistant"]
    content: str
    reasoning: str | None = None
    metrics: MessageMetrics | None = None
    attachments: list[Attachment] = Field(default_factory=list)
    steps: list[ToolStep] = Field(default_factory=list)
    created_at: str


class ConversationSummary(BaseModel):
    id: str
    title: str
    model_id: str | None = None
    system_prompt: str = "You are a helpful, accurate AI assistant."
    params: InferenceParams = Field(default_factory=InferenceParams)
    message_count: int = 0
    created_at: str
    updated_at: str


class ConversationDetail(ConversationSummary):
    messages: list[ChatMessage] = Field(default_factory=list)


class CreateConversationRequest(BaseModel):
    title: str = "New Chat"
    system_prompt: str = "You are a helpful, accurate AI assistant."
    params: InferenceParams | None = None


class UpdateConversationRequest(BaseModel):
    title: str | None = None
    system_prompt: str | None = None
    params: InferenceParams | None = None


class StreamMessageRequest(BaseModel):
    content: str
    params: InferenceParams | None = None
    system_prompt: str | None = None
    regenerate_from_message_id: str | None = None
    attachment_ids: list[str] = Field(default_factory=list, max_length=20)
    # A model of an online provider; without these the model on the Colab GPU answers.
    provider_id: str | None = None
    provider_model: str | None = None
    image_size: str | None = Field(default=None, pattern=r"^\d{3,4}x\d{3,4}$")


class OpenAIServerStatus(BaseModel):
    running: bool
    host: str = "127.0.0.1"
    port: int = 1234
    base_url: str = "http://127.0.0.1:1234/v1"
    cors_enabled: bool = False
    active_model: str | None = None
    tunnel_ready: bool = False
    request_count: int = 0


class StartOpenAIServerRequest(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=1234, ge=1024, le=65535)
    cors_enabled: bool = False


class ApiRequestLog(BaseModel):
    id: str
    timestamp: str
    method: str
    path: str
    model: str | None = None
    status_code: int
    duration_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    tok_per_sec: float | None = None
    stream: bool = False
    client_ip: str = "127.0.0.1"
    error: str | None = None


# ----------------------------------------------------------------------
# AI agents that use Colab through this app
# ----------------------------------------------------------------------

AgentPermission = Literal[
    "start_vm", "stop_vm", "run_code", "transfer_files", "connect_drive", "load_model"
]
AgentDecision = Literal["allow_once", "allow_session", "deny"]


class AgentFact(BaseModel):
    label: str
    value: str


class AgentCall(BaseModel):
    """One request of an agent, from question to result."""

    id: str
    agent: str
    permission: AgentPermission
    title: str
    # The agent's own words, which may be wrong or misleading.
    reason: str | None = None
    facts: list[AgentFact] = Field(default_factory=list)
    detail: str | None = None
    status: Literal["waiting_approval", "running", "done", "denied", "failed", "cancelled"]
    output: str = ""
    result: str | None = None
    created_at: str
    finished_at: str | None = None


class StartVmArgs(BaseModel):
    kind: Literal["start_vm"]
    gpu: GpuTier = "T4"
    high_ram: bool = False


class StopVmArgs(BaseModel):
    kind: Literal["stop_vm"]
    vm: str | None = None


class RunCodeArgs(BaseModel):
    kind: Literal["run_code"]
    code: str = Field(min_length=1, max_length=200_000)
    language: Literal["python", "bash"] = "python"
    vm: str | None = None
    timeout_minutes: float = Field(default=60, gt=0, le=720)


class CopyFileArgs(BaseModel):
    kind: Literal["copy_file"]
    direction: Literal["to_vm", "from_vm"]
    local_path: str = Field(min_length=1)
    vm_path: str = Field(min_length=1)
    vm: str | None = None
    overwrite: bool = False


class ConnectDriveArgs(BaseModel):
    kind: Literal["connect_drive"]
    vm: str | None = None


class LoadModelArgs(BaseModel):
    kind: Literal["load_model"]
    repo_id: str | None = None
    drive_model_id: str | None = None
    filename: str | None = None
    gpu: Literal["T4", "L4", "G4", "A100", "H100"] | None = None
    context_length: int | None = Field(default=None, ge=2048)
    purpose: PlanPurpose = "agents"


class AgentRequest(BaseModel):
    agent: str = Field(min_length=1, max_length=60)
    reason: str | None = Field(default=None, max_length=500)
    action: Annotated[
        StartVmArgs | StopVmArgs | RunCodeArgs | CopyFileArgs | ConnectDriveArgs | LoadModelArgs,
        Field(discriminator="kind"),
    ]


class AgentAnswer(BaseModel):
    decision: AgentDecision


class AgentClient(BaseModel):
    """An AI app that can be connected to CollabChat."""

    id: str
    name: str
    installed: bool
    # "outdated": an entry exists but starts another copy of CollabChat.
    state: Literal["connected", "outdated", "not_connected"]
    config_path: str
    problem: str | None = None


class AgentSetup(BaseModel):
    clients: list[AgentClient]
    # For any other agent: the server entry, and the command that adds it to Claude Code.
    config_json: str
    claude_code_command: str


class AppSettingsModel(BaseModel):
    drive_mount_path: str = "/content/drive"
    drive_models_subpath: str = "MyDrive/CollabChat/models"
    default_gpu: GpuTier = "L4"
    default_engine: EngineType = "llama.cpp"
    default_storage_mode: StorageMode = "stage_nvme"
    idle_timeout_min: int = 45
    stop_vm_on_idle: bool = True
    openai_port: int = 1234
    openai_auto_start: bool = True
    hf_token_set: bool = False
    theme: Literal["dark", "light"] = "dark"
    keep_gpu_code: bool = True
    # Project with the Colab API turned on; empty means that VMs are asked for like the CLI does.
    cloud_project: str = ""
    # Requests of agents that need no question. Everything not listed is asked.
    agent_permissions: dict[AgentPermission, Literal["ask", "allow"]] = Field(default_factory=dict)


class UpdateAppSettingsRequest(BaseModel):
    drive_mount_path: str | None = None
    drive_models_subpath: str | None = None
    default_gpu: GpuTier | None = None
    default_engine: EngineType | None = None
    default_storage_mode: StorageMode | None = None
    idle_timeout_min: int | None = None
    stop_vm_on_idle: bool | None = None
    openai_port: int | None = None
    openai_auto_start: bool | None = None
    hf_token: str | None = None
    theme: Literal["dark", "light"] | None = None
    keep_gpu_code: bool | None = None
    cloud_project: str | None = Field(default=None, pattern=r"^([a-z][a-z0-9-]{4,28}[a-z0-9])?$")
    agent_permissions: dict[AgentPermission, Literal["ask", "allow"]] | None = None
