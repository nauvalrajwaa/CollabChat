import React, { useEffect, useMemo, useState } from "react";
import {
  Cpu,
  HardDrive,
  Layers,
  Loader2,
  Play,
  Sparkles,
  X,
  Zap,
} from "lucide-react";
import type {
  DriveModelRecord,
  EngineType,
  GpuSpec,
  GpuTier,
  LoadModelRequest,
  StorageMode,
  UsageInfo,
  VramFitLevel,
} from "../types/api";
import { formatBytes, getFitBadgeStyle } from "../lib/format";

export interface LoadModelPrefill {
  source?: "drive" | "huggingface";
  driveModelId?: string;
  hfRepoId?: string;
  hfFilename?: string;
  mmprojPath?: string;
  engine?: EngineType;
  gpu?: GpuTier;
  sizeGb?: number;
}

interface LoadModelModalProps {
  open: boolean;
  onClose: () => void;
  prefill: LoadModelPrefill | null;
  driveModels: DriveModelRecord[];
  gpus: GpuSpec[];
  usage: UsageInfo | null;
  defaultGpu: GpuTier;
  defaultEngine: EngineType;
  defaultStorageMode: StorageMode;
  onSubmit: (req: LoadModelRequest) => Promise<void>;
}

export const LoadModelModal: React.FC<LoadModelModalProps> = ({
  open,
  onClose,
  prefill,
  driveModels,
  gpus,
  usage,
  defaultGpu,
  defaultEngine,
  defaultStorageMode,
  onSubmit,
}) => {
  const [source, setSource] = useState<"drive" | "huggingface">("drive");
  const [driveModelId, setDriveModelId] = useState<string>("");
  const [hfRepoId, setHfRepoId] = useState<string>("");
  const [hfFilename, setHfFilename] = useState<string>("");
  const [mmprojPath, setMmprojPath] = useState<string>("");
  const [gpu, setGpu] = useState<GpuTier>(defaultGpu);
  const [highMem, setHighMem] = useState(false);
  const [engine, setEngine] = useState<EngineType>(defaultEngine);
  const [storageMode, setStorageMode] =
    useState<StorageMode>(defaultStorageMode);
  const [contextLength, setContextLength] = useState(8192);
  const [gpuLayers, setGpuLayers] = useState(-1);
  const [allGpuLayers, setAllGpuLayers] = useState(true);
  const [flashAttention, setFlashAttention] = useState(true);
  const [kvCacheQuant, setKvCacheQuant] = useState("q8_0");
  const [gpuMemUtil, setGpuMemUtil] = useState(0.9);
  const [vllmQuant, setVllmQuant] = useState("auto");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setError(null);
    setSource(prefill?.source ?? (driveModels.length > 0 ? "drive" : "huggingface"));
    setDriveModelId(prefill?.driveModelId ?? driveModels[0]?.id ?? "");
    setHfRepoId(prefill?.hfRepoId ?? "unsloth/Qwen3-8B-GGUF");
    setHfFilename(prefill?.hfFilename ?? "Qwen3-8B-UD-Q4_K_XL.gguf");
    setMmprojPath(prefill?.mmprojPath ?? "");
    setGpu(prefill?.gpu ?? defaultGpu);
    setEngine(prefill?.engine ?? defaultEngine);
    setStorageMode(defaultStorageMode);
  }, [open, prefill, driveModels, defaultGpu, defaultEngine, defaultStorageMode]);

  const selectedDriveModel = useMemo(
    () => driveModels.find((m) => m.id === driveModelId) ?? null,
    [driveModels, driveModelId]
  );

  useEffect(() => {
    if (source === "drive" && selectedDriveModel && !prefill?.engine) {
      setEngine(selectedDriveModel.engine_hint);
    }
  }, [source, selectedDriveModel, prefill?.engine]);

  const selectedGpuSpec = useMemo(
    () => gpus.find((g) => g.id === gpu) ?? null,
    [gpus, gpu]
  );

  const estimatedSizeGb = useMemo(() => {
    if (source === "drive" && selectedDriveModel) {
      return Math.max(1, selectedDriveModel.size_bytes / 1024 ** 3);
    }
    if (prefill?.sizeGb) return prefill.sizeGb;
    return 5.5;
  }, [source, selectedDriveModel, prefill?.sizeGb]);

  const estimatedVramGb = useMemo(() => {
    const kvFactor = kvCacheQuant === "q4_0" ? 0.55 : kvCacheQuant === "q8_0" ? 0.75 : 1.0;
    const kvOverhead =
      engine === "llama.cpp"
        ? Math.max(0.7, (contextLength / 8192) * (0.9 + estimatedSizeGb * 0.045) * kvFactor)
        : Math.max(1.4, (contextLength / 8192) * 1.6);
    return Number((estimatedSizeGb * 1.08 + kvOverhead).toFixed(2));
  }, [estimatedSizeGb, contextLength, kvCacheQuant, engine]);

  const fitAssessment: VramFitLevel = useMemo(() => {
    const vram = selectedGpuSpec?.vram_gb ?? 22.5;
    if (vram <= 0) return "partial_offload";
    const ratio = estimatedVramGb / vram;
    if (ratio <= 0.85) return "full_gpu";
    if (ratio <= 0.98) return "tight_fit";
    if (ratio <= 1.45) return "partial_offload";
    return "too_large";
  }, [estimatedVramGb, selectedGpuSpec]);

  if (!open) return null;

  const fitBadge = getFitBadgeStyle(fitAssessment);
  const vramTotal = selectedGpuSpec?.vram_gb ?? 22.5;
  const vramFillPct =
    vramTotal > 0 ? Math.min(100, Math.round((estimatedVramGb / vramTotal) * 100)) : 100;

  const estHoursLeft =
    usage && selectedGpuSpec && selectedGpuSpec.est_cu_per_hour > 0
      ? usage.balance / selectedGpuSpec.est_cu_per_hour
      : null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    if (source === "drive" && !driveModelId) {
      setError("Select a Drive model or switch to Hugging Face Repo.");
      return;
    }
    if (source === "huggingface" && !hfRepoId.trim()) {
      setError("Enter a Hugging Face repository ID.");
      return;
    }

    setSubmitting(true);
    try {
      const payload: LoadModelRequest = {
        gpu,
        high_mem: highMem,
        engine,
        model_source: source,
        drive_model_id: source === "drive" ? driveModelId : undefined,
        model_path:
          source === "drive" ? selectedDriveModel?.drive_path : undefined,
        hf_repo_id: source === "huggingface" ? hfRepoId.trim() : undefined,
        hf_filename:
          source === "huggingface" && hfFilename.trim()
            ? hfFilename.trim()
            : undefined,
        mmproj_path:
          mmprojPath.trim() || selectedDriveModel?.mmproj_path || undefined,
        storage_mode: storageMode,
        context_length: contextLength,
        gpu_layers: allGpuLayers ? -1 : gpuLayers,
        flash_attention: flashAttention,
        kv_cache_quant: kvCacheQuant,
        gpu_memory_utilization: gpuMemUtil,
        max_model_len: contextLength,
        quantization: vllmQuant === "auto" ? null : vllmQuant,
        auto_create_session: true,
        auto_mount_drive: true,
      };
      await onSubmit(payload);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/65 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="load-model-title"
    >
      <form
        onSubmit={handleSubmit}
        className="w-full max-w-2xl max-h-[90vh] flex flex-col rounded-xl border shadow-2xl overflow-hidden"
        style={{
          backgroundColor: "var(--color-card)",
          borderColor: "var(--color-border-strong)",
        }}
      >
        {/* Header */}
        <div
          className="flex items-center justify-between px-5 py-4 border-b shrink-0"
          style={{ borderColor: "var(--color-border)" }}
        >
          <div className="flex items-center gap-2.5">
            <span className="w-8 h-8 rounded-lg bg-emerald-500/15 border border-emerald-500/35 flex items-center justify-center text-emerald-400">
              <Sparkles className="w-4 h-4" />
            </span>
            <div>
              <h2
                id="load-model-title"
                className="text-base font-semibold text-[var(--color-foreground)]"
              >
                Load Model on Colab GPU
              </h2>
              <p className="text-xs text-[var(--color-muted-foreground)]">
                Provision VM, mount Drive, stage weights, and start SSH-tunneled inference
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-md text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)] hover:bg-[var(--color-muted)] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="p-5 overflow-y-auto space-y-5">
          {/* Source Tabs */}
          <div>
            <div className="text-xs font-medium text-[var(--color-muted-foreground)] mb-2">
              Model Source
            </div>
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => setSource("drive")}
                className={`flex items-center justify-center gap-2 py-2 px-3 rounded-lg border text-xs font-medium transition-colors duration-150 cursor-pointer ${
                  source === "drive"
                    ? "bg-emerald-500/15 text-emerald-400 border-emerald-500/45"
                    : "border-[var(--color-border)] text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)]"
                }`}
              >
                <HardDrive className="w-3.5 h-3.5" />
                From Google Drive ({driveModels.length})
              </button>
              <button
                type="button"
                onClick={() => setSource("huggingface")}
                className={`flex items-center justify-center gap-2 py-2 px-3 rounded-lg border text-xs font-medium transition-colors duration-150 cursor-pointer ${
                  source === "huggingface"
                    ? "bg-emerald-500/15 text-emerald-400 border-emerald-500/45"
                    : "border-[var(--color-border)] text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)]"
                }`}
              >
                <Layers className="w-3.5 h-3.5" />
                Direct Hugging Face Repo
              </button>
            </div>
          </div>

          {source === "drive" ? (
            <div>
              <label className="block text-xs font-medium text-[var(--color-muted-foreground)] mb-1.5">
                Synced / Cached Drive Model
              </label>
              {driveModels.length === 0 ? (
                <div className="rounded-lg border border-dashed border-[var(--color-border)] p-3 text-xs text-[var(--color-muted-foreground)]">
                  No Drive models cached yet. Sync Drive in My Drive or use Direct Hugging Face Repo above.
                </div>
              ) : (
                <select
                  value={driveModelId}
                  onChange={(e) => setDriveModelId(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg border text-sm font-mono-tech"
                  style={{
                    backgroundColor: "var(--color-background)",
                    borderColor: "var(--color-border)",
                    color: "var(--color-foreground)",
                  }}
                >
                  {driveModels.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name} ({m.quantization} · {formatBytes(m.size_bytes)} · {m.engine_hint})
                    </option>
                  ))}
                </select>
              )}
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-medium text-[var(--color-muted-foreground)] mb-1.5">
                  Hugging Face Repo ID
                </label>
                <input
                  type="text"
                  value={hfRepoId}
                  onChange={(e) => setHfRepoId(e.target.value)}
                  placeholder="unsloth/Qwen3-8B-GGUF"
                  className="w-full px-3 py-2 rounded-lg border text-xs font-mono-tech"
                  style={{
                    backgroundColor: "var(--color-background)",
                    borderColor: "var(--color-border)",
                    color: "var(--color-foreground)",
                  }}
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-[var(--color-muted-foreground)] mb-1.5">
                  GGUF Filename (optional for vLLM)
                </label>
                <input
                  type="text"
                  value={hfFilename}
                  onChange={(e) => setHfFilename(e.target.value)}
                  placeholder="Qwen3-8B-UD-Q4_K_XL.gguf"
                  className="w-full px-3 py-2 rounded-lg border text-xs font-mono-tech"
                  style={{
                    backgroundColor: "var(--color-background)",
                    borderColor: "var(--color-border)",
                    color: "var(--color-foreground)",
                  }}
                />
              </div>
            </div>
          )}

          {/* Target GPU & Engine */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-medium text-[var(--color-muted-foreground)] mb-1.5">
                Target Colab GPU
              </label>
              <select
                value={gpu}
                onChange={(e) => setGpu(e.target.value as GpuTier)}
                className="w-full px-3 py-2 rounded-lg border text-xs font-mono-tech"
                style={{
                  backgroundColor: "var(--color-background)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-foreground)",
                }}
              >
                {gpus
                  .filter((g) => g.id !== "CPU")
                  .map((g) => (
                    <option key={g.id} value={g.id}>
                      {g.name} ({g.vram_gb} GB · ~{g.est_cu_per_hour.toFixed(2)} CU/hr)
                    </option>
                  ))}
              </select>
              {selectedGpuSpec && (
                <div className="mt-1.5 flex items-center justify-between text-[11px] font-mono-tech text-[var(--color-muted-foreground)]">
                  <span className="flex items-center gap-1">
                    <Zap className="w-3 h-3 text-amber-400" />
                    {selectedGpuSpec.est_cu_range}
                  </span>
                  {estHoursLeft !== null && (
                    <span>~{estHoursLeft.toFixed(1)}h left in balance</span>
                  )}
                </div>
              )}
              {selectedGpuSpec?.supports_high_mem && (
                <label className="mt-2 inline-flex items-center gap-2 text-xs text-[var(--color-muted-foreground)] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={highMem}
                    onChange={(e) => setHighMem(e.target.checked)}
                    className="accent-emerald-500"
                  />
                  High-RAM VM ({selectedGpuSpec.high_mem_ram_gb} GB RAM)
                </label>
              )}
            </div>

            <div>
              <label className="block text-xs font-medium text-[var(--color-muted-foreground)] mb-1.5">
                Inference Engine
              </label>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => setEngine("llama.cpp")}
                  className={`py-2 px-2.5 rounded-lg border text-xs font-medium transition-colors duration-150 cursor-pointer text-left ${
                    engine === "llama.cpp"
                      ? "bg-emerald-500/15 text-emerald-400 border-emerald-500/45"
                      : "border-[var(--color-border)] text-[var(--color-muted-foreground)]"
                  }`}
                >
                  <div className="font-mono-tech font-semibold">llama.cpp</div>
                  <div className="text-[10px] opacity-80">GGUF / Unsloth 2.0</div>
                </button>
                <button
                  type="button"
                  onClick={() => setEngine("vllm")}
                  className={`py-2 px-2.5 rounded-lg border text-xs font-medium transition-colors duration-150 cursor-pointer text-left ${
                    engine === "vllm"
                      ? "bg-emerald-500/15 text-emerald-400 border-emerald-500/45"
                      : "border-[var(--color-border)] text-[var(--color-muted-foreground)]"
                  }`}
                >
                  <div className="font-mono-tech font-semibold">vLLM</div>
                  <div className="text-[10px] opacity-80">Safetensors / FP8</div>
                </button>
              </div>
            </div>
          </div>

          {/* Storage Mode */}
          <div>
            <div className="text-xs font-medium text-[var(--color-muted-foreground)] mb-1.5">
              Hybrid Storage Strategy
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => setStorageMode("stage_nvme")}
                className={`p-2.5 rounded-lg border text-left transition-colors duration-150 cursor-pointer ${
                  storageMode === "stage_nvme"
                    ? "bg-emerald-500/10 border-emerald-500/45"
                    : "border-[var(--color-border)] opacity-80 hover:opacity-100"
                }`}
              >
                <div className="flex items-center justify-between text-xs font-semibold text-[var(--color-foreground)]">
                  <span>Stage to VM NVMe (/content/models)</span>
                  <span className="text-[10px] font-mono-tech text-emerald-400">
                    Recommended
                  </span>
                </div>
                <p className="text-[11px] text-[var(--color-muted-foreground)] mt-0.5">
                  Fast local SSD load &amp; zero FUSE read stalls.
                </p>
              </button>
              <button
                type="button"
                onClick={() => setStorageMode("direct_drive")}
                className={`p-2.5 rounded-lg border text-left transition-colors duration-150 cursor-pointer ${
                  storageMode === "direct_drive"
                    ? "bg-emerald-500/10 border-emerald-500/45"
                    : "border-[var(--color-border)] opacity-80 hover:opacity-100"
                }`}
              >
                <div className="text-xs font-semibold text-[var(--color-foreground)]">
                  Direct from Google Drive FUSE
                </div>
                <p className="text-[11px] text-[var(--color-muted-foreground)] mt-0.5">
                  Saves VM disk space; slower initial mmap read.
                </p>
              </button>
            </div>
          </div>

          {/* Live VRAM Fit Meter */}
          <div
            className="rounded-lg border p-3.5"
            style={{
              backgroundColor: "var(--color-background)",
              borderColor: "var(--color-border)",
            }}
          >
            <div className="flex items-center justify-between gap-2 mb-2">
              <div className="flex items-center gap-2 text-xs font-medium">
                <Cpu className="w-3.5 h-3.5 text-emerald-400" />
                <span>Estimated VRAM Footprint</span>
              </div>
              <span
                className={`px-2 py-0.5 rounded-full text-[11px] font-mono-tech ${fitBadge.className}`}
              >
                {fitBadge.label} · {estimatedVramGb.toFixed(1)} / {vramTotal.toFixed(0)} GB
              </span>
            </div>
            <div className="w-full h-2 rounded-full bg-[var(--color-muted)] overflow-hidden">
              <div
                className={`h-full rounded-full transition-all duration-200 ${fitBadge.barClass}`}
                style={{ width: `${vramFillPct}%` }}
              />
            </div>
          </div>

          {/* Hardware & Context Controls */}
          <div className="space-y-4">
            <div>
              <div className="flex items-center justify-between text-xs mb-1.5">
                <span className="font-medium text-[var(--color-muted-foreground)]">
                  Context Length (tokens)
                </span>
                <span className="font-mono-tech font-semibold text-emerald-400">
                  {contextLength.toLocaleString()}
                </span>
              </div>
              <input
                type="range"
                min={2048}
                max={65536}
                step={1024}
                value={contextLength}
                onChange={(e) => setContextLength(Number(e.target.value))}
                className="w-full accent-emerald-500 cursor-pointer"
              />
              <div className="flex justify-between text-[10px] font-mono-tech text-[var(--color-muted-foreground)] mt-0.5">
                <span>2,048</span>
                <span>8,192</span>
                <span>16,384</span>
                <span>32,768</span>
                <span>65,536</span>
              </div>
            </div>

            {engine === "llama.cpp" ? (
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <div>
                  <div className="flex items-center justify-between text-xs mb-1">
                    <span className="text-[var(--color-muted-foreground)]">
                      GPU Offload
                    </span>
                    <label className="flex items-center gap-1 text-[11px] font-mono-tech cursor-pointer">
                      <input
                        type="checkbox"
                        checked={allGpuLayers}
                        onChange={(e) => setAllGpuLayers(e.target.checked)}
                        className="accent-emerald-500"
                      />
                      All (-1)
                    </label>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={99}
                    disabled={allGpuLayers}
                    value={allGpuLayers ? 99 : gpuLayers}
                    onChange={(e) => setGpuLayers(Number(e.target.value))}
                    className="w-full accent-emerald-500 disabled:opacity-40 cursor-pointer"
                  />
                </div>

                <div>
                  <label className="block text-xs text-[var(--color-muted-foreground)] mb-1">
                    KV Cache Quant
                  </label>
                  <select
                    value={kvCacheQuant}
                    onChange={(e) => setKvCacheQuant(e.target.value)}
                    className="w-full px-2.5 py-1.5 rounded-lg border text-xs font-mono-tech"
                    style={{
                      backgroundColor: "var(--color-background)",
                      borderColor: "var(--color-border)",
                      color: "var(--color-foreground)",
                    }}
                  >
                    <option value="q8_0">q8_0 (Balanced)</option>
                    <option value="q4_0">q4_0 (Low VRAM)</option>
                    <option value="f16">f16 (Max Precision)</option>
                  </select>
                </div>

                <div className="flex items-end pb-1.5">
                  <label className="flex items-center gap-2 text-xs text-[var(--color-foreground)] cursor-pointer">
                    <input
                      type="checkbox"
                      checked={flashAttention}
                      onChange={(e) => setFlashAttention(e.target.checked)}
                      className="accent-emerald-500"
                    />
                    Flash Attention (-fa)
                  </label>
                </div>
              </div>
            ) : (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div>
                  <div className="flex items-center justify-between text-xs mb-1">
                    <span className="text-[var(--color-muted-foreground)]">
                      GPU Memory Utilization
                    </span>
                    <span className="font-mono-tech text-emerald-400">
                      {gpuMemUtil.toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.7}
                    max={0.95}
                    step={0.01}
                    value={gpuMemUtil}
                    onChange={(e) => setGpuMemUtil(Number(e.target.value))}
                    className="w-full accent-emerald-500 cursor-pointer"
                  />
                </div>

                <div>
                  <label className="block text-xs text-[var(--color-muted-foreground)] mb-1">
                    vLLM Quantization
                  </label>
                  <select
                    value={vllmQuant}
                    onChange={(e) => setVllmQuant(e.target.value)}
                    className="w-full px-2.5 py-1.5 rounded-lg border text-xs font-mono-tech"
                    style={{
                      backgroundColor: "var(--color-background)",
                      borderColor: "var(--color-border)",
                      color: "var(--color-foreground)",
                    }}
                  >
                    <option value="auto">auto</option>
                    <option value="awq">awq</option>
                    <option value="fp8">fp8</option>
                    <option value="gptq">gptq</option>
                  </select>
                </div>
              </div>
            )}
          </div>

          {error && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
              {error}
            </div>
          )}
        </div>

        {/* Footer */}
        <div
          className="flex items-center justify-end gap-2.5 px-5 py-3.5 border-t shrink-0"
          style={{
            borderColor: "var(--color-border)",
            backgroundColor: "var(--color-surface-elevated)",
          }}
        >
          <button
            type="button"
            onClick={onClose}
            className="px-4 py-2 rounded-lg text-xs font-medium text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)] hover:bg-[var(--color-muted)] transition-colors duration-150 cursor-pointer"
          >
            Cancel
          </button>
          <button
            type="submit"
            disabled={submitting}
            className="flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold bg-emerald-500 text-slate-950 hover:bg-emerald-400 disabled:opacity-60 transition-colors duration-150 cursor-pointer"
          >
            {submitting ? (
              <>
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                Provisioning...
              </>
            ) : (
              <>
                <Play className="w-3.5 h-3.5 fill-current" />
                Provision &amp; Load Model
              </>
            )}
          </button>
        </div>
      </form>
    </div>
  );
};
