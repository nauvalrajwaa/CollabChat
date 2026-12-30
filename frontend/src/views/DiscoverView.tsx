import React, { useEffect, useMemo, useState } from "react";
import {
  Brain,
  CheckCircle2,
  Compass,
  Cpu,
  Download,
  Eye,
  Flame,
  HardDrive,
  Loader2,
  Play,
  Search,
  Sparkles,
  X,
} from "lucide-react";
import type {
  GpuTier,
  HubFileOption,
  HubModelSummary,
  HubRepoDetail,
} from "../types/api";
import {
  downloadToDrive,
  getCuratedHubModels,
  getHubRepoDetail,
  searchHubModels,
} from "../lib/api";
import { formatBytes, formatNumber, getFitBadgeStyle } from "../lib/format";
import type { LoadModelPrefill } from "../components/LoadModelModal";

interface DiscoverViewProps {
  selectedGpu: GpuTier;
  onSelectGpu: (gpu: GpuTier) => void;
  onOpenLoadModal: (prefill: LoadModelPrefill) => void;
  onNavigateDrive: () => void;
}

type FilterChip =
  | "all"
  | "unsloth"
  | "t4"
  | "l4"
  | "a100"
  | "reasoning"
  | "coding"
  | "vision"
  | "vllm";

const FILTER_CHIPS: Array<{ id: FilterChip; label: string }> = [
  { id: "all", label: "All Curated" },
  { id: "unsloth", label: "Unsloth Dynamic 2.0" },
  { id: "t4", label: "Fits T4 (16GB)" },
  { id: "l4", label: "Fits L4 (24GB)" },
  { id: "a100", label: "Fits A100 (40GB+)" },
  { id: "reasoning", label: "Reasoning" },
  { id: "coding", label: "Coding" },
  { id: "vision", label: "Vision" },
  { id: "vllm", label: "vLLM Native" },
];

const GPU_TIERS: GpuTier[] = ["T4", "L4", "A100", "H100"];

export const DiscoverView: React.FC<DiscoverViewProps> = ({
  selectedGpu,
  onSelectGpu,
  onOpenLoadModal,
  onNavigateDrive,
}) => {
  const [models, setModels] = useState<HubModelSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [query, setQuery] = useState("");
  const [activeFilter, setActiveFilter] = useState<FilterChip>("all");
  const [searchError, setSearchError] = useState<string | null>(null);

  const [selectedRepoId, setSelectedRepoId] = useState<string | null>(null);
  const [repoDetail, setRepoDetail] = useState<HubRepoDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);

  const [useCheapCpuVm, setUseCheapCpuVm] = useState(true);
  const [autoStopCpuVm, setAutoStopCpuVm] = useState(true);
  const [downloadingKey, setDownloadingKey] = useState<string | null>(null);
  const [downloadBanner, setDownloadBanner] = useState<string | null>(null);

  const activeGpuForFit: GpuTier = selectedGpu === "CPU" ? "L4" : selectedGpu;

  useEffect(() => {
    setLoading(true);
    getCuratedHubModels()
      .then((list) => {
        setModels(list);
        setSearchError(null);
      })
      .catch((err) => setSearchError(err instanceof Error ? err.message : String(err)))
      .finally(() => setLoading(false));
  }, []);

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = query.trim();
    setLoading(true);
    setSearchError(null);
    try {
      const res = trimmed
        ? await searchHubModels(trimmed, 30)
        : await getCuratedHubModels();
      setModels(res);
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const openInspector = async (repoId: string) => {
    setSelectedRepoId(repoId);
    setDetailLoading(true);
    setDetailError(null);
    setRepoDetail(null);
    try {
      const detail = await getHubRepoDetail(repoId);
      setRepoDetail(detail);
    } catch (err) {
      setDetailError(err instanceof Error ? err.message : String(err));
    } finally {
      setDetailLoading(false);
    }
  };

  const handleDownloadToDrive = async (
    repoId: string,
    file?: HubFileOption | null,
    engineHint: "llama.cpp" | "vllm" = "llama.cpp"
  ) => {
    const key = `${repoId}:${file?.filename ?? "vllm"}`;
    setDownloadingKey(key);
    setDetailError(null);
    try {
      const job = await downloadToDrive({
        repo_id: repoId,
        filename: file?.filename ?? null,
        quantization: file?.quantization ?? null,
        mmproj_filename: repoDetail?.mmproj_files[0]?.filename ?? null,
        engine_hint: engineHint,
        use_cheap_cpu_vm: useCheapCpuVm,
        auto_stop_cpu_vm: autoStopCpuVm,
      });
      setDownloadBanner(
        `Queued ${job.filename} → Drive (${useCheapCpuVm ? "CPU VM ~0.10 CU/hr" : "Active VM"}).`
      );
    } catch (err) {
      setDetailError(err instanceof Error ? err.message : String(err));
    } finally {
      setDownloadingKey(null);
    }
  };

  const filteredModels = useMemo(() => {
    return models.filter((m) => {
      if (activeFilter === "all") return true;
      if (activeFilter === "unsloth") return m.is_unsloth;
      if (activeFilter === "reasoning") return m.supports_reasoning;
      if (activeFilter === "vision") return m.supports_vision;
      if (activeFilter === "coding") return m.categories.includes("coding") || m.tags.includes("coding");
      if (activeFilter === "vllm") return m.recommended_engine === "vllm" || !m.is_gguf;
      if (activeFilter === "t4") {
        const fit = m.fit_by_gpu["T4"]?.fit;
        return fit === "full_gpu" || fit === "tight_fit";
      }
      if (activeFilter === "l4") {
        const fit = m.fit_by_gpu["L4"]?.fit;
        return fit === "full_gpu" || fit === "tight_fit";
      }
      if (activeFilter === "a100") {
        const fit = m.fit_by_gpu["A100"]?.fit;
        return fit === "full_gpu" || fit === "tight_fit";
      }
      return true;
    });
  }, [models, activeFilter]);

  return (
    <div className="flex h-full min-h-0 overflow-hidden">
      {/* Main Catalog Area */}
      <div className="flex-1 flex flex-col min-w-0 min-h-0 overflow-y-auto p-5 space-y-4">
        {/* Header & Search */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-lg font-semibold flex items-center gap-2 text-[var(--color-foreground)]">
              <Compass className="w-5 h-5 text-emerald-400" />
              Discover Models · Unsloth &amp; Hugging Face Hub
            </h1>
            <p className="text-xs text-[var(--color-muted-foreground)] mt-0.5">
              Live VRAM fit &amp; tok/s estimates across Google Colab GPUs
            </p>
          </div>

          {/* Target GPU Switcher */}
          <div className="flex items-center gap-1.5 p-1 rounded-lg border border-[var(--color-border)] bg-[var(--color-card)]">
            <span className="text-[11px] text-[var(--color-muted-foreground)] px-2 flex items-center gap-1">
              <Cpu className="w-3 h-3" /> Fit GPU:
            </span>
            {GPU_TIERS.map((tier) => (
              <button
                key={tier}
                type="button"
                onClick={() => onSelectGpu(tier)}
                className={`px-2.5 py-1 rounded-md text-xs font-mono-tech font-medium transition-colors duration-150 cursor-pointer ${
                  activeGpuForFit === tier
                    ? "bg-emerald-500 text-slate-950"
                    : "text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)]"
                }`}
              >
                {tier}
              </button>
            ))}
          </div>
        </div>

        {/* Search Bar + Filter Chips */}
        <form onSubmit={handleSearch} className="flex gap-2">
          <div className="relative flex-1">
            <Search className="w-4 h-4 text-[var(--color-muted-foreground)] absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search Hugging Face (e.g. unsloth/Qwen3, DeepSeek-R1, Gemma-3, Llama-3.3)..."
              className="w-full pl-9 pr-3 py-2 rounded-lg border text-sm"
              style={{
                backgroundColor: "var(--color-card)",
                borderColor: "var(--color-border)",
                color: "var(--color-foreground)",
              }}
            />
          </div>
          <button
            type="submit"
            className="px-4 py-2 rounded-lg text-xs font-semibold bg-emerald-500 text-slate-950 hover:bg-emerald-400 transition-colors duration-150 cursor-pointer"
          >
            Search HF
          </button>
        </form>

        <div className="flex flex-wrap gap-1.5">
          {FILTER_CHIPS.map((chip) => (
            <button
              key={chip.id}
              type="button"
              onClick={() => setActiveFilter(chip.id)}
              className={`px-2.5 py-1 rounded-full text-xs font-medium border transition-colors duration-150 cursor-pointer ${
                activeFilter === chip.id
                  ? "bg-emerald-500/15 text-emerald-400 border-emerald-500/40"
                  : "border-[var(--color-border)] text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)]"
              }`}
            >
              {chip.label}
            </button>
          ))}
        </div>

        {downloadBanner && (
          <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-4 py-2.5 flex items-center justify-between gap-3 text-xs">
            <div className="flex items-center gap-2 text-emerald-300">
              <CheckCircle2 className="w-4 h-4 shrink-0" />
              <span>{downloadBanner}</span>
            </div>
            <button
              type="button"
              onClick={onNavigateDrive}
              className="px-2.5 py-1 rounded bg-emerald-500 text-slate-950 font-semibold hover:bg-emerald-400 cursor-pointer"
            >
              View Queue
            </button>
          </div>
        )}

        {searchError && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-300">
            {searchError}
          </div>
        )}

        {/* Models Grid */}
        {loading ? (
          <div className="flex items-center justify-center py-16 text-xs text-[var(--color-muted-foreground)] gap-2">
            <Loader2 className="w-4 h-4 animate-spin text-emerald-400" />
            Fetching catalog from Hugging Face...
          </div>
        ) : filteredModels.length === 0 ? (
          <div className="text-center py-14 text-xs text-[var(--color-muted-foreground)]">
            No models match your search or hardware filter.
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 2xl:grid-cols-3 gap-3.5">
            {filteredModels.map((m) => {
              const fit = m.fit_by_gpu[activeGpuForFit];
              const badge = fit ? getFitBadgeStyle(fit.fit) : null;
              const isSelected = selectedRepoId === m.repo_id;

              return (
                <div
                  key={m.repo_id}
                  role="button"
                  tabIndex={0}
                  onClick={() => void openInspector(m.repo_id)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      void openInspector(m.repo_id);
                    }
                  }}
                  className={`rounded-xl border p-4 flex flex-col justify-between gap-3 transition-all duration-150 cursor-pointer hover:border-emerald-500/50 ${
                    isSelected ? "ring-1 ring-emerald-500 border-emerald-500/60" : ""
                  }`}
                  style={{
                    backgroundColor: "var(--color-card)",
                    borderColor: isSelected ? undefined : "var(--color-border)",
                  }}
                >
                  <div className="space-y-2">
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="text-sm font-semibold truncate text-[var(--color-foreground)]">
                          {m.name}
                        </div>
                        <div className="text-[11px] font-mono-tech text-[var(--color-muted-foreground)] truncate">
                          {m.repo_id}
                        </div>
                      </div>
                      {badge && fit && (
                        <span
                          className={`px-2 py-0.5 rounded-full text-[10px] font-mono-tech shrink-0 ${badge.className}`}
                        >
                          {badge.shortLabel} · {fit.est_tok_per_sec}
                        </span>
                      )}
                    </div>

                    <p className="text-xs text-[var(--color-muted-foreground)] line-clamp-2 leading-relaxed">
                      {m.description || "Community Hugging Face checkpoint"}
                    </p>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[var(--color-border)]/60">
                    <div className="flex flex-wrap items-center gap-1.5">
                      {m.is_unsloth && (
                        <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-mono-tech bg-emerald-500/15 text-emerald-400">
                          <Flame className="w-2.5 h-2.5" />
                          Unsloth 2.0
                        </span>
                      )}
                      {m.supports_reasoning && (
                        <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-mono-tech bg-violet-500/15 text-violet-300">
                          <Brain className="w-2.5 h-2.5" />
                          Reasoning
                        </span>
                      )}
                      {m.supports_vision && (
                        <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-mono-tech bg-sky-500/15 text-sky-300">
                          <Eye className="w-2.5 h-2.5" />
                          Vision
                        </span>
                      )}
                      {m.default_quant && (
                        <span className="px-1.5 py-0.5 rounded text-[10px] font-mono-tech bg-[var(--color-muted)] text-[var(--color-muted-foreground)]">
                          {m.default_quant}
                        </span>
                      )}
                    </div>

                    <div className="text-[11px] font-mono-tech text-[var(--color-muted-foreground)]">
                      {m.est_size_gb ? `${m.est_size_gb.toFixed(1)} GB · ` : ""}
                      {formatNumber(m.downloads)} DL
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Right Model Inspector Drawer */}
      {selectedRepoId && (
        <aside
          className="w-96 xl:w-[440px] shrink-0 border-l flex flex-col min-h-0"
          style={{
            backgroundColor: "var(--color-surface-elevated)",
            borderColor: "var(--color-border)",
          }}
        >
          <div
            className="flex items-center justify-between px-4 py-3 border-b shrink-0"
            style={{ borderColor: "var(--color-border)" }}
          >
            <div className="min-w-0">
              <div className="text-xs font-semibold truncate text-[var(--color-foreground)]">
                Model Inspector
              </div>
              <div className="text-[11px] font-mono-tech text-[var(--color-muted-foreground)] truncate">
                {selectedRepoId}
              </div>
            </div>
            <button
              type="button"
              onClick={() => setSelectedRepoId(null)}
              className="p-1.5 rounded-md text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)] hover:bg-[var(--color-muted)] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <div className="flex-1 overflow-y-auto p-4 space-y-4">
            {detailLoading ? (
              <div className="flex items-center justify-center py-12 text-xs text-[var(--color-muted-foreground)] gap-2">
                <Loader2 className="w-4 h-4 animate-spin text-emerald-400" />
                Inspecting Hugging Face files &amp; quantizations...
              </div>
            ) : detailError ? (
              <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">
                {detailError}
              </div>
            ) : (
              repoDetail && (
                <>
                  <div>
                    <h2 className="text-base font-semibold text-[var(--color-foreground)]">
                      {repoDetail.summary.name}
                    </h2>
                    <p className="text-xs text-[var(--color-muted-foreground)] mt-1 leading-relaxed">
                      {repoDetail.summary.description}
                    </p>
                  </div>

                  {/* Cost-saving CPU VM Download Toggles */}
                  <div
                    className="rounded-lg border p-3 space-y-2"
                    style={{
                      backgroundColor: "var(--color-card)",
                      borderColor: "var(--color-border)",
                    }}
                  >
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-muted-foreground)]">
                      Download to Google Drive Options
                    </div>
                    <label className="flex items-center gap-2 text-xs text-[var(--color-foreground)] cursor-pointer">
                      <input
                        type="checkbox"
                        checked={useCheapCpuVm}
                        onChange={(e) => setUseCheapCpuVm(e.target.checked)}
                        className="accent-emerald-500"
                      />
                      <span>
                        Use Cheap CPU VM{" "}
                        <span className="font-mono-tech text-emerald-400">
                          (~0.10 CU/hr)
                        </span>
                      </span>
                    </label>
                    <label className="flex items-center gap-2 text-xs text-[var(--color-muted-foreground)] cursor-pointer">
                      <input
                        type="checkbox"
                        checked={autoStopCpuVm}
                        onChange={(e) => setAutoStopCpuVm(e.target.checked)}
                        disabled={!useCheapCpuVm}
                        className="accent-emerald-500"
                      />
                      <span>Auto-stop CPU VM when download completes</span>
                    </label>
                  </div>

                  {/* vLLM Safetensors Option */}
                  {repoDetail.safetensors_total_bytes > 0 && (
                    <div
                      className="rounded-lg border p-3 space-y-2.5"
                      style={{
                        backgroundColor: "var(--color-card)",
                        borderColor: "var(--color-border)",
                      }}
                    >
                      <div className="flex items-center justify-between">
                        <div>
                          <div className="text-xs font-semibold font-mono-tech text-[var(--color-foreground)]">
                            vLLM Safetensors Snapshot
                          </div>
                          <div className="text-[11px] font-mono-tech text-[var(--color-muted-foreground)]">
                            {formatBytes(repoDetail.safetensors_total_bytes)}
                          </div>
                        </div>
                        <span className="px-2 py-0.5 rounded text-[10px] font-mono-tech bg-sky-500/15 text-sky-300">
                          vLLM
                        </span>
                      </div>
                      <div className="grid grid-cols-4 gap-1 text-[10px] font-mono-tech">
                        {GPU_TIERS.map((tier) => {
                          const fit = repoDetail.vllm_fit_by_gpu[tier];
                          if (!fit) return null;
                          const st = getFitBadgeStyle(fit.fit);
                          return (
                            <div
                              key={tier}
                              className={`px-1.5 py-1 rounded text-center ${st.className}`}
                              title={fit.label}
                            >
                              {tier}: {st.shortLabel}
                            </div>
                          );
                        })}
                      </div>
                      <div className="flex gap-2">
                        <button
                          type="button"
                          onClick={() =>
                            void handleDownloadToDrive(
                              repoDetail.summary.repo_id,
                              null,
                              "vllm"
                            )
                          }
                          disabled={
                            downloadingKey ===
                            `${repoDetail.summary.repo_id}:vllm`
                          }
                          className="flex-1 flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-emerald-500 text-slate-950 hover:bg-emerald-400 cursor-pointer"
                        >
                          <HardDrive className="w-3.5 h-3.5" />
                          Download to Drive
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            onOpenLoadModal({
                              source: "huggingface",
                              hfRepoId: repoDetail.summary.repo_id,
                              engine: "vllm",
                              gpu: activeGpuForFit,
                              sizeGb:
                                repoDetail.safetensors_total_bytes / 1024 ** 3,
                            })
                          }
                          className="px-3 py-1.5 rounded-lg border border-[var(--color-border-strong)] text-xs font-medium hover:bg-[var(--color-muted)] cursor-pointer flex items-center gap-1"
                        >
                          <Play className="w-3 h-3" />
                          Load
                        </button>
                      </div>
                    </div>
                  )}

                  {/* GGUF Quantizations List */}
                  <div className="space-y-2.5">
                    <div className="flex items-center justify-between text-xs font-semibold text-[var(--color-foreground)]">
                      <span>GGUF Variants ({repoDetail.files.length})</span>
                      {repoDetail.mmproj_files.length > 0 && (
                        <span className="text-[11px] font-mono-tech text-sky-400">
                          +{repoDetail.mmproj_files.length} mmproj vision adapter
                        </span>
                      )}
                    </div>

                    {repoDetail.files.length === 0 ? (
                      <div className="text-xs text-[var(--color-muted-foreground)] py-4">
                        No GGUF files listed in this repo.
                      </div>
                    ) : (
                      repoDetail.files.map((file) => {
                        const fit = file.fit_by_gpu[activeGpuForFit];
                        const st = fit ? getFitBadgeStyle(fit.fit) : null;
                        const dlKey = `${repoDetail.summary.repo_id}:${file.filename}`;
                        const isDownloading = downloadingKey === dlKey;

                        return (
                          <div
                            key={file.filename}
                            className="rounded-lg border p-3 space-y-2.5"
                            style={{
                              backgroundColor: "var(--color-card)",
                              borderColor: "var(--color-border)",
                            }}
                          >
                            <div className="flex items-start justify-between gap-2">
                              <div className="min-w-0">
                                <div className="flex items-center gap-1.5">
                                  <span className="text-xs font-mono-tech font-semibold text-[var(--color-foreground)]">
                                    {file.quantization}
                                  </span>
                                  {file.quantization.startsWith("UD-") && (
                                    <Sparkles className="w-3 h-3 text-emerald-400" />
                                  )}
                                </div>
                                <div className="text-[11px] font-mono-tech text-[var(--color-muted-foreground)] truncate">
                                  {file.filename}
                                </div>
                              </div>
                              <div className="text-right shrink-0">
                                <div className="text-xs font-mono-tech font-semibold text-[var(--color-foreground)]">
                                  {formatBytes(file.size_bytes)}
                                </div>
                                {st && fit && (
                                  <span
                                    className={`inline-block mt-0.5 px-1.5 py-0.5 rounded text-[10px] font-mono-tech ${st.className}`}
                                  >
                                    {activeGpuForFit}: {st.shortLabel}
                                  </span>
                                )}
                              </div>
                            </div>

                            {/* Multi-GPU fit strip */}
                            <div className="grid grid-cols-4 gap-1 text-[10px] font-mono-tech">
                              {GPU_TIERS.map((tier) => {
                                const gf = file.fit_by_gpu[tier];
                                if (!gf) return null;
                                const gst = getFitBadgeStyle(gf.fit);
                                return (
                                  <div
                                    key={tier}
                                    className={`px-1 py-0.5 rounded text-center truncate ${gst.className}`}
                                    title={`${tier}: ${gf.label} (${gf.est_tok_per_sec})`}
                                  >
                                    {tier} {gf.est_tok_per_sec.replace(" tok/s", "")}
                                  </div>
                                );
                              })}
                            </div>

                            <div className="flex gap-2">
                              <button
                                type="button"
                                onClick={() =>
                                  void handleDownloadToDrive(
                                    repoDetail.summary.repo_id,
                                    file,
                                    file.recommended_engine
                                  )
                                }
                                disabled={isDownloading}
                                className="flex-1 flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-emerald-500 text-slate-950 hover:bg-emerald-400 disabled:opacity-60 transition-colors duration-150 cursor-pointer"
                              >
                                {isDownloading ? (
                                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                                ) : (
                                  <Download className="w-3.5 h-3.5" />
                                )}
                                Download to Drive
                              </button>
                              <button
                                type="button"
                                onClick={() =>
                                  onOpenLoadModal({
                                    source: "huggingface",
                                    hfRepoId: repoDetail.summary.repo_id,
                                    hfFilename: file.filename,
                                    engine: file.recommended_engine,
                                    gpu: activeGpuForFit,
                                    sizeGb: file.size_bytes / 1024 ** 3,
                                  })
                                }
                                className="px-3 py-1.5 rounded-lg border border-[var(--color-border-strong)] text-xs font-medium hover:bg-[var(--color-muted)] transition-colors duration-150 cursor-pointer flex items-center gap-1"
                              >
                                <Play className="w-3 h-3" />
                                Load Directly
                              </button>
                            </div>
                          </div>
                        );
                      })
                    )}
                  </div>
                </>
              )
            )}
          </div>
        </aside>
      )}
    </div>
  );
};
