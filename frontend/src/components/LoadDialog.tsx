import React, { useMemo, useState } from "react";
import { ChevronRight } from "lucide-react";
import type {
  AppSettingsModel,
  DriveModelRecord,
  EngineType,
  GpuSpec,
  GpuTier,
  LoadModelRequest,
  PlanOption,
  PlanPurpose,
  StorageMode,
  UsageInfo,
} from "../types/api";
import { estimateFit, FIT_LABEL, formatBytes } from "../lib/format";
import {
  contextChoices,
  formatContext,
  longestContext,
  memoryNeedGb,
  pickFor,
  PURPOSE_CONTEXT,
  PURPOSES,
  useModelPlan,
} from "../lib/plan";
import { Badge, Button, Empty, Input, Modal, Row, Segmented, Select, Toggle } from "./ui";

/** A Hugging Face model to run without saving it to Drive first. */
export interface HubPick {
  repoId: string;
  filename: string | null;
  mmprojFilename: string | null;
  label: string;
  sizeBytes: number;
  engine: EngineType;
  /** What the dialog recommends a setup for. */
  purpose?: PlanPurpose;
}

interface LoadDialogProps {
  drive: DriveModelRecord[];
  initialDriveId: string | null;
  hub: HubPick | null;
  /** The GPU that Google had none of a moment ago. */
  unavailableGpu: GpuTier | null;
  gpus: GpuSpec[];
  usage: UsageInfo | null;
  settings: AppSettingsModel | null;
  runningGpus: string[];
  /** Shown above the choices, to switch to online models. */
  tabs?: React.ReactNode;
  onClose: () => void;
  onBrowse: () => void;
  onLoad: (req: LoadModelRequest) => Promise<boolean>;
}

const DEFAULT_CONTEXT = 8192;

/** Goes by size alone: the preferred GPU if the model fits on it, else the cheapest that does. */
function pickGpu(gpus: GpuSpec[], sizeGb: number, preferred: GpuTier): GpuTier {
  const fits = gpus
    .filter((g) => ["full_gpu", "tight_fit"].includes(estimateFit(sizeGb, g.vram_gb, DEFAULT_CONTEXT).fit))
    .sort((a, b) => a.est_cu_per_hour - b.est_cu_per_hour);
  if (fits.length === 0) {
    return gpus.reduce((a, b) => (b.vram_gb > a.vram_gb ? b : a), gpus[0])?.id ?? preferred;
  }
  return fits.find((g) => g.id === preferred)?.id ?? fits[0].id;
}

/** The cheapest other GPU with enough context, or else the one with the most. */
function otherGpu(
  gpus: GpuSpec[],
  option: PlanOption | null,
  wanted: number
): GpuTier | null {
  if (!option) return null;
  const fits = gpus
    .filter((g) => longestContext(option, g.id) > 0)
    .sort((a, b) => a.est_cu_per_hour - b.est_cu_per_hour);
  const reaches = fits.find((g) => longestContext(option, g.id) >= wanted);
  const most = [...fits].sort((a, b) => longestContext(option, b.id) - longestContext(option, a.id))[0];
  return (reaches ?? most)?.id ?? null;
}

export const LoadDialog: React.FC<LoadDialogProps> = ({
  drive,
  initialDriveId,
  hub,
  unavailableGpu,
  gpus: allGpus,
  usage,
  settings,
  runningGpus,
  tabs,
  onClose,
  onBrowse,
  onLoad,
}) => {
  const gpus = useMemo(() => allGpus.filter((g) => g.id !== "CPU"), [allGpus]);
  const preferred = settings?.default_gpu ?? "L4";
  const [driveId, setDriveId] = useState(initialDriveId ?? drive[0]?.id ?? "");
  const model = drive.find((m) => m.id === driveId) ?? null;
  const sizeBytes = hub?.sizeBytes ?? model?.size_bytes ?? 0;
  const sizeGb = sizeBytes / 1e9;
  const engine: EngineType = hub?.engine ?? model?.engine_hint ?? "llama.cpp";
  const makesImages = engine === "sd.cpp";

  const [purpose, setPurpose] = useState<PlanPurpose>(hub?.purpose ?? "chat");
  const planQuery = useMemo(() => {
    if (makesImages) return null;
    if (hub) return { repo_id: hub.repoId, filename: hub.filename, media: hub.mmprojFilename !== null };
    return driveId ? { drive_model_id: driveId } : null;
  }, [makesImages, hub, driveId]);
  const { plan, failed } = useModelPlan(planQuery);
  const planning = planQuery !== null && plan === null && !failed;
  const option = plan?.options[0] ?? null;
  const pick = pickFor(plan, purpose);

  const [chosenGpu, setChosenGpu] = useState<GpuTier | null>(null);
  const inPlan = (id: GpuTier) => usage?.eligible_gpus?.includes(id) ?? true;
  const offered = gpus.filter((g) => inPlan(g.id));
  const suggested = pick?.gpu ?? pickGpu(offered, sizeGb, preferred);
  const instead =
    unavailableGpu === suggested || !inPlan(suggested)
      ? otherGpu(offered.filter((g) => g.id !== unavailableGpu), option, PURPOSE_CONTEXT[purpose])
      : null;
  const gpu = chosenGpu ?? instead ?? suggested;
  const spec = gpus.find((g) => g.id === gpu);
  const [chosenContext, setChosenContext] = useState<number | null>(null);
  const [advanced, setAdvanced] = useState(false);
  const [storage, setStorage] = useState<StorageMode>(settings?.default_storage_mode ?? "stage_nvme");
  const [kvQuant, setKvQuant] = useState("q8_0");
  const [flash, setFlash] = useState(true);
  const [gpuLayers, setGpuLayers] = useState("");
  const [highMem, setHighMem] = useState(false);
  const [memUtil, setMemUtil] = useState("0.90");
  const [busy, setBusy] = useState(false);

  const longest = option ? longestContext(option, gpu, kvQuant) : 0;
  const modelLimit = plan?.max_context ?? null;
  const contextSteps = contextChoices(
    // Without a plan, or on a GPU that is too small, any length may be tried.
    longest || Math.min(modelLimit ?? 131072, 131072),
    modelLimit
  );
  const wanted = chosenContext ?? pick?.context_length ?? DEFAULT_CONTEXT;
  // Another GPU or cache precision may allow less than what was chosen before.
  const context = contextSteps.filter((c) => c <= wanted).pop() ?? contextSteps[0] ?? DEFAULT_CONTEXT;
  const estimate = estimateFit(sizeGb, spec?.vram_gb ?? 0, context, kvQuant);
  const speed = option?.gpus[gpu]?.tok_per_sec;
  const isRecommended = pick !== null && gpu === pick.gpu && context === pick.context_length;
  const layers = gpuLayers.trim() === "" ? -1 : Number(gpuLayers);
  const util = Number(memUtil);
  const valid =
    (hub !== null || model !== null) &&
    Number.isInteger(layers) &&
    layers >= -1 &&
    util >= 0.1 &&
    util <= 0.99;

  const submit = async () => {
    setBusy(true);
    const ok = await onLoad({
      gpu,
      high_mem: Boolean(spec?.supports_high_mem && highMem),
      engine,
      model_source: hub ? "huggingface" : "drive",
      drive_model_id: hub ? null : driveId,
      hf_repo_id: hub?.repoId ?? null,
      hf_filename: hub?.filename ?? null,
      hf_mmproj_filename: hub?.mmprojFilename ?? null,
      storage_mode: storage,
      context_length: context,
      max_model_len: context,
      gpu_layers: layers,
      flash_attention: flash,
      kv_cache_quant: kvQuant,
      gpu_memory_utilization: util,
    });
    setBusy(false);
    if (ok) onClose();
  };

  if (!hub && drive.length === 0) {
    return (
      <Modal title="Choose a model" onClose={onClose} width="max-w-xl">
        {tabs}
        <Empty title="No models in your Drive yet">
          <p className="text-dim">
            Find a model in Discover. You can save it to Google Drive, or run it once without saving.
          </p>
          <Button kind="primary" onClick={onBrowse}>
            Open Discover
          </Button>
        </Empty>
      </Modal>
    );
  }

  return (
    <Modal
      title={hub ? "Load a model" : "Choose a model"}
      onClose={onClose}
      width="max-w-xl"
      footer={
        <>
          <p className="mr-auto text-xs text-dim">
            {runningGpus.includes(gpu)
              ? `Uses your running ${gpu} VM.`
              : spec &&
                `About ${spec.est_cu_per_hour.toFixed(1)} units per hour${
                  usage && !usage.error
                    ? `, so ${Math.floor(usage.balance / spec.est_cu_per_hour)} hours left`
                    : ""
                }.`}
          </p>
          <Button onClick={onClose}>Cancel</Button>
          <Button kind="primary" busy={busy} disabled={!valid || planning} onClick={() => void submit()}>
            Load model
          </Button>
        </>
      }
    >
      <div className="space-y-5">
        {!hub && tabs}
        {hub ? (
          <div className="rounded-lg border border-line bg-card px-4 py-3">
            <div className="font-medium">{hub.label}</div>
            <p className="text-dim">
              {formatBytes(hub.sizeBytes)} from {makesImages ? "Hugging Face" : hub.repoId}, not saved to your Drive.
            </p>
          </div>
        ) : (
          <div role="radiogroup" aria-label="Model" className="max-h-52 overflow-y-auto rounded-lg border border-line bg-card p-1">
            {drive.map((m) => (
              <button
                key={m.id}
                type="button"
                role="radio"
                aria-checked={m.id === driveId}
                onClick={() => {
                  setDriveId(m.id);
                  setChosenGpu(null);
                  setChosenContext(null);
                }}
                className={`flex w-full items-center justify-between gap-4 rounded-md px-3 py-1.5 text-left ${m.id === driveId ? "bg-accent text-on-accent" : "hover:bg-hover"}`}
              >
                <span className="truncate">{m.name}</span>
                <span className="shrink-0 text-xs tabular-nums opacity-80">
                  {m.engine_hint === "sd.cpp" ? "Creates images" : m.quantization} · {formatBytes(m.size_bytes)}
                </span>
              </button>
            ))}
          </div>
        )}

        {!makesImages && (
          <div>
            <div className="mb-2 flex items-center justify-between gap-4">
              <span className="font-medium">Recommended for</span>
              <Segmented
                label="Recommended for"
                value={purpose}
                options={PURPOSES}
                onChange={(next) => {
                  setPurpose(next);
                  setChosenGpu(null);
                  setChosenContext(null);
                }}
              />
            </div>
            <p className="text-xs text-dim">
              {PURPOSES.find((p) => p.value === purpose)?.hint}.
              {pick && !pick.meets_target && " No GPU reaches that with this model, so this is the closest."}
              {plan?.max_context && ` This model was made for up to ${formatContext(plan.max_context)}.`}
              {plan?.supports_tools === false &&
                purpose === "agents" &&
                " It was not trained to call tools, so agents will work poorly with it."}
            </p>
          </div>
        )}

        <div>
          <div className="mb-2 flex items-baseline justify-between">
            <span className="font-medium">GPU</span>
            {isRecommended && <span className="text-xs text-link">Recommended setup</span>}
          </div>
          <div role="radiogroup" aria-label="GPU" className="grid grid-cols-5 gap-2">
            {gpus.map((g) => {
              const reach = option ? longestContext(option, g.id, kvQuant) : 0;
              const rough = estimateFit(sizeGb, g.vram_gb, DEFAULT_CONTEXT, kvQuant).fit;
              // The size rule only tells how far off a model is that does not fit.
              const f = FIT_LABEL[option && !reach && rough !== "too_large" ? "partial_offload" : rough];
              return (
                <button
                  key={g.id}
                  type="button"
                  role="radio"
                  aria-checked={g.id === gpu}
                  disabled={!inPlan(g.id)}
                  title={`${g.name}. ${f.hint}.`}
                  onClick={() => setChosenGpu(g.id)}
                  className={`rounded-lg border px-2.5 py-2 text-left disabled:opacity-50 ${g.id === gpu ? "border-accent bg-accent/10" : "border-line hover:bg-hover"}`}
                >
                  <div className="font-medium">{g.id}</div>
                  <div className="text-xs text-dim">{Math.round(g.vram_gb)} GB</div>
                  {!inPlan(g.id) ? (
                    <Badge>Not in plan</Badge>
                  ) : g.id === unavailableGpu ? (
                    <Badge tone="warn">None free</Badge>
                  ) : reach > 0 ? (
                    <Badge tone="ok">{formatContext(reach)} context</Badge>
                  ) : (
                    <Badge tone={planning ? "neutral" : f.tone}>{planning ? "Checking" : f.text}</Badge>
                  )}
                </button>
              );
            })}
          </div>
          <p className="mt-2 text-xs text-dim">
            {longest > 0 && option
              ? `Needs about ${memoryNeedGb(option, context, kvQuant).toFixed(1)} of ${spec?.vram_gb.toFixed(0)} GB. Writes roughly ${speed} tokens a second.`
              : planning
                ? "Working out what fits."
                : `${FIT_LABEL[option && estimate.fit !== "too_large" ? "partial_offload" : estimate.fit].hint}.`}
            {plan && !plan.exact && " Estimated from the file size, because the model's details could not be read."}
          </p>
        </div>

        <div className="divide-y divide-line rounded-lg border border-line bg-card">
          {!makesImages && (
            <Row
              label="Context length"
              help={
                longest > 0
                  ? `How much the model can see at once. Up to ${formatContext(longest)} fits on this ${gpu}.`
                  : "How much the model can see at once. Longer needs more memory."
              }
            >
              <Select
                aria-label="Context length"
                value={context}
                onChange={(e) => setChosenContext(Number(e.target.value))}
                className="!w-36"
              >
                {contextSteps.map((c) => (
                  <option key={c} value={c}>
                    {c.toLocaleString("en")} tokens
                  </option>
                ))}
              </Select>
            </Row>
          )}
          <button
            type="button"
            aria-expanded={advanced}
            onClick={() => setAdvanced((v) => !v)}
            className="flex w-full items-center gap-1.5 px-4 py-2.5 text-left text-dim hover:text-fg"
          >
            <ChevronRight className={`size-3.5 transition-transform ${advanced ? "rotate-90" : ""}`} />
            Advanced
          </button>
          {advanced && (
            <>
              {!hub && (
                <Row
                  label="Copy to the VM first"
                  help="Takes a moment, then loads and runs reliably. Off reads straight from Drive, for models larger than the VM disk."
                >
                  <Toggle
                    label="Copy to the VM first"
                    checked={storage === "stage_nvme"}
                    onChange={(on) => setStorage(on ? "stage_nvme" : "direct_drive")}
                  />
                </Row>
              )}
              {spec?.supports_high_mem && (
                <Row label="High-RAM VM" help="More system memory, at a higher rate.">
                  <Toggle label="High-RAM VM" checked={highMem} onChange={setHighMem} />
                </Row>
              )}
              {engine === "llama.cpp" && (
                <>
                  <Row label="Layers on the GPU" help="Leave empty to put all of them on the GPU.">
                    <Input
                      aria-label="Layers on the GPU"
                      inputMode="numeric"
                      placeholder="All"
                      value={gpuLayers}
                      onChange={(e) => setGpuLayers(e.target.value)}
                      className="!w-24 text-right"
                    />
                  </Row>
                  <Row label="Context cache precision" help="Lower saves memory and can slightly reduce quality.">
                    <Select
                      aria-label="Context cache precision"
                      value={kvQuant}
                      onChange={(e) => setKvQuant(e.target.value)}
                      className="!w-36"
                    >
                      <option value="f16">Full (f16)</option>
                      <option value="q8_0">8-bit (q8_0)</option>
                      <option value="q4_0">4-bit (q4_0)</option>
                    </Select>
                  </Row>
                  <Row label="Flash attention" help="Faster, and required for a reduced context cache.">
                    <Toggle label="Flash attention" checked={flash} onChange={setFlash} />
                  </Row>
                </>
              )}
              {engine === "vllm" && (
                <Row label="GPU memory share" help="How much of the GPU vLLM may reserve, from 0.1 to 0.99.">
                  <Input
                    aria-label="GPU memory share"
                    inputMode="decimal"
                    value={memUtil}
                    onChange={(e) => setMemUtil(e.target.value)}
                    className="!w-24 text-right"
                  />
                </Row>
              )}
            </>
          )}
        </div>
      </div>
    </Modal>
  );
};
