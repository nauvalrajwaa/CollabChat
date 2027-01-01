import React, { useEffect, useMemo, useState } from "react";
import { Download, ExternalLink, Play } from "lucide-react";
import type {
  GpuTier,
  HubModelSummary,
  HubRepoDetail,
  ImageModel,
  ModelPlan,
  PlanPick,
  PlanPurpose,
} from "../types/api";
import { downloadToDrive, getHubRepoDetail, getImageModels, searchHubModels, type HubFilter } from "../lib/api";
import { errorText, estimateFit, FIT_LABEL, formatBytes, formatNumber, openExternal } from "../lib/format";
import { formatContext, longestContext, pickFor, PURPOSES, useModelPlan } from "../lib/plan";
import { isActiveDownload, type AppState } from "../lib/useAppState";
import type { HubPick } from "../components/LoadDialog";
import {
  Badge,
  Button,
  Empty,
  IconButton,
  Input,
  Progress,
  Segmented,
  Select,
  Toggle,
  useFeedback,
} from "../components/ui";

const FILTERS: { value: HubFilter; label: string; hint: string }[] = [
  { value: "all", label: "All", hint: "Popular models for chat; a search also finds image models" },
  { value: "tools", label: "Calls tools", hint: "For agents such as Claude Code, Cline or Hermes" },
  { value: "reasoning", label: "Thinks first", hint: "Can think before they answer" },
  { value: "coding", label: "Coding", hint: "Made for writing code" },
  { value: "vision", label: "Reads images", hint: "Answer questions about pictures, but do not create them" },
  { value: "images", label: "Creates images", hint: "Draw pictures from your description" },
  { value: "unsloth", label: "Unsloth", hint: "Converted by Unsloth" },
  { value: "vllm", label: "vLLM", hint: "Full models for the vLLM engine" },
];

/** What a model does, in the words of the filters. */
function abilities(m: HubModelSummary): string {
  if (m.creates_images) return "Creates images, cannot run here";
  if (m.image_note) return "Helps an image model, creates no images";
  return [
    "Chat",
    m.supports_vision && "reads images",
    m.supports_tools && "calls tools",
    m.supports_reasoning && "thinks first",
  ]
    .filter(Boolean)
    .join(" · ");
}

const FilterChips: React.FC<{ value: HubFilter; onChange: (next: HubFilter) => void }> = ({
  value,
  onChange,
}) => (
  <div role="radiogroup" aria-label="Filter" className="flex flex-wrap gap-1.5">
    {FILTERS.map((f) => (
      <button
        key={f.value}
        type="button"
        role="radio"
        aria-checked={f.value === value}
        title={f.hint}
        onClick={() => onChange(f.value)}
        className={`h-6 whitespace-nowrap rounded-full border px-2 text-xs font-medium transition-colors ${
          f.value === value
            ? "border-accent bg-hover text-fg"
            : "border-line-strong text-dim hover:text-fg"
        }`}
      >
        {f.label}
      </button>
    ))}
  </div>
);

interface DiscoverViewProps {
  app: AppState;
  initialFilter: HubFilter;
  onRun: (pick: HubPick) => void;
  onShowDownloads: () => void;
}

/** One thing that can be downloaded or run: a GGUF variant, or a whole vLLM repository. */
interface Choice {
  filename: string | null;
  label: string;
  sizeBytes: number;
}

function choicesOf(detail: HubRepoDetail): Choice[] {
  const files = detail.files.map((f) => ({
    filename: f.filename,
    label: f.quantization,
    sizeBytes: f.size_bytes,
  }));
  if (files.length > 0) return files;
  return detail.safetensors_total_bytes > 0
    ? [{ filename: null, label: "Full model", sizeBytes: detail.safetensors_total_bytes }]
    : [];
}

/** What to load for a purpose, and why: the shortest way from a model to a good setup. */
const Recommendation: React.FC<{
  /** Null while it is being worked out. */
  plan: ModelPlan | null;
  purpose: PlanPurpose;
  onPurpose: (next: PlanPurpose) => void;
  balance: number | null;
  onLoad: (pick: PlanPick) => void;
}> = ({ plan, purpose, onPurpose, balance, onLoad }) => {
  const pick = pickFor(plan, purpose);
  return (
    <section className="rounded-lg border border-line bg-card">
      <div className="flex items-center justify-between gap-4 border-b border-line px-4 py-2.5">
        <h2 className="font-semibold">Recommended for</h2>
        <Segmented label="Recommended for" value={purpose} options={PURPOSES} onChange={onPurpose} />
      </div>
      {pick ? (
        <div className="flex items-center justify-between gap-4 px-4 py-3">
          <div className="min-w-0">
            <div className="font-medium">
              {pick.label} on {pick.gpu} with {formatContext(pick.context_length)} context
            </div>
            <p className="mt-0.5 text-xs text-dim">
              Roughly {pick.tok_per_sec} tokens a second, {pick.units_per_hour.toFixed(1)} units per hour
              {balance !== null && ` (${Math.floor(balance / pick.units_per_hour)} hours left)`}.
              {!pick.meets_target && " No GPU gives this model the context that this needs; this is the closest."}
              {plan?.supports_tools === false &&
                purpose === "agents" &&
                " It was not trained to call tools, so agents will work poorly with it."}
            </p>
          </div>
          <Button kind="primary" icon={<Play className="size-3.5" />} onClick={() => onLoad(pick)}>
            Load
          </Button>
        </div>
      ) : (
        <p className="flex min-h-[60px] items-center px-4 text-dim">
          {plan ? "This model does not fit on any Colab GPU." : "Working out what fits"}
        </p>
      )}
    </section>
  );
};

const Detail: React.FC<{
  repoId: string;
  app: AppState;
  gpu: GpuTier;
  onRun: (pick: HubPick) => void;
  onShowDownloads: () => void;
  onShowImageModels: () => void;
}> = ({ repoId, app, gpu, onRun, onShowDownloads, onShowImageModels }) => {
  const { attempt, notify } = useFeedback();
  const [detail, setDetail] = useState<HubRepoDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [withVision, setWithVision] = useState(true);
  const [starting, setStarting] = useState<string | null>(null);
  const [purpose, setPurpose] = useState<PlanPurpose>("chat");
  const planQuery = useMemo(
    () => ({ repo_id: repoId, media: withVision }),
    [repoId, withVision]
  );
  const { plan, failed } = useModelPlan(planQuery);

  useEffect(() => {
    let stale = false;
    setDetail(null);
    setError(null);
    getHubRepoDetail(repoId)
      .then((d) => !stale && setDetail(d))
      .catch((err: unknown) => !stale && setError(errorText(err)));
    return () => {
      stale = true;
    };
  }, [repoId]);

  if (error) {
    return (
      <Empty title="Could not open this model">
        <p className="text-dim">{error}</p>
      </Empty>
    );
  }
  if (!detail) return <Empty title="Loading files" />;

  const { summary } = detail;
  if (summary.creates_images) {
    return (
      <Empty title={`${summary.name} creates images, but cannot run here`}>
        <p className="mx-auto max-w-md text-dim">
          An image model needs several matching files. CollabChat runs the ones that it has put
          together and knows the settings for.
        </p>
        <div className="mt-4 flex justify-center gap-2">
          <Button kind="primary" onClick={onShowImageModels}>
            Show image models that run here
          </Button>
          <Button
            icon={<ExternalLink className="size-3.5" />}
            onClick={() => void attempt(() => openExternal(`https://huggingface.co/${repoId}`))}
          >
            Model page
          </Button>
        </div>
      </Empty>
    );
  }
  const vram = app.gpus.find((g) => g.id === gpu)?.vram_gb ?? 0;
  const choices = choicesOf(detail);
  const pick = pickFor(plan, purpose);
  const best = choices.find((c) => pick !== null && c.filename === pick.filename) ?? null;
  const engine = detail.files.length > 0 ? "llama.cpp" : "vllm";
  const projector = detail.projector;
  const mmproj = withVision ? (projector?.filename ?? null) : null;

  const save = async (choice: Choice) => {
    setStarting(choice.label);
    const job = await attempt(() =>
      downloadToDrive({
        repo_id: repoId,
        filename: choice.filename,
        mmproj_filename: mmproj,
        engine_hint: engine,
        use_cheap_cpu_vm: true,
        auto_stop_cpu_vm: true,
      })
    );
    setStarting(null);
    if (job) notify("Saving to Google Drive. Follow it in Models.", "ok");
  };

  const run = (choice: Choice) =>
    onRun({
      repoId,
      filename: choice.filename,
      mmprojFilename: mmproj,
      label: `${summary.name} ${choice.filename ? choice.label : ""}`.trim(),
      sizeBytes: choice.sizeBytes,
      engine,
      purpose,
    });

  return (
    <div className="space-y-5 p-6">
      <div className="flex items-start justify-between gap-4">
        <div className="min-w-0">
          <h1 className="selectable break-words text-lg font-semibold">{summary.name}</h1>
          <p className="text-dim">
            {[
              summary.author,
              summary.params_b && `${summary.params_b}B parameters`,
              (plan?.max_context ?? summary.context_length) &&
                `up to ${formatContext(plan?.max_context ?? summary.context_length ?? 0)} context`,
              `${formatNumber(summary.downloads)} downloads`,
            ]
              .filter(Boolean)
              .join(" · ")}
          </p>
          <div className="mt-2 flex gap-1.5">
            {plan?.supports_tools && (
              <Badge tone="accent" title="Knows how to call tools, so agents can use it">
                Calls tools
              </Badge>
            )}
            {summary.supports_reasoning && (
              <Badge title="Can think before it answers">Thinks first</Badge>
            )}
            {summary.supports_vision && (
              <Badge title="Answers questions about pictures, but does not create them">Reads images</Badge>
            )}
          </div>
        </div>
        <Button
          icon={<ExternalLink className="size-3.5" />}
          onClick={() => void attempt(() => openExternal(`https://huggingface.co/${repoId}`))}
        >
          Model page
        </Button>
      </div>

      {summary.image_note && (
        <div className="flex items-center justify-between gap-4 rounded-lg border border-line bg-card px-4 py-2.5">
          <p className="text-warn">{summary.image_note}</p>
          <Button onClick={onShowImageModels}>Show models that do</Button>
        </div>
      )}

      {choices.length > 0 && !failed && (
        <Recommendation
          plan={plan}
          purpose={purpose}
          onPurpose={setPurpose}
          balance={app.usage && !app.usage.error ? app.usage.balance : null}
          onLoad={() => best && run(best)}
        />
      )}

      {projector && (
        <div className="flex items-center justify-between rounded-lg border border-line bg-card px-4 py-2.5">
          <span>
            Include support for images and other media <span className="text-dim">({formatBytes(projector.size_bytes)})</span>
          </span>
          <Toggle label="Include support for images and other media" checked={withVision} onChange={setWithVision} />
        </div>
      )}

      {choices.length === 0 ? (
        <Empty title="No files that CollabChat can run">
          <p className="text-dim">It needs GGUF or safetensors files.</p>
        </Empty>
      ) : (
        <div className="divide-y divide-line rounded-lg border border-line bg-card">
          {choices.map((c) => {
            const option = plan?.options.find((o) => o.filename === c.filename);
            const reach = option ? longestContext(option, gpu) : 0;
            const fit = FIT_LABEL[estimateFit(c.sizeBytes / 1e9, vram, 8192).fit];
            const saved = app.drive?.models.some(
              (m) =>
                m.repo_id === repoId &&
                (c.filename === null || m.filename === c.filename.split("/").pop())
            );
            const job = app.downloads.find(
              (d) => isActiveDownload(d) && d.repo_id === repoId && d.filename === (c.filename ?? "snapshot")
            );
            return (
              <div key={c.filename ?? "all"} className="flex h-11 items-center gap-3 px-4">
                <span className="min-w-0 flex-1 truncate" title={c.filename ?? undefined}>
                  <span className="font-medium">{c.label}</span>
                  {c === best && <span className="ml-2 text-xs text-link">Recommended</span>}
                </span>
                <span className="w-16 text-right tabular-nums text-dim">{formatBytes(c.sizeBytes)}</span>
                <span className="w-24 shrink-0">
                  {reach > 0 ? (
                    <Badge tone="ok" title={`Longest context on ${gpu}`}>
                      {formatContext(reach)} context
                    </Badge>
                  ) : (
                    plan && (
                      <Badge tone={option ? "bad" : fit.tone} title={option ? `Needs more memory than ${gpu} has` : fit.hint}>
                        {option ? `Not on ${gpu}` : fit.text}
                      </Badge>
                    )
                  )}
                </span>
                {job ? (
                  <button type="button" onClick={onShowDownloads} className="w-36 text-xs text-dim hover:text-fg">
                    <span className="mb-1 block text-right">{Math.round(job.progress_pct)}% saved</span>
                    <Progress value={job.progress_pct || null} label="Download" />
                  </button>
                ) : (
                  <div className="flex w-36 items-center justify-end gap-1.5">
                    {saved ? (
                      <Badge tone="ok">In your Drive</Badge>
                    ) : (
                      <Button
                        kind={c === best ? "primary" : "default"}
                        busy={starting === c.label}
                        icon={<Download className="size-3.5" />}
                        onClick={() => void save(c)}
                      >
                        Save to Drive
                      </Button>
                    )}
                    <IconButton
                      label="Run without saving"
                      onClick={() => run(c)}
                    >
                      <Play className="size-3.5" />
                    </IconButton>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
      <p className="text-xs text-dim">
        Saving uses a small CPU VM, not a GPU, and stops it when the file is safely in your Drive.
      </p>
    </div>
  );
};

/** An image model: several files that are saved and loaded together. */
const ImageModelDetail: React.FC<{
  model: ImageModel;
  app: AppState;
  onRun: (pick: HubPick) => void;
  onShowDownloads: () => void;
}> = ({ model, app, onRun, onShowDownloads }) => {
  const { attempt, notify } = useFeedback();
  const [starting, setStarting] = useState(false);
  const repoId = `image:${model.id}`;
  const saved = app.drive?.models.some((m) => m.repo_id === repoId);
  const job = app.downloads.find((d) => isActiveDownload(d) && d.repo_id === repoId);

  const save = async () => {
    setStarting(true);
    const started = await attempt(() =>
      downloadToDrive({
        repo_id: repoId,
        filename: null,
        mmproj_filename: null,
        engine_hint: "sd.cpp",
        use_cheap_cpu_vm: true,
        auto_stop_cpu_vm: true,
      })
    );
    setStarting(false);
    if (started) notify("Saving to Google Drive. Follow it in Models.", "ok");
  };

  return (
    <div className="space-y-5 p-6">
      <div>
        <h1 className="selectable text-lg font-semibold">{model.name}</h1>
        <p className="text-dim">
          {model.author} · {model.license} · {formatBytes(model.size_bytes)}
        </p>
      </div>
      <p>{model.description}</p>
      <div className="flex items-center gap-2">
        {saved && <Badge tone="ok">In your Drive</Badge>}
        {!saved && job && (
          <Button onClick={onShowDownloads}>Saving, {Math.round(job.progress_pct)}%</Button>
        )}
        {!saved && !job && (
          <Button
            kind="primary"
            busy={starting}
            icon={<Download className="size-3.5" />}
            onClick={() => void save()}
          >
            Save to Drive
          </Button>
        )}
        <Button
          icon={<Play className="size-3.5" />}
          onClick={() =>
            onRun({
              repoId,
              filename: null,
              mmprojFilename: null,
              label: model.name,
              sizeBytes: model.size_bytes,
              engine: "sd.cpp",
            })
          }
        >
          Run without saving
        </Button>
      </div>
      <p className="text-xs text-dim">Once it is loaded, describe an image in the chat to create it.</p>
    </div>
  );
};

export const DiscoverView: React.FC<DiscoverViewProps> = ({ app, initialFilter, onRun, onShowDownloads }) => {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState(initialFilter);
  const [gpuChoice, setGpuChoice] = useState<GpuTier | null>(null);
  const [results, setResults] = useState<HubModelSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  // What the user clicked; until then, or once it is gone from the list, the first one is shown.
  const [clicked, setClicked] = useState<string | null>(null);
  const [imageModels, setImageModels] = useState<ImageModel[]>([]);
  const imagesOnly = filter === "images";
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  const matchingImages = imageModels.filter((m) =>
    words.every((word) => `${m.name} ${m.author}`.toLowerCase().includes(word))
  );
  // A search by name shows these above what Hugging Face finds.
  const shownImages = imagesOnly || (filter === "all" && words.length > 0) ? matchingImages : [];
  const clickedModel = imagesOnly ? undefined : results?.find((m) => m.repo_id === clicked);
  const selectedImage =
    shownImages.find((m) => m.id === clicked) ?? (clickedModel ? undefined : shownImages[0]);
  const selected = selectedImage ? null : ((clickedModel ?? results?.[0])?.repo_id ?? null);

  const gpus = app.gpus.filter((g) => g.id !== "CPU");
  const gpu = gpuChoice ?? app.settings?.default_gpu ?? "L4";
  const vram = gpus.find((g) => g.id === gpu)?.vram_gb ?? 0;

  useEffect(() => {
    let stale = false;
    getImageModels()
      .then((list) => !stale && setImageModels(list))
      .catch((err: unknown) => !stale && setError(errorText(err)));
    return () => {
      stale = true;
    };
  }, []);

  useEffect(() => {
    setError(null);
    if (imagesOnly) return;
    const controller = new AbortController();
    const timer = setTimeout(
      () => {
        searchHubModels(query.trim(), filter, controller.signal)
          .then(setResults)
          .catch((err: unknown) => {
            if (!controller.signal.aborted) setError(errorText(err));
          });
      },
      query ? 350 : 0
    );
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [query, filter, imagesOnly]);

  return (
    <div className="flex h-full min-h-0">
      <aside className="flex w-[376px] shrink-0 flex-col border-r border-line">
        <div className="space-y-2.5 p-3">
          <div className="flex items-center gap-2">
            <Input
              type="search"
              autoFocus
              aria-label="Search models"
              placeholder="Search models on Hugging Face"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            <Select
              aria-label="Show fit for GPU"
              title="Show what fits this GPU"
              value={gpu}
              onChange={(e) => setGpuChoice(e.target.value as GpuTier)}
              className="!w-[72px] !px-1.5"
            >
              {gpus.map((g) => (
                <option key={g.id}>{g.id}</option>
              ))}
            </Select>
          </div>
          <FilterChips value={filter} onChange={setFilter} />
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto px-2 pb-2">
          {error && <p className="p-3 text-bad">{error}</p>}
          {shownImages.map((m) => (
            <button
              key={m.id}
              type="button"
              aria-current={m === selectedImage}
              onClick={() => setClicked(m.id)}
              className={`block w-full rounded-md px-3 py-2 text-left ${m === selectedImage ? "bg-hover" : "hover:bg-hover/60"}`}
            >
              <div className="truncate font-medium">{m.name}</div>
              <div className="flex justify-between gap-2 text-xs text-dim">
                <span className="truncate">{m.author}</span>
                <span className="tabular-nums">{formatBytes(m.size_bytes)}</span>
              </div>
              <div className="truncate text-xs text-link">
                {m.can_edit ? "Creates and edits images" : "Creates images"}
              </div>
            </button>
          ))}
          {imagesOnly && imageModels.length > 0 && shownImages.length === 0 && (
            <Empty title="No matching image model" />
          )}
          {!imagesOnly && !error && results === null && <p className="p-3 text-dim">Loading models</p>}
          {!imagesOnly && !error && results?.length === 0 && shownImages.length === 0 && (
            <Empty title="No models found">
              <p className="text-dim">Try a shorter name, such as "qwen" or "gemma".</p>
            </Empty>
          )}
          {!imagesOnly &&
            !error &&
            results?.map((m) => {
              const fit = m.est_size_gb ? FIT_LABEL[estimateFit(m.est_size_gb, vram, 8192).fit] : null;
              return (
                <button
                  key={m.repo_id}
                  type="button"
                  aria-current={m.repo_id === selected}
                  onClick={() => setClicked(m.repo_id)}
                  className={`block w-full rounded-md px-3 py-2 text-left ${m.repo_id === selected ? "bg-hover" : "hover:bg-hover/60"}`}
                >
                  <div className="truncate font-medium">{m.name.replace(/-GGUF$/i, "")}</div>
                  <div className="flex justify-between gap-2 text-xs text-dim">
                    <span className="truncate">
                      {m.author}
                      {m.params_b ? ` · ${m.params_b}B` : ""}
                    </span>
                    {fit && !m.creates_images && (
                      <Badge tone={fit.tone} title={`4-bit version on ${gpu}: ${fit.hint}`}>
                        {fit.text}
                      </Badge>
                    )}
                  </div>
                  <div className={`truncate text-xs ${m.creates_images || m.image_note ? "text-warn" : "text-dim"}`}>
                    {abilities(m)}
                  </div>
                </button>
              );
            })}
        </div>
      </aside>
      <div className="min-w-0 flex-1 overflow-y-auto">
        {selectedImage ? (
          <ImageModelDetail
            key={selectedImage.id}
            model={selectedImage}
            app={app}
            onRun={onRun}
            onShowDownloads={onShowDownloads}
          />
        ) : imagesOnly ? null : selected ? (
          <Detail
            key={selected}
            repoId={selected}
            app={app}
            gpu={gpu}
            onRun={onRun}
            onShowDownloads={onShowDownloads}
            onShowImageModels={() => {
              setQuery("");
              setFilter("images");
            }}
          />
        ) : (
          results !== null && <Empty title="Select a model to see its files" />
        )}
      </div>
    </div>
  );
};
