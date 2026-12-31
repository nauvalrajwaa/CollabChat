import React, { useEffect, useState } from "react";
import { Download, ExternalLink, Play } from "lucide-react";
import type { GpuTier, HubModelSummary, HubRepoDetail, ImageModel } from "../types/api";
import { downloadToDrive, getHubRepoDetail, getImageModels, searchHubModels, type HubFilter } from "../lib/api";
import { errorText, estimateFit, FIT_LABEL, formatBytes, formatNumber, openExternal } from "../lib/format";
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

const FILTERS: { value: HubFilter; label: string }[] = [
  { value: "all", label: "Popular" },
  { value: "unsloth", label: "Unsloth" },
  { value: "vision", label: "Vision" },
  { value: "vllm", label: "vLLM" },
  { value: "images", label: "Image creation" },
];

interface DiscoverViewProps {
  app: AppState;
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

/** The best quality that still fits: the largest file rated "Fits" on this GPU. */
function recommended(choices: Choice[], vramGb: number): Choice | null {
  const fitting = choices.filter(
    (c) => c.sizeBytes > 0 && estimateFit(c.sizeBytes / 1e9, vramGb, 8192).fit === "full_gpu"
  );
  // Beyond 8-bit, files only get bigger, not noticeably better.
  const sensible = fitting.filter((c) => !/F16|F32|BF16/.test(c.label));
  return [...(sensible.length > 0 ? sensible : fitting)].sort((a, b) => b.sizeBytes - a.sizeBytes)[0] ?? null;
}

const Detail: React.FC<{
  repoId: string;
  app: AppState;
  gpu: GpuTier;
  onRun: (pick: HubPick) => void;
  onShowDownloads: () => void;
}> = ({ repoId, app, gpu, onRun, onShowDownloads }) => {
  const { attempt, notify } = useFeedback();
  const [detail, setDetail] = useState<HubRepoDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [withVision, setWithVision] = useState(true);
  const [starting, setStarting] = useState<string | null>(null);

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
  const vram = app.gpus.find((g) => g.id === gpu)?.vram_gb ?? 0;
  const choices = choicesOf(detail);
  const best = recommended(choices, vram);
  const engine = detail.files.length > 0 ? "llama.cpp" : "vllm";
  const projector =
    detail.mmproj_files.find((f) => /(^|[^B])F16/i.test(f.filename)) ?? detail.mmproj_files[0] ?? null;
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

  return (
    <div className="space-y-5 p-6">
      <div className="flex items-start justify-between gap-4">
        <div className="min-w-0">
          <h1 className="selectable break-words text-lg font-semibold">{summary.name}</h1>
          <p className="text-dim">
            {[
              summary.author,
              summary.params_b && `${summary.params_b}B parameters`,
              summary.context_length && `up to ${Math.round(summary.context_length / 1024)}K context`,
              `${formatNumber(summary.downloads)} downloads`,
            ]
              .filter(Boolean)
              .join(" · ")}
          </p>
        </div>
        <Button
          icon={<ExternalLink className="size-3.5" />}
          onClick={() => void attempt(() => openExternal(`https://huggingface.co/${repoId}`))}
        >
          Model page
        </Button>
      </div>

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
                  {c === best && <span className="ml-2 text-xs text-link">Best for {gpu}</span>}
                </span>
                <span className="w-16 text-right tabular-nums text-dim">{formatBytes(c.sizeBytes)}</span>
                <span className="w-20 shrink-0">
                  <Badge tone={fit.tone} title={fit.hint}>
                    {fit.text}
                  </Badge>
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
                      onClick={() =>
                        onRun({
                          repoId,
                          filename: c.filename,
                          mmprojFilename: mmproj,
                          label: `${summary.name} ${c.filename ? c.label : ""}`.trim(),
                          sizeBytes: c.sizeBytes,
                          engine,
                          maxContext: summary.context_length,
                        })
                      }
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
              maxContext: null,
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

export const DiscoverView: React.FC<DiscoverViewProps> = ({ app, onRun, onShowDownloads }) => {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<HubFilter>("all");
  const [gpuChoice, setGpuChoice] = useState<GpuTier | null>(null);
  const [results, setResults] = useState<HubModelSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [imageModels, setImageModels] = useState<ImageModel[]>([]);
  const imagesOnly = filter === "images";
  const words = query.trim().toLowerCase();
  const shownImages = imageModels.filter((m) => `${m.name} ${m.author}`.toLowerCase().includes(words));
  const selectedImage = shownImages.find((m) => m.id === selected) ?? shownImages[0];

  const gpus = app.gpus.filter((g) => g.id !== "CPU");
  const gpu = gpuChoice ?? app.settings?.default_gpu ?? "L4";
  const vram = gpus.find((g) => g.id === gpu)?.vram_gb ?? 0;

  useEffect(() => {
    const controller = new AbortController();
    setError(null);
    if (imagesOnly) {
      getImageModels()
        .then(setImageModels)
        .catch((err: unknown) => {
          if (!controller.signal.aborted) setError(errorText(err));
        });
      return () => controller.abort();
    }
    const timer = setTimeout(
      () => {
        searchHubModels(query.trim(), filter, controller.signal)
          .then((list) => {
            setResults(list);
            setSelected((prev) =>
              list.some((m) => m.repo_id === prev) ? prev : (list[0]?.repo_id ?? null)
            );
          })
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
          <Segmented label="Filter" value={filter} options={FILTERS} onChange={setFilter} />
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto px-2 pb-2">
          {error && <p className="p-3 text-bad">{error}</p>}
          {imagesOnly &&
            shownImages.map((m) => (
              <button
                key={m.id}
                type="button"
                aria-current={m === selectedImage}
                onClick={() => setSelected(m.id)}
                className={`block w-full rounded-md px-3 py-2 text-left ${m === selectedImage ? "bg-hover" : "hover:bg-hover/60"}`}
              >
                <div className="truncate font-medium">{m.name}</div>
                <div className="flex justify-between gap-2 text-xs text-dim">
                  <span className="truncate">
                    {m.author} · {m.can_edit ? "creates and edits" : "creates"}
                  </span>
                  <span className="tabular-nums">{formatBytes(m.size_bytes)}</span>
                </div>
              </button>
            ))}
          {imagesOnly && imageModels.length > 0 && shownImages.length === 0 && (
            <Empty title="No matching image model" />
          )}
          {!imagesOnly && !error && results === null && <p className="p-3 text-dim">Loading models</p>}
          {!imagesOnly && !error && results?.length === 0 && (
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
                  onClick={() => setSelected(m.repo_id)}
                  className={`block w-full rounded-md px-3 py-2 text-left ${m.repo_id === selected ? "bg-hover" : "hover:bg-hover/60"}`}
                >
                  <div className="truncate font-medium">{m.name.replace(/-GGUF$/i, "")}</div>
                  <div className="flex justify-between gap-2 text-xs text-dim">
                    <span className="truncate">
                      {m.author}
                      {m.params_b ? ` · ${m.params_b}B` : ""}
                      {m.supports_vision ? " · images" : ""}
                    </span>
                    {fit && (
                      <Badge tone={fit.tone} title={`4-bit version on ${gpu}: ${fit.hint}`}>
                        {fit.text}
                      </Badge>
                    )}
                  </div>
                </button>
              );
            })}
        </div>
      </aside>
      <div className="min-w-0 flex-1 overflow-y-auto">
        {imagesOnly ? (
          selectedImage && (
            <ImageModelDetail
              key={selectedImage.id}
              model={selectedImage}
              app={app}
              onRun={onRun}
              onShowDownloads={onShowDownloads}
            />
          )
        ) : selected ? (
          <Detail
            key={selected}
            repoId={selected}
            app={app}
            gpu={gpu}
            onRun={onRun}
            onShowDownloads={onShowDownloads}
          />
        ) : (
          results !== null && <Empty title="Select a model to see its files" />
        )}
      </div>
    </div>
  );
};
