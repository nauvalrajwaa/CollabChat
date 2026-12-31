import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowUp,
  Globe,
  Loader2,
  PanelLeft,
  PanelRight,
  Paperclip,
  Pencil,
  RotateCcw,
  Square,
  SquarePen,
  Trash2,
} from "lucide-react";
import type {
  Attachment,
  ChatMessage,
  ConversationDetail,
  ConversationSummary,
  EngineStatus,
  InferenceParams,
  MessageMetrics,
  ToolStep,
} from "../types/api";
import {
  createChat,
  deleteChat,
  deleteChatMessage,
  fetchAttachment,
  getChat,
  listChats,
  streamChatMessage,
  updateChat,
  uploadAttachment,
} from "../lib/api";
import { kindOfFile, refusal, type ActiveModel } from "../lib/activeModel";
import { errorText, formatDuration, formatRelativeTime } from "../lib/format";
import { isLoading, type AppState } from "../lib/useAppState";
import { ComposerFiles, MessageAttachments, type PendingFile } from "../components/Attachments";
import { LoadProgress } from "../components/LoadProgress";
import { MarkdownMessage } from "../components/MarkdownMessage";
import { WebSteps } from "../components/WebSteps";
import { Button, CopyButton, IconButton, Input, Row, Select, Toggle, useFeedback } from "../components/ui";

interface ChatViewProps {
  app: AppState;
  /** The model that answers. */
  model: ActiveModel;
  onPickModel: (from?: "colab" | "online") => void;
  onBrowse: () => void;
  /** Shows the models that create images. */
  onBrowseImages: () => void;
  onCancelLoad: () => void;
  /** Repeats the load that failed for lack of a GPU; null when that is not possible. */
  onRetryLoad: (() => void) | null;
  onPickOtherGpu: () => void;
  onOpenSettings: () => void;
}

interface ChatConfig {
  system_prompt: string;
  params: InferenceParams;
}

/** The reply being generated. It belongs to one chat, whichever chat is on screen. */
interface LiveReply {
  chatId: string;
  content: string;
  reasoning: string;
  status: string;
  steps: ToolStep[];
}

/** What to send: a new message, or a new reply to an existing one. */
interface Outgoing {
  text?: string;
  files?: Attachment[];
  /** The reply to drop and generate again. */
  replaceId?: string;
}

const DEFAULT_CONFIG: ChatConfig = {
  system_prompt: "You are a helpful, accurate AI assistant.",
  params: {
    temperature: 0.7,
    top_p: 0.9,
    top_k: 40,
    max_tokens: null,
    repeat_penalty: 1.05,
    seed: null,
    stop: [],
    enable_thinking: true,
    web_access: true,
  },
};

const SAVE_DELAY_MS = 500;
/** Where the slider for the longest reply starts when Automatic is turned off. */
const FIRST_REPLY_LIMIT = 8192;

const CUT_OFF_TEXT = {
  limit: "The reply stopped at its longest length.",
  context: "The reply stopped because the model's context is full. Start a new chat, or load it with a longer context.",
};

const IMAGE_SHAPES = ["Square", "Wide", "Tall"] as const;
type ImageShape = (typeof IMAGE_SHAPES)[number];
/** Online models follow OpenAI's sizes; models on the GPU work best near one megapixel. */
const IMAGE_SIZES: Record<"gpu" | "online", Record<ImageShape, string>> = {
  gpu: { Square: "1024x1024", Wide: "1216x832", Tall: "832x1216" },
  online: { Square: "1024x1024", Wide: "1536x1024", Tall: "1024x1536" },
};

const MetricsLine: React.FC<{ metrics: MessageMetrics }> = ({ metrics }) => (
  <span className="tabular-nums">
    {[
      metrics.model_id,
      metrics.tok_per_sec !== null && `${metrics.tok_per_sec.toFixed(1)} tokens/s`,
      metrics.completion_tokens !== null && `${metrics.completion_tokens} tokens`,
      metrics.ttft_ms !== null
        ? `first after ${formatDuration(metrics.ttft_ms)}`
        : metrics.total_ms !== null && formatDuration(metrics.total_ms),
    ]
      .filter(Boolean)
      .join(" · ")}
  </span>
);

const NumberRow: React.FC<{
  label: string;
  help?: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
}> = ({ label, help, value, min, max, step, onChange }) => (
  <label className="block px-4 py-2.5" title={help}>
    <span className="flex justify-between">
      {label}
      <span className="tabular-nums text-dim">{value}</span>
    </span>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(Number(e.target.value))}
      className="mt-1.5 h-1 w-full accent-accent"
    />
  </label>
);

export const ChatView: React.FC<ChatViewProps> = ({
  app,
  model,
  onPickModel,
  onBrowse,
  onBrowseImages,
  onCancelLoad,
  onRetryLoad,
  onPickOtherGpu,
  onOpenSettings,
}) => {
  const { engine } = app;
  const { attempt, confirm } = useFeedback();
  const { ready } = model;

  const [chats, setChats] = useState<ConversationSummary[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [chat, setChat] = useState<ConversationDetail | null>(null);
  const [config, setConfig] = useState<ChatConfig>(DEFAULT_CONFIG);
  const [query, setQuery] = useState("");
  const [draft, setDraft] = useState("");
  const [files, setFiles] = useState<PendingFile[]>([]);
  const [dropping, setDropping] = useState(false);
  const [shape, setShape] = useState<ImageShape>("Square");
  const [live, setLive] = useState<LiveReply | null>(null);
  const [failure, setFailure] = useState<{ chatId: string; message: string } | null>(null);
  const [renaming, setRenaming] = useState<{ id: string; title: string } | null>(null);
  const [showChats, setShowChats] = useState(true);
  const [showConfig, setShowConfig] = useState(false);

  const activeIdRef = useRef<string | null>(null);
  activeIdRef.current = activeId;
  const abort = useRef<AbortController | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const followBottom = useRef(true);
  const lastTop = useRef(0);
  const input = useRef<HTMLTextAreaElement>(null);
  const filePicker = useRef<HTMLInputElement>(null);
  const pendingSave = useRef<{ timer: ReturnType<typeof setTimeout>; run: () => void } | null>(null);

  const refreshChats = useCallback(async () => {
    const list = await listChats();
    setChats(list);
    return list;
  }, []);

  // Reloads after a reconnect too, since the first attempt can precede the backend.
  useEffect(() => {
    if (!app.connected) return;
    void attempt(refreshChats).then((list) => {
      if (list && activeIdRef.current === null) setActiveId(list[0]?.id ?? null);
    });
  }, [app.connected, attempt, refreshChats]);

  const flushSave = useCallback(() => {
    const pending = pendingSave.current;
    pendingSave.current = null;
    if (pending) {
      clearTimeout(pending.timer);
      pending.run();
    }
  }, []);

  useEffect(() => {
    if (!activeId) {
      setChat(null);
      return;
    }
    let stale = false;
    void attempt(() => getChat(activeId)).then((detail) => {
      if (stale || !detail) return;
      setChat(detail);
      setConfig({ system_prompt: detail.system_prompt, params: detail.params });
      followBottom.current = true;
    });
    return () => {
      stale = true;
      flushSave();
    };
  }, [activeId, attempt, flushSave]);

  const shown = chat?.id === activeId ? chat : null;
  const liveHere = live !== null && live.chatId === activeId ? live : null;
  const failureHere = failure !== null && failure.chatId === activeId ? failure.message : null;
  const messages = shown?.messages ?? [];

  const stayAtBottom = () => {
    const el = scroller.current;
    if (el && followBottom.current) el.scrollTop = el.scrollHeight;
  };
  useEffect(stayAtBottom, [messages.length, liveHere, failureHere, engine?.state]);

  useEffect(() => {
    const el = input.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, [draft]);

  const visibleChats = useMemo(() => {
    const q = query.trim().toLowerCase();
    return q ? chats.filter((c) => c.title.toLowerCase().includes(q)) : chats;
  }, [chats, query]);

  const changeConfig = (next: ChatConfig) => {
    setConfig(next);
    if (!activeId) return;
    if (pendingSave.current) clearTimeout(pendingSave.current.timer);
    const id = activeId;
    const run = () => void attempt(() => updateChat(id, next));
    pendingSave.current = { run, timer: setTimeout(flushSave, SAVE_DELAY_MS) };
  };
  const changeParams = (patch: Partial<InferenceParams>) =>
    changeConfig({ ...config, params: { ...config.params, ...patch } });

  const newChat = async () => {
    // An untouched chat is already a new chat.
    if (shown && shown.messages.length === 0) {
      input.current?.focus();
      return;
    }
    const created = await attempt(() => createChat(config));
    if (!created) return;
    setChats((prev) => [created, ...prev]);
    setChat(created);
    setActiveId(created.id);
    input.current?.focus();
  };

  const removeChat = async (target: ConversationSummary) => {
    const ok = await confirm({
      title: "Delete this chat?",
      body: `"${target.title}" and its messages will be deleted. This cannot be undone.`,
      action: "Delete",
      danger: true,
    });
    if (!ok) return;
    if (live?.chatId === target.id) abort.current?.abort();
    if (!(await attempt(() => deleteChat(target.id)))) return;
    const rest = chats.filter((c) => c.id !== target.id);
    setChats(rest);
    if (activeId === target.id) setActiveId(rest[0]?.id ?? null);
  };

  const commitRename = async () => {
    const target = renaming;
    setRenaming(null);
    const title = target?.title.trim();
    if (!target || !title) return;
    if (await attempt(() => updateChat(target.id, { title }))) await attempt(refreshChats);
  };

  const addFiles = (added: Iterable<File>) => {
    for (const file of added) {
      const key = crypto.randomUUID();
      const update = (patch: Partial<PendingFile>) =>
        setFiles((prev) => prev.map((f) => (f.key === key ? { ...f, ...patch } : f)));
      const entry: PendingFile = { key, name: file.name, kind: kindOfFile(file), uploaded: null, error: null };
      setFiles((prev) => [...prev, entry]);
      uploadAttachment(file)
        .then((uploaded) => update({ uploaded, kind: uploaded.kind }))
        .catch((err: unknown) => update({ error: errorText(err) }));
    }
    input.current?.focus();
  };

  /** Puts a created image into the composer, to change it or ask about it. */
  const reuseImage = (image: Attachment) =>
    attempt(async () => {
      const blob = await fetchAttachment(image.id);
      addFiles([new File([blob], image.name, { type: image.mime })]);
    });

  const sendable =
    ready &&
    files.every((f) => f.uploaded && !refusal(model, f.kind)) &&
    // An image cannot be created without a description.
    Boolean(draft.trim() || (files.length > 0 && !model.createsImages));

  const sendDraft = () => {
    if (!sendable || live) return;
    void send({ text: draft, files: files.flatMap((f) => (f.uploaded ? [f.uploaded] : [])) });
  };

  const send = async ({ text = "", files: attached = [], replaceId }: Outgoing) => {
    if (live || !ready) return;
    const content = text.trim();

    let target = shown;
    if (!target) {
      const created = await attempt(() => createChat(config));
      if (!created) return;
      target = created;
      setChats((prev) => [created, ...prev]);
      setActiveId(created.id);
    }
    const chatId = target.id;
    const kept = replaceId
      ? target.messages.slice(0, target.messages.findIndex((m) => m.id === replaceId))
      : target.messages;
    const last = kept[kept.length - 1];
    const isRetry =
      attached.length === 0 && (!content || (last?.role === "user" && last.content === content));
    const own: ChatMessage = {
      id: "pending",
      conversation_id: chatId,
      role: "user",
      content,
      reasoning: null,
      metrics: null,
      attachments: attached,
      steps: [],
      created_at: new Date().toISOString(),
    };
    setChat({ ...target, messages: isRetry ? kept : [...kept, own] });
    if (!isRetry) {
      setDraft("");
      setFiles([]);
    }
    setFailure(null);
    setLive({ chatId, content: "", reasoning: "", status: "", steps: [] });
    followBottom.current = true;

    const append = (key: "content" | "reasoning") => (delta: string) =>
      setLive((prev) => (prev ? { ...prev, [key]: prev[key] + delta } : prev));
    const controller = new AbortController();
    abort.current = controller;
    try {
      await streamChatMessage(
        chatId,
        {
          content,
          ...config,
          regenerate_from_message_id: replaceId,
          attachment_ids: attached.map((f) => f.id),
          provider_id: model.provider?.id,
          provider_model: model.providerModelId,
          image_size: model.createsImages ? IMAGE_SIZES[model.provider ? "online" : "gpu"][shape] : null,
        },
        {
          onStatus: (status) => setLive((prev) => (prev ? { ...prev, status } : prev)),
          onDeltaContent: append("content"),
          onDeltaReasoning: append("reasoning"),
          onStep: (index, step) =>
            setLive((prev) => {
              if (!prev) return prev;
              const steps = [...prev.steps];
              steps[index] = step;
              // What comes after a search is a new paragraph, as in the stored reply.
              const close = (text: string) => (text.trim() ? `${text.trimEnd()}\n\n` : "");
              return { ...prev, steps, content: close(prev.content), reasoning: close(prev.reasoning) };
            }),
          onMetrics: () => undefined,
          onDone: () => undefined,
          onError: (message) => setFailure({ chatId, message }),
        },
        controller.signal
      );
    } catch (err) {
      if (controller.signal.aborted) {
        // The backend stores the partial reply once it notices the closed connection.
        await new Promise((resolve) => setTimeout(resolve, 400));
      } else {
        setFailure({ chatId, message: errorText(err) });
      }
    } finally {
      abort.current = null;
      const saved = await getChat(chatId).catch(() => null);
      if (saved && activeIdRef.current === chatId) setChat(saved);
      setLive(null);
      await attempt(refreshChats);
    }
  };

  const deleteMessage = async (id: string) => {
    if (!shown || !(await attempt(() => deleteChatMessage(shown.id, id)))) return;
    setChat({ ...shown, messages: shown.messages.filter((m) => m.id !== id) });
  };

  const lastMessage = messages[messages.length - 1];

  const renderReady = () => (
    <div className="text-center">
      <h1 className="text-lg font-semibold">{model.name}</h1>
      <p className="text-dim">
        {model.provider ? `Online, from ${model.place}.` : `Ready on ${model.place}.`}{" "}
        {model.createsImages ? "Describe an image below." : "Type a message below."}
      </p>
      {model.imageNote && (
        <div className="mx-auto mt-4 max-w-md space-y-3">
          <p className="text-warn">{model.imageNote}</p>
          <Button onClick={onBrowseImages}>Show models that create images</Button>
        </div>
      )}
    </div>
  );

  const renderFailure = (failed: EngineStatus) =>
    failed.unavailable_gpu ? (
      <div className="mx-auto max-w-md space-y-3 text-center">
        <h1 className="text-lg font-semibold">{failed.progress_message}</h1>
        <p className="text-dim">{failed.error_message}</p>
        <div className="flex justify-center gap-2">
          <Button kind="primary" onClick={onPickOtherGpu}>
            Choose another GPU
          </Button>
          {onRetryLoad && <Button onClick={onRetryLoad}>Try again</Button>}
          {app.settings?.cloud_project === "" && failed.unavailable_gpu !== "T4" && (
            <Button onClick={onOpenSettings}>Set up the Colab API</Button>
          )}
        </div>
      </div>
    ) : (
      <div className="mx-auto max-w-lg space-y-3">
        <h1 className="text-lg font-semibold">{failed.progress_message}</h1>
        <pre className="max-h-64 overflow-auto whitespace-pre-wrap rounded-lg border border-line bg-card p-3 text-xs text-bad">
          {failed.error_message}
        </pre>
        <Button kind="primary" onClick={() => onPickModel()}>
          Choose a model
        </Button>
      </div>
    );

  const renderEmpty = () => {
    if (model.provider) return renderReady();
    if (engine && isLoading(engine)) return <LoadProgress engine={engine} onCancel={onCancelLoad} />;
    if (engine?.state === "error") return renderFailure(engine);
    if (app.auth?.overall_status === "action_required") {
      return (
        <div className="mx-auto max-w-md space-y-3 text-center">
          <h1 className="text-lg font-semibold">Connect your Google account</h1>
          <p className="text-dim">
            CollabChat runs models on your own Colab GPUs. Finish the setup once and it stays connected.
          </p>
          <Button kind="primary" onClick={onOpenSettings}>
            Open account settings
          </Button>
        </div>
      );
    }
    if (ready) return renderReady();
    const saved = app.drive?.models.length ?? 0;
    return (
      <div className="mx-auto max-w-md space-y-3 text-center">
        <h1 className="text-lg font-semibold">
          {saved > 0 ? "Load a model to start" : "Get your first model"}
        </h1>
        <p className="text-dim">
          {saved > 0
            ? `You have ${saved} ${saved === 1 ? "model" : "models"} in Google Drive.`
            : "Find one that fits a Colab GPU, then save it to your Google Drive or run it right away."}
        </p>
        <div className="flex justify-center gap-2">
          {saved > 0 && (
            <Button kind="primary" onClick={() => onPickModel("colab")}>
              Choose a model
            </Button>
          )}
          <Button kind={saved > 0 ? "default" : "primary"} onClick={onBrowse}>
            Open Discover
          </Button>
          <Button onClick={() => onPickModel("online")}>Use an API key</Button>
        </div>
      </div>
    );
  };

  return (
    <div className="flex h-full min-h-0">
      {showChats && (
        <aside className="flex w-60 shrink-0 flex-col border-r border-line bg-sidebar">
          <div className="flex items-center gap-1.5 p-2.5">
            <Input
              type="search"
              aria-label="Search chats"
              placeholder="Search chats"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            <IconButton label="New chat" onClick={() => void newChat()}>
              <SquarePen className="size-4" />
            </IconButton>
          </div>
          <div className="min-h-0 flex-1 space-y-px overflow-y-auto px-2 pb-2">
            {visibleChats.length === 0 && (
              <p className="px-2 py-6 text-center text-xs text-dim">
                {query ? "No matching chats" : "Your chats appear here"}
              </p>
            )}
            {visibleChats.map((c) =>
              renaming?.id === c.id ? (
                <Input
                  key={c.id}
                  autoFocus
                  aria-label="Chat title"
                  value={renaming.title}
                  onChange={(e) => setRenaming({ id: c.id, title: e.target.value })}
                  onBlur={() => void commitRename()}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") e.currentTarget.blur();
                    if (e.key === "Escape") setRenaming(null);
                  }}
                />
              ) : (
                <div
                  key={c.id}
                  className={`group flex items-center rounded-md pr-0.5 ${c.id === activeId ? "bg-hover" : "hover:bg-hover/60"}`}
                >
                  <button
                    type="button"
                    onClick={() => setActiveId(c.id)}
                    title={`${c.title}, ${formatRelativeTime(c.updated_at)}`}
                    className="h-8 min-w-0 flex-1 truncate pl-2.5 pr-1 text-left"
                  >
                    {live?.chatId === c.id && <span className="mr-1.5 animate-pulse text-link">●</span>}
                    {c.title}
                  </button>
                  <div className="hidden group-focus-within:flex group-hover:flex">
                    <IconButton
                      label="Rename"
                      className="!size-6"
                      onClick={() => setRenaming({ id: c.id, title: c.title })}
                    >
                      <Pencil className="size-3.5" />
                    </IconButton>
                    <IconButton label="Delete" className="!size-6" onClick={() => void removeChat(c)}>
                      <Trash2 className="size-3.5" />
                    </IconButton>
                  </div>
                </div>
              )
            )}
          </div>
        </aside>
      )}

      <section
        className={`flex min-w-0 flex-1 flex-col ${dropping ? "bg-hover/60" : ""}`}
        onDragOver={(e) => {
          if (!e.dataTransfer.types.includes("Files")) return;
          e.preventDefault();
          setDropping(true);
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDropping(false);
        }}
        onDrop={(e) => {
          e.preventDefault();
          setDropping(false);
          addFiles(e.dataTransfer.files);
        }}
      >
        <div className="flex h-10 shrink-0 items-center gap-2 px-2.5">
          <IconButton
            label={showChats ? "Hide chats" : "Show chats"}
            onClick={() => setShowChats((v) => !v)}
          >
            <PanelLeft className="size-4" />
          </IconButton>
          <span className="min-w-0 flex-1 truncate text-center text-dim">
            {messages.length > 0 && shown?.title}
          </span>
          <IconButton
            label={showConfig ? "Hide chat settings" : "Show chat settings"}
            onClick={() => setShowConfig((v) => !v)}
          >
            <PanelRight className="size-4" />
          </IconButton>
        </div>

        <div
          ref={scroller}
          // Images get their height only once they are loaded.
          onLoadCapture={stayAtBottom}
          onScroll={(e) => {
            const el = e.currentTarget;
            if (el.scrollHeight - el.scrollTop - el.clientHeight < 60) followBottom.current = true;
            // Growing content also leaves the bottom behind; only moving up is the user's choice.
            else if (el.scrollTop < lastTop.current) followBottom.current = false;
            lastTop.current = el.scrollTop;
          }}
          className="min-h-0 flex-1 overflow-y-auto px-6"
        >
          {messages.length === 0 && !liveHere && !failureHere ? (
            <div className="flex min-h-full flex-col justify-center py-8">{renderEmpty()}</div>
          ) : (
            <div className="mx-auto max-w-3xl space-y-6 py-4">
              {messages.map((m) =>
                m.role === "user" ? (
                  <div key={m.id} className="group flex flex-col items-end">
                    <MessageAttachments files={m.attachments} />
                    {m.content && (
                      <div className="selectable mt-1.5 max-w-[85%] whitespace-pre-wrap break-words rounded-2xl bg-hover px-4 py-2.5 text-sm leading-relaxed">
                        {m.content}
                      </div>
                    )}
                    <div className="mt-1 flex h-7 opacity-0 transition-opacity group-focus-within:opacity-100 group-hover:opacity-100">
                      {m.content && <CopyButton text={m.content} />}
                      {!live && (
                        <IconButton label="Delete" onClick={() => void deleteMessage(m.id)}>
                          <Trash2 className="size-3.5" />
                        </IconButton>
                      )}
                    </div>
                  </div>
                ) : (
                  <div key={m.id} className="group">
                    <WebSteps steps={m.steps} />
                    {(m.content || m.reasoning) && (
                      <MarkdownMessage content={m.content} reasoning={m.reasoning} />
                    )}
                    <MessageAttachments
                      large
                      files={m.attachments}
                      imageAction={
                        refusal(model, "image") || live
                          ? undefined
                          : {
                              label: model.createsImages ? "Edit this image" : "Ask about this image",
                              run: (image) => void reuseImage(image),
                            }
                      }
                    />
                    {m.metrics?.cut_off && (
                      <div className="mt-2.5 flex items-center gap-3 text-sm">
                        <p className="text-warn">{CUT_OFF_TEXT[m.metrics.cut_off]}</p>
                        {m.metrics.cut_off === "limit" && m === lastMessage && ready && !live && (
                          <Button onClick={() => void send({ text: "Continue where you stopped." })}>
                            Continue
                          </Button>
                        )}
                      </div>
                    )}
                    <div className="mt-1.5 flex h-7 items-center text-xs text-dim">
                      {m.metrics && <MetricsLine metrics={m.metrics} />}
                      <div className="ml-1.5 flex opacity-0 transition-opacity group-focus-within:opacity-100 group-hover:opacity-100">
                        {m.content && <CopyButton text={m.content} />}
                        {m === lastMessage && ready && !live && (
                          <IconButton label="Generate again" onClick={() => void send({ replaceId: m.id })}>
                            <RotateCcw className="size-3.5" />
                          </IconButton>
                        )}
                        {!live && (
                          <IconButton label="Delete" onClick={() => void deleteMessage(m.id)}>
                            <Trash2 className="size-3.5" />
                          </IconButton>
                        )}
                      </div>
                    </div>
                  </div>
                )
              )}
              {liveHere?.status && !liveHere.content && (
                <p className="flex items-center gap-2 text-sm text-dim">
                  <Loader2 className="size-4 animate-spin" />
                  {liveHere.status}
                </p>
              )}
              {liveHere && !(liveHere.status && !liveHere.content) && (
                <div>
                  <WebSteps steps={liveHere.steps} />
                  {!(liveHere.steps.some((s) => s.running) && !liveHere.content && !liveHere.reasoning) && (
                    <MarkdownMessage content={liveHere.content} reasoning={liveHere.reasoning} isStreaming />
                  )}
                </div>
              )}
              {!liveHere && (failureHere || lastMessage?.role === "user") && (
                <div className="flex items-center gap-3 text-sm">
                  <p className={failureHere ? "text-bad" : "text-dim"}>
                    {failureHere ?? "No reply yet."}
                  </p>
                  {ready && lastMessage?.role === "user" && (
                    <Button onClick={() => void send({})}>Try again</Button>
                  )}
                </div>
              )}
              {engine && isLoading(engine) && (
                <div className="rounded-lg border border-line p-5">
                  <LoadProgress engine={engine} onCancel={onCancelLoad} />
                </div>
              )}
              {!model.provider && engine?.state === "error" && (
                <div className="rounded-lg border border-line p-5">{renderFailure(engine)}</div>
              )}
            </div>
          )}
        </div>

        <div className="shrink-0 px-6 pb-4 pt-2">
          {model.imageNote && messages.length > 0 && (
            <div className="mx-auto mb-2 flex max-w-3xl items-center gap-3">
              <p className="text-warn">{model.imageNote}</p>
              <Button onClick={onBrowseImages}>Show models that do</Button>
            </div>
          )}
          <div className="mx-auto max-w-3xl rounded-2xl border border-line-strong bg-card p-2 focus-within:border-accent">
            {files.length > 0 && (
              <ComposerFiles
                files={files}
                refusalOf={(kind) => (ready ? refusal(model, kind) : null)}
                onRemove={(key) => setFiles((prev) => prev.filter((f) => f.key !== key))}
              />
            )}
            <div className="flex items-end gap-2">
              <input
                ref={filePicker}
                type="file"
                multiple
                hidden
                onChange={(e) => {
                  addFiles([...(e.target.files ?? [])]);
                  // Choosing the same file again must fire another change.
                  e.target.value = "";
                }}
              />
              <IconButton label="Attach files" onClick={() => filePicker.current?.click()}>
                <Paperclip className="size-4" />
              </IconButton>
              <textarea
                ref={input}
                rows={1}
                aria-label="Message"
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                onKeyDown={(e) => {
                  // Enter also confirms a word in Japanese, Chinese and similar input methods.
                  if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                    e.preventDefault();
                    sendDraft();
                  }
                }}
                onPaste={(e) => {
                  if (e.clipboardData.files.length === 0) return;
                  e.preventDefault();
                  addFiles(e.clipboardData.files);
                }}
                placeholder={
                  !ready
                    ? "Load a model to send messages"
                    : model.createsImages
                      ? "Describe an image"
                      : `Message ${model.name}`
                }
                className="max-h-[200px] min-h-6 flex-1 resize-none bg-transparent py-1 text-sm leading-5 outline-none placeholder:text-dim"
                style={{ outline: "none" }}
              />
              {!model.createsImages && !model.imageNote && (
                <IconButton
                  label={config.params.web_access ? "Web access is on" : "Web access is off"}
                  aria-pressed={config.params.web_access}
                  onClick={() => changeParams({ web_access: !config.params.web_access })}
                  className={config.params.web_access ? "!text-link" : ""}
                >
                  <Globe className="size-4" />
                </IconButton>
              )}
              {model.createsImages && files.length === 0 && (
                <Select
                  aria-label="Image shape"
                  value={shape}
                  onChange={(e) => setShape(e.target.value as ImageShape)}
                  className="!w-24"
                >
                  {IMAGE_SHAPES.map((s) => (
                    <option key={s}>{s}</option>
                  ))}
                </Select>
              )}
              {live ? (
                <IconButton
                  label="Stop generating"
                  onClick={() => abort.current?.abort()}
                  className="!rounded-full bg-hover !text-fg"
                >
                  <Square className="size-3 fill-current" />
                </IconButton>
              ) : (
                <IconButton
                  label="Send"
                  disabled={!sendable}
                  onClick={sendDraft}
                  className="!rounded-full bg-accent !text-on-accent hover:!bg-accent-hover"
                >
                  <ArrowUp className="size-4" />
                </IconButton>
              )}
            </div>
          </div>
        </div>
      </section>

      {showConfig && (
        <aside className="w-72 shrink-0 overflow-y-auto border-l border-line bg-sidebar pb-4">
          <h2 className="px-4 pb-1 pt-3 font-semibold">Chat settings</h2>
          <label className="block px-4 py-2.5">
            System prompt
            <textarea
              rows={5}
              value={config.system_prompt}
              onChange={(e) => changeConfig({ ...config, system_prompt: e.target.value })}
              className="mt-1.5 w-full resize-y rounded-md border border-line-strong bg-bg px-2.5 py-1.5"
            />
          </label>
          {model.provider?.kind !== "anthropic" && (
            <NumberRow label="Temperature" help="Higher is more varied" value={config.params.temperature} min={0} max={2} step={0.05} onChange={(v) => changeParams({ temperature: v })} />
          )}
          <Row label="Reply length" help="Automatic lets the model finish">
            <Select
              aria-label="Reply length"
              value={config.params.max_tokens === null ? "auto" : "limit"}
              onChange={(e) =>
                changeParams({ max_tokens: e.target.value === "auto" ? null : FIRST_REPLY_LIMIT })
              }
              className="!w-28"
            >
              <option value="auto">Automatic</option>
              <option value="limit">Limited</option>
            </Select>
          </Row>
          {config.params.max_tokens !== null && (
            <NumberRow label="Longest reply (tokens)" value={config.params.max_tokens} min={256} max={32768} step={256} onChange={(v) => changeParams({ max_tokens: v })} />
          )}
          {!model.createsImages && !model.imageNote && (
            <Row label="Web access" help="The model can search the web and read pages">
              <Toggle
                label="Web access"
                checked={config.params.web_access}
                onChange={(v) => changeParams({ web_access: v })}
              />
            </Row>
          )}
          {model.provider?.kind !== "anthropic" && (
            <NumberRow label="Top P" value={config.params.top_p} min={0.05} max={1} step={0.05} onChange={(v) => changeParams({ top_p: v })} />
          )}
          {!model.provider && (model.engine === null || model.engine === "llama.cpp") && (
            <>
              <NumberRow label="Top K" value={config.params.top_k} min={0} max={200} step={1} onChange={(v) => changeParams({ top_k: v })} />
              <NumberRow label="Repeat penalty" value={config.params.repeat_penalty} min={1} max={1.5} step={0.01} onChange={(v) => changeParams({ repeat_penalty: v })} />
            </>
          )}
          {(model.provider ? model.provider.kind === "anthropic" : model.engine === null || model.engine === "llama.cpp") && (
            <>
              <Row label="Thinking" help="For models that can reason before answering">
                <Toggle
                  label="Thinking"
                  checked={config.params.enable_thinking}
                  onChange={(v) => changeParams({ enable_thinking: v })}
                />
              </Row>
            </>
          )}
        </aside>
      )}
    </div>
  );
};
