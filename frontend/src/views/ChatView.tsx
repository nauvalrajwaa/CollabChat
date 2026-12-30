import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowUp,
  PanelLeft,
  PanelRight,
  Pencil,
  RotateCcw,
  Square,
  SquarePen,
  Trash2,
} from "lucide-react";
import type {
  ChatMessage,
  ConversationDetail,
  ConversationSummary,
  InferenceParams,
  MessageMetrics,
} from "../types/api";
import {
  createChat,
  deleteChat,
  deleteChatMessage,
  getChat,
  listChats,
  streamChatMessage,
  updateChat,
} from "../lib/api";
import { errorText, formatDuration, formatRelativeTime } from "../lib/format";
import { isLoading, type AppState } from "../lib/useAppState";
import { LoadProgress } from "../components/LoadProgress";
import { MarkdownMessage } from "../components/MarkdownMessage";
import { Button, CopyButton, IconButton, Input, Row, Toggle, useFeedback } from "../components/ui";

interface ChatViewProps {
  app: AppState;
  onPickModel: () => void;
  onBrowse: () => void;
  onCancelLoad: () => void;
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
}

const DEFAULT_CONFIG: ChatConfig = {
  system_prompt: "You are a helpful, accurate AI assistant.",
  params: {
    temperature: 0.7,
    top_p: 0.9,
    top_k: 40,
    max_tokens: 2048,
    repeat_penalty: 1.05,
    seed: null,
    stop: [],
    enable_thinking: true,
  },
};

const SAVE_DELAY_MS = 500;

const MetricsLine: React.FC<{ metrics: MessageMetrics }> = ({ metrics }) => (
  <span className="tabular-nums">
    {metrics.tok_per_sec !== null && `${metrics.tok_per_sec.toFixed(1)} tokens/s`}
    {metrics.completion_tokens !== null && ` · ${metrics.completion_tokens} tokens`}
    {metrics.ttft_ms !== null && ` · first after ${formatDuration(metrics.ttft_ms)}`}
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
  onPickModel,
  onBrowse,
  onCancelLoad,
  onOpenSettings,
}) => {
  const { engine } = app;
  const { attempt, confirm } = useFeedback();
  const ready = engine?.state === "running" && engine.tunnel_connected;

  const [chats, setChats] = useState<ConversationSummary[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [chat, setChat] = useState<ConversationDetail | null>(null);
  const [config, setConfig] = useState<ChatConfig>(DEFAULT_CONFIG);
  const [query, setQuery] = useState("");
  const [draft, setDraft] = useState("");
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
  const input = useRef<HTMLTextAreaElement>(null);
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

  useEffect(() => {
    const el = scroller.current;
    if (el && followBottom.current) el.scrollTop = el.scrollHeight;
  }, [messages.length, liveHere, failureHere]);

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

  /** Sends `text`, or with `replaceId` drops that reply and generates it again. */
  const send = async (text: string, replaceId?: string) => {
    if (live || !ready) return;
    const content = text.trim();
    if (!content && !replaceId) return;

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
    const isRetry = last?.role === "user" && last.content === content;
    const own: ChatMessage[] =
      content && !isRetry
        ? [
            {
              id: "pending",
              conversation_id: chatId,
              role: "user",
              content,
              reasoning: null,
              metrics: null,
              created_at: new Date().toISOString(),
            },
          ]
        : [];
    setChat({ ...target, messages: [...kept, ...own] });
    if (content && !isRetry) setDraft("");
    setFailure(null);
    setLive({ chatId, content: "", reasoning: "" });
    followBottom.current = true;

    const append = (key: "content" | "reasoning") => (delta: string) =>
      setLive((prev) => (prev ? { ...prev, [key]: prev[key] + delta } : prev));
    const controller = new AbortController();
    abort.current = controller;
    try {
      await streamChatMessage(
        chatId,
        { content, ...config, regenerate_from_message_id: replaceId },
        {
          onDeltaContent: append("content"),
          onDeltaReasoning: append("reasoning"),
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

  const renderEmpty = () => {
    if (engine && isLoading(engine)) return <LoadProgress engine={engine} onCancel={onCancelLoad} />;
    if (engine?.state === "error") {
      return (
        <div className="mx-auto max-w-lg space-y-3">
          <h1 className="text-lg font-semibold">{engine.progress_message}</h1>
          <pre className="max-h-64 overflow-auto whitespace-pre-wrap rounded-lg border border-line bg-card p-3 text-xs text-bad">
            {engine.error_message}
          </pre>
          <Button kind="primary" onClick={onPickModel}>
            Choose a model
          </Button>
        </div>
      );
    }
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
    if (ready) {
      return (
        <div className="text-center">
          <h1 className="text-lg font-semibold">{engine?.model_name}</h1>
          <p className="text-dim">Ready on {engine?.gpu}. Type a message below.</p>
        </div>
      );
    }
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
            <Button kind="primary" onClick={onPickModel}>
              Choose a model
            </Button>
          )}
          <Button kind={saved > 0 ? "default" : "primary"} onClick={onBrowse}>
            Open Discover
          </Button>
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

      <section className="flex min-w-0 flex-1 flex-col">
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
          onScroll={(e) => {
            const el = e.currentTarget;
            followBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 60;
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
                    <div className="selectable max-w-[85%] whitespace-pre-wrap break-words rounded-2xl bg-hover px-4 py-2.5 text-sm leading-relaxed">
                      {m.content}
                    </div>
                    <div className="mt-1 flex h-7 opacity-0 transition-opacity group-focus-within:opacity-100 group-hover:opacity-100">
                      <CopyButton text={m.content} />
                      {!live && (
                        <IconButton label="Delete" onClick={() => void deleteMessage(m.id)}>
                          <Trash2 className="size-3.5" />
                        </IconButton>
                      )}
                    </div>
                  </div>
                ) : (
                  <div key={m.id} className="group">
                    <MarkdownMessage content={m.content} reasoning={m.reasoning} />
                    <div className="mt-1.5 flex h-7 items-center text-xs text-dim">
                      {m.metrics && <MetricsLine metrics={m.metrics} />}
                      <div className="ml-1.5 flex opacity-0 transition-opacity group-focus-within:opacity-100 group-hover:opacity-100">
                        <CopyButton text={m.content} />
                        {m === lastMessage && ready && !live && (
                          <IconButton label="Generate again" onClick={() => void send("", m.id)}>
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
              {liveHere && (
                <MarkdownMessage content={liveHere.content} reasoning={liveHere.reasoning} isStreaming />
              )}
              {!liveHere && (failureHere || lastMessage?.role === "user") && (
                <div className="flex items-center gap-3 text-sm">
                  <p className={failureHere ? "text-bad" : "text-dim"}>
                    {failureHere ?? "No reply yet."}
                  </p>
                  {ready && lastMessage?.role === "user" && (
                    <Button onClick={() => void send(lastMessage.content)}>Try again</Button>
                  )}
                </div>
              )}
              {engine && isLoading(engine) && (
                <div className="rounded-lg border border-line p-5">
                  <LoadProgress engine={engine} onCancel={onCancelLoad} />
                </div>
              )}
            </div>
          )}
        </div>

        <div className="shrink-0 px-6 pb-4 pt-2">
          <div className="mx-auto flex max-w-3xl items-end gap-2 rounded-2xl border border-line-strong bg-card py-2 pl-4 pr-2 focus-within:border-accent">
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
                  void send(draft);
                }
              }}
              placeholder={ready ? `Message ${engine?.model_name ?? "the model"}` : "Load a model to send messages"}
              className="max-h-[200px] min-h-6 flex-1 resize-none bg-transparent py-1 text-sm leading-5 outline-none placeholder:text-dim"
              style={{ outline: "none" }}
            />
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
                disabled={!ready || !draft.trim()}
                onClick={() => void send(draft)}
                className="!rounded-full bg-accent !text-on-accent hover:!bg-accent-hover"
              >
                <ArrowUp className="size-4" />
              </IconButton>
            )}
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
          <NumberRow label="Temperature" help="Higher is more varied" value={config.params.temperature} min={0} max={2} step={0.05} onChange={(v) => changeParams({ temperature: v })} />
          <NumberRow label="Longest reply (tokens)" value={config.params.max_tokens} min={256} max={32768} step={256} onChange={(v) => changeParams({ max_tokens: v })} />
          <NumberRow label="Top P" value={config.params.top_p} min={0.05} max={1} step={0.05} onChange={(v) => changeParams({ top_p: v })} />
          {engine?.engine !== "vllm" && (
            <>
              <NumberRow label="Top K" value={config.params.top_k} min={0} max={200} step={1} onChange={(v) => changeParams({ top_k: v })} />
              <NumberRow label="Repeat penalty" value={config.params.repeat_penalty} min={1} max={1.5} step={0.01} onChange={(v) => changeParams({ repeat_penalty: v })} />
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
