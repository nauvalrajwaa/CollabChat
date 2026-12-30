import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Brain,
  Check,
  Copy,
  Edit3,
  Loader2,
  MessageSquarePlus,
  PanelLeftClose,
  PanelLeftOpen,
  PanelRightClose,
  PanelRightOpen,
  RefreshCw,
  RotateCcw,
  Search,
  Send,
  SlidersHorizontal,
  Sparkles,
  Square,
  Trash2,
} from "lucide-react";
import type {
  ChatMessage,
  ConversationDetail,
  ConversationSummary,
  EngineStatus,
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
import { formatDuration, formatRelativeTime } from "../lib/format";
import { MarkdownMessage } from "../components/MarkdownMessage";

interface ChatViewProps {
  engineStatus: EngineStatus | null;
  onOpenLoadModal: () => void;
  onNavigateDiscover: () => void;
}

const DEFAULT_PARAMS: InferenceParams = {
  temperature: 0.7,
  top_p: 0.9,
  top_k: 40,
  max_tokens: 2048,
  repeat_penalty: 1.05,
  seed: null,
  stop: [],
  enable_thinking: true,
};

const STARTER_PROMPTS = [
  "Explain how KV cache quantization (q8_0 vs q4_0) impacts VRAM and perplexity.",
  "Write a clean Python asyncio worker pool with graceful SIGTERM shutdown.",
  "Compare Unsloth Dynamic 2.0 GGUF quants vs AWQ/FP8 vLLM for 24GB L4 GPUs.",
  "Solve and verify: find all prime numbers p such that p^2 + 2 is also prime.",
];

export const ChatView: React.FC<ChatViewProps> = ({
  engineStatus,
  onOpenLoadModal,
  onNavigateDiscover,
}) => {
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeChatId, setActiveChatId] = useState<string | null>(null);
  const [activeChat, setActiveChat] = useState<ConversationDetail | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [leftOpen, setLeftOpen] = useState(true);
  const [rightOpen, setRightOpen] = useState(true);

  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [streamContent, setStreamContent] = useState("");
  const [streamReasoning, setStreamReasoning] = useState("");
  const [streamMetrics, setStreamMetrics] = useState<MessageMetrics | null>(null);
  const [streamError, setStreamError] = useState<string | null>(null);

  const [systemPrompt, setSystemPrompt] = useState(
    "You are a helpful, accurate AI assistant."
  );
  const [params, setParams] = useState<InferenceParams>(DEFAULT_PARAMS);
  const [stopSeqText, setStopSeqText] = useState("");
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameText, setRenameText] = useState("");
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  const modelRunning = engineStatus?.state === "running";

  const refreshList = async (selectId?: string | null) => {
    try {
      const list = await listChats();
      setConversations(list);
      const targetId = selectId ?? activeChatId ?? list[0]?.id ?? null;
      if (targetId && list.some((c) => c.id === targetId)) {
        setActiveChatId(targetId);
      }
    } catch (err) {
      console.error("Failed to list chats:", err);
    }
  };

  useEffect(() => {
    void refreshList();
  }, []);

  useEffect(() => {
    if (!activeChatId) {
      setActiveChat(null);
      return;
    }
    let cancelled = false;
    getChat(activeChatId)
      .then((detail) => {
        if (cancelled) return;
        setActiveChat(detail);
        setSystemPrompt(detail.system_prompt);
        setParams(detail.params);
        setStopSeqText((detail.params.stop ?? []).join(", "));
      })
      .catch((err) => {
        if (!cancelled) {
          setStreamError(err instanceof Error ? err.message : String(err));
        }
      });
    return () => {
      cancelled = true;
    };
  }, [activeChatId]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeChat?.messages.length, streamContent, streamReasoning]);

  const filteredConversations = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return conversations;
    return conversations.filter((c) => c.title.toLowerCase().includes(q));
  }, [conversations, searchQuery]);

  const handleNewChat = async () => {
    const created = await createChat({
      title: "New Chat",
      system_prompt: systemPrompt,
      params,
    });
    setConversations((prev) => [created, ...prev]);
    setActiveChatId(created.id);
    setActiveChat(created);
    setStreamError(null);
  };

  const handleDeleteChat = async (id: string) => {
    await deleteChat(id);
    const remaining = conversations.filter((c) => c.id !== id);
    setConversations(remaining);
    if (activeChatId === id) {
      setActiveChatId(remaining[0]?.id ?? null);
    }
  };

  const handleCommitRename = async (id: string) => {
    const trimmed = renameText.trim();
    setRenamingId(null);
    if (!trimmed) return;
    const updated = await updateChat(id, { title: trimmed });
    setConversations((prev) =>
      prev.map((c) => (c.id === id ? { ...c, title: updated.title } : c))
    );
    if (activeChat?.id === id) {
      setActiveChat((prev) => (prev ? { ...prev, title: updated.title } : prev));
    }
  };

  const saveDrawerSettings = async (
    nextParams: InferenceParams,
    nextSystemPrompt = systemPrompt
  ) => {
    setParams(nextParams);
    if (!activeChatId) return;
    try {
      await updateChat(activeChatId, {
        system_prompt: nextSystemPrompt,
        params: nextParams,
      });
    } catch {
      // Non-fatal: settings still applied on next message request
    }
  };

  const sendMessage = async (
    promptText: string,
    regenerateFromId?: string | null
  ) => {
    if (streaming) return;
    const content = promptText.trim();
    if (!content && !regenerateFromId) return;

    setStreamError(null);
    let chatId = activeChatId;
    if (!chatId) {
      const created = await createChat({
        title: content.slice(0, 42) || "New Chat",
        system_prompt: systemPrompt,
        params,
      });
      chatId = created.id;
      setConversations((prev) => [created, ...prev]);
      setActiveChatId(created.id);
      setActiveChat(created);
    }

    if (!regenerateFromId) {
      setInput("");
      const optimisticUser: ChatMessage = {
        id: `temp-user-${Date.now()}`,
        conversation_id: chatId,
        role: "user",
        content,
        reasoning: null,
        metrics: null,
        created_at: new Date().toISOString(),
      };
      setActiveChat((prev) =>
        prev
          ? { ...prev, messages: [...prev.messages, optimisticUser] }
          : prev
      );
    }

    setStreaming(true);
    setStreamContent("");
    setStreamReasoning("");
    setStreamMetrics(null);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamChatMessage(
        chatId,
        {
          content,
          params,
          system_prompt: systemPrompt,
          regenerate_from_message_id: regenerateFromId ?? undefined,
        },
        {
          onDeltaContent: (delta) => setStreamContent((p) => p + delta),
          onDeltaReasoning: (delta) => setStreamReasoning((p) => p + delta),
          onMetrics: (m) => setStreamMetrics(m),
          onDone: () => {},
          onError: (msg) => setStreamError(msg),
        },
        controller.signal
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setStreamError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      abortRef.current = null;
      setStreaming(false);
      setStreamContent("");
      setStreamReasoning("");
      setStreamMetrics(null);
      if (chatId) {
        const refreshed = await getChat(chatId).catch(() => null);
        if (refreshed) setActiveChat(refreshed);
        void refreshList(chatId);
      }
    }
  };

  const handleStopStream = () => {
    abortRef.current?.abort();
  };

  const handleCopyMessage = async (msg: ChatMessage) => {
    await navigator.clipboard.writeText(msg.content);
    setCopiedId(msg.id);
    setTimeout(() => setCopiedId(null), 1600);
  };

  const handleDeleteMessage = async (msgId: string) => {
    if (!activeChatId) return;
    await deleteChatMessage(activeChatId, msgId);
    setActiveChat((prev) =>
      prev
        ? { ...prev, messages: prev.messages.filter((m) => m.id !== msgId) }
        : prev
    );
  };

  const messages = activeChat?.messages ?? [];

  return (
    <div className="flex h-full min-h-0 w-full overflow-hidden">
      {/* Left Sidebar: Conversations */}
      {leftOpen && (
        <aside
          className="w-64 shrink-0 flex flex-col border-r min-h-0"
          style={{
            backgroundColor: "var(--color-surface-elevated)",
            borderColor: "var(--color-border)",
          }}
        >
          <div className="p-3 space-y-2 border-b" style={{ borderColor: "var(--color-border)" }}>
            <button
              type="button"
              onClick={handleNewChat}
              className="w-full flex items-center justify-center gap-2 px-3 py-2 rounded-lg text-xs font-semibold bg-emerald-500 text-slate-950 hover:bg-emerald-400 transition-colors duration-150 cursor-pointer"
            >
              <MessageSquarePlus className="w-4 h-4" />
              New Chat
            </button>
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-[var(--color-muted-foreground)] absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search chats..."
                className="w-full pl-8 pr-2.5 py-1.5 rounded-lg border text-xs"
                style={{
                  backgroundColor: "var(--color-background)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-foreground)",
                }}
              />
            </div>
          </div>

          <div className="flex-1 overflow-y-auto p-2 space-y-1">
            {filteredConversations.length === 0 ? (
              <div className="text-center py-8 px-3 text-xs text-[var(--color-muted-foreground)]">
                No conversations yet. Start a new chat above.
              </div>
            ) : (
              filteredConversations.map((c) => {
                const isActive = c.id === activeChatId;
                return (
                  <div
                    key={c.id}
                    className={`group flex items-center justify-between gap-1.5 px-2.5 py-2 rounded-lg text-xs transition-colors duration-150 ${
                      isActive
                        ? "bg-emerald-500/15 text-[var(--color-foreground)] border border-emerald-500/30"
                        : "text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)] hover:bg-[var(--color-muted)]/50 border border-transparent"
                    }`}
                  >
                    {renamingId === c.id ? (
                      <input
                        autoFocus
                        value={renameText}
                        onChange={(e) => setRenameText(e.target.value)}
                        onBlur={() => void handleCommitRename(c.id)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") void handleCommitRename(c.id);
                          if (e.key === "Escape") setRenamingId(null);
                        }}
                        className="flex-1 px-1.5 py-0.5 rounded bg-[var(--color-background)] border border-emerald-500 text-xs text-[var(--color-foreground)]"
                      />
                    ) : (
                      <button
                        type="button"
                        onClick={() => setActiveChatId(c.id)}
                        className="flex-1 min-w-0 text-left cursor-pointer"
                      >
                        <div className="truncate font-medium">{c.title}</div>
                        <div className="text-[10px] font-mono-tech opacity-70">
                          {c.message_count} msgs · {formatRelativeTime(c.updated_at)}
                        </div>
                      </button>
                    )}

                    <div className="hidden group-hover:flex items-center gap-0.5 shrink-0">
                      <button
                        type="button"
                        onClick={() => {
                          setRenamingId(c.id);
                          setRenameText(c.title);
                        }}
                        title="Rename chat"
                        className="p-1 rounded hover:bg-[var(--color-muted)] cursor-pointer"
                      >
                        <Edit3 className="w-3 h-3" />
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleDeleteChat(c.id)}
                        title="Delete chat"
                        className="p-1 rounded hover:bg-rose-500/20 hover:text-rose-400 cursor-pointer"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </aside>
      )}

      {/* Center: Chat Canvas */}
      <div className="flex-1 flex flex-col min-w-0 min-h-0">
        {/* Subheader bar */}
        <div
          className="h-10 shrink-0 flex items-center justify-between px-3 border-b"
          style={{ borderColor: "var(--color-border)" }}
        >
          <div className="flex items-center gap-2 min-w-0">
            <button
              type="button"
              onClick={() => setLeftOpen((v) => !v)}
              className="p-1.5 rounded-md text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)] hover:bg-[var(--color-muted)] cursor-pointer"
              title={leftOpen ? "Hide Conversations" : "Show Conversations"}
            >
              {leftOpen ? (
                <PanelLeftClose className="w-4 h-4" />
              ) : (
                <PanelLeftOpen className="w-4 h-4" />
              )}
            </button>
            <span className="text-xs font-medium truncate text-[var(--color-foreground)]">
              {activeChat?.title ?? "CollabChat Workspace"}
            </span>
          </div>

          <div className="flex items-center gap-2">
            {modelRunning && engineStatus?.model_name && (
              <span className="hidden sm:inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[11px] font-mono-tech bg-emerald-500/10 text-emerald-400 border border-emerald-500/30">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
                {engineStatus.model_name}
              </span>
            )}
            <button
              type="button"
              onClick={() => setRightOpen((v) => !v)}
              className="flex items-center gap-1.5 px-2 py-1 rounded-md text-xs text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)] hover:bg-[var(--color-muted)] cursor-pointer"
              title={rightOpen ? "Hide Parameters" : "Show Parameters"}
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
              <span className="hidden md:inline">Params</span>
              {rightOpen ? (
                <PanelRightClose className="w-3.5 h-3.5" />
              ) : (
                <PanelRightOpen className="w-3.5 h-3.5" />
              )}
            </button>
          </div>
        </div>

        {/* No Model Loaded Banner */}
        {!modelRunning && (
          <div className="mx-4 mt-3 rounded-lg border border-amber-500/35 bg-amber-500/10 px-4 py-2.5 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5 text-xs">
              <Sparkles className="w-4 h-4 text-amber-400 shrink-0" />
              <span className="text-[var(--color-foreground)]">
                {engineStatus?.state && engineStatus.state !== "idle"
                  ? `Engine status: ${engineStatus.state} — ${engineStatus.progress_message}`
                  : "No Colab LLM is currently loaded. Load a model from Google Drive or Hugging Face to start chatting."}
              </span>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={onNavigateDiscover}
                className="px-2.5 py-1 rounded-md border border-[var(--color-border-strong)] text-xs font-medium hover:bg-[var(--color-muted)] cursor-pointer"
              >
                Discover Models
              </button>
              <button
                type="button"
                onClick={onOpenLoadModal}
                className="px-3 py-1 rounded-md bg-emerald-500 text-slate-950 text-xs font-semibold hover:bg-emerald-400 cursor-pointer"
              >
                Load Model
              </button>
            </div>
          </div>
        )}

        {/* Messages Area */}
        <div className="flex-1 overflow-y-auto px-4 py-5 space-y-5">
          {messages.length === 0 && !streaming ? (
            <div className="max-w-2xl mx-auto py-10 text-center space-y-6">
              <div className="inline-flex w-12 h-12 rounded-xl bg-emerald-500/15 border border-emerald-500/35 items-center justify-center text-emerald-400">
                <Sparkles className="w-6 h-6" />
              </div>
              <div>
                <h1 className="text-lg font-semibold text-[var(--color-foreground)]">
                  Local-Feel Studio on Google Colab GPUs
                </h1>
                <p className="text-xs text-[var(--color-muted-foreground)] mt-1">
                  Run Unsloth Dynamic 2.0 GGUF &amp; vLLM models via SSH tunnel with live reasoning traces and tok/s telemetry.
                </p>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-left">
                {STARTER_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    onClick={() => setInput(prompt)}
                    className="p-3 rounded-lg border text-xs leading-relaxed text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)] hover:border-emerald-500/45 transition-colors duration-150 cursor-pointer"
                    style={{
                      backgroundColor: "var(--color-card)",
                      borderColor: "var(--color-border)",
                    }}
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="max-w-3xl mx-auto space-y-5">
              {messages.map((msg) => {
                const isUser = msg.role === "user";
                return (
                  <div
                    key={msg.id}
                    className={`group flex flex-col ${
                      isUser ? "items-end" : "items-start"
                    }`}
                  >
                    <div
                      className={`max-w-[92%] rounded-xl px-4 py-3 border ${
                        isUser
                          ? "bg-[var(--color-primary)] text-[var(--color-on-primary)] border-[var(--color-border-strong)]"
                          : "bg-[var(--color-card)] text-[var(--color-card-foreground)] border-[var(--color-border)] w-full"
                      }`}
                    >
                      {isUser ? (
                        <div className="text-sm whitespace-pre-wrap leading-relaxed">
                          {msg.content}
                        </div>
                      ) : (
                        <MarkdownMessage
                          content={msg.content}
                          reasoning={msg.reasoning}
                        />
                      )}
                    </div>

                    {/* Message Footer: Telemetry + Actions */}
                    <div className="mt-1.5 flex items-center gap-2 text-[11px] font-mono-tech text-[var(--color-muted-foreground)]">
                      {!isUser && msg.metrics && (
                        <span className="flex items-center gap-1.5 px-2 py-0.5 rounded bg-[var(--color-muted)]/60">
                          {msg.metrics.tok_per_sec !== null && (
                            <span className="text-emerald-400 font-semibold">
                              {msg.metrics.tok_per_sec.toFixed(1)} tok/s
                            </span>
                          )}
                          {msg.metrics.ttft_ms !== null && (
                            <span>· TTFT {Math.round(msg.metrics.ttft_ms)}ms</span>
                          )}
                          {msg.metrics.completion_tokens !== null && (
                            <span>· {msg.metrics.completion_tokens} toks</span>
                          )}
                          {msg.metrics.total_ms !== null && (
                            <span>· {formatDuration(msg.metrics.total_ms)}</span>
                          )}
                          {msg.metrics.gpu && <span>· {msg.metrics.gpu}</span>}
                        </span>
                      )}

                      <div className="flex items-center gap-1 opacity-70 group-hover:opacity-100 transition-opacity">
                        <button
                          type="button"
                          onClick={() => void handleCopyMessage(msg)}
                          className="p-1 rounded hover:bg-[var(--color-muted)] cursor-pointer"
                          title="Copy message"
                        >
                          {copiedId === msg.id ? (
                            <Check className="w-3 h-3 text-emerald-400" />
                          ) : (
                            <Copy className="w-3 h-3" />
                          )}
                        </button>
                        {!isUser && !streaming && (
                          <button
                            type="button"
                            onClick={() => void sendMessage("", msg.id)}
                            className="p-1 rounded hover:bg-[var(--color-muted)] cursor-pointer"
                            title="Regenerate response"
                          >
                            <RefreshCw className="w-3 h-3" />
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => void handleDeleteMessage(msg.id)}
                          className="p-1 rounded hover:bg-rose-500/20 hover:text-rose-400 cursor-pointer"
                          title="Delete message"
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      </div>
                    </div>
                  </div>
                );
              })}

              {streaming && (
                <div className="flex flex-col items-start">
                  <div
                    className="w-full rounded-xl px-4 py-3 border"
                    style={{
                      backgroundColor: "var(--color-card)",
                      borderColor: "rgba(34, 197, 94, 0.4)",
                    }}
                  >
                    <MarkdownMessage
                      content={streamContent}
                      reasoning={streamReasoning}
                      isStreaming
                    />
                  </div>
                  {streamMetrics && (
                    <div className="mt-1.5 text-[11px] font-mono-tech text-emerald-400">
                      {streamMetrics.tok_per_sec?.toFixed(1) ?? "—"} tok/s
                    </div>
                  )}
                </div>
              )}

              {streamError && (
                <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-300">
                  {streamError}
                </div>
              )}
              <div ref={messagesEndRef} />
            </div>
          )}
        </div>

        {/* Composer */}
        <div
          className="p-3 border-t shrink-0"
          style={{
            borderColor: "var(--color-border)",
            backgroundColor: "var(--color-surface-elevated)",
          }}
        >
          <div
            className="max-w-3xl mx-auto rounded-xl border p-2.5 transition-colors focus-within:border-emerald-500/60"
            style={{
              backgroundColor: "var(--color-card)",
              borderColor: "var(--color-border)",
            }}
          >
            <textarea
              rows={2}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void sendMessage(input);
                }
              }}
              placeholder={
                modelRunning
                  ? "Message the loaded Colab LLM... (Enter to send, Shift+Enter for newline)"
                  : "Type a message (load a Colab model to stream inference)..."
              }
              className="w-full bg-transparent resize-none text-sm outline-none text-[var(--color-foreground)] placeholder:text-[var(--color-muted-foreground)]"
            />
            <div className="flex items-center justify-between pt-2 mt-1 border-t border-[var(--color-border)]/60">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() =>
                    void saveDrawerSettings({
                      ...params,
                      enable_thinking: !params.enable_thinking,
                    })
                  }
                  className={`flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium border transition-colors duration-150 cursor-pointer ${
                    params.enable_thinking
                      ? "bg-emerald-500/15 text-emerald-400 border-emerald-500/40"
                      : "border-[var(--color-border)] text-[var(--color-muted-foreground)]"
                  }`}
                  title="Toggle Thinking / Reasoning mode (<think> trace)"
                >
                  <Brain className="w-3.5 h-3.5" />
                  <span>Thinking {params.enable_thinking ? "On" : "Off"}</span>
                </button>
              </div>

              <div className="flex items-center gap-2">
                {streaming ? (
                  <button
                    type="button"
                    onClick={handleStopStream}
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-rose-500 text-white hover:bg-rose-400 transition-colors duration-150 cursor-pointer"
                  >
                    <Square className="w-3 h-3 fill-current" />
                    Stop
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => void sendMessage(input)}
                    disabled={!input.trim()}
                    className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-emerald-500 text-slate-950 hover:bg-emerald-400 disabled:opacity-40 transition-colors duration-150 cursor-pointer"
                  >
                    <Send className="w-3.5 h-3.5" />
                    Send
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Right Drawer: Inference Parameters */}
      {rightOpen && (
        <aside
          className="w-72 shrink-0 border-l flex flex-col min-h-0"
          style={{
            backgroundColor: "var(--color-surface-elevated)",
            borderColor: "var(--color-border)",
          }}
        >
          <div
            className="flex items-center justify-between px-3.5 py-2.5 border-b"
            style={{ borderColor: "var(--color-border)" }}
          >
            <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-muted-foreground)]">
              Inference Parameters
            </span>
            <button
              type="button"
              onClick={() => {
                setSystemPrompt("You are a helpful, accurate AI assistant.");
                setStopSeqText("");
                void saveDrawerSettings(
                  DEFAULT_PARAMS,
                  "You are a helpful, accurate AI assistant."
                );
              }}
              className="flex items-center gap-1 text-[11px] text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)] cursor-pointer"
              title="Reset to defaults"
            >
              <RotateCcw className="w-3 h-3" />
              Reset
            </button>
          </div>

          <div className="flex-1 overflow-y-auto p-3.5 space-y-4">
            <div>
              <label className="block text-xs font-medium text-[var(--color-muted-foreground)] mb-1.5">
                System Prompt
              </label>
              <textarea
                rows={4}
                value={systemPrompt}
                onChange={(e) => setSystemPrompt(e.target.value)}
                onBlur={() => void saveDrawerSettings(params, systemPrompt)}
                className="w-full p-2.5 rounded-lg border text-xs leading-relaxed resize-y"
                style={{
                  backgroundColor: "var(--color-background)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-foreground)",
                }}
              />
            </div>

            <ParamSlider
              label="Temperature"
              value={params.temperature}
              min={0}
              max={2}
              step={0.05}
              onChange={(v) =>
                void saveDrawerSettings({ ...params, temperature: v })
              }
            />
            <ParamSlider
              label="Top-P"
              value={params.top_p}
              min={0.05}
              max={1}
              step={0.05}
              onChange={(v) => void saveDrawerSettings({ ...params, top_p: v })}
            />
            <ParamSlider
              label="Top-K"
              value={params.top_k}
              min={1}
              max={200}
              step={1}
              integer
              onChange={(v) => void saveDrawerSettings({ ...params, top_k: v })}
            />
            <ParamSlider
              label="Max Tokens"
              value={params.max_tokens}
              min={128}
              max={16384}
              step={128}
              integer
              onChange={(v) =>
                void saveDrawerSettings({ ...params, max_tokens: v })
              }
            />
            <ParamSlider
              label="Repeat Penalty"
              value={params.repeat_penalty}
              min={0.9}
              max={1.5}
              step={0.01}
              onChange={(v) =>
                void saveDrawerSettings({ ...params, repeat_penalty: v })
              }
            />

            <div>
              <label className="block text-xs font-medium text-[var(--color-muted-foreground)] mb-1">
                Seed (optional)
              </label>
              <input
                type="number"
                value={params.seed ?? ""}
                placeholder="Random"
                onChange={(e) => {
                  const val = e.target.value;
                  void saveDrawerSettings({
                    ...params,
                    seed: val === "" ? null : Number(val),
                  });
                }}
                className="w-full px-2.5 py-1.5 rounded-lg border text-xs font-mono-tech"
                style={{
                  backgroundColor: "var(--color-background)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-foreground)",
                }}
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-[var(--color-muted-foreground)] mb-1">
                Stop Sequences (comma-separated)
              </label>
              <input
                type="text"
                value={stopSeqText}
                placeholder="</s>, <|im_end|>"
                onChange={(e) => setStopSeqText(e.target.value)}
                onBlur={() => {
                  const stop = stopSeqText
                    .split(",")
                    .map((s) => s.trim())
                    .filter(Boolean);
                  void saveDrawerSettings({ ...params, stop });
                }}
                className="w-full px-2.5 py-1.5 rounded-lg border text-xs font-mono-tech"
                style={{
                  backgroundColor: "var(--color-background)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-foreground)",
                }}
              />
            </div>
          </div>

          {streaming && (
            <div className="p-3 border-t border-[var(--color-border)] flex items-center gap-2 text-xs text-emerald-400 font-mono-tech">
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              Streaming tokens...
            </div>
          )}
        </aside>
      )}
    </div>
  );
};

interface ParamSliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  integer?: boolean;
  onChange: (value: number) => void;
}

const ParamSlider: React.FC<ParamSliderProps> = ({
  label,
  value,
  min,
  max,
  step,
  integer = false,
  onChange,
}) => (
  <div>
    <div className="flex items-center justify-between text-xs mb-1">
      <span className="text-[var(--color-muted-foreground)]">{label}</span>
      <span className="font-mono-tech font-semibold text-[var(--color-foreground)]">
        {integer ? value : value.toFixed(2)}
      </span>
    </div>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(Number(e.target.value))}
      className="w-full accent-emerald-500 cursor-pointer"
    />
  </div>
);
