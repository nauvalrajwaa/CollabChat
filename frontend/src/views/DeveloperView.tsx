import React, { useEffect, useState } from "react";
import {
  Check,
  Copy,
  Loader2,
  Play,
  Square,
  Terminal,
  Trash2,
} from "lucide-react";
import type { ApiRequestLog, OpenAIServerStatus } from "../types/api";
import {
  clearOpenAIServerLogs,
  startOpenAIServer,
  stopOpenAIServer,
} from "../lib/api";
import { formatDuration, formatRelativeTime } from "../lib/format";

interface DeveloperViewProps {
  serverStatus: OpenAIServerStatus | null;
  requestLogs: ApiRequestLog[];
  onRefresh: () => Promise<void>;
}

type SnippetTab = "curl" | "python" | "cursor" | "langchain";

export const DeveloperView: React.FC<DeveloperViewProps> = ({
  serverStatus,
  requestLogs,
  onRefresh,
}) => {
  const [host, setHost] = useState(serverStatus?.host ?? "127.0.0.1");
  const [port, setPort] = useState(serverStatus?.port ?? 1234);
  const [corsEnabled, setCorsEnabled] = useState(
    serverStatus?.cors_enabled ?? true
  );
  const [toggling, setToggling] = useState(false);
  const [snippetTab, setSnippetTab] = useState<SnippetTab>("curl");
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (serverStatus) {
      setHost(serverStatus.host);
      setPort(serverStatus.port);
      setCorsEnabled(serverStatus.cors_enabled);
    }
  }, [serverStatus]);

  const baseUrl = serverStatus?.base_url ?? `http://${host}:${port}/v1`;
  const activeModel = serverStatus?.active_model ?? "colab-loaded-model";

  const snippets: Record<SnippetTab, string> = {
    curl: `curl ${baseUrl}/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${activeModel}",
    "messages": [
      {"role": "system", "content": "You are a helpful coding assistant."},
      {"role": "user", "content": "Write a quicksort in Rust."}
    ],
    "temperature": 0.7,
    "stream": true
  }'`,
    python: `from openai import OpenAI

client = OpenAI(
    base_url="${baseUrl}",
    api_key="collabchat-local",
)

stream = client.chat.completions.create(
    model="${activeModel}",
    messages=[{"role": "user", "content": "Explain CUDA tensor cores concisely."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)`,
    cursor: `// Cursor / Cline / OpenCode Custom OpenAI Provider
{
  "provider": "openai-compatible",
  "baseURL": "${baseUrl}",
  "apiKey": "collabchat-local",
  "model": "${activeModel}"
}`,
    langchain: `from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    base_url="${baseUrl}",
    api_key="collabchat-local",
    model="${activeModel}",
    temperature=0.3,
)
print(llm.invoke("Summarize the benefits of Unsloth Dynamic 2.0 GGUF.").content)`,
  };

  const handleToggleServer = async () => {
    setToggling(true);
    setError(null);
    try {
      if (serverStatus?.running) {
        await stopOpenAIServer();
      } else {
        await startOpenAIServer({ host, port, cors_enabled: corsEnabled });
      }
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setToggling(false);
    }
  };

  const handleCopySnippet = async () => {
    await navigator.clipboard.writeText(snippets[snippetTab]);
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };

  return (
    <div className="h-full overflow-y-auto p-5 space-y-5">
      <div>
        <h1 className="text-lg font-semibold flex items-center gap-2 text-[var(--color-foreground)]">
          <Terminal className="w-5 h-5 text-emerald-400" />
          Developer · OpenAI-Compatible Local Server
        </h1>
        <p className="text-xs text-[var(--color-muted-foreground)] mt-0.5">
          Expose your Colab-hosted LLM locally on <span className="font-mono-tech">{baseUrl}</span> for Cursor, Cline, OpenCode, or Python scripts
        </p>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-300">
          {error}
        </div>
      )}

      {/* Server Control Card */}
      <section
        className="rounded-xl border p-4 space-y-4"
        style={{
          backgroundColor: "var(--color-card)",
          borderColor: serverStatus?.running
            ? "rgba(34, 197, 94, 0.45)"
            : "var(--color-border)",
        }}
      >
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2.5">
              <span
                className={`w-2.5 h-2.5 rounded-full ${
                  serverStatus?.running
                    ? "bg-emerald-400 shadow-[0_0_8px_rgba(34,197,94,0.8)]"
                    : "bg-slate-500"
                }`}
              />
              <span className="text-sm font-semibold text-[var(--color-foreground)]">
                Local OpenAI Server is {serverStatus?.running ? "Running" : "Stopped"}
              </span>
              <span
                className={`px-2 py-0.5 rounded-full text-[10px] font-mono-tech ${
                  serverStatus?.tunnel_ready
                    ? "bg-emerald-500/15 text-emerald-400"
                    : "bg-amber-500/15 text-amber-300"
                }`}
              >
                {serverStatus?.tunnel_ready ? "Tunnel Ready" : "Waiting for Loaded Model"}
              </span>
            </div>
            <div className="text-xs font-mono-tech text-[var(--color-muted-foreground)]">
              Endpoint: <span className="text-[var(--color-foreground)]">{baseUrl}</span> · Model:{" "}
              <span className="text-emerald-400">{activeModel}</span> · Requests:{" "}
              {serverStatus?.request_count ?? 0}
            </div>
          </div>

          <button
            type="button"
            onClick={() => void handleToggleServer()}
            disabled={toggling}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold transition-colors cursor-pointer ${
              serverStatus?.running
                ? "bg-rose-500/15 text-rose-400 border border-rose-500/40 hover:bg-rose-500/25"
                : "bg-emerald-500 text-slate-950 hover:bg-emerald-400"
            }`}
          >
            {toggling ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : serverStatus?.running ? (
              <Square className="w-3.5 h-3.5 fill-current" />
            ) : (
              <Play className="w-3.5 h-3.5 fill-current" />
            )}
            {serverStatus?.running ? "Stop Server" : "Start Server"}
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-2 border-t border-[var(--color-border)]/60">
          <div>
            <label className="block text-[11px] font-medium text-[var(--color-muted-foreground)] mb-1">
              Bind Host
            </label>
            <input
              type="text"
              value={host}
              disabled={serverStatus?.running}
              onChange={(e) => setHost(e.target.value)}
              className="w-full px-3 py-1.5 rounded-lg border text-xs font-mono-tech disabled:opacity-60"
              style={{
                backgroundColor: "var(--color-background)",
                borderColor: "var(--color-border)",
                color: "var(--color-foreground)",
              }}
            />
          </div>
          <div>
            <label className="block text-[11px] font-medium text-[var(--color-muted-foreground)] mb-1">
              Port
            </label>
            <input
              type="number"
              value={port}
              disabled={serverStatus?.running}
              onChange={(e) => setPort(Number(e.target.value))}
              className="w-full px-3 py-1.5 rounded-lg border text-xs font-mono-tech disabled:opacity-60"
              style={{
                backgroundColor: "var(--color-background)",
                borderColor: "var(--color-border)",
                color: "var(--color-foreground)",
              }}
            />
          </div>
          <div className="flex items-end pb-1.5">
            <label className="flex items-center gap-2 text-xs text-[var(--color-foreground)] cursor-pointer">
              <input
                type="checkbox"
                checked={corsEnabled}
                disabled={serverStatus?.running}
                onChange={(e) => setCorsEnabled(e.target.checked)}
                className="accent-emerald-500"
              />
              Enable CORS (*) for Browser Tools
            </label>
          </div>
        </div>
      </section>

      {/* Integration Snippets */}
      <section
        className="rounded-xl border overflow-hidden"
        style={{
          backgroundColor: "var(--color-card)",
          borderColor: "var(--color-border)",
        }}
      >
        <div
          className="px-4 py-2.5 border-b flex flex-wrap items-center justify-between gap-2"
          style={{ borderColor: "var(--color-border)" }}
        >
          <div className="flex items-center gap-1.5">
            {(
              [
                ["curl", "cURL"],
                ["python", "Python (OpenAI SDK)"],
                ["cursor", "Cursor / Cline / OpenCode"],
                ["langchain", "LangChain"],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setSnippetTab(id)}
                className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors cursor-pointer ${
                  snippetTab === id
                    ? "bg-emerald-500/15 text-emerald-400"
                    : "text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)]"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => void handleCopySnippet()}
            className="flex items-center gap-1.5 px-2.5 py-1 rounded-md border border-[var(--color-border)] text-xs hover:bg-[var(--color-muted)] cursor-pointer"
          >
            {copied ? (
              <>
                <Check className="w-3.5 h-3.5 text-emerald-400" />
                <span className="text-emerald-400">Copied</span>
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" />
                <span>Copy</span>
              </>
            )}
          </button>
        </div>
        <pre
          className="p-4 text-xs font-mono-tech overflow-x-auto leading-relaxed"
          style={{ backgroundColor: "var(--hljs-bg)" }}
        >
          <code>{snippets[snippetTab]}</code>
        </pre>
      </section>

      {/* Live API Request Inspector */}
      <section
        className="rounded-xl border overflow-hidden"
        style={{
          backgroundColor: "var(--color-card)",
          borderColor: "var(--color-border)",
        }}
      >
        <div
          className="px-4 py-3 border-b flex items-center justify-between"
          style={{ borderColor: "var(--color-border)" }}
        >
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-muted-foreground)]">
            Live API Request / Response Inspector ({requestLogs.length})
          </span>
          <button
            type="button"
            onClick={() => void clearOpenAIServerLogs().then(onRefresh)}
            className="flex items-center gap-1 text-xs text-[var(--color-muted-foreground)] hover:text-rose-400 cursor-pointer"
          >
            <Trash2 className="w-3.5 h-3.5" />
            Clear Logs
          </button>
        </div>

        {requestLogs.length === 0 ? (
          <div className="p-6 text-center text-xs text-[var(--color-muted-foreground)]">
            No API requests captured yet. Send a request to {baseUrl}/chat/completions.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs font-mono-tech">
              <thead>
                <tr
                  className="border-b text-[11px] uppercase tracking-wider text-[var(--color-muted-foreground)] font-sans"
                  style={{
                    borderColor: "var(--color-border)",
                    backgroundColor: "var(--color-surface-elevated)",
                  }}
                >
                  <th className="py-2 px-3">Time</th>
                  <th className="py-2 px-3">Method / Path</th>
                  <th className="py-2 px-3">Model</th>
                  <th className="py-2 px-3">Status</th>
                  <th className="py-2 px-3">Duration</th>
                  <th className="py-2 px-3">Tokens</th>
                  <th className="py-2 px-3">Speed</th>
                  <th className="py-2 px-3">Mode</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--color-border)]/60">
                {requestLogs.map((log) => (
                  <tr key={log.id} className="hover:bg-[var(--color-muted)]/30">
                    <td className="py-2 px-3 text-[var(--color-muted-foreground)]">
                      {formatRelativeTime(log.timestamp)}
                    </td>
                    <td className="py-2 px-3">
                      <span className="text-emerald-400 mr-1.5">{log.method}</span>
                      <span>{log.path}</span>
                    </td>
                    <td className="py-2 px-3 truncate max-w-[160px]">
                      {log.model ?? "—"}
                    </td>
                    <td className="py-2 px-3">
                      <span
                        className={`px-1.5 py-0.5 rounded text-[10px] ${
                          log.status_code < 300
                            ? "bg-emerald-500/15 text-emerald-400"
                            : "bg-rose-500/15 text-rose-400"
                        }`}
                      >
                        {log.status_code}
                      </span>
                    </td>
                    <td className="py-2 px-3">{formatDuration(log.duration_ms)}</td>
                    <td className="py-2 px-3 text-[var(--color-muted-foreground)]">
                      {log.prompt_tokens ?? "—"} / {log.completion_tokens ?? "—"}
                    </td>
                    <td className="py-2 px-3 text-emerald-400">
                      {log.tok_per_sec !== null ? `${log.tok_per_sec.toFixed(1)} tok/s` : "—"}
                    </td>
                    <td className="py-2 px-3">
                      {log.stream ? "SSE" : "JSON"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
};
