import React, { useEffect, useState } from "react";
import { clearOpenAIServerLogs, startOpenAIServer, stopOpenAIServer, updateSettings } from "../lib/api";
import { formatDuration } from "../lib/format";
import type { AppState } from "../lib/useAppState";
import { Button, CopyButton, Empty, Input, PageHeader, Row, Section, Segmented, Toggle, useFeedback } from "../components/ui";

type Sample = "curl" | "python" | "javascript";

const SAMPLES: { value: Sample; label: string }[] = [
  { value: "curl", label: "curl" },
  { value: "python", label: "Python" },
  { value: "javascript", label: "JavaScript" },
];

function sampleCode(kind: Sample, baseUrl: string, model: string): string {
  if (kind === "python") {
    return `from openai import OpenAI

client = OpenAI(base_url="${baseUrl}", api_key="not-needed")
reply = client.chat.completions.create(
    model="${model}",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(reply.choices[0].message.content)`;
  }
  if (kind === "javascript") {
    return `import OpenAI from "openai";

const client = new OpenAI({ baseURL: "${baseUrl}", apiKey: "not-needed" });
const reply = await client.chat.completions.create({
  model: "${model}",
  messages: [{ role: "user", content: "Hello!" }],
});
console.log(reply.choices[0].message.content);`;
  }
  return `curl ${baseUrl}/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{"model": "${model}", "messages": [{"role": "user", "content": "Hello!"}]}'`;
}

export const DeveloperView: React.FC<{ app: AppState }> = ({ app }) => {
  const { server, requests, engine, settings } = app;
  const { attempt } = useFeedback();
  const [busy, setBusy] = useState(false);
  const [sample, setSample] = useState<Sample>("curl");
  const [port, setPort] = useState("1234");
  const savedPort = server?.port;
  useEffect(() => {
    if (savedPort) setPort(String(savedPort));
  }, [savedPort]);

  const portNumber = Number(port);
  const portValid = Number.isInteger(portNumber) && portNumber >= 1024 && portNumber <= 65535;
  const running = server?.running ?? false;
  const code = sampleCode(
    sample,
    server?.base_url ?? "http://127.0.0.1:1234/v1",
    engine?.model_name ?? "your-model"
  );

  const apply = async (on: boolean, cors: boolean) => {
    setBusy(true);
    const next = await attempt(() =>
      on
        ? startOpenAIServer({ host: "127.0.0.1", port: portNumber, cors_enabled: cors })
        : stopOpenAIServer()
    );
    if (next) {
      app.setServer(next);
      const saved = await attempt(() => updateSettings({ openai_auto_start: on, openai_port: next.port }));
      if (saved) app.setSettings(saved);
    }
    setBusy(false);
  };

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-4xl space-y-6 p-6">
        <PageHeader
          title="Developer"
          subtitle="Use the loaded model from your own code and tools through an OpenAI-compatible API."
        />

        <Section title="Local server">
          <Row
            label={running ? "Running" : "Stopped"}
            help={
              running && engine?.state !== "running"
                ? "Requests fail until a model is loaded."
                : settings?.openai_auto_start
                  ? "Starts with CollabChat"
                  : undefined
            }
          >
            <Toggle
              label="Local server"
              checked={running}
              disabled={busy || (!running && !portValid)}
              onChange={(on) => void apply(on, server?.cors_enabled ?? false)}
            />
          </Row>
          <Row label="Address">
            <code className="selectable">{server?.base_url}</code>
            {server && <CopyButton text={server.base_url} label="Copy address" />}
          </Row>
          <Row label="Port" help={portValid ? undefined : "Use a number from 1024 to 65535."}>
            <Input
              aria-label="Port"
              inputMode="numeric"
              value={port}
              onChange={(e) => setPort(e.target.value)}
              className="!w-24 text-right"
            />
            {portNumber !== savedPort && (
              <Button busy={busy} disabled={!portValid} onClick={() => void apply(true, server?.cors_enabled ?? false)}>
                Use
              </Button>
            )}
          </Row>
          <Row
            label="Allow web pages (CORS)"
            help="Needed only for browser apps. While on, any site you visit can send requests to your model."
          >
            <Toggle
              label="Allow web pages"
              checked={server?.cors_enabled ?? false}
              disabled={busy || !running}
              onChange={(on) => void apply(true, on)}
            />
          </Row>
        </Section>

        <Section
          title="Example"
          action={<Segmented label="Language" value={sample} options={SAMPLES} onChange={setSample} />}
        >
          <div className="flex items-start gap-2 p-3 pl-4">
            <pre className="min-w-0 flex-1 overflow-x-auto py-1 text-xs leading-relaxed">{code}</pre>
            <CopyButton text={code} label="Copy example" />
          </div>
        </Section>

        <Section
          title="Requests"
          action={
            <Button
              kind="ghost"
              disabled={requests.length === 0}
              onClick={() => void attempt(clearOpenAIServerLogs).then((ok) => ok && app.clearRequests())}
            >
              Clear
            </Button>
          }
        >
          {requests.length === 0 ? (
            <Empty title="No requests yet" />
          ) : (
            <div className="max-h-96 overflow-y-auto">
              <table className="w-full text-left text-xs tabular-nums">
                <thead className="sticky top-0 bg-card text-dim">
                  <tr className="h-8">
                    <th className="px-4 font-medium">Time</th>
                    <th className="font-medium">Endpoint</th>
                    <th className="font-medium">Status</th>
                    <th className="text-right font-medium">Tokens</th>
                    <th className="text-right font-medium">Speed</th>
                    <th className="px-4 text-right font-medium">Duration</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-line">
                  {requests.map((r) => (
                    <tr key={r.id} className="h-8" title={r.error ?? undefined}>
                      <td className="px-4 text-dim">{new Date(r.timestamp).toLocaleTimeString("en-GB")}</td>
                      <td className="font-mono">{r.path}</td>
                      <td className={r.status_code >= 400 ? "text-bad" : "text-ok"}>{r.status_code}</td>
                      <td className="text-right">{r.completion_tokens ?? ""}</td>
                      <td className="text-right">{r.tok_per_sec ? `${r.tok_per_sec.toFixed(1)}/s` : ""}</td>
                      <td className="px-4 text-right">{formatDuration(r.duration_ms)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Section>
      </div>
    </div>
  );
};
