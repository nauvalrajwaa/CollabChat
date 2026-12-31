import React, { useCallback, useEffect, useState } from "react";
import type { AgentCall, AgentClient, AgentPermission, AgentSetup } from "../types/api";
import { cancelAgentCall, getAgentSetup, setAgentClient, updateSettings } from "../lib/api";
import { formatRelativeTime, type Tone } from "../lib/format";
import type { AppState } from "../lib/useAppState";
import { Badge, Button, CopyButton, Empty, PageHeader, Row, Section, Segmented, useFeedback } from "../components/ui";

const PERMISSIONS: { id: AgentPermission; label: string; help: string }[] = [
  { id: "start_vm", label: "Start VMs", help: "Uses compute units until the VM stops." },
  { id: "run_code", label: "Run code and terminal commands", help: "On the VM only, never on this Mac." },
  { id: "transfer_files", label: "Copy files", help: "Between this Mac and the VM. Hidden files are always refused." },
  { id: "load_model", label: "Load models", help: "Replaces the loaded model, and may start a VM." },
  { id: "connect_drive", label: "Connect Google Drive", help: "Google asks you in the browser as well." },
  { id: "stop_vm", label: "Stop VMs", help: "Deletes the files on the VM. Google Drive is kept." },
];

const STATUS: Record<AgentCall["status"], { text: string; tone: Tone }> = {
  waiting_approval: { text: "Needs your answer", tone: "warn" },
  running: { text: "Running", tone: "accent" },
  done: { text: "Done", tone: "ok" },
  denied: { text: "Not allowed", tone: "neutral" },
  failed: { text: "Failed", tone: "bad" },
  cancelled: { text: "Cancelled", tone: "neutral" },
};

const CLIENT_HELP: Record<AgentClient["state"], string> = {
  connected: "Connected",
  outdated: "Connected to another copy of CollabChat",
  not_connected: "Not connected",
};

/** Starts Claude Code with the loaded model, for this one run only. */
function claudeCodeCommand(server: string, model: string, context: number): string {
  // Other names than the user's own models, so every tier has to point at this one.
  const tiers = ["OPUS", "SONNET", "HAIKU"].map((t) => `ANTHROPIC_DEFAULT_${t}_MODEL='${model}'`);
  return [
    // Claude Code adds /v1 itself.
    `ANTHROPIC_BASE_URL=${server.replace(/\/v1$/, "")}`,
    "ANTHROPIC_AUTH_TOKEN=not-needed",
    ...tiers,
    // It cannot look these up for a model that it does not know.
    `CLAUDE_CODE_MAX_CONTEXT_TOKENS=${context}`,
    `CLAUDE_CODE_MAX_OUTPUT_TOKENS=${Math.min(8192, Math.floor(context / 4))}`,
    // This line changes with every session, which would keep the engine from reusing its cache.
    "CLAUDE_CODE_ATTRIBUTION_HEADER=0",
    "claude",
    `--model '${model}'`,
  ].join(" ");
}

const MIN_AGENT_CONTEXT = 32768;

export const AgentsView: React.FC<{ app: AppState; onReview: (call: AgentCall) => void }> = ({
  app,
  onReview,
}) => {
  const { attempt, notify } = useFeedback();
  const [setup, setSetup] = useState<AgentSetup | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [open, setOpen] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    const next = await attempt(getAgentSetup);
    if (next) setSetup(next);
  }, [attempt]);
  useEffect(() => {
    void refresh();
  }, [refresh]);

  const change = async (client: AgentClient, connect: boolean) => {
    setBusy(client.id);
    const next = await attempt(() => setAgentClient(client.id, connect));
    if (next) {
      notify(`Restart ${client.name} to ${connect ? "use" : "remove"} CollabChat there.`, "ok");
      await refresh();
    }
    setBusy(null);
  };

  const allowed = app.settings?.agent_permissions ?? {};
  const setPermission = async (id: AgentPermission, value: "ask" | "allow") => {
    const saved = await attempt(() => updateSettings({ agent_permissions: { ...allowed, [id]: value } }));
    if (saved) app.setSettings(saved);
  };

  const server = app.server?.base_url ?? "http://127.0.0.1:1234/v1";
  const loaded = app.engine?.state === "running" && !app.engine.creates_images ? app.engine : null;

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-4xl space-y-6 p-6">
        <PageHeader
          title="Agents"
          subtitle="Let AI apps on this Mac use your Colab GPUs. They ask you here first."
        />

        <Section title="Apps">
          {setup?.clients.map((c) => (
            <Row
              key={c.id}
              label={c.name}
              help={c.problem ?? (c.installed ? CLIENT_HELP[c.state] : "Not installed on this Mac")}
            >
              {c.state !== "not_connected" && (
                <Button busy={busy === c.id} onClick={() => void change(c, false)}>
                  Disconnect
                </Button>
              )}
              {c.state !== "connected" && (
                <Button
                  kind="primary"
                  busy={busy === c.id}
                  disabled={!c.installed || Boolean(c.problem)}
                  onClick={() => void change(c, true)}
                >
                  {c.state === "outdated" ? "Use this copy" : "Connect"}
                </Button>
              )}
            </Row>
          ))}
          {setup && (
            <Row label="Claude Code" help="Run this command once in a terminal.">
              <CopyButton text={setup.claude_code_command} label="Copy command" />
            </Row>
          )}
          {setup && (
            <Row label="Any other app" help="Add this to its MCP servers.">
              <CopyButton text={setup.config_json} label="Copy configuration" />
            </Row>
          )}
        </Section>

        <Section title="Permissions">
          {PERMISSIONS.map((p) => (
            <Row key={p.id} label={p.label} help={p.help}>
              <Segmented
                label={p.label}
                value={allowed[p.id] ?? "ask"}
                options={[
                  { value: "ask", label: "Ask me" },
                  { value: "allow", label: "Always allow" },
                ]}
                onChange={(value) => void setPermission(p.id, value)}
              />
            </Row>
          ))}
        </Section>

        <Section title="Requests">
          {app.agentCalls.length === 0 ? (
            <Empty title="No requests yet">
              <p className="text-dim">Connect an app, then ask it to do something on Colab.</p>
            </Empty>
          ) : (
            app.agentCalls.map((call) => (
              <div key={call.id}>
                <Row
                  label={call.title}
                  help={`${call.agent}, ${formatRelativeTime(call.created_at)}${call.reason ? `. ${call.reason}` : ""}`}
                >
                  <Badge tone={STATUS[call.status].tone}>{STATUS[call.status].text}</Badge>
                  {call.status === "waiting_approval" && (
                    <Button kind="primary" onClick={() => onReview(call)}>
                      Review
                    </Button>
                  )}
                  {call.status === "running" && (
                    <Button onClick={() => void attempt(() => cancelAgentCall(call.id))}>Stop</Button>
                  )}
                  <Button
                    kind="ghost"
                    aria-expanded={open === call.id}
                    onClick={() => setOpen(open === call.id ? null : call.id)}
                  >
                    {open === call.id ? "Hide" : "Details"}
                  </Button>
                </Row>
                {open === call.id && (
                  <pre className="selectable max-h-72 overflow-auto whitespace-pre-wrap break-words px-4 pb-3 text-xs leading-relaxed text-dim">
                    {[call.facts.map((f) => `${f.label}: ${f.value}`).join("\n"), call.detail, call.output, call.result]
                      .filter(Boolean)
                      .join("\n\n")}
                  </pre>
                )}
              </div>
            ))
          )}
        </Section>

        <Section title="Use your Colab model as the agent">
          <Row
            label="OpenAI-compatible apps"
            help="Cline, OpenCode, Continue and others. The app provides the tools and the terminal; the model decides when to use them."
          >
            <code className="selectable">{server}</code>
            <CopyButton text={server} label="Copy address" />
          </Row>
          <Row
            label="Claude Code"
            help={
              !loaded
                ? "Load a model with the Agents setup first."
                : loaded.context_length < MIN_AGENT_CONTEXT
                  ? "The loaded model has less than 32K of context, which Claude Code needs. Load it again with the Agents setup."
                  : `Starts Claude Code with ${loaded.model_name}, for that one run.`
            }
          >
            {loaded?.model_name && loaded.context_length >= MIN_AGENT_CONTEXT && (
              <CopyButton
                text={claudeCodeCommand(server, loaded.model_name, loaded.context_length)}
                label="Copy command"
              />
            )}
          </Row>
        </Section>
      </div>
    </div>
  );
};
