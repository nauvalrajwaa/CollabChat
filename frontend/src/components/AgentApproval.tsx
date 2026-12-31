import React, { useEffect, useState } from "react";
import type { AgentCall, AgentDecision } from "../types/api";
import { decideAgentCall } from "../lib/api";
import { errorText } from "../lib/format";
import { Button, Modal } from "./ui";

/** Asks the user about one request of an agent. Closing it leaves the request waiting. */
export const AgentApproval: React.FC<{
  call: AgentCall;
  /** Requests behind this one. */
  others: number;
  onDecided: (call: AgentCall) => void;
  onLater: () => void;
}> = ({ call, others, onDecided, onLater }) => {
  const [busy, setBusy] = useState<AgentDecision | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    // The user is most likely in the agent's window, so this one has to come forward.
    void window.collabChatDesktop?.requestAttention();
  }, []);

  const answer = async (decision: AgentDecision) => {
    setBusy(decision);
    setError(null);
    try {
      onDecided(await decideAgentCall(call.id, decision));
    } catch (err) {
      setError(errorText(err));
      setBusy(null);
    }
  };

  const button = (decision: AgentDecision, label: string, kind?: "primary") => (
    <Button
      kind={kind}
      busy={busy === decision}
      disabled={busy !== null}
      onClick={() => void answer(decision)}
    >
      {label}
    </Button>
  );

  return (
    <Modal
      title={`${call.title}?`}
      onClose={onLater}
      width="max-w-xl"
      footer={
        <>
          <span className="mr-auto text-xs text-dim">{others > 0 && `${others} more waiting`}</span>
          {button("deny", "Deny")}
          {button("allow_session", "Allow until I quit")}
          {button("allow_once", "Allow", "primary")}
        </>
      }
    >
      <div className="space-y-4">
        <p>
          <strong>{call.agent}</strong> asks for this.
          {call.reason && <span className="selectable text-dim"> Its reason: {call.reason}</span>}
        </p>
        {call.facts.length > 0 && (
          <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 rounded-lg border border-line bg-card px-4 py-3">
            {call.facts.map((f) => (
              <React.Fragment key={f.label}>
                <dt className="text-dim">{f.label}</dt>
                <dd className="selectable min-w-0 break-words">{f.value}</dd>
              </React.Fragment>
            ))}
          </dl>
        )}
        {call.detail && (
          <pre
            tabIndex={0}
            aria-label="Code"
            className="selectable max-h-72 overflow-auto rounded-lg border border-line bg-card px-4 py-3 text-xs leading-relaxed"
          >
            {call.detail}
          </pre>
        )}
        {error && <p className="text-bad">{error}</p>}
      </div>
    </Modal>
  );
};
