import React, { useState } from "react";
import type { DriveConsentPrompt } from "../types/api";
import { errorText, openExternal } from "../lib/format";
import { Button, CopyButton, Modal } from "./ui";

interface DriveConsentModalProps {
  prompt: DriveConsentPrompt;
  onConfirm: (requestId: string) => Promise<void>;
  onCancel: (requestId: string) => Promise<void>;
}

/** Google's own approval page opens in the browser; this dialog waits for the user to finish. */
export const DriveConsentModal: React.FC<DriveConsentModalProps> = ({
  prompt,
  onConfirm,
  onCancel,
}) => {
  const [opened, setOpened] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async (work: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    try {
      await work();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  };

  const completing = busy || prompt.status === "completing";
  return (
    <Modal
      title={prompt.optional ? "Start faster with Google Drive?" : "Allow Colab to use your Google Drive"}
      onClose={() => void run(() => onCancel(prompt.request_id))}
      footer={
        <>
          <Button onClick={() => void run(() => onCancel(prompt.request_id))}>
            {prompt.optional ? "Skip" : "Cancel"}
          </Button>
          <Button
            kind={opened ? "default" : "primary"}
            onClick={() => {
              setOpened(true);
              void run(() => openExternal(prompt.consent_url));
            }}
          >
            {opened ? "Open again" : "Open Google"}
          </Button>
          {opened && (
            <Button
              kind="primary"
              busy={completing}
              onClick={() => void run(() => onConfirm(prompt.request_id))}
            >
              I approved it
            </Button>
          )}
        </>
      }
    >
      <div className="space-y-3">
        <p>
          {prompt.optional
            ? "A new T4 spends about four minutes preparing its GPU code. CollabChat keeps the result in your Drive, so with access to it the next start takes far less time. Your model is loading meanwhile."
            : "Your models are stored in your Drive, so the Colab VM needs access to it."}{" "}
          Google asks for this once for every new VM. After you approve, CollabChat continues by
          itself.
        </p>
        {prompt.expected_email && (
          <p>
            Approve with <strong>{prompt.expected_email}</strong>. Another account will not work.
          </p>
        )}
        <div className="flex items-center gap-1 text-xs text-dim">
          Wrong browser? Copy the link instead
          <CopyButton text={prompt.consent_url} label="Copy link" />
        </div>
        {(error || prompt.status === "failed") && (
          <p className="text-bad">{error ?? prompt.message}</p>
        )}
      </div>
    </Modal>
  );
};
