import React, { useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  ExternalLink,
  HardDrive,
  Loader2,
  X,
} from "lucide-react";
import type { DriveConsentPrompt } from "../types/api";

interface DriveConsentModalProps {
  prompt: DriveConsentPrompt | null;
  onConfirm: (requestId: string) => Promise<void>;
  onCancel: (requestId: string) => Promise<void>;
}

export const DriveConsentModal: React.FC<DriveConsentModalProps> = ({
  prompt,
  onConfirm,
  onCancel,
}) => {
  const [confirming, setConfirming] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [copied, setCopied] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  if (!prompt) return null;

  const openExternalUrl = async () => {
    setLocalError(null);
    if (window.collabChatDesktop?.openExternal) {
      await window.collabChatDesktop.openExternal(prompt.consent_url);
    } else {
      window.open(prompt.consent_url, "_blank", "noopener,noreferrer");
    }
  };

  const handleCopy = async () => {
    await navigator.clipboard.writeText(prompt.consent_url);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleConfirm = async () => {
    setConfirming(true);
    setLocalError(null);
    try {
      await onConfirm(prompt.request_id);
    } catch (err) {
      setLocalError(err instanceof Error ? err.message : String(err));
    } finally {
      setConfirming(false);
    }
  };

  const handleCancel = async () => {
    setCancelling(true);
    try {
      await onCancel(prompt.request_id);
    } finally {
      setCancelling(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/65 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="drive-consent-title"
    >
      <div
        className="w-full max-w-lg rounded-xl border p-6 shadow-2xl transition-all duration-150"
        style={{
          backgroundColor: "var(--color-card)",
          borderColor: "var(--color-border-strong)",
        }}
      >
        <div className="flex items-start justify-between gap-3 mb-4">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-lg bg-emerald-500/15 border border-emerald-500/35 flex items-center justify-center text-emerald-400 shrink-0">
              <HardDrive className="w-5 h-5" />
            </div>
            <div>
              <h2
                id="drive-consent-title"
                className="text-base font-semibold text-[var(--color-foreground)]"
              >
                Authorize Google Drive Mount
              </h2>
              <p className="text-xs font-mono-tech text-[var(--color-muted-foreground)]">
                dfs_ephemeral · session {prompt.session_name} → {prompt.mount_path}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={handleCancel}
            disabled={confirming || cancelling}
            className="p-1.5 rounded-md text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)] hover:bg-[var(--color-muted)] cursor-pointer"
            aria-label="Cancel Drive Mount"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <p className="text-sm text-[var(--color-muted-foreground)] leading-relaxed mb-4">
          Google Colab requires one-time browser authorization for{" "}
          <span className="font-mono-tech text-[var(--color-foreground)]">
            drive.mount(&quot;{prompt.mount_path}&quot;)
          </span>{" "}
          so your VM can read and save models in Google Drive.
        </p>

        {prompt.expected_email && (
          <div className="mb-4 rounded-lg border border-amber-500/35 bg-amber-500/10 px-3.5 py-2.5 flex items-start gap-2.5">
            <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
            <div className="text-xs leading-relaxed">
              <div className="font-semibold text-amber-300">
                Sign in with the exact matching Google account:
              </div>
              <div className="font-mono-tech text-[var(--color-foreground)] mt-0.5">
                {prompt.expected_email}
              </div>
            </div>
          </div>
        )}

        <div className="space-y-3 mb-5">
          <div
            className="rounded-lg border p-3"
            style={{
              backgroundColor: "var(--color-background)",
              borderColor: "var(--color-border)",
            }}
          >
            <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-muted-foreground)] mb-2">
              Step 1 · Approve in Google OAuth
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={openExternalUrl}
                className="flex-1 flex items-center justify-center gap-2 px-3.5 py-2 rounded-lg text-sm font-medium border border-[var(--color-border-strong)] bg-[var(--color-primary)] text-[var(--color-on-primary)] hover:opacity-90 transition-opacity duration-150 cursor-pointer"
              >
                <ExternalLink className="w-4 h-4" />
                Open Google Drive Authorization
              </button>
              <button
                type="button"
                onClick={handleCopy}
                className="px-3 py-2 rounded-lg border border-[var(--color-border)] text-xs font-medium text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)] hover:bg-[var(--color-muted)] transition-colors duration-150 cursor-pointer flex items-center gap-1.5"
                title="Copy authorization URL"
              >
                {copied ? (
                  <Check className="w-3.5 h-3.5 text-emerald-400" />
                ) : (
                  <Copy className="w-3.5 h-3.5" />
                )}
                {copied ? "Copied" : "Copy URL"}
              </button>
            </div>
          </div>

          <div
            className="rounded-lg border p-3"
            style={{
              backgroundColor: "var(--color-background)",
              borderColor: "var(--color-border)",
            }}
          >
            <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-muted-foreground)] mb-2">
              Step 2 · Finalize Mount on Colab VM
            </div>
            <button
              type="button"
              onClick={handleConfirm}
              disabled={confirming || prompt.status === "completing"}
              className="w-full flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg text-sm font-semibold bg-emerald-500 text-slate-950 hover:bg-emerald-400 disabled:opacity-60 transition-colors duration-150 cursor-pointer"
            >
              {confirming || prompt.status === "completing" ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Completing Google Drive Mount...
                </>
              ) : (
                <>
                  <CheckCircle2 className="w-4 h-4" />
                  I Approved in Browser — Complete Mount
                </>
              )}
            </button>
          </div>
        </div>

        {(localError || (prompt.status === "failed" && prompt.message)) && (
          <div className="mb-4 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
            {localError || prompt.message}
          </div>
        )}

        <div className="flex justify-end">
          <button
            type="button"
            onClick={handleCancel}
            disabled={confirming || cancelling}
            className="px-3.5 py-1.5 rounded-lg text-xs font-medium text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)] hover:bg-[var(--color-muted)] transition-colors duration-150 cursor-pointer"
          >
            {cancelling ? "Cancelling..." : "Cancel"}
          </button>
        </div>
      </div>
    </div>
  );
};
