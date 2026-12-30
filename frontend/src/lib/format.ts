import type { VramFitLevel } from "../types/api";

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || Number.isNaN(bytes) || bytes <= 0) {
    return "0 B";
  }
  const units = ["B", "KB", "MB", "GB", "TB"];
  let val = bytes;
  let idx = 0;
  while (val >= 1000 && idx < units.length - 1) {
    val /= 1000;
    idx += 1;
  }
  const decimals = idx >= 3 ? 1 : 0;
  return `${val.toFixed(decimals)} ${units[idx]}`;
}

export function formatVram(mb: number | null | undefined): string {
  if (mb === null || mb === undefined || Number.isNaN(mb) || mb <= 0) {
    return "0.0 GB";
  }
  if (mb < 1024) {
    return `${Math.round(mb)} MB`;
  }
  return `${(mb / 1024).toFixed(1)} GB`;
}

export function formatNumber(n: number | null | undefined): string {
  if (n === null || n === undefined || Number.isNaN(n)) {
    return "0";
  }
  if (n >= 1_000_000) {
    return `${(n / 1_000_000).toFixed(1)}M`;
  }
  if (n >= 1_000) {
    return `${(n / 1_000).toFixed(1)}K`;
  }
  return String(n);
}

export function formatDuration(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || Number.isNaN(ms)) {
    return "—";
  }
  if (ms < 1000) {
    return `${Math.round(ms)}ms`;
  }
  const sec = ms / 1000;
  if (sec < 60) {
    return `${sec.toFixed(1)}s`;
  }
  const min = Math.floor(sec / 60);
  const rem = Math.round(sec % 60);
  return `${min}m ${rem}s`;
}

export function formatRelativeTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  const diffSec = Math.round((Date.now() - date.getTime()) / 1000);
  if (diffSec < 0) {
    const abs = Math.abs(diffSec);
    if (abs < 60) return `in ${abs}s`;
    if (abs < 3600) return `in ${Math.round(abs / 60)}m`;
    return `in ${Math.round(abs / 3600)}h`;
  }
  if (diffSec < 10) return "just now";
  if (diffSec < 60) return `${diffSec}s ago`;
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m ago`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h ago`;
  return `${Math.floor(diffSec / 86400)}d ago`;
}

export type Tone = "ok" | "warn" | "bad" | "accent" | "neutral";

export const FIT_LABEL: Record<VramFitLevel, { text: string; tone: Tone; hint: string }> = {
  full_gpu: { text: "Fits", tone: "ok", hint: "Runs fully on the GPU" },
  tight_fit: { text: "Tight", tone: "warn", hint: "Fits, with little room for a longer context" },
  partial_offload: { text: "Partly CPU", tone: "warn", hint: "Part of the model runs on the CPU, so it is slow" },
  too_large: { text: "Too large", tone: "bad", hint: "Needs a bigger GPU or a smaller quantization" },
};

/** VRAM estimate for weights plus KV cache; mirrors the backend's rule of thumb. */
export function estimateFit(
  sizeGb: number,
  vramGb: number,
  contextLength: number,
  kvCacheQuant = "q8_0"
): { fit: VramFitLevel; vramGb: number } {
  const kvFactor = kvCacheQuant === "q4_0" ? 0.55 : kvCacheQuant === "q8_0" ? 0.75 : 1;
  const kv = Math.max(0.8, (contextLength / 8192) * (0.9 + sizeGb * 0.045) * kvFactor);
  const need = sizeGb * 1.08 + kv;
  const ratio = vramGb > 0 ? need / vramGb : Infinity;
  const fit: VramFitLevel =
    ratio <= 0.85 ? "full_gpu" : ratio <= 0.98 ? "tight_fit" : ratio <= 1.45 ? "partial_offload" : "too_large";
  return { fit, vramGb: need };
}

export function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export async function openExternal(url: string): Promise<void> {
  if (window.collabChatDesktop) {
    await window.collabChatDesktop.openExternal(url);
  } else {
    window.open(url, "_blank", "noopener,noreferrer");
  }
}
