import type { VramFitLevel } from "../types/api";

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || Number.isNaN(bytes) || bytes <= 0) {
    return "0 B";
  }
  const units = ["B", "KB", "MB", "GB", "TB"];
  let val = bytes;
  let idx = 0;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx += 1;
  }
  const decimals = idx >= 3 ? 2 : idx >= 1 ? 1 : 0;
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

export function formatCu(cu: number | null | undefined, showUnit = true): string {
  if (cu === null || cu === undefined || Number.isNaN(cu)) {
    return showUnit ? "0.00 CU" : "0.00";
  }
  return showUnit ? `${cu.toFixed(2)} CU` : cu.toFixed(2);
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

export function getFitBadgeStyle(fit: VramFitLevel): {
  label: string;
  shortLabel: string;
  className: string;
  barClass: string;
} {
  switch (fit) {
    case "full_gpu":
      return {
        label: "Full GPU Offload",
        shortLabel: "Full GPU",
        className:
          "bg-emerald-500/15 text-emerald-400 border border-emerald-500/35",
        barClass: "bg-emerald-500",
      };
    case "tight_fit":
      return {
        label: "Tight Fit",
        shortLabel: "Tight Fit",
        className: "bg-amber-500/15 text-amber-400 border border-amber-500/35",
        barClass: "bg-amber-500",
      };
    case "partial_offload":
      return {
        label: "Partial Offload",
        shortLabel: "Partial",
        className:
          "bg-orange-500/15 text-orange-400 border border-orange-500/35",
        barClass: "bg-orange-500",
      };
    case "too_large":
    default:
      return {
        label: "Too Large",
        shortLabel: "Too Large",
        className: "bg-rose-500/15 text-rose-400 border border-rose-500/35",
        barClass: "bg-rose-500",
      };
  }
}
