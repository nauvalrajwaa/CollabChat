import { useEffect, useState } from "react";
import type { GpuTier, ModelPlan, PlanOption, PlanPick, PlanPurpose } from "../types/api";
import { getModelPlan, type PlanQuery } from "./api";

export const PURPOSES: { value: PlanPurpose; label: string; hint: string }[] = [
  { value: "chat", label: "Chat", hint: "16K of context, enough for everyday questions" },
  { value: "agents", label: "Agents", hint: "64K of context, because agents send their tools and files every time" },
  { value: "documents", label: "Long documents", hint: "128K of context, about 300 pages" },
];

/** Tokens each purpose needs; mirrors the backend's plan. */
export const PURPOSE_CONTEXT: Record<PlanPurpose, number> = {
  chat: 16384,
  agents: 65536,
  documents: 131072,
};

const STEPS = [2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024].map((k) => k * 1024);

export const formatContext = (tokens: number): string =>
  tokens >= 1024 * 1024 ? `${Math.round(tokens / 1024 / 1024)}M` : `${Math.round(tokens / 1024)}K`;

/** Usual lengths up to `longest`, plus the model's own limit where that is another number. */
export function contextChoices(longest: number, modelLimit: number | null): number[] {
  const steps = STEPS.filter((s) => s <= longest);
  return modelLimit !== null && modelLimit <= longest && !steps.includes(modelLimit)
    ? [...steps, modelLimit].sort((a, b) => a - b)
    : steps;
}

/** The cache precision to plan with; vLLM has only one. */
export const cacheKind = (option: PlanOption, wanted = "q8_0"): string =>
  wanted in option.token_bytes ? wanted : Object.keys(option.token_bytes)[0];

/** Longest context on a GPU, or 0 when the model itself does not fit. */
export const longestContext = (option: PlanOption, gpu: GpuTier, kv?: string): number =>
  option.gpus[gpu]?.max_context[cacheKind(option, kv)] ?? 0;

export function memoryNeedGb(option: PlanOption, context: number, kv?: string): number {
  const kind = cacheKind(option, kv);
  return (option.fixed_bytes[kind] + option.token_bytes[kind] * context) / 1024 ** 3;
}

export const pickFor = (plan: ModelPlan | null, purpose: PlanPurpose): PlanPick | null =>
  plan?.picks.find((p) => p.purpose === purpose) ?? null;

/** Loads the plan of a model; null while loading or when there is none. */
export function useModelPlan(query: PlanQuery | null): { plan: ModelPlan | null; failed: boolean } {
  const [state, setState] = useState<{ key: string; plan: ModelPlan | null }>({ key: "", plan: null });
  const key = query ? JSON.stringify(query) : "";
  useEffect(() => {
    if (!key) return;
    let stale = false;
    getModelPlan(JSON.parse(key) as PlanQuery)
      .then((plan) => !stale && setState({ key, plan }))
      .catch((err: unknown) => {
        console.warn("No plan for this model:", err);
        if (!stale) setState({ key, plan: null });
      });
    return () => {
      stale = true;
    };
  }, [key]);
  // The plan of the previous model must not show up for this one.
  const current = state.key === key;
  return { plan: current ? state.plan : null, failed: current && key !== "" && state.plan === null };
}
