import React from "react";
import { Check, Loader2 } from "lucide-react";
import type { EngineStatus } from "../types/api";
import { Button, Progress } from "./ui";

const STEPS: { state: EngineStatus["state"]; label: string }[] = [
  { state: "provisioning", label: "Get a GPU from Colab" },
  { state: "mounting_drive", label: "Connect Google Drive" },
  { state: "staging", label: "Prepare the engine and model" },
  { state: "starting", label: "Load into GPU memory" },
];

/** What a model load is doing right now, step by step. */
export const LoadProgress: React.FC<{ engine: EngineStatus; onCancel: () => void }> = ({
  engine,
  onCancel,
}) => {
  // Models streamed from Hugging Face never touch Drive.
  const steps = STEPS.filter(
    (s) =>
      s.state !== "mounting_drive" ||
      engine.state === "mounting_drive" ||
      engine.model_path?.startsWith("/content/drive")
  );
  const current = steps.findIndex((s) => s.state === engine.state);

  return (
    <div className="mx-auto w-full max-w-md space-y-5">
      <div>
        <h1 className="text-lg font-semibold">Loading {engine.model_name}</h1>
        <p className="text-dim">
          On {engine.gpu}. Usually a few minutes: a new VM starts empty each time.
        </p>
      </div>
      <ol className="space-y-3">
        {steps.map((step, i) => (
          <li key={step.state} className="flex gap-3">
            <span className="flex size-5 shrink-0 items-center justify-center">
              {i < current ? (
                <Check className="size-4 text-ok" />
              ) : i === current ? (
                <Loader2 className="size-4 animate-spin text-link" />
              ) : (
                <span className="size-1.5 rounded-full bg-line-strong" />
              )}
            </span>
            <div className="min-w-0 flex-1">
              <div className={i > current ? "text-dim" : "font-medium"}>{step.label}</div>
              {i === current && (
                <div className="mt-1.5 space-y-1.5">
                  <div className="flex justify-between text-xs tabular-nums text-dim">
                    <span>{engine.progress_message}</span>
                    {engine.progress_pct !== null && <span>{Math.round(engine.progress_pct)}%</span>}
                  </div>
                  <Progress value={engine.progress_pct} label={step.label} />
                </div>
              )}
            </div>
          </li>
        ))}
      </ol>
      <Button onClick={onCancel}>Cancel</Button>
    </div>
  );
};
