import React, { useState } from "react";
import { ChevronRight, Globe, Loader2 } from "lucide-react";
import type { ToolStep } from "../types/api";
import { openExternal } from "../lib/format";

function describe(step: ToolStep): string {
  if (step.tool === "web_search") {
    if (step.running) return `Searching for "${step.input}"`;
    const found = step.error ? ", which failed" : step.sources.length === 0 ? ", nothing found" : "";
    return `Searched for "${step.input}"${found}`;
  }
  if (step.tool === "open_page") {
    const title = step.sources[0]?.title || step.input;
    return `${step.running ? "Reading" : step.error ? "Could not read" : "Read"} ${title}`;
  }
  return step.error ?? step.tool;
}

const StepRow: React.FC<{ step: ToolStep }> = ({ step }) => {
  const [open, setOpen] = useState(false);
  const known = step.tool === "web_search" || step.tool === "open_page";
  const detail = known ? step.error : null;
  const hasMore = step.sources.length > 0 || detail !== null;
  return (
    <div>
      <button
        type="button"
        aria-expanded={hasMore ? open : undefined}
        disabled={!hasMore}
        onClick={() => setOpen(!open)}
        className="flex max-w-full items-center gap-1.5 text-left text-dim enabled:hover:text-fg"
      >
        {step.running ? (
          <Loader2 className="size-3.5 shrink-0 animate-spin" />
        ) : (
          <Globe className="size-3.5 shrink-0" />
        )}
        <span className="truncate">{describe(step)}</span>
        {hasMore && (
          <ChevronRight className={`size-3.5 shrink-0 transition-transform ${open ? "rotate-90" : ""}`} />
        )}
      </button>
      {open && (
        <ul className="mb-1 ml-1.5 mt-1 space-y-0.5 border-l-2 border-line-strong pl-3.5">
          {detail && <li className="text-warn">{detail}</li>}
          {step.sources.map((source) => (
            <li key={source.url} className="truncate">
              <button
                type="button"
                title={source.url}
                onClick={() => void openExternal(source.url)}
                className="text-link hover:underline"
              >
                {source.title || source.url}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
};

/** What the model looked up before it answered. */
export const WebSteps: React.FC<{ steps: ToolStep[] }> = ({ steps }) =>
  steps.length > 0 ? (
    <div className="mb-2.5 space-y-1 text-[13px]">
      {steps.map((step, i) => (
        <StepRow key={i} step={step} />
      ))}
    </div>
  ) : null;
