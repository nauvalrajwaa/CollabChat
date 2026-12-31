import React, { useEffect, useState } from "react";
import type { Provider, ProviderModel } from "../types/api";
import { getProviderModels } from "../lib/api";
import { errorText } from "../lib/format";
import { Button, Empty, Input, Modal } from "./ui";

const INPUT_NAMES = { image: "images", audio: "audio", video: "video" };

function abilities(model: ProviderModel): string {
  if (model.creates_images) return "Creates images";
  return model.inputs.length > 0 ? `Text, ${model.inputs.map((i) => INPUT_NAMES[i]).join(", ")}` : "Text";
}

type Listing = { models: ProviderModel[] } | { error: string };

/** Picks a model of a provider that the user added with an API key. */
export const OnlineModels: React.FC<{
  providers: Provider[];
  current: { providerId: string; modelId: string } | null;
  tabs: React.ReactNode;
  onChoose: (providerId: string, model: ProviderModel) => void;
  onOpenSettings: () => void;
  onClose: () => void;
}> = ({ providers, current, tabs, onChoose, onOpenSettings, onClose }) => {
  const [query, setQuery] = useState("");
  const [listings, setListings] = useState<Record<string, Listing>>({});

  useEffect(() => {
    let stale = false;
    for (const { id } of providers) {
      getProviderModels(id)
        .then((models): Listing => ({ models }))
        .catch((err: unknown): Listing => ({ error: errorText(err) }))
        .then((listing) => {
          if (!stale) setListings((prev) => ({ ...prev, [id]: listing }));
        });
    }
    return () => {
      stale = true;
    };
  }, [providers]);

  const words = query.trim().toLowerCase().split(/\s+/);
  const matches = (m: ProviderModel) => {
    const text = `${m.name} ${m.id}`.toLowerCase();
    return words.every((w) => text.includes(w));
  };

  return (
    <Modal title="Choose a model" onClose={onClose} width="max-w-xl">
      <div className="space-y-4">
        {tabs}
        {providers.length === 0 ? (
          <Empty title="No API key added yet">
            <p className="text-dim">
              Add a key from OpenAI, Anthropic, Google Gemini, OpenRouter or another provider. These models run at the
              provider and need no Colab GPU.
            </p>
            <Button kind="primary" onClick={onOpenSettings}>
              Add an API key
            </Button>
          </Empty>
        ) : (
          <>
            <Input
              type="search"
              autoFocus
              aria-label="Search online models"
              placeholder="Search models"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            <div className="h-80 space-y-4 overflow-y-auto">
              {providers.map((provider) => {
                const listing = listings[provider.id];
                const shown = listing && "models" in listing ? listing.models.filter(matches) : [];
                return (
                  <section key={provider.id}>
                    <h3 className="mb-1 text-xs font-medium text-dim">{provider.name}</h3>
                    {!listing && <p className="text-dim">Loading models</p>}
                    {listing && "error" in listing && <p className="text-bad">{listing.error}</p>}
                    {listing && "models" in listing && shown.length === 0 && (
                      <p className="text-dim">No matching models</p>
                    )}
                    {shown.map((m) => {
                      const selected = current?.providerId === provider.id && current.modelId === m.id;
                      return (
                        <button
                          key={m.id}
                          type="button"
                          aria-current={selected}
                          title={m.id}
                          onClick={() => onChoose(provider.id, m)}
                          className={`flex w-full items-center justify-between gap-4 rounded-md px-3 py-1.5 text-left ${selected ? "bg-accent text-on-accent" : "hover:bg-hover"}`}
                        >
                          <span className="truncate">{m.name}</span>
                          <span className="shrink-0 text-xs opacity-80">{abilities(m)}</span>
                        </button>
                      );
                    })}
                  </section>
                );
              })}
            </div>
            <p className="text-xs text-dim">
              Messages and files go to the provider, which charges your account there.
            </p>
          </>
        )}
      </div>
    </Modal>
  );
};
