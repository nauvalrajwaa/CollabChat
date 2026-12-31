import { useMemo, useState } from "react";
import type { AttachmentKind, EngineType, MediaKind, Provider, ProviderModel } from "../types/api";
import type { AppState } from "./useAppState";

const STORAGE_KEY = "collabchat.onlineModel";

/** The model that answers in the chat, on a Colab GPU or at an online provider. */
export interface ActiveModel {
  name: string;
  /** The GPU or the provider, for display. */
  place: string;
  ready: boolean;
  inputs: MediaKind[];
  createsImages: boolean;
  /** Set for a model that belongs to an image model but creates no images. */
  imageNote: string | null;
  engine: EngineType | null;
  provider: Provider | null;
  /** The provider's id for the model; null on a GPU. */
  providerModelId: string | null;
}

interface OnlineChoice {
  providerId: string;
  model: ProviderModel;
}

function loadChoice(): OnlineChoice | null {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "null") as OnlineChoice | null;
    return saved?.providerId && saved.model?.id && Array.isArray(saved.model.inputs) ? saved : null;
  } catch {
    return null;
  }
}

/** Remembers an online model across restarts; without one, the model on the GPU is active. */
export function useActiveModel(app: AppState): {
  active: ActiveModel;
  chooseOnline: (choice: OnlineChoice | null) => void;
} {
  const [choice, setChoice] = useState(loadChoice);
  const { engine, providers } = app;

  const active = useMemo<ActiveModel>(() => {
    // Gone once its provider is removed.
    const provider = choice ? providers?.find((p) => p.id === choice.providerId) : undefined;
    if (choice && provider) {
      return {
        name: choice.model.name,
        place: provider.name,
        ready: app.connected,
        inputs: choice.model.inputs,
        createsImages: choice.model.creates_images,
        imageNote: null,
        engine: null,
        provider,
        providerModelId: choice.model.id,
      };
    }
    return {
      name: engine?.model_name ?? "the model",
      place: engine?.gpu ?? "",
      ready: engine?.state === "running" && engine.tunnel_connected,
      inputs: engine?.inputs ?? [],
      createsImages: engine?.creates_images ?? false,
      imageNote: engine?.image_note ?? null,
      engine: engine?.engine ?? null,
      provider: null,
      providerModelId: null,
    };
  }, [app.connected, choice, engine, providers]);

  const chooseOnline = (next: OnlineChoice | null) => {
    setChoice(next);
    if (next) localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    else localStorage.removeItem(STORAGE_KEY);
  };
  return { active, chooseOnline };
}

const KIND_BY_TYPE: [RegExp, AttachmentKind][] = [
  [/^image\//, "image"],
  [/^audio\//, "audio"],
  [/^video\//, "video"],
];

export function kindOfFile(file: File): AttachmentKind {
  return KIND_BY_TYPE.find(([pattern]) => pattern.test(file.type))?.[1] ?? "document";
}

const KIND_NAMES: Record<AttachmentKind, string> = {
  image: "images",
  audio: "audio",
  video: "videos",
  document: "documents",
};

/** Why the model cannot take a file of this kind, or null if it can. */
export function refusal(model: ActiveModel, kind: AttachmentKind): string | null {
  const accepted = kind === "document" ? !model.createsImages : model.inputs.includes(kind);
  return accepted ? null : `${model.name} cannot open ${KIND_NAMES[kind]}. Choose a model that can.`;
}
