import React, { useEffect, useState } from "react";
import type { Provider, ProviderKind, ProviderPreset } from "../types/api";
import { addProvider, getProviderPresets, removeProvider } from "../lib/api";
import { errorText, openExternal } from "../lib/format";
import type { AppState } from "../lib/useAppState";
import { Button, Input, Modal, Row, Section, Select, useFeedback } from "./ui";

const CUSTOM: ProviderPreset = { name: "Other", kind: "openai", base_url: "", key_url: "" };

const Field: React.FC<{ label: string; children: React.ReactNode }> = ({ label, children }) => (
  <label className="block space-y-1.5">
    <span>{label}</span>
    {children}
  </label>
);

const AddProviderDialog: React.FC<{ onClose: () => void; onAdded: () => Promise<void> }> = ({
  onClose,
  onAdded,
}) => {
  const { attempt, notify } = useFeedback();
  const [presets, setPresets] = useState<ProviderPreset[]>([]);
  const [chosen, setChosen] = useState("OpenAI");
  const [name, setName] = useState("");
  const [address, setAddress] = useState("");
  const [kind, setKind] = useState<ProviderKind>("openai");
  const [key, setKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void attempt(getProviderPresets).then((list) => list && setPresets(list));
  }, [attempt]);

  const custom = chosen === CUSTOM.name;
  const preset = presets.find((p) => p.name === chosen);
  const target = custom ? { name: name.trim(), kind, base_url: address.trim() } : preset;
  // A server on the own network may need no key.
  const valid = Boolean(target?.name && target.base_url && (custom || key.trim()));

  const submit = async () => {
    if (!target || !valid) return;
    setBusy(true);
    setError(null);
    try {
      await addProvider({ name: target.name, kind: target.kind, base_url: target.base_url, api_key: key.trim() });
      await onAdded();
      notify(`${target.name} added. Choose one of its models at the top of the window.`, "ok");
      onClose();
    } catch (err) {
      setError(errorText(err));
      setBusy(false);
    }
  };

  return (
    <Modal
      title="Add an API key"
      onClose={onClose}
      footer={
        <>
          <Button onClick={onClose}>Cancel</Button>
          <Button kind="primary" busy={busy} disabled={!valid} onClick={() => void submit()}>
            {busy ? "Checking the key" : "Add"}
          </Button>
        </>
      }
    >
      <form
        className="space-y-4"
        onSubmit={(e) => {
          e.preventDefault();
          void submit();
        }}
      >
        <Field label="Provider">
          <Select value={chosen} onChange={(e) => setChosen(e.target.value)}>
            {[...presets, CUSTOM].map((p) => (
              <option key={p.name}>{p.name}</option>
            ))}
          </Select>
        </Field>
        {custom && (
          <>
            <Field label="Name">
              <Input value={name} onChange={(e) => setName(e.target.value)} />
            </Field>
            <Field label="Address">
              <Input
                placeholder="https://api.example.com/v1"
                spellCheck={false}
                value={address}
                onChange={(e) => setAddress(e.target.value)}
              />
            </Field>
            <Field label="Format">
              <Select value={kind} onChange={(e) => setKind(e.target.value as ProviderKind)}>
                <option value="openai">OpenAI compatible</option>
                <option value="anthropic">Anthropic compatible</option>
              </Select>
            </Field>
          </>
        )}
        <Field label={custom ? "API key (leave empty if the server needs none)" : "API key"}>
          <Input type="password" autoComplete="off" value={key} onChange={(e) => setKey(e.target.value)} />
        </Field>
        {error && <p className="selectable text-bad">{error}</p>}
        <div className="flex items-center justify-between gap-4">
          <p className="text-xs text-dim">
            The key is stored in your Mac's Keychain and sent only to this provider.
          </p>
          {preset && (
            <Button onClick={() => void attempt(() => openExternal(preset.key_url))}>Get a key</Button>
          )}
        </div>
      </form>
    </Modal>
  );
};

/** Settings for online models that are used with the user's own API keys. */
export const ProvidersSection: React.FC<{ app: AppState }> = ({ app }) => {
  const { attempt, confirm } = useFeedback();
  const [adding, setAdding] = useState(false);

  const remove = async (provider: Provider) => {
    const ok = await confirm({
      title: `Remove ${provider.name}?`,
      body: "This deletes its API key from your Keychain. Your chats are kept.",
      action: "Remove",
      danger: true,
    });
    if (ok && (await attempt(() => removeProvider(provider.id)))) await attempt(app.refreshProviders);
  };

  return (
    <>
      <Section title="Online models" action={<Button onClick={() => setAdding(true)}>Add an API key</Button>}>
        {(app.providers ?? []).map((p) => (
          <Row key={p.id} label={p.name} help={p.base_url}>
            <Button onClick={() => void remove(p)}>Remove</Button>
          </Row>
        ))}
        {app.providers?.length === 0 && (
          <Row
            label="No API keys"
            help="Add one to chat with models from OpenAI, Anthropic, Google Gemini, OpenRouter and others, without a Colab GPU."
          />
        )}
      </Section>
      {adding && <AddProviderDialog onClose={() => setAdding(false)} onAdded={app.refreshProviders} />}
    </>
  );
};
