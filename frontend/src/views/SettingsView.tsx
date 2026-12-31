import React, { useEffect, useState } from "react";
import type {
  AppSettingsModel,
  GpuTier,
  OAuthStartResponse,
  PermissionCheckItem,
  StorageMode,
} from "../types/api";
import { checkOfficialApi, completeOAuth, generateSshKey, logoutAuth, startOAuth, updateSettings } from "../lib/api";
import { formatRelativeTime, openExternal, type Tone } from "../lib/format";
import type { AppState } from "../lib/useAppState";
import { ProvidersSection } from "../components/ProvidersSection";
import { Button, Dot, Input, Modal, PageHeader, Row, Section, Segmented, Select, Toggle, useFeedback } from "../components/ui";

const COLAB_API_PAGE = "https://console.cloud.google.com/apis/library/colaboratory.googleapis.com";

const STATUS_TONE: Record<PermissionCheckItem["status"], Tone> = {
  ok: "ok",
  info: "neutral",
  warn: "warn",
  error: "bad",
};

const SignInDialog: React.FC<{
  flow: OAuthStartResponse;
  onClose: () => void;
  onDone: () => Promise<void>;
}> = ({ flow, onClose, onDone }) => {
  const { attempt, notify } = useFeedback();
  const [code, setCode] = useState("");
  const [busy, setBusy] = useState(false);

  const finish = async () => {
    setBusy(true);
    const report = await attempt(() => completeOAuth(flow.flow_id, code.trim()));
    setBusy(false);
    // A code works only once, so a failed attempt needs a new sign-in.
    onClose();
    if (report) {
      notify("Signed in to Google Colab.", "ok");
      await onDone();
    }
  };

  return (
    <Modal
      title="Sign in with Google"
      onClose={onClose}
      footer={
        <>
          <Button onClick={onClose}>Cancel</Button>
          <Button kind="primary" busy={busy} disabled={!code.trim()} onClick={() => void finish()}>
            Finish sign-in
          </Button>
        </>
      }
    >
      <div className="space-y-4">
        <p>
          Google opens in your browser. Allow every permission listed there, then copy the code it shows
          and paste it here.
        </p>
        <Button onClick={() => void attempt(() => openExternal(flow.auth_url))}>Open Google again</Button>
        <label className="block space-y-1.5">
          <span>Code from Google</span>
          <Input
            autoFocus
            type="password"
            autoComplete="off"
            value={code}
            onChange={(e) => setCode(e.target.value)}
          />
        </label>
      </div>
    </Modal>
  );
};

export const SettingsView: React.FC<{ app: AppState }> = ({ app }) => {
  const { auth, settings } = app;
  const { attempt, confirm, notify } = useFeedback();
  const [busy, setBusy] = useState<string | null>(null);
  const [flow, setFlow] = useState<OAuthStartResponse | null>(null);
  const [token, setToken] = useState("");
  const [folder, setFolder] = useState("");
  const savedFolder = settings?.drive_models_subpath ?? "";
  useEffect(() => setFolder(savedFolder), [savedFolder]);
  const [project, setProject] = useState("");
  const savedProject = settings?.cloud_project ?? "";
  useEffect(() => setProject(savedProject), [savedProject]);

  const run = async (id: string, work: () => Promise<unknown>) => {
    setBusy(id);
    await attempt(work);
    setBusy(null);
  };
  const recheck = () => run("check", app.refreshAuth);

  const signIn = () =>
    run("signin", async () => {
      const next = await startOAuth();
      setFlow(next);
      await openExternal(next.auth_url);
    });

  const signOut = async () => {
    const ok = await confirm({
      title: "Sign out of Google Colab?",
      body: "This removes the sign-in from your Keychain, also for the colab command line tool. Running VMs keep running, so stop them first.",
      action: "Sign out",
      danger: true,
    });
    if (ok) {
      await run("signout", async () => {
        await logoutAuth();
        await app.refreshAuth();
      });
    }
  };

  const save = async (patch: Parameters<typeof updateSettings>[0]): Promise<AppSettingsModel | undefined> => {
    const next = await attempt(() => updateSettings(patch));
    if (next) app.setSettings(next);
    return next;
  };

  const saveProject = () =>
    run("project", async () => {
      const next = await save({ cloud_project: project.trim() });
      if (!next?.cloud_project) return;
      const { gpus } = await checkOfficialApi();
      notify(`The Colab API works. It offers you ${gpus.join(", ")}.`, "ok");
    });

  const actionFor = (item: PermissionCheckItem): React.ReactNode => {
    if (item.id === auth?.oauth2.id) {
      return (
        <>
          {item.status !== "error" && (
            <Button busy={busy === "signout"} onClick={() => void signOut()}>
              Sign out
            </Button>
          )}
          {item.status !== "ok" && (
            <Button kind="primary" busy={busy === "signin"} onClick={() => void signIn()}>
              {item.status === "error" ? "Sign in" : "Sign in again"}
            </Button>
          )}
        </>
      );
    }
    if (item.id === auth?.ssh_key.id && item.status !== "ok") {
      return (
        <Button
          kind="primary"
          busy={busy === "ssh"}
          onClick={() =>
            void run("ssh", async () => {
              await generateSshKey(false);
              await app.refreshAuth();
            })
          }
        >
          Create key
        </Button>
      );
    }
    return null;
  };

  const checks = auth
    ? [auth.oauth2, auth.drive_access, auth.ssh_key, auth.compute_units, auth.colab_cli]
    : [];

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-3xl space-y-6 p-6">
        <PageHeader title="Settings" />

        <Section
          title="Account and permissions"
          action={
            <span className="flex items-center gap-3 text-xs text-dim">
              {auth && `Checked ${formatRelativeTime(auth.checked_at)}`}
              <Button busy={busy === "check"} onClick={() => void recheck()}>
                Check again
              </Button>
            </span>
          }
        >
          {checks.length === 0 && <Row label="Checking your account" />}
          {checks.map((c) => (
            <Row
              key={c.id}
              label={
                <span className="flex items-center gap-2.5">
                  <Dot tone={STATUS_TONE[c.status]} />
                  <span className="font-medium">{c.label}</span>
                  <span className="text-dim">{c.summary}</span>
                </span>
              }
              help={c.detail && <span className="block pl-[18px]">{c.detail}</span>}
            >
              {actionFor(c)}
            </Row>
          ))}
          <Row
            label="Google Cloud project"
            help="Optional, but can get you an L4, G4 or A100 more often, because the official Colab API waits longer for one. Turn on the Colab API in a project of yours, then enter the project's ID here."
          >
            <Button onClick={() => void attempt(() => openExternal(COLAB_API_PAGE))}>Open Google Cloud</Button>
            <Input
              aria-label="Google Cloud project ID"
              placeholder="Project ID"
              value={project}
              onChange={(e) => setProject(e.target.value)}
              className="!w-48"
            />
            {(project.trim() !== "" || savedProject !== "") && (
              <Button
                busy={busy === "project"}
                disabled={!/^([a-z][a-z0-9-]{4,28}[a-z0-9])?$/.test(project.trim())}
                onClick={() => void saveProject()}
              >
                {project.trim() === savedProject ? "Check" : "Save"}
              </Button>
            )}
          </Row>
        </Section>

        {auth && (
          <Section title="How long access lasts">
            {auth.expiration_matrix.map((t) => (
              <Row key={t.layer} label={t.layer} help={t.notes}>
                <span className="block max-w-64 text-right text-dim">{t.lifetime}</span>
              </Row>
            ))}
          </Section>
        )}

        <ProvidersSection app={app} />

        <Section title="Models">
          <Row label="Preferred GPU" help="Shown first in Discover. When you load a model, CollabChat suggests the cheapest one that does the job.">
            <Select
              aria-label="Preferred GPU"
              value={settings?.default_gpu ?? "L4"}
              onChange={(e) => void save({ default_gpu: e.target.value as GpuTier })}
              className="!w-40"
            >
              {app.gpus
                .filter((g) => g.id !== "CPU")
                .map((g) => (
                  <option key={g.id} value={g.id}>
                    {g.id} ({Math.round(g.vram_gb)} GB)
                  </option>
                ))}
            </Select>
          </Row>
          <Row label="Reading models" help="Copying to the VM is faster and more reliable for everything that fits its disk.">
            <Select
              aria-label="Reading models"
              value={settings?.default_storage_mode ?? "stage_nvme"}
              onChange={(e) => void save({ default_storage_mode: e.target.value as StorageMode })}
              className="!w-40"
            >
              <option value="stage_nvme">Copy to the VM</option>
              <option value="direct_drive">Read from Drive</option>
            </Select>
          </Row>
          <Row
            label="Keep prepared GPU code in Google Drive"
            help="New T4 VMs start minutes sooner. Google asks you to approve Drive for each new VM."
          >
            <Toggle
              label="Keep prepared GPU code in Google Drive"
              checked={settings?.keep_gpu_code ?? true}
              onChange={(next) => void save({ keep_gpu_code: next })}
            />
          </Row>
          <Row label="Drive folder" help="Changing it does not move existing models.">
            <Input
              aria-label="Drive folder"
              value={folder}
              onChange={(e) => setFolder(e.target.value)}
              className="!w-64"
            />
            {folder.trim() !== savedFolder && (
              <Button
                disabled={!/^MyDrive\/[^/]/.test(folder.trim())}
                title="Must start with MyDrive/"
                onClick={() => void save({ drive_models_subpath: folder.trim() })}
              >
                Save
              </Button>
            )}
          </Row>
          <Row
            label="Hugging Face token"
            help={
              settings?.hf_token_set
                ? "Saved on this Mac, and sent to your VM only while it downloads or runs a model."
                : "Only needed for models that require you to accept a licence."
            }
          >
            <Input
              aria-label="Hugging Face token"
              type="password"
              autoComplete="off"
              placeholder={settings?.hf_token_set ? "Saved" : "hf_…"}
              value={token}
              onChange={(e) => setToken(e.target.value)}
              className="!w-48"
            />
            {token.trim() ? (
              <Button
                onClick={() =>
                  void save({ hf_token: token.trim() }).then((ok) => {
                    if (!ok) return;
                    setToken("");
                    notify("Token saved.", "ok");
                  })
                }
              >
                Save
              </Button>
            ) : (
              settings?.hf_token_set && <Button onClick={() => void save({ hf_token: "" })}>Remove</Button>
            )}
          </Row>
        </Section>

        <Section title="Appearance">
          <Row label="Theme">
            <Segmented
              label="Theme"
              value={settings?.theme ?? "dark"}
              options={[
                { value: "dark", label: "Dark" },
                { value: "light", label: "Light" },
              ]}
              onChange={(theme) => void save({ theme })}
            />
          </Row>
        </Section>
      </div>
      {flow && <SignInDialog flow={flow} onClose={() => setFlow(null)} onDone={app.refreshAuth} />}
    </div>
  );
};
