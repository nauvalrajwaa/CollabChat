import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  ExternalLink,
  HardDrive,
  KeyRound,
  Loader2,
  LogOut,
  RefreshCw,
  Save,
  ShieldCheck,
  Terminal,
  XCircle,
  Zap,
} from "lucide-react";
import type {
  AppSettingsModel,
  AuthVerificationReport,
  ColabSessionInfo,
  EngineType,
  GpuTier,
  OAuthStartResponse,
  PermissionCheckItem,
  StorageMode,
} from "../types/api";
import {
  completeOAuth,
  createColabSession,
  generateSshKey,
  logoutAuth,
  mountSessionDrive,
  startOAuth,
  updateSettings,
} from "../lib/api";

interface AuthPermissionsViewProps {
  report: AuthVerificationReport | null;
  settings: AppSettingsModel | null;
  sessions: ColabSessionInfo[];
  onVerifyAll: () => Promise<void>;
  onRefreshAll: () => Promise<void>;
}

export const AuthPermissionsView: React.FC<AuthPermissionsViewProps> = ({
  report,
  settings,
  sessions,
  onVerifyAll,
  onRefreshAll,
}) => {
  const [verifying, setVerifying] = useState(false);
  const [oauthFlow, setOauthFlow] = useState<OAuthStartResponse | null>(null);
  const [oauthCode, setOauthCode] = useState("");
  const [oauthBusy, setOauthBusy] = useState(false);
  const [actionBusy, setActionBusy] = useState<string | null>(null);
  const [banner, setBanner] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Settings form state
  const [driveSubpath, setDriveSubpath] = useState("MyDrive/CollabChat/models");
  const [defaultGpu, setDefaultGpu] = useState<GpuTier>("L4");
  const [defaultEngine, setDefaultEngine] = useState<EngineType>("llama.cpp");
  const [defaultStorage, setDefaultStorage] =
    useState<StorageMode>("stage_nvme");
  const [hfToken, setHfToken] = useState("");
  const [savingSettings, setSavingSettings] = useState(false);

  useEffect(() => {
    if (settings) {
      setDriveSubpath(settings.drive_models_subpath);
      setDefaultGpu(settings.default_gpu);
      setDefaultEngine(settings.default_engine);
      setDefaultStorage(settings.default_storage_mode);
    }
  }, [settings]);

  const runVerify = async () => {
    setVerifying(true);
    setError(null);
    try {
      await onVerifyAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setVerifying(false);
    }
  };

  const handleStartOAuth = async () => {
    setOauthBusy(true);
    setError(null);
    try {
      const flow = await startOAuth();
      setOauthFlow(flow);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setOauthBusy(false);
    }
  };

  const handleCompleteOAuth = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!oauthFlow || !oauthCode.trim()) return;
    setOauthBusy(true);
    setError(null);
    try {
      await completeOAuth(oauthFlow.flow_id, oauthCode.trim());
      setOauthFlow(null);
      setOauthCode("");
      setBanner("Google OAuth2 credentials saved to macOS Keychain.");
      await onVerifyAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setOauthBusy(false);
    }
  };

  const handleLogout = async () => {
    setActionBusy("logout");
    setError(null);
    try {
      await logoutAuth();
      setBanner("Signed out from Google Colab OAuth2 credentials.");
      await onVerifyAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setActionBusy(null);
    }
  };

  const handleGenerateSsh = async () => {
    setActionBusy("ssh");
    setError(null);
    try {
      const res = await generateSshKey(false);
      setBanner(res.message);
      await onVerifyAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setActionBusy(null);
    }
  };

  const handleTestMountDrive = async () => {
    setActionBusy("drive");
    setError(null);
    try {
      let targetSession = sessions[0]?.name;
      if (!targetSession) {
        const created = await createColabSession({
          gpu: "CPU",
          high_mem: false,
          auto_mount_drive: true,
        });
        targetSession = created.name;
      } else {
        await mountSessionDrive(targetSession);
      }
      setBanner(`Google Drive verification completed on session ${targetSession}.`);
      await onRefreshAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setActionBusy(null);
    }
  };

  const handleSaveSettings = async (e: React.FormEvent) => {
    e.preventDefault();
    setSavingSettings(true);
    setError(null);
    try {
      await updateSettings({
        drive_models_subpath: driveSubpath.trim(),
        default_gpu: defaultGpu,
        default_engine: defaultEngine,
        default_storage_mode: defaultStorage,
        hf_token: hfToken.trim() || undefined,
      });
      setHfToken("");
      setBanner("Application settings updated.");
      await onRefreshAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingSettings(false);
    }
  };

  const openExternal = async (url: string) => {
    if (window.collabChatDesktop?.openExternal) {
      await window.collabChatDesktop.openExternal(url);
    } else {
      window.open(url, "_blank", "noopener,noreferrer");
    }
  };

  const overall = report?.overall_status ?? "attention";

  return (
    <div className="h-full overflow-y-auto p-5 space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold flex items-center gap-2 text-[var(--color-foreground)]">
            <ShieldCheck className="w-5 h-5 text-emerald-400" />
            Auth, Permissions &amp; Token Lifecycle Center
          </h1>
          <p className="text-xs text-[var(--color-muted-foreground)] mt-0.5">
            Automated verification for google-colab-cli, Google OAuth2, SSH Ed25519 keys, Compute Units, and DriveFS
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          {report?.email && (
            <span className="px-2.5 py-1 rounded-full border border-[var(--color-border)] bg-[var(--color-card)] text-xs font-mono-tech text-[var(--color-foreground)]">
              {report.email}
            </span>
          )}
          <span
            className={`px-3 py-1 rounded-full text-xs font-semibold border ${
              overall === "ready"
                ? "bg-emerald-500/15 text-emerald-400 border-emerald-500/40"
                : overall === "attention"
                  ? "bg-amber-500/15 text-amber-300 border-amber-500/40"
                  : "bg-rose-500/15 text-rose-400 border-rose-500/40"
            }`}
          >
            {overall === "ready"
              ? "All Permissions Ready"
              : overall === "attention"
                ? "Attention Recommended"
                : "Action Required"}
          </span>

          <button
            type="button"
            onClick={() => void runVerify()}
            disabled={verifying}
            className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-emerald-500 text-slate-950 hover:bg-emerald-400 disabled:opacity-60 cursor-pointer"
          >
            {verifying ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <RefreshCw className="w-3.5 h-3.5" />
            )}
            Verify All Permissions
          </button>
        </div>
      </div>

      {banner && (
        <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-3.5 py-2.5 text-xs text-emerald-300 flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 shrink-0" />
          <span>{banner}</span>
        </div>
      )}

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-300">
          {error}
        </div>
      )}

      {/* 5 Structured Diagnostic Cards */}
      {report && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3.5">
          <DiagnosticCard
            item={report.colab_cli}
            icon={<Terminal className="w-4 h-4" />}
          />

          <DiagnosticCard
            item={report.oauth2}
            icon={<KeyRound className="w-4 h-4" />}
            extraContent={
              Array.isArray(report.oauth2.metadata?.scopes) && (
                <div className="flex flex-wrap gap-1 mt-2">
                  {(report.oauth2.metadata.scopes as string[]).map((sc) => (
                    <span
                      key={sc}
                      className="px-1.5 py-0.5 rounded text-[10px] font-mono-tech bg-[var(--color-muted)] text-[var(--color-muted-foreground)]"
                    >
                      {sc.split("/").pop()}
                    </span>
                  ))}
                </div>
              )
            }
            actions={
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => void handleStartOAuth()}
                  disabled={oauthBusy}
                  className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-emerald-500 text-slate-950 hover:bg-emerald-400 cursor-pointer"
                >
                  Re-Authenticate in App
                </button>
                <button
                  type="button"
                  onClick={() => void handleLogout()}
                  disabled={actionBusy === "logout"}
                  className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-[var(--color-border)] text-xs hover:bg-rose-500/10 hover:text-rose-400 cursor-pointer"
                >
                  <LogOut className="w-3 h-3" />
                  Sign Out
                </button>
              </div>
            }
          />

          <DiagnosticCard
            item={report.ssh_key}
            icon={<KeyRound className="w-4 h-4" />}
            actions={
              <button
                type="button"
                onClick={() => void handleGenerateSsh()}
                disabled={actionBusy === "ssh"}
                className="px-3 py-1.5 rounded-lg border border-[var(--color-border-strong)] text-xs font-medium hover:bg-[var(--color-muted)] cursor-pointer"
              >
                {actionBusy === "ssh"
                  ? "Generating..."
                  : report.ssh_key.status === "ok"
                    ? "Verify / Ensure Ed25519 Key"
                    : "Generate Ed25519 Key"}
              </button>
            }
          />

          <DiagnosticCard
            item={report.compute_units}
            icon={<Zap className="w-4 h-4" />}
          />

          <DiagnosticCard
            item={report.drive_access}
            icon={<HardDrive className="w-4 h-4" />}
            className="lg:col-span-2"
            actions={
              <button
                type="button"
                onClick={() => void handleTestMountDrive()}
                disabled={actionBusy === "drive"}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-emerald-500 text-slate-950 hover:bg-emerald-400 cursor-pointer"
              >
                {actionBusy === "drive" && (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                )}
                Test / Mount Google Drive
              </button>
            }
          />
        </div>
      )}

      {/* Interactive In-App OAuth2 Login Card */}
      {oauthFlow && (
        <section
          className="rounded-xl border border-emerald-500/45 p-4 space-y-3"
          style={{ backgroundColor: "var(--color-card)" }}
        >
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-[var(--color-foreground)]">
              In-App Google OAuth2 Authorization
            </h2>
            <button
              type="button"
              onClick={() => setOauthFlow(null)}
              className="text-xs text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)] cursor-pointer"
            >
              Close
            </button>
          </div>
          <p className="text-xs text-[var(--color-muted-foreground)]">
            1. Click below to open Google Sign-In in your browser, approve Colab &amp; Drive scopes, then paste the authorization code here to store credentials in macOS Keychain.
          </p>
          <button
            type="button"
            onClick={() => void openExternal(oauthFlow.auth_url)}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg border border-[var(--color-border-strong)] bg-[var(--color-primary)] text-[var(--color-on-primary)] text-xs font-semibold hover:opacity-90 cursor-pointer"
          >
            <ExternalLink className="w-3.5 h-3.5" />
            Open Google Sign-In Page
          </button>

          <form onSubmit={handleCompleteOAuth} className="flex gap-2">
            <input
              type="text"
              value={oauthCode}
              onChange={(e) => setOauthCode(e.target.value)}
              placeholder="Paste authorization code from Google..."
              className="flex-1 px-3 py-2 rounded-lg border text-xs font-mono-tech"
              style={{
                backgroundColor: "var(--color-background)",
                borderColor: "var(--color-border)",
                color: "var(--color-foreground)",
              }}
            />
            <button
              type="submit"
              disabled={oauthBusy || !oauthCode.trim()}
              className="px-4 py-2 rounded-lg text-xs font-semibold bg-emerald-500 text-slate-950 hover:bg-emerald-400 disabled:opacity-50 cursor-pointer"
            >
              {oauthBusy ? "Saving..." : "Complete Authorization"}
            </button>
          </form>
        </section>
      )}

      {/* Token & Access Expiration Matrix */}
      {report && report.expiration_matrix.length > 0 && (
        <section
          className="rounded-xl border overflow-hidden"
          style={{
            backgroundColor: "var(--color-card)",
            borderColor: "var(--color-border)",
          }}
        >
          <div
            className="px-4 py-3 border-b flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[var(--color-muted-foreground)]"
            style={{ borderColor: "var(--color-border)" }}
          >
            <Clock className="w-4 h-4 text-emerald-400" />
            Token &amp; Access Expiration Matrix
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr
                  className="border-b text-[11px] uppercase tracking-wider text-[var(--color-muted-foreground)]"
                  style={{
                    borderColor: "var(--color-border)",
                    backgroundColor: "var(--color-surface-elevated)",
                  }}
                >
                  <th className="py-2.5 px-4">Layer</th>
                  <th className="py-2.5 px-3">Token Type</th>
                  <th className="py-2.5 px-3">Lifetime</th>
                  <th className="py-2.5 px-3">Auto-Refresh</th>
                  <th className="py-2.5 px-3">Notes</th>
                  <th className="py-2.5 px-4">Remediation</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--color-border)]/60">
                {report.expiration_matrix.map((row) => (
                  <tr key={row.layer} className="hover:bg-[var(--color-muted)]/25">
                    <td className="py-2.5 px-4 font-semibold text-[var(--color-foreground)]">
                      {row.layer}
                    </td>
                    <td className="py-2.5 px-3 font-mono-tech text-[var(--color-muted-foreground)]">
                      {row.token_type}
                    </td>
                    <td className="py-2.5 px-3 font-mono-tech text-emerald-400">
                      {row.lifetime}
                    </td>
                    <td className="py-2.5 px-3 font-mono-tech">
                      {row.auto_refresh ? (
                        <span className="text-emerald-400">Yes</span>
                      ) : (
                        <span className="text-amber-300">No</span>
                      )}
                    </td>
                    <td className="py-2.5 px-3 text-[var(--color-muted-foreground)]">
                      {row.notes}
                    </td>
                    <td className="py-2.5 px-4 text-[var(--color-muted-foreground)]">
                      {row.remediation}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* App Settings Card */}
      <form
        onSubmit={handleSaveSettings}
        className="rounded-xl border p-4 space-y-4"
        style={{
          backgroundColor: "var(--color-card)",
          borderColor: "var(--color-border)",
        }}
      >
        <div className="flex items-center justify-between">
          <div className="text-xs font-semibold uppercase tracking-wider text-[var(--color-muted-foreground)]">
            Application &amp; Hugging Face Settings
          </div>
          <button
            type="submit"
            disabled={savingSettings}
            className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-emerald-500 text-slate-950 hover:bg-emerald-400 disabled:opacity-60 cursor-pointer"
          >
            {savingSettings ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Save className="w-3.5 h-3.5" />
            )}
            Save Settings
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
          <div>
            <label className="block text-[11px] font-medium text-[var(--color-muted-foreground)] mb-1">
              Drive Models Folder Subpath
            </label>
            <input
              type="text"
              value={driveSubpath}
              onChange={(e) => setDriveSubpath(e.target.value)}
              className="w-full px-3 py-1.5 rounded-lg border text-xs font-mono-tech"
              style={{
                backgroundColor: "var(--color-background)",
                borderColor: "var(--color-border)",
                color: "var(--color-foreground)",
              }}
            />
          </div>

          <div>
            <label className="block text-[11px] font-medium text-[var(--color-muted-foreground)] mb-1">
              Default Colab GPU
            </label>
            <select
              value={defaultGpu}
              onChange={(e) => setDefaultGpu(e.target.value as GpuTier)}
              className="w-full px-3 py-1.5 rounded-lg border text-xs font-mono-tech"
              style={{
                backgroundColor: "var(--color-background)",
                borderColor: "var(--color-border)",
                color: "var(--color-foreground)",
              }}
            >
              <option value="T4">T4 (15 GB)</option>
              <option value="L4">L4 (22.5 GB)</option>
              <option value="G4">G4 (24 GB)</option>
              <option value="A100">A100 (40 GB)</option>
              <option value="H100">H100 (80 GB)</option>
            </select>
          </div>

          <div>
            <label className="block text-[11px] font-medium text-[var(--color-muted-foreground)] mb-1">
              Default Inference Engine
            </label>
            <select
              value={defaultEngine}
              onChange={(e) => setDefaultEngine(e.target.value as EngineType)}
              className="w-full px-3 py-1.5 rounded-lg border text-xs font-mono-tech"
              style={{
                backgroundColor: "var(--color-background)",
                borderColor: "var(--color-border)",
                color: "var(--color-foreground)",
              }}
            >
              <option value="llama.cpp">llama.cpp (GGUF)</option>
              <option value="vllm">vLLM (Safetensors)</option>
            </select>
          </div>

          <div>
            <label className="block text-[11px] font-medium text-[var(--color-muted-foreground)] mb-1">
              Default Storage Strategy
            </label>
            <select
              value={defaultStorage}
              onChange={(e) => setDefaultStorage(e.target.value as StorageMode)}
              className="w-full px-3 py-1.5 rounded-lg border text-xs font-mono-tech"
              style={{
                backgroundColor: "var(--color-background)",
                borderColor: "var(--color-border)",
                color: "var(--color-foreground)",
              }}
            >
              <option value="stage_nvme">Stage to VM NVMe (Recommended)</option>
              <option value="direct_drive">Direct from Google Drive FUSE</option>
            </select>
          </div>

          <div className="sm:col-span-2">
            <label className="block text-[11px] font-medium text-[var(--color-muted-foreground)] mb-1">
              Hugging Face Access Token{" "}
              {settings?.hf_token_set && (
                <span className="text-emerald-400 font-mono-tech">
                  (Configured · enter new token to replace)
                </span>
              )}
            </label>
            <input
              type="password"
              value={hfToken}
              onChange={(e) => setHfToken(e.target.value)}
              placeholder={
                settings?.hf_token_set
                  ? "•••••••••••••••••••• (saved)"
                  : "hf_... (optional, for gated Llama / Gemma repos)"
              }
              className="w-full px-3 py-1.5 rounded-lg border text-xs font-mono-tech"
              style={{
                backgroundColor: "var(--color-background)",
                borderColor: "var(--color-border)",
                color: "var(--color-foreground)",
              }}
            />
          </div>
        </div>
      </form>
    </div>
  );
};

interface DiagnosticCardProps {
  item: PermissionCheckItem;
  icon: React.ReactNode;
  actions?: React.ReactNode;
  extraContent?: React.ReactNode;
  className?: string;
}

const DiagnosticCard: React.FC<DiagnosticCardProps> = ({
  item,
  icon,
  actions,
  extraContent,
  className = "",
}) => {
  const statusIcon =
    item.status === "ok" ? (
      <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
    ) : item.status === "warn" ? (
      <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
    ) : (
      <XCircle className="w-4 h-4 text-rose-400 shrink-0" />
    );

  const badgeClass =
    item.status === "ok"
      ? "bg-emerald-500/15 text-emerald-400 border-emerald-500/35"
      : item.status === "warn"
        ? "bg-amber-500/15 text-amber-300 border-amber-500/35"
        : "bg-rose-500/15 text-rose-400 border-rose-500/35";

  return (
    <div
      className={`rounded-xl border p-4 flex flex-col justify-between gap-3 ${className}`}
      style={{
        backgroundColor: "var(--color-card)",
        borderColor: "var(--color-border)",
      }}
    >
      <div className="space-y-2">
        <div className="flex items-start justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="p-1.5 rounded-lg bg-[var(--color-muted)] text-emerald-400">
              {icon}
            </span>
            <div>
              <div className="text-xs font-semibold text-[var(--color-foreground)]">
                {item.label}
              </div>
              <div className="text-xs font-mono-tech text-[var(--color-muted-foreground)]">
                {item.summary}
              </div>
            </div>
          </div>
          <span
            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-mono-tech uppercase border ${badgeClass}`}
          >
            {statusIcon}
            {item.status}
          </span>
        </div>

        {item.detail && (
          <p className="text-xs text-[var(--color-muted-foreground)] leading-relaxed">
            {item.detail}
          </p>
        )}
        {extraContent}
      </div>

      {actions && <div className="pt-1">{actions}</div>}
    </div>
  );
};
