import React, { useState } from "react";
import { Play, RefreshCw, Trash2 } from "lucide-react";
import type { DownloadJob, DriveModelRecord } from "../types/api";
import { cancelDriveDownload, deleteDriveModel, downloadToDrive, syncDriveModels } from "../lib/api";
import { formatBytes, formatRelativeTime } from "../lib/format";
import { isActiveDownload, type AppState } from "../lib/useAppState";
import { Badge, Button, Empty, IconButton, PageHeader, Progress, Section, useFeedback } from "../components/ui";

const DownloadRow: React.FC<{ job: DownloadJob }> = ({ job }) => {
  const { attempt } = useFeedback();
  const active = isActiveDownload(job);
  const name = job.filename === "snapshot" ? job.repo_id.replace(/^image:/, "") : (job.filename.split("/").pop() ?? job.filename);

  const retry = () =>
    attempt(() =>
      downloadToDrive({
        repo_id: job.repo_id,
        filename: job.filename === "snapshot" ? null : job.filename,
        mmproj_filename: job.mmproj_filename,
        engine_hint: job.engine_hint,
        use_cheap_cpu_vm: true,
        auto_stop_cpu_vm: true,
      })
    );

  return (
    <div className="space-y-2 px-4 py-3">
      <div className="flex items-center justify-between gap-4">
        <span className="truncate font-medium">{name}</span>
        {active ? (
          <Button
            disabled={job.message === "Cancelling"}
            onClick={() => void attempt(() => cancelDriveDownload(job.id))}
          >
            Cancel
          </Button>
        ) : (
          job.status !== "completed" && <Button onClick={() => void retry()}>Try again</Button>
        )}
      </div>
      {active && (
        <Progress
          value={job.status === "downloading" && job.progress_pct > 0 ? job.progress_pct : null}
          label={`Saving ${name}`}
        />
      )}
      <p className={`text-xs tabular-nums ${job.status === "failed" ? "text-bad" : "text-dim"}`}>
        {job.error ?? job.message}
        {job.status === "downloading" &&
          job.total_bytes > 0 &&
          ` · ${formatBytes(job.downloaded_bytes)} of ${formatBytes(job.total_bytes)}`}
        {active && job.speed_mbps >= 1 && ` · ${Math.round(job.speed_mbps)} MB/s`}
      </p>
    </div>
  );
};

export const ModelsView: React.FC<{
  app: AppState;
  onLoad: (driveId: string) => void;
  onBrowse: () => void;
}> = ({ app, onLoad, onBrowse }) => {
  const { attempt, confirm, notify } = useFeedback();
  const [syncing, setSyncing] = useState(false);
  const [deleting, setDeleting] = useState<string | null>(null);

  const models = app.drive?.models ?? [];
  const hasVm = app.sessions.some((s) => !s.is_orphan);
  const dayAgo = Date.now() - 86_400_000;
  const downloads = app.downloads.filter(
    (d) => isActiveDownload(d) || (d.status !== "cancelled" && Date.parse(d.updated_at) > dayAgo)
  );
  const folder = app.drive?.drive_root.replace(/^\/content\/drive\/MyDrive\//, "My Drive/") ?? "";
  const tempVm = "No Colab VM is running, so this starts a small CPU VM for a minute or two and then stops it.";

  const sync = async () => {
    if (
      !hasVm &&
      !(await confirm({ title: "Check your Drive for models?", body: tempVm, action: "Check Drive" }))
    ) {
      return;
    }
    setSyncing(true);
    const result = await attempt(() => syncDriveModels(!hasVm));
    setSyncing(false);
    if (result) {
      app.setDrive(result);
      notify(`${result.models.length} ${result.models.length === 1 ? "model" : "models"} in your Drive.`, "ok");
    }
  };

  const remove = async (m: DriveModelRecord) => {
    const ok = await confirm({
      title: `Delete ${m.name} from Google Drive?`,
      body: `This frees ${formatBytes(m.size_bytes)} and cannot be undone here. ${hasVm ? "" : tempVm}`,
      action: "Delete",
      danger: true,
    });
    if (!ok) return;
    setDeleting(m.id);
    await attempt(() => deleteDriveModel(m.id, !hasVm));
    setDeleting(null);
  };

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-4xl space-y-6 p-6">
        <PageHeader
          title="Models"
          subtitle={
            models.length > 0
              ? `${formatBytes(app.drive?.total_size_bytes)} in ${folder}`
              : `Saved in your Google Drive, in ${folder}`
          }
        >
          <Button busy={syncing} icon={<RefreshCw className="size-3.5" />} onClick={() => void sync()}>
            Check Drive
          </Button>
          <Button kind="primary" onClick={onBrowse}>
            Find models
          </Button>
        </PageHeader>

        {downloads.length > 0 && (
          <Section title="Downloads">
            {downloads.map((d) => (
              <DownloadRow key={d.id} job={d} />
            ))}
          </Section>
        )}

        {models.length === 0 ? (
          <div className="rounded-lg border border-line bg-card">
            <Empty title="No models here yet">
              <p className="text-dim">
                Save one from Discover. If you already have models in this folder, choose Check Drive.
              </p>
            </Empty>
          </div>
        ) : (
          <div className="overflow-hidden rounded-lg border border-line bg-card">
            <table className="w-full table-fixed text-left">
              <thead className="border-b border-line text-xs text-dim">
                <tr className="h-8">
                  <th className="px-4 font-medium">Name</th>
                  <th className="w-32 font-medium">Version</th>
                  <th className="w-24 text-right font-medium">Size</th>
                  <th className="w-36" />
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {models.map((m) => {
                  const loaded = app.engine?.state === "running" && app.engine.model_id === m.id;
                  return (
                    <tr key={m.id} className="h-11">
                      <td className="truncate px-4" title={m.drive_path}>
                        <span className="font-medium">{m.name}</span>
                        {m.image_note ? (
                          <span className="ml-2 text-xs text-warn" title={m.image_note}>
                            does not create images
                          </span>
                        ) : (
                          m.mmproj_path && <span className="ml-2 text-xs text-dim">reads images</span>
                        )}
                      </td>
                      <td className="truncate text-dim">
                        {m.engine_hint === "sd.cpp" ? "Creates images" : m.quantization}
                      </td>
                      <td className="text-right tabular-nums text-dim">{formatBytes(m.size_bytes)}</td>
                      <td className="pr-3">
                        <div className="flex items-center justify-end gap-1.5">
                          {loaded ? (
                            <Badge tone="ok">Loaded</Badge>
                          ) : (
                            <Button icon={<Play className="size-3.5" />} onClick={() => onLoad(m.id)}>
                              Load
                            </Button>
                          )}
                          <IconButton
                            label={`Delete ${m.name}`}
                            disabled={loaded || deleting !== null}
                            onClick={() => void remove(m)}
                          >
                            {deleting === m.id ? (
                              <RefreshCw className="size-3.5 animate-spin" />
                            ) : (
                              <Trash2 className="size-3.5" />
                            )}
                          </IconButton>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
        {app.drive?.last_synced_at && (
          <p className="text-xs text-dim">Last checked {formatRelativeTime(app.drive.last_synced_at)}</p>
        )}
      </div>
    </div>
  );
};
