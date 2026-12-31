import React, { useState } from "react";
import { AlertCircle, AudioLines, Download, FileText, Film, ImagePlus, Loader2, X } from "lucide-react";
import type { Attachment, AttachmentKind } from "../types/api";
import { attachmentUrl, fetchAttachment } from "../lib/api";
import { formatBytes } from "../lib/format";
import { IconButton, Modal, useFeedback } from "./ui";

/** A file in the composer. It is uploaded as soon as it is added. */
export interface PendingFile {
  key: string;
  name: string;
  kind: AttachmentKind;
  /** Null while it uploads or after that failed. */
  uploaded: Attachment | null;
  error: string | null;
}

const KIND_ICON: Record<AttachmentKind, typeof FileText> = {
  image: ImagePlus,
  audio: AudioLines,
  video: Film,
  document: FileText,
};

async function saveCopy(file: Attachment): Promise<void> {
  const url = URL.createObjectURL(await fetchAttachment(file.id));
  const link = document.createElement("a");
  link.href = url;
  link.download = file.name;
  link.click();
  // The download reads the URL after this returns.
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

const FileChip: React.FC<{
  name: string;
  detail: string;
  icon: React.ReactNode;
  tone?: string;
  children?: React.ReactNode;
}> = ({ name, detail, icon, tone = "text-dim", children }) => (
  <div className="flex max-w-72 items-center gap-2.5 rounded-lg border border-line bg-card py-1.5 pl-2.5 pr-1.5">
    {icon}
    <div className="min-w-0 pr-1">
      <div className="truncate text-xs font-medium" title={name}>
        {name}
      </div>
      <div className={`text-xs ${tone}`}>{detail}</div>
    </div>
    {children}
  </div>
);

/** The files of a sent message, or the image a model created. */
export const MessageAttachments: React.FC<{
  files: Attachment[];
  large?: boolean;
  /** Offered on images when given, for example to edit one. */
  imageAction?: { label: string; run: (file: Attachment) => void };
}> = ({ files, large = false, imageAction }) => {
  const { attempt } = useFeedback();
  const [zoomed, setZoomed] = useState<Attachment | null>(null);
  if (files.length === 0) return null;

  return (
    <div className={`flex flex-wrap gap-2 ${large ? "" : "justify-end"}`}>
      {files.map((file) => {
        if (file.kind === "image") {
          return (
            <figure key={file.id} className="space-y-1">
              <button type="button" onClick={() => setZoomed(file)} title={file.name} className="block">
                <img
                  src={attachmentUrl(file.id)}
                  alt={file.name}
                  className={`rounded-lg border border-line object-contain ${large ? "max-h-[480px] max-w-full" : "max-h-52 max-w-72"}`}
                />
              </button>
              {large && (
                <figcaption className="flex gap-1">
                  <IconButton label="Save image" onClick={() => void attempt(() => saveCopy(file))}>
                    <Download className="size-3.5" />
                  </IconButton>
                  {imageAction && (
                    <IconButton label={imageAction.label} onClick={() => imageAction.run(file)}>
                      <ImagePlus className="size-3.5" />
                    </IconButton>
                  )}
                </figcaption>
              )}
            </figure>
          );
        }
        if (file.kind === "audio") {
          return <audio key={file.id} controls preload="metadata" src={attachmentUrl(file.id)} title={file.name} />;
        }
        if (file.kind === "video") {
          return (
            <video
              key={file.id}
              controls
              preload="metadata"
              src={attachmentUrl(file.id)}
              title={file.name}
              className="max-h-64 max-w-80 rounded-lg border border-line"
            />
          );
        }
        return (
          <FileChip
            key={file.id}
            name={file.name}
            detail={`Text, ${formatBytes(file.size_bytes)}`}
            icon={<FileText className="size-4 shrink-0 text-dim" />}
          />
        );
      })}
      {zoomed && (
        <Modal title={zoomed.name} onClose={() => setZoomed(null)} width="max-w-5xl">
          <img src={attachmentUrl(zoomed.id)} alt={zoomed.name} className="mx-auto max-h-[75vh] rounded-lg" />
        </Modal>
      )}
    </div>
  );
};

/** The files waiting in the composer. `refusalOf` says why the active model cannot take one. */
export const ComposerFiles: React.FC<{
  files: PendingFile[];
  refusalOf: (kind: AttachmentKind) => string | null;
  onRemove: (key: string) => void;
}> = ({ files, refusalOf, onRemove }) => (
  <div className="flex flex-wrap gap-2 pb-2">
    {files.map((file) => {
      const problem = file.error ?? refusalOf(file.kind);
      const Icon = problem ? AlertCircle : KIND_ICON[file.kind];
      let icon = <Icon className={`size-4 shrink-0 ${problem ? "text-bad" : "text-dim"}`} />;
      if (!file.uploaded && !file.error) icon = <Loader2 className="size-4 shrink-0 animate-spin text-dim" />;
      else if (file.kind === "image" && file.uploaded) {
        icon = <img src={attachmentUrl(file.uploaded.id)} alt="" className="size-9 shrink-0 rounded object-cover" />;
      }
      return (
        <FileChip
          key={file.key}
          name={file.name}
          detail={problem ?? (file.uploaded ? formatBytes(file.uploaded.size_bytes) : "Preparing")}
          tone={problem ? "text-bad" : "text-dim"}
          icon={icon}
        >
          <IconButton label={`Remove ${file.name}`} className="!size-6" onClick={() => onRemove(file.key)}>
            <X className="size-3.5" />
          </IconButton>
        </FileChip>
      );
    })}
  </div>
);
