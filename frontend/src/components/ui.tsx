import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { Check, Copy, Loader2, X } from "lucide-react";
import { errorText, type Tone } from "../lib/format";

const TONE_TEXT: Record<Tone, string> = {
  ok: "text-ok",
  warn: "text-warn",
  bad: "text-bad",
  accent: "text-link",
  neutral: "text-dim",
};

const BUTTON_KIND = {
  primary: "bg-accent text-on-accent hover:bg-accent-hover",
  default: "bg-card border border-line-strong hover:bg-hover",
  ghost: "text-dim hover:text-fg hover:bg-hover",
  danger: "border border-line-strong text-bad hover:bg-bad/10",
};

interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  kind?: keyof typeof BUTTON_KIND;
  busy?: boolean;
  icon?: React.ReactNode;
}

export const Button: React.FC<ButtonProps> = ({
  kind = "default",
  busy = false,
  icon,
  children,
  className = "",
  disabled,
  ...rest
}) => (
  <button
    type="button"
    disabled={disabled || busy}
    className={`inline-flex h-7 shrink-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-md px-3 font-medium transition-colors disabled:opacity-50 ${BUTTON_KIND[kind]} ${className}`}
    {...rest}
  >
    {busy ? <Loader2 className="size-3.5 animate-spin" /> : icon}
    {children}
  </button>
);

interface IconButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  label: string;
}

export const IconButton: React.FC<IconButtonProps> = ({ label, className = "", ...rest }) => (
  <button
    type="button"
    title={label}
    aria-label={label}
    className={`inline-flex size-7 shrink-0 items-center justify-center rounded-md text-dim transition-colors hover:bg-hover hover:text-fg disabled:opacity-40 ${className}`}
    {...rest}
  />
);

export const Badge: React.FC<{ tone?: Tone; title?: string; children: React.ReactNode }> = ({
  tone = "neutral",
  title,
  children,
}) => (
  <span title={title} className={`whitespace-nowrap text-xs font-medium ${TONE_TEXT[tone]}`}>
    {children}
  </span>
);

export const Dot: React.FC<{ tone: Tone; pulse?: boolean }> = ({ tone, pulse }) => (
  <span
    className={`inline-block size-2 shrink-0 rounded-full bg-current ${TONE_TEXT[tone]} ${pulse ? "animate-pulse" : ""}`}
  />
);

/** Indeterminate when `value` is null. */
export const Progress: React.FC<{ value: number | null; label: string }> = ({ value, label }) => (
  <div
    role="progressbar"
    aria-label={label}
    aria-valuenow={value ?? undefined}
    className="h-1 w-full overflow-hidden rounded-full bg-hover"
  >
    <div
      className={`h-full rounded-full bg-accent transition-[width] duration-500 ${value === null ? "w-1/3 animate-pulse" : ""}`}
      style={value === null ? undefined : { width: `${Math.min(100, Math.max(1, value))}%` }}
    />
  </div>
);

export const Meter: React.FC<{ label: string; used: number; total: number; unit: string }> = ({
  label,
  used,
  total,
  unit,
}) => (
  <div className="space-y-1.5">
    <div className="flex justify-between text-xs">
      <span className="text-dim">{label}</span>
      <span className="tabular-nums">
        {used.toFixed(unit === "%" ? 0 : 1)}
        {unit === "%" ? "%" : ` of ${total.toFixed(1)} ${unit}`}
      </span>
    </div>
    <Progress value={total > 0 ? (used / total) * 100 : 0} label={label} />
  </div>
);

const CONTROL =
  "h-7 w-full rounded-md border border-line-strong bg-bg px-2.5 text-fg placeholder:text-dim disabled:opacity-50";

export const Input: React.FC<React.InputHTMLAttributes<HTMLInputElement>> = ({
  className = "",
  ...rest
}) => <input className={`${CONTROL} ${className}`} {...rest} />;

export const Select: React.FC<React.SelectHTMLAttributes<HTMLSelectElement>> = ({
  className = "",
  ...rest
}) => <select className={`${CONTROL} pr-1 ${className}`} {...rest} />;

export const Toggle: React.FC<{
  checked: boolean;
  onChange: (next: boolean) => void;
  label: string;
  disabled?: boolean;
}> = ({ checked, onChange, label, disabled }) => (
  <button
    type="button"
    role="switch"
    aria-checked={checked}
    aria-label={label}
    disabled={disabled}
    onClick={() => onChange(!checked)}
    className={`relative h-[18px] w-8 shrink-0 rounded-full transition-colors disabled:opacity-50 ${checked ? "bg-accent" : "bg-line-strong"}`}
  >
    <span
      className={`absolute top-0.5 size-3.5 rounded-full bg-white transition-[left] ${checked ? "left-4" : "left-0.5"}`}
    />
  </button>
);

export function Segmented<T extends string>({
  value,
  options,
  onChange,
  label,
}: {
  value: T;
  options: { value: T; label: string }[];
  onChange: (next: T) => void;
  label: string;
}): React.ReactElement {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex rounded-md bg-hover p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={o.value === value}
          onClick={() => onChange(o.value)}
          className={`h-6 whitespace-nowrap rounded px-2.5 text-xs font-medium transition-colors ${o.value === value ? "bg-bg text-fg shadow-sm" : "text-dim hover:text-fg"}`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

/** Label and help on the left, control on the right: one line of a settings list. */
export const Row: React.FC<{
  label: React.ReactNode;
  help?: React.ReactNode;
  children?: React.ReactNode;
}> = ({ label, help, children }) => (
  <div className="flex items-center justify-between gap-6 px-4 py-2.5">
    <div className="min-w-0">
      <div>{label}</div>
      {help && <p className="mt-0.5 text-xs text-dim">{help}</p>}
    </div>
    {children && <div className="flex shrink-0 items-center gap-2">{children}</div>}
  </div>
);

export const Section: React.FC<{
  title: string;
  action?: React.ReactNode;
  children: React.ReactNode;
}> = ({ title, action, children }) => (
  <section>
    <div className="mb-2 flex min-h-7 items-center justify-between">
      <h2 className="font-semibold">{title}</h2>
      {action}
    </div>
    <div className="divide-y divide-line rounded-lg border border-line bg-card">{children}</div>
  </section>
);

export const PageHeader: React.FC<{
  title: string;
  subtitle?: React.ReactNode;
  children?: React.ReactNode;
}> = ({ title, subtitle, children }) => (
  <header className="flex items-start justify-between gap-6">
    <div className="min-w-0">
      <h1 className="text-lg font-semibold">{title}</h1>
      {subtitle && <p className="text-dim">{subtitle}</p>}
    </div>
    {children && <div className="flex shrink-0 items-center gap-2">{children}</div>}
  </header>
);

export const Empty: React.FC<{ title: string; children?: React.ReactNode }> = ({
  title,
  children,
}) => (
  <div className="flex flex-col items-center gap-3 px-6 py-10 text-center">
    <p className="font-medium">{title}</p>
    {children}
  </div>
);

/** Open dialogs, topmost last: only that one reacts to the keyboard. */
const openModals: object[] = [];

export const Modal: React.FC<{
  title: string;
  onClose: () => void;
  children: React.ReactNode;
  footer?: React.ReactNode;
  width?: string;
}> = ({ title, onClose, children, footer, width = "max-w-lg" }) => {
  const panel = useRef<HTMLDivElement>(null);
  const close = useRef(onClose);
  close.current = onClose;

  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    const self = {};
    openModals.push(self);
    panel.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (openModals[openModals.length - 1] !== self) return;
      if (e.key === "Escape") {
        e.stopImmediatePropagation();
        close.current();
        return;
      }
      if (e.key !== "Tab" || !panel.current) return;
      const items = panel.current.querySelectorAll<HTMLElement>(
        "button:not(:disabled), input:not(:disabled), select:not(:disabled), a[href]"
      );
      const first = items[0];
      const last = items[items.length - 1];
      if (e.shiftKey && (document.activeElement === first || document.activeElement === panel.current)) {
        e.preventDefault();
        last?.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first?.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      openModals.splice(openModals.indexOf(self), 1);
      previous?.focus();
    };
  }, []);

  return (
    <div
      className="app-no-drag fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-6"
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}
    >
      <div
        ref={panel}
        tabIndex={-1}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        className={`flex max-h-full w-full flex-col rounded-xl border border-line-strong bg-bg outline-none ${width}`}
        style={{ boxShadow: "var(--shadow)" }}
      >
        <div className="flex shrink-0 items-center justify-between py-3 pl-5 pr-3">
          <h2 className="text-[15px] font-semibold">{title}</h2>
          <IconButton label="Close" onClick={onClose}>
            <X className="size-4" />
          </IconButton>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto px-5 pb-5">{children}</div>
        {footer && (
          <div className="flex shrink-0 items-center justify-end gap-2 border-t border-line px-5 py-3">
            {footer}
          </div>
        )}
      </div>
    </div>
  );
};

export const CopyButton: React.FC<{ text: string; label?: string }> = ({
  text,
  label = "Copy",
}) => {
  const [copied, setCopied] = useState(false);
  return (
    <IconButton
      label={copied ? "Copied" : label}
      onClick={() =>
        void navigator.clipboard.writeText(text).then(() => {
          setCopied(true);
          setTimeout(() => setCopied(false), 1500);
        })
      }
    >
      {copied ? <Check className="size-3.5 text-ok" /> : <Copy className="size-3.5" />}
    </IconButton>
  );
};

// ---------- App-wide feedback: toasts and confirmation ----------

interface ConfirmOptions {
  title: string;
  body: React.ReactNode;
  action: string;
  danger?: boolean;
}

interface Feedback {
  notify: (message: string, tone?: Tone) => void;
  confirm: (options: ConfirmOptions) => Promise<boolean>;
  /** Runs `work`, showing a failure as a toast. Resolves to undefined when it failed. */
  attempt: <T>(work: () => Promise<T>) => Promise<T | undefined>;
}

const FeedbackContext = createContext<Feedback | null>(null);

export function useFeedback(): Feedback {
  const value = useContext(FeedbackContext);
  if (!value) throw new Error("useFeedback needs FeedbackProvider");
  return value;
}

export const FeedbackProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [toasts, setToasts] = useState<{ id: number; message: string; tone: Tone }[]>([]);
  const [question, setQuestion] = useState<
    (ConfirmOptions & { resolve: (ok: boolean) => void }) | null
  >(null);
  const nextId = useRef(0);

  const dismiss = useCallback((id: number) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const notify = useCallback(
    (message: string, tone: Tone = "neutral") => {
      const id = nextId.current++;
      setToasts((prev) => [...prev.slice(-2), { id, message, tone }]);
      setTimeout(() => dismiss(id), tone === "bad" ? 12000 : 5000);
    },
    [dismiss]
  );

  const confirm = useCallback(
    (options: ConfirmOptions) =>
      new Promise<boolean>((resolve) => setQuestion({ ...options, resolve })),
    []
  );

  const attempt = useCallback(
    async <T,>(work: () => Promise<T>): Promise<T | undefined> => {
      try {
        return await work();
      } catch (err) {
        notify(errorText(err), "bad");
        return undefined;
      }
    },
    [notify]
  );

  const [value] = useState<Feedback>(() => ({ notify, confirm, attempt }));

  const answer = (ok: boolean) => {
    question?.resolve(ok);
    setQuestion(null);
  };

  return (
    <FeedbackContext.Provider value={value}>
      {children}
      {question && (
        <Modal
          title={question.title}
          onClose={() => answer(false)}
          width="max-w-md"
          footer={
            <>
              <Button onClick={() => answer(false)}>Cancel</Button>
              <Button kind={question.danger ? "danger" : "primary"} onClick={() => answer(true)}>
                {question.action}
              </Button>
            </>
          }
        >
          <p className="text-dim">{question.body}</p>
        </Modal>
      )}
      <div
        role="status"
        className="pointer-events-none fixed bottom-10 right-4 z-[60] flex w-96 flex-col gap-2"
      >
        {toasts.map((t) => (
          <div
            key={t.id}
            className="pointer-events-auto flex items-start gap-2.5 rounded-lg border border-line-strong bg-card py-2 pl-3 pr-1.5"
            style={{ boxShadow: "var(--shadow)" }}
          >
            <span className="pt-1">
              <Dot tone={t.tone} />
            </span>
            <p className="max-h-40 min-w-0 flex-1 overflow-y-auto whitespace-pre-wrap break-words pt-0.5">
              {t.message}
            </p>
            <IconButton label="Dismiss" onClick={() => dismiss(t.id)}>
              <X className="size-3.5" />
            </IconButton>
          </div>
        ))}
      </div>
    </FeedbackContext.Provider>
  );
};
