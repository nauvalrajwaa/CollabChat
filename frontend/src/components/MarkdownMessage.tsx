import React, { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import rehypeHighlight from "rehype-highlight";
import { Brain, Check, ChevronDown, ChevronRight, Copy } from "lucide-react";

interface MarkdownMessageProps {
  content: string;
  reasoning?: string | null;
  isStreaming?: boolean;
}

interface CodeBlockProps {
  className?: string;
  children?: React.ReactNode;
}

const CodeBlock: React.FC<CodeBlockProps> = ({ className, children }) => {
  const [copied, setCopied] = useState(false);
  const match = /language-(\w+)/.exec(className || "");
  const lang = match ? match[1] : "text";
  const isInline = !className && typeof children === "string" && !children.includes("\n");

  if (isInline) {
    return (
      <code className="px-1.5 py-0.5 rounded text-[0.85em] font-mono-tech bg-[var(--color-muted)] text-emerald-300">
        {children}
      </code>
    );
  }

  const extractText = (node: React.ReactNode): string => {
    if (typeof node === "string") return node;
    if (Array.isArray(node)) return node.map(extractText).join("");
    if (React.isValidElement<{ children?: React.ReactNode }>(node)) {
      return extractText(node.props.children);
    }
    return "";
  };

  const handleCopy = async () => {
    const raw = extractText(children).replace(/\n$/, "");
    await navigator.clipboard.writeText(raw);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div
      className="my-3 rounded-lg border overflow-hidden"
      style={{
        borderColor: "var(--color-border)",
        backgroundColor: "var(--hljs-bg)",
      }}
    >
      <div
        className="flex items-center justify-between px-3 py-1.5 border-b text-[11px] font-mono-tech"
        style={{
          borderColor: "var(--color-border)",
          backgroundColor: "var(--color-muted)",
          color: "var(--color-muted-foreground)",
        }}
      >
        <span className="uppercase tracking-wider">{lang}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="flex items-center gap-1 px-2 py-0.5 rounded hover:bg-[var(--color-card)] hover:text-[var(--color-foreground)] transition-colors duration-150 cursor-pointer"
        >
          {copied ? (
            <>
              <Check className="w-3 h-3 text-emerald-400" />
              <span className="text-emerald-400">Copied</span>
            </>
          ) : (
            <>
              <Copy className="w-3 h-3" />
              <span>Copy code</span>
            </>
          )}
        </button>
      </div>
      <pre className="p-3.5 text-xs leading-relaxed overflow-x-auto">
        <code className={className}>{children}</code>
      </pre>
    </div>
  );
};

export const MarkdownMessage: React.FC<MarkdownMessageProps> = ({
  content,
  reasoning,
  isStreaming = false,
}) => {
  const hasReasoning = Boolean(reasoning && reasoning.trim().length > 0);
  const [expanded, setExpanded] = useState<boolean>(Boolean(isStreaming && !content));

  const isOpen = expanded || (isStreaming && hasReasoning && !content);

  return (
    <div className="space-y-2.5 text-sm leading-relaxed">
      {hasReasoning && (
        <div
          className="rounded-lg border overflow-hidden transition-colors duration-150"
          style={{
            borderColor: "var(--color-border)",
            backgroundColor: "var(--color-background)",
          }}
        >
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            className="w-full flex items-center justify-between px-3 py-2 text-xs font-medium text-[var(--color-muted-foreground)] hover:text-[var(--color-foreground)] hover:bg-[var(--color-muted)]/40 transition-colors duration-150 cursor-pointer"
          >
            <div className="flex items-center gap-2">
              <Brain
                className={`w-3.5 h-3.5 ${
                  isStreaming && !content
                    ? "text-emerald-400 animate-pulse"
                    : "text-emerald-400"
                }`}
              />
              <span className="font-mono-tech">
                {isStreaming && !content
                  ? "Thinking..."
                  : "Reasoning Trace"}
              </span>
              <span className="text-[11px] font-mono-tech opacity-75">
                ({reasoning?.length ?? 0} chars)
              </span>
            </div>
            {isOpen ? (
              <ChevronDown className="w-3.5 h-3.5" />
            ) : (
              <ChevronRight className="w-3.5 h-3.5" />
            )}
          </button>

          {isOpen && (
            <div
              className="px-3.5 py-2.5 border-t text-xs font-mono-tech whitespace-pre-wrap leading-relaxed text-[var(--color-muted-foreground)] max-h-72 overflow-y-auto"
              style={{ borderColor: "var(--color-border)" }}
            >
              {reasoning}
            </div>
          )}
        </div>
      )}

      <div className="markdown-body prose-sm max-w-none break-words [&_p]:my-2 [&_p:first-child]:mt-0 [&_p:last-child]:mb-0 [&_ul]:list-disc [&_ul]:pl-5 [&_ul]:my-2 [&_ol]:list-decimal [&_ol]:pl-5 [&_ol]:my-2 [&_blockquote]:border-l-2 [&_blockquote]:border-emerald-500/60 [&_blockquote]:pl-3 [&_blockquote]:text-[var(--color-muted-foreground)] [&_table]:w-full [&_table]:border-collapse [&_table]:my-3 [&_th]:border [&_th]:border-[var(--color-border)] [&_th]:px-2.5 [&_th]:py-1.5 [&_th]:text-left [&_th]:bg-[var(--color-muted)] [&_td]:border [&_td]:border-[var(--color-border)] [&_td]:px-2.5 [&_td]:py-1.5 [&_a]:text-emerald-400 [&_a]:underline">
        <ReactMarkdown
          remarkPlugins={[remarkGfm, remarkMath]}
          rehypePlugins={[rehypeKatex, rehypeHighlight]}
          components={{
            pre({ children }) {
              return <>{children}</>;
            },
            code({ className, children }) {
              return <CodeBlock className={className}>{children}</CodeBlock>;
            },
          }}
        >
          {content || (isStreaming && !hasReasoning ? "▍" : "")}
        </ReactMarkdown>
      </div>
    </div>
  );
};
