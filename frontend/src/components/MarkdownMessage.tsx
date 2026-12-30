import React, { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import rehypeHighlight from "rehype-highlight";
import { ChevronRight } from "lucide-react";
import { openExternal } from "../lib/format";
import { CopyButton } from "./ui";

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
  const match = /language-(\w+)/.exec(className || "");
  const lang = match ? match[1] : "text";
  const isInline = !className && typeof children === "string" && !children.includes("\n");

  if (isInline) {
    return (
      <code className="rounded bg-hover px-1.5 py-0.5 text-[0.9em]">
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

  return (
    <div className="my-3 overflow-hidden rounded-lg border border-line" style={{ backgroundColor: "var(--hljs-bg)" }}>
      <div className="flex h-8 items-center justify-between border-b border-line pl-3.5 pr-1 text-xs text-dim">
        {lang}
        <CopyButton text={extractText(children).replace(/\n$/, "")} label="Copy code" />
      </div>
      <pre className="p-3.5 text-xs leading-relaxed">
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
  const thinking = isStreaming && hasReasoning && !content;
  // Follows the model until the user opens or closes it.
  const [override, setOverride] = useState<boolean | null>(null);
  const isOpen = override ?? thinking;

  return (
    <div className="space-y-2.5 text-sm leading-relaxed">
      {hasReasoning && (
        <div>
          <button
            type="button"
            aria-expanded={isOpen}
            onClick={() => setOverride(!isOpen)}
            className="flex items-center gap-1 text-[13px] text-dim hover:text-fg"
          >
            <ChevronRight className={`size-3.5 transition-transform ${isOpen ? "rotate-90" : ""}`} />
            <span className={thinking ? "animate-pulse" : ""}>{thinking ? "Thinking" : "Thoughts"}</span>
          </button>
          {isOpen && (
            <div className="selectable mt-1.5 max-h-72 overflow-y-auto whitespace-pre-wrap border-l-2 border-line-strong pl-3.5 text-[13px] text-dim">
              {reasoning}
            </div>
          )}
        </div>
      )}

      <div className="markdown-body [&_h1]:text-xl [&_h2]:text-lg [&_h3]:text-base [&_h1]:font-semibold [&_h2]:font-semibold [&_h3]:font-semibold [&_h1]:mt-5 [&_h2]:mt-5 [&_h3]:mt-4 [&_h1]:mb-2 [&_h2]:mb-2 [&_h3]:mb-1 max-w-none break-words [&_p]:my-2 [&_p:first-child]:mt-0 [&_p:last-child]:mb-0 [&_ul]:list-disc [&_ul]:pl-5 [&_ul]:my-2 [&_ol]:list-decimal [&_ol]:pl-5 [&_ol]:my-2 [&_blockquote]:border-l-2 [&_blockquote]:border-line-strong [&_blockquote]:pl-3 [&_blockquote]:text-dim [&_table]:w-full [&_table]:border-collapse [&_table]:my-3 [&_th]:border [&_th]:border-line [&_th]:px-2.5 [&_th]:py-1.5 [&_th]:text-left [&_th]:bg-card [&_td]:border [&_td]:border-line [&_td]:px-2.5 [&_td]:py-1.5 [&_a]:text-link [&_a]:underline">
        <ReactMarkdown
          remarkPlugins={[remarkGfm, remarkMath]}
          rehypePlugins={[rehypeKatex, rehypeHighlight]}
          components={{
            // A link must not replace the app itself.
            a({ href, children }) {
              return (
                <a
                  href={href}
                  onClick={(e) => {
                    e.preventDefault();
                    if (href && /^https?:/.test(href)) void openExternal(href);
                  }}
                >
                  {children}
                </a>
              );
            },
            // Remote images would tell their server what was generated here.
            img({ alt, src }) {
              return <span className="text-dim">[image: {alt || String(src ?? "")}]</span>;
            },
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
