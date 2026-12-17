"use client";

import { ChevronRight, CodeXml, Copy } from "lucide-react";
import { useMemo, useState } from "react";
import { useCopy } from "@/lib/use-copy";

interface CodeDisclosureProps {
  readonly title: string;
  readonly getCode: () => string | null;
  readonly note?: string;
}

export function CodeDisclosure({ title, getCode, note }: CodeDisclosureProps) {
  const [open, setOpen] = useState(false);
  const code = useMemo(() => (open ? getCode() : null), [open, getCode]);
  const { copy, feedback } = useCopy();

  return (
    <details
      className="code-disclosure"
      onToggle={(event) => setOpen(event.currentTarget.open)}
    >
      <summary>
        <ChevronRight size={16} aria-hidden="true" />
        <CodeXml size={18} aria-hidden="true" />
        {title}
      </summary>
      {note && <p className="muted">{note}</p>}
      {open &&
        (code !== null ? (
          <div className="code-content">
            <button
              className="button copy-code"
              onClick={() => void copy(code)}
            >
              <Copy size={14} aria-hidden="true" />
              {feedback === "copied" ? "Copied!" : "Copy"}
            </button>
            <pre tabIndex={0}>
              <code>{code}</code>
            </pre>
          </div>
        ) : (
          <p className="muted">
            Fix the validation errors to generate this example.
          </p>
        ))}
      {feedback && (
        <p
          role="status"
          className={feedback === "copied" ? "sr-only" : "field-error"}
        >
          {feedback === "copied" ? "Code copied." : "Could not copy the code."}
        </p>
      )}
    </details>
  );
}
