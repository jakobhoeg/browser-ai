"use client";

import { ArrowUpRight, Moon, Share2, Sun, Workflow } from "lucide-react";
import { useTheme } from "next-themes";
import { useCopy } from "@/lib/use-copy";

export function PlaygroundHeader({
  getShareUrl,
}: {
  readonly getShareUrl?: () => string;
}) {
  const { setTheme } = useTheme();
  const { copy, feedback } = useCopy();

  return (
    <header className="playground-header">
      <div className="shell header-inner">
        <div className="brand">
          <span className="brand-icon">
            <Workflow size={26} aria-hidden="true" />
          </span>
          <div>
            <h1>Decisions Playground</h1>
            <p>
              Run Boolean, choice, and score questions on-device with the Vercel
              AI SDK.
            </p>
          </div>
        </div>
        <div className="header-actions">
          <button
            className="button icon-button"
            aria-label="Toggle color theme"
            onClick={() =>
              setTheme(
                document.documentElement.classList.contains("dark")
                  ? "light"
                  : "dark",
              )
            }
          >
            <Moon className="dark:hidden" size={17} aria-hidden="true" />
            <Sun className="hidden dark:block" size={17} aria-hidden="true" />
          </button>
          <button
            className="button"
            disabled={!getShareUrl}
            onClick={() => getShareUrl && void copy(getShareUrl())}
          >
            <Share2 size={16} aria-hidden="true" />
            {feedback === "copied" ? "Copied!" : "Share"}
          </button>
          <a
            className="button"
            href="https://ai-sdk.dev/docs/ai-sdk-core/decisions"
            target="_blank"
            rel="noreferrer"
          >
            Read the docs <ArrowUpRight size={16} aria-hidden="true" />
          </a>
          {feedback && (
            <span
              role="status"
              className={feedback === "copied" ? "sr-only" : "field-error"}
            >
              {feedback === "copied"
                ? "Share link copied."
                : "Could not copy the share link."}
            </span>
          )}
        </div>
      </div>
    </header>
  );
}
