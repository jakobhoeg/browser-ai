"use client";

import type {} from "@browser-ai/decisions/native";
import { CircleCheck, Info } from "lucide-react";
import { useEffect, useState } from "react";

type BrowserSupport = "checking" | "missing" | "available" | "polyfill";

export function useBrowserSupport(): BrowserSupport {
  const [support, setSupport] = useState<BrowserSupport>("checking");
  useEffect(() => {
    const api = window.DecisionModel;
    if (
      typeof api !== "function" ||
      typeof api.availability !== "function" ||
      typeof api.create !== "function"
    ) {
      setSupport("missing");
      return;
    }
    const { webai } = window as Window & {
      webai?: {
        decisions?: { isPolyfilled?: boolean };
        classifier?: { isPolyfilled?: boolean };
      };
    };
    setSupport(
      webai?.decisions?.isPolyfilled === true ||
        webai?.classifier?.isPolyfilled === true
        ? "polyfill"
        : "available",
    );
  }, []);
  return support;
}

export function BrowserNotice({
  support,
}: {
  readonly support: BrowserSupport;
}) {
  const native = support === "available";
  return (
    <aside
      className={`browser-notice${native ? " browser-notice-ready" : ""}`}
      aria-live="polite"
    >
      {native ? (
        <CircleCheck size={19} aria-hidden="true" />
      ) : (
        <Info size={19} aria-hidden="true" />
      )}
      <div>
        {support === "checking" && <p>Checking browser support…</p>}
        {support === "missing" && (
          <>
            <strong>Enable Chrome’s Decisions API</strong>
            <p>
              In Chrome 160 or newer, enable <code>#decisions-api</code> with
              EmbeddingGemma V1 in <code>chrome://flags</code>, relaunch Chrome,
              and turn on On-device AI in Settings.
            </p>
          </>
        )}
        {support === "available" && (
          <>
            <strong>Decisions API detected</strong>
            <p>
              Check model readiness in Step 2. Score questions require Chrome
              160’s zero-based score result.
            </p>
          </>
        )}
        {support === "polyfill" && (
          <>
            <strong>WebAI Studio extension detected</strong>
            <p>
              Use Chrome’s native Decisions API for this example. WebAI Studio
              0.12.11 returns probability arrays, while the adapter expects
              probabilities keyed by label.
            </p>
          </>
        )}
      </div>
    </aside>
  );
}
