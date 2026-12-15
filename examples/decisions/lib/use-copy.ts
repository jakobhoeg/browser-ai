"use client";

import { useEffect, useRef, useState } from "react";

export function useCopy() {
  const [feedback, setFeedback] = useState<"copied" | "error" | null>(null);
  const timeout = useRef<number | undefined>(undefined);
  useEffect(() => () => window.clearTimeout(timeout.current), []);

  async function copy(value: string) {
    window.clearTimeout(timeout.current);
    try {
      await navigator.clipboard.writeText(value);
      setFeedback("copied");
    } catch {
      setFeedback("error");
    }
    timeout.current = window.setTimeout(() => setFeedback(null), 2500);
  }

  return { feedback, copy };
}
