"use client";

import { useEffect, useState, type ReactNode } from "react";

interface StepCardProps {
  readonly id: string;
  readonly step: number;
  readonly title: string;
  readonly children: ReactNode;
}

export function StepCard({ id, step, title, children }: StepCardProps) {
  return (
    <section className="step-card" aria-labelledby={id}>
      <div className="step-heading">
        <span className="step-number" aria-label={`Step ${step}`}>
          {step}
        </span>
        <h2 id={id}>{title}</h2>
      </div>
      {children}
    </section>
  );
}

export function ElapsedTime({
  startedAt,
  elapsed,
}: {
  readonly startedAt?: number;
  readonly elapsed?: number;
}) {
  const [now, setNow] = useState<number>();
  useEffect(() => {
    if (startedAt === undefined) return;
    const timer = window.setInterval(() => setNow(performance.now()), 100);
    return () => window.clearInterval(timer);
  }, [startedAt]);
  const time =
    elapsed ??
    (startedAt === undefined
      ? undefined
      : Math.max(0, (now ?? startedAt) - startedAt));
  return time === undefined ? null : (
    <span className="timing">{Math.round(time)} ms</span>
  );
}
