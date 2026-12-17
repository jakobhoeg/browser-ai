import { ArrowRight, Sparkles } from "lucide-react";
import { useCallback } from "react";
import { normalizeResult } from "@/lib/result";
import type { ExecutionState } from "@/lib/use-decision-operations";
import { CodeDisclosure } from "./code-disclosure";
import { ElapsedTime, StepCard } from "./step-card";

interface ExecutionStepProps {
  readonly enabled: boolean;
  readonly execution: ExecutionState | null;
  readonly getCode: () => string | null;
  readonly onDecide: () => void;
  readonly onAbort: () => void;
}

function percentage(value: number) {
  return `${(value * 100).toFixed(1)}%`;
}

export function ExecutionStep({
  enabled,
  execution,
  getCode,
  onDecide,
  onAbort,
}: ExecutionStepProps) {
  const pending = execution?.status === "pending";
  const result = execution?.status === "done" ? execution.result : null;
  const getResultJson = useCallback(
    () => (result ? JSON.stringify(result, null, 2) : null),
    [result],
  );
  return (
    <StepCard id="execution" step={5} title="Execution">
      <div className="control-row">
        <button
          className="button primary"
          disabled={!enabled || pending}
          onClick={onDecide}
        >
          Decide <ArrowRight size={16} aria-hidden="true" />
        </button>
        {pending && execution.canAbort && (
          <button className="button" onClick={onAbort}>
            Abort
          </button>
        )}
      </div>
      <div className="output">
        <div className="row-between">
          <h3>
            <Sparkles size={17} aria-hidden="true" />
            Execution output
          </h3>
          {pending && <ElapsedTime startedAt={execution.startedAt} />}
          {execution && execution.status !== "pending" && (
            <ElapsedTime elapsed={execution.elapsed} />
          )}
        </div>
        {!execution && (
          <p className="muted">
            Run a decision to see its answers and probabilities.
          </p>
        )}
        {pending && (
          <p role="status" className="muted">
            Deciding…
          </p>
        )}
        {execution?.status === "error" && (
          <p role="alert" className="field-error">
            {execution.message}
          </p>
        )}
        {execution?.status === "done" && (
          <>
            {normalizeResult(execution.questions, execution.result).map(
              ({
                id,
                type,
                instructions,
                confidence,
                winner,
                probability,
                score,
                bars,
              }) => (
                <article key={id} className="result-card">
                  <div className="row-between">
                    <span className="pill">{type}</span>
                    {confidence !== undefined && (
                      <span className="muted">
                        {percentage(confidence)} confidence
                      </span>
                    )}
                  </div>
                  <h4>
                    <code>{id}</code>
                    {winner !== undefined && (
                      <>
                        {" "}
                        <span aria-hidden="true">→</span> {winner}
                      </>
                    )}
                  </h4>
                  <p className="muted">{instructions}</p>
                  {probability !== undefined && (
                    <p className="measure">P(true) {percentage(probability)}</p>
                  )}
                  {score && (
                    <p className="measure">
                      Score {score.value.toFixed(2)} / {score.max}
                    </p>
                  )}
                  {bars.map((bar) => (
                    <div className="probability" key={bar.label}>
                      <div className="row-between">
                        <span>
                          {bar.label}
                          {bar.description && ` · ${bar.description}`}
                        </span>
                        <span>{percentage(bar.probability)}</span>
                      </div>
                      <meter
                        aria-label={`${bar.label} probability`}
                        min={0}
                        max={1}
                        value={bar.probability}
                      />
                    </div>
                  ))}
                </article>
              ),
            )}
            <CodeDisclosure
              title="Raw AI SDK Result JSON"
              getCode={getResultJson}
            />
          </>
        )}
      </div>
      <CodeDisclosure
        title="View Execution Code"
        getCode={getCode}
        note="Save the Step 3 snippet as session.ts beside this module."
      />
    </StepCard>
  );
}
