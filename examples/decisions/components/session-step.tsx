import { LoaderCircle, Play, RotateCw, Trash2 } from "lucide-react";
import type { CreationState } from "@/lib/use-decision-operations";
import { CodeDisclosure } from "./code-disclosure";
import { ElapsedTime, StepCard } from "./step-card";

interface SessionStepProps {
  readonly enabled: boolean;
  readonly active: boolean;
  readonly stale: boolean;
  readonly invalid: boolean;
  readonly sessionElapsed?: number;
  readonly creation: CreationState | null;
  readonly getCode: () => string | null;
  readonly onCreate: () => void;
  readonly onAbort: () => void;
  readonly onDestroy: () => void;
}

export function SessionStep({
  enabled,
  active,
  stale,
  invalid,
  sessionElapsed,
  creation,
  getCode,
  onCreate,
  onAbort,
  onDestroy,
}: SessionStepProps) {
  const pending = creation?.status === "pending" ? creation : null;
  return (
    <StepCard id="session" step={3} title="Decision session">
      <div className="control-row">
        {!active && (
          <button
            className="button primary"
            disabled={!enabled || !!pending}
            onClick={onCreate}
          >
            <Play size={15} aria-hidden="true" />
            Create Decision Model
          </button>
        )}
        {active && (
          <>
            <span
              role="status"
              className={`pill ${stale || invalid ? "waiting" : "success"}`}
            >
              {stale ? "Session stale" : "Session active"}
            </span>
            <ElapsedTime elapsed={sessionElapsed} />
            <button className="button danger" onClick={onDestroy}>
              <Trash2 size={16} aria-hidden="true" />
              Destroy Session
            </button>
          </>
        )}
        {stale && (
          <button
            className="button primary"
            disabled={!enabled}
            onClick={onCreate}
          >
            <RotateCw size={15} aria-hidden="true" />
            Recreate Session
          </button>
        )}
      </div>
      {stale && (
        <p className="muted">
          The questions have changed. Recreate the session to run decisions.
        </p>
      )}
      {active && invalid && (
        <p className="muted">
          Fix the question configuration to use this session.
        </p>
      )}
      {pending && (
        <div className="operation">
          <div className="control-row">
            <LoaderCircle
              size={16}
              className="animate-spin"
              aria-hidden="true"
            />
            <span role="status">
              {pending.progress === undefined
                ? "Creating session…"
                : `Downloading model${pending.progress === null ? "…" : ` · ${Math.round(pending.progress * 100)}%`}`}
            </span>
            <ElapsedTime startedAt={pending.startedAt} />
            {pending.canAbort && (
              <button className="button small" onClick={onAbort}>
                Abort
              </button>
            )}
          </div>
          {pending.progress !== undefined && (
            <progress
              aria-label="Model download"
              max={1}
              value={pending.progress ?? undefined}
            />
          )}
        </div>
      )}
      {creation?.status === "error" && (
        <div className="control-row">
          <p role="alert" className="field-error">
            {creation.message}
          </p>
          <ElapsedTime elapsed={creation.elapsed} />
        </div>
      )}
      <CodeDisclosure
        title="View Session Creation Code"
        getCode={getCode}
        note="Bind createSession directly to the Create Decision Model button."
      />
    </StepCard>
  );
}
