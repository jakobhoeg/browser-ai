import { Search } from "lucide-react";
import type { AvailabilityState } from "@/lib/use-decision-operations";
import { CodeDisclosure } from "./code-disclosure";
import { ElapsedTime, StepCard } from "./step-card";

interface AvailabilityStepProps {
  readonly enabled: boolean;
  readonly state: AvailabilityState | null;
  readonly code: string | null;
  readonly onCheck: () => void;
}

export function AvailabilityStep({
  enabled,
  state,
  code,
  onCheck,
}: AvailabilityStepProps) {
  return (
    <StepCard id="availability" step={2} title="Model availability">
      <div className="control-row">
        <button
          className="button"
          disabled={!enabled || state?.status === "pending"}
          onClick={onCheck}
        >
          <Search size={16} aria-hidden="true" />
          Check Availability
        </button>
        {state?.status === "pending" && (
          <>
            <span role="status" className="pill waiting">
              Checking…
            </span>
            <ElapsedTime startedAt={state.startedAt} />
          </>
        )}
        {state?.status === "done" && (
          <>
            <span
              role="status"
              className={`pill ${state.readiness === "available" ? "success" : "waiting"}`}
            >
              {state.readiness}
            </span>
            <ElapsedTime elapsed={state.elapsed} />
          </>
        )}
        {state?.status === "error" && <ElapsedTime elapsed={state.elapsed} />}
      </div>
      {state?.status === "error" && (
        <p role="alert" className="field-error">
          {state.message}
        </p>
      )}
      <CodeDisclosure title="View Initialization Code" code={code} />
    </StepCard>
  );
}
