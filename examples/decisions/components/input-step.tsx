import type { InputMode } from "@/lib/schema";
import { StepCard } from "./step-card";

interface InputStepProps {
  readonly mode: InputMode;
  readonly input: string;
  readonly error: string | null;
  readonly setMode: (mode: InputMode) => void;
  readonly setInput: (input: string) => void;
}

export function InputStep({
  mode,
  input,
  error,
  setMode,
  setInput,
}: InputStepProps) {
  return (
    <StepCard id="input" step={4} title="Input">
      <div className="segmented" role="group" aria-label="Input format">
        <button aria-pressed={mode === "text"} onClick={() => setMode("text")}>
          Text
        </button>
        <button aria-pressed={mode === "json"} onClick={() => setMode("json")}>
          JSON
        </button>
      </div>
      <div className="row-between input-heading">
        <label htmlFor="decision-input">Decision input</label>
        <span className="control-row">
          <span className="muted">{input.length} chars</span>
          {mode === "json" && (
            <span className={`pill ${error ? "waiting" : "success"}`}>
              {error ? "Invalid JSON" : "Valid JSON"}
            </span>
          )}
        </span>
      </div>
      <textarea
        id="decision-input"
        className={mode === "json" ? "editor" : undefined}
        rows={5}
        value={input}
        onChange={(event) => setInput(event.currentTarget.value)}
        aria-invalid={!!error}
        aria-describedby={error ? "input-error" : undefined}
        spellCheck={mode === "text"}
      />
      {error && (
        <p id="input-error" className="field-error">
          {error}
        </p>
      )}
    </StepCard>
  );
}
