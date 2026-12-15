import { ChevronRight, Plus, Trash2 } from "lucide-react";
import {
  useState,
  type ChangeEvent,
  type ClipboardEvent,
  type Dispatch,
  type SetStateAction,
} from "react";
import type {
  ChoiceDraft,
  DecisionQuestionType,
  QuestionDraft,
  ScoreLevelDraft,
} from "@/lib/schema";
import { StepCard } from "./step-card";

export type EditorMode = "visual" | "json";

interface ConfigurationStepProps {
  readonly mode: EditorMode;
  readonly onModeChange: (mode: EditorMode) => void;
  readonly drafts: QuestionDraft[];
  readonly setDrafts: Dispatch<SetStateAction<QuestionDraft[]>>;
  readonly json: string;
  readonly setJson: (json: string) => void;
  readonly error: string | null;
  readonly useAbort: boolean;
  readonly setUseAbort: (enabled: boolean) => void;
}

const questionTypes: Record<DecisionQuestionType, string> = {
  boolean: "Boolean · P(true)",
  choice: "Choice · Option distribution",
  score: "Score · Expected value",
};

let draftNumber = 0;

function newUid() {
  return `draft-${++draftNumber}`;
}

function newChoice(): ChoiceDraft {
  return { uid: newUid(), label: "", description: null };
}

function newScore(): ScoreLevelDraft {
  return { uid: newUid(), description: "" };
}

export function ConfigurationStep({
  mode,
  onModeChange,
  drafts,
  setDrafts,
  json,
  setJson,
  error,
  useAbort,
  setUseAbort,
}: ConfigurationStepProps) {
  return (
    <StepCard id="configuration" step={1} title="Configuration">
      <div
        className="segmented"
        role="group"
        aria-label="Question editor"
        aria-describedby={error ? "question-error" : undefined}
      >
        <button
          aria-pressed={mode === "visual"}
          disabled={mode !== "visual" && !!error}
          onClick={() => onModeChange("visual")}
        >
          Visual Builder
        </button>
        <button
          aria-pressed={mode === "json"}
          disabled={mode !== "json" && !!error}
          onClick={() => onModeChange("json")}
        >
          Questions JSON
        </button>
      </div>
      {error && (
        <p id="question-error" role="status" className="field-error">
          {error} Fix this to switch editors.
        </p>
      )}

      {mode === "json" ? (
        <label className="field">
          <span className="field-heading">
            Questions JSON{" "}
            {!error && <span className="pill success">Valid</span>}
          </span>
          <textarea
            className="editor"
            aria-invalid={!!error}
            value={json}
            rows={14}
            onChange={(event) => setJson(event.currentTarget.value)}
            spellCheck={false}
          />
        </label>
      ) : (
        <div className="stack">
          <div className="row-between">
            <h3>
              Questions <span className="muted">({drafts.length})</span>
            </h3>
            <button
              className="button"
              disabled={drafts.length >= 16}
              onClick={() => {
                const draft: QuestionDraft = {
                  uid: newUid(),
                  id: "",
                  type: "boolean",
                  instructions: "",
                  choices: [],
                  scores: [],
                };
                setDrafts((previous) => [...previous, draft]);
              }}
            >
              <Plus size={15} aria-hidden="true" />
              Add question
            </button>
          </div>
          <p className="muted" id="question-text-escapes">
            Fields with escaped line breaks show <code>{"\\n"}</code> or{" "}
            <code>{"\\r"}</code>. In those fields, use <code>{"\\\\"}</code> for
            a literal backslash.
          </p>
          {drafts.map((draft) => (
            <QuestionEditor
              key={draft.uid}
              draft={draft}
              update={(change) =>
                setDrafts((previous) =>
                  previous.map((item) =>
                    item.uid === draft.uid ? { ...item, ...change } : item,
                  ),
                )
              }
              remove={() =>
                setDrafts((previous) =>
                  previous.filter((item) => item.uid !== draft.uid),
                )
              }
            />
          ))}
        </div>
      )}

      <details className="advanced">
        <summary>
          <ChevronRight size={16} aria-hidden="true" />
          Advanced Session Configuration
        </summary>
        <label>
          <input
            type="checkbox"
            checked={useAbort}
            onChange={(event) => setUseAbort(event.currentTarget.checked)}
          />{" "}
          Use Abort Signal for Cancellations
        </label>
      </details>
    </StepCard>
  );
}

interface QuestionEditorProps {
  readonly draft: QuestionDraft;
  readonly update: (change: Partial<QuestionDraft>) => void;
  readonly remove: () => void;
}

function QuestionEditor({ draft, update, remove }: QuestionEditorProps) {
  const { id, type, instructions, choices, scores } = draft;
  return (
    <article className="question-editor">
      <div className="question-fields">
        <label className="field">
          Question ID
          <DraftTextField
            className="identifier"
            value={id}
            onValueChange={(id) => update({ id })}
            spellCheck={false}
          />
        </label>
        <label className="field">
          Question Type
          <select
            value={type}
            onChange={(event) => {
              const next = event.currentTarget.value as DecisionQuestionType;
              update({
                type: next,
                choices:
                  next === "choice" && !choices.length
                    ? [newChoice(), newChoice()]
                    : choices,
                scores:
                  next === "score" && !scores.length
                    ? [newScore(), newScore()]
                    : scores,
              });
            }}
          >
            {Object.entries(questionTypes).map(([value, label]) => (
              <option key={value} value={value}>
                {label}
              </option>
            ))}
          </select>
        </label>
        <button
          className="button icon-button danger"
          aria-label={`Remove question${id ? ` ${id}` : ""}`}
          onClick={remove}
        >
          <Trash2 size={16} aria-hidden="true" />
        </button>
      </div>
      <label className="field">
        Instructions
        <DraftTextField
          value={instructions}
          rows={2}
          onValueChange={(instructions) => update({ instructions })}
        />
      </label>

      {type === "choice" && (
        <div className="criteria">
          <div className="row-between">
            <h4>Choices</h4>
            <button
              className="button small"
              disabled={choices.length >= 26}
              onClick={() => update({ choices: [...choices, newChoice()] })}
            >
              <Plus size={14} aria-hidden="true" />
              Add choice
            </button>
          </div>
          {choices.map((choice, index) => (
            <div className="choice-row" key={choice.uid}>
              <DraftTextField
                aria-label={`Choice ${index + 1} label`}
                className="identifier"
                placeholder="Label"
                value={choice.label}
                spellCheck={false}
                onValueChange={(label) => {
                  update({
                    choices: choices.map((item) =>
                      item.uid === choice.uid ? { ...item, label } : item,
                    ),
                  });
                }}
              />
              <DraftTextField
                aria-label={`Choice ${index + 1} description`}
                placeholder="Optional description"
                value={choice.description ?? ""}
                onValueChange={(value) => {
                  update({
                    choices: choices.map((item) =>
                      item.uid === choice.uid
                        ? { ...item, description: value.trim() ? value : null }
                        : item,
                    ),
                  });
                }}
              />
              <button
                className="button icon-button danger"
                aria-label={`Remove choice ${index + 1}`}
                onClick={() =>
                  update({
                    choices: choices.filter((item) => item.uid !== choice.uid),
                  })
                }
              >
                <Trash2 size={15} aria-hidden="true" />
              </button>
            </div>
          ))}
        </div>
      )}

      {type === "score" && (
        <div className="criteria">
          <div className="row-between">
            <h4>Rubric levels</h4>
            <button
              className="button small"
              disabled={scores.length >= 11}
              onClick={() => update({ scores: [...scores, newScore()] })}
            >
              <Plus size={14} aria-hidden="true" />
              Add level
            </button>
          </div>
          {scores.map((score, index) => (
            <div className="score-row" key={score.uid}>
              <span className="score-index">{index}</span>
              <DraftTextField
                aria-label={`Score ${index} description`}
                placeholder="Level description"
                value={score.description}
                onValueChange={(description) => {
                  update({
                    scores: scores.map((item) =>
                      item.uid === score.uid ? { ...item, description } : item,
                    ),
                  });
                }}
              />
              <button
                className="button icon-button danger"
                aria-label={`Remove score level ${index}`}
                onClick={() =>
                  update({
                    scores: scores.filter((item) => item.uid !== score.uid),
                  })
                }
              >
                <Trash2 size={15} aria-hidden="true" />
              </button>
            </div>
          ))}
        </div>
      )}
    </article>
  );
}

interface DraftTextFieldProps {
  readonly value: string;
  readonly onValueChange: (value: string) => void;
  readonly rows?: number;
  readonly "aria-label"?: string;
  readonly className?: string;
  readonly placeholder?: string;
  readonly spellCheck?: boolean;
}

const escapes = { n: "\n", r: "\r", "\\": "\\" } as const;

function DraftTextField({
  value,
  onValueChange,
  rows,
  ...attributes
}: DraftTextFieldProps) {
  const [edit, setEdit] = useState<{ text: string; value: string }>();
  const multiline = rows !== undefined;
  const needsEscapes = (text: string) =>
    (multiline ? /\r/ : /[\r\n]/).test(text);
  const escapedMode = edit !== undefined || needsEscapes(value);

  function encode(text: string) {
    const escaped = text.replaceAll("\\", "\\\\").replaceAll("\r", "\\r");
    return multiline ? escaped : escaped.replaceAll("\n", "\\n");
  }

  function updateEscapedText(text: string) {
    const decoded = text.replace(
      /\\([nr\\])/g,
      (_, escape: keyof typeof escapes) => escapes[escape],
    );
    // Keep the spelling the user is typing, including an unfinished escape.
    setEdit({ text, value: decoded });
    onValueChange(decoded);
  }

  function onChange(
    event: ChangeEvent<HTMLInputElement | HTMLTextAreaElement>,
  ) {
    const text = event.currentTarget.value;
    if (escapedMode) updateEscapedText(text);
    else onValueChange(text);
  }

  function onPaste(
    event: ClipboardEvent<HTMLInputElement | HTMLTextAreaElement>,
  ) {
    const pasted = event.clipboardData.getData("text/plain");
    // Inputs strip line breaks on paste. Textareas normalize carriage returns.
    if (!needsEscapes(pasted)) return;
    event.preventDefault();
    const field = event.currentTarget;
    const start = field.selectionStart ?? field.value.length;
    const end = field.selectionEnd ?? start;

    if (escapedMode) {
      field.setRangeText(encode(pasted), start, end, "end");
    } else {
      const leadingText = encode(field.value.slice(0, start) + pasted);
      const trailingText = encode(field.value.slice(end));
      field.setRangeText(
        leadingText + trailingText,
        0,
        field.value.length,
        "end",
      );
      field.setSelectionRange(leadingText.length, leadingText.length);
    }
    updateEscapedText(field.value);
  }

  const props = {
    ...attributes,
    "aria-describedby": escapedMode ? "question-text-escapes" : undefined,
    value:
      edit?.value === value ? edit.text : escapedMode ? encode(value) : value,
    onChange,
    onPaste,
  };
  return (
    <span className="draft-text-field">
      {escapedMode && (
        <span className="muted" aria-hidden="true">
          Escaped text
        </span>
      )}
      {rows === undefined ? (
        <input {...props} />
      ) : (
        <textarea {...props} rows={rows} />
      )}
    </span>
  );
}
