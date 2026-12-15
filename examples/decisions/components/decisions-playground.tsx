"use client";

import { useEffect, useState } from "react";
import {
  generateAvailabilityCode,
  generateExecutionCode,
  generateSessionCode,
} from "@/lib/codegen";
import {
  defaultJsonInput,
  defaultQuestions,
  defaultTextInput,
  draftsToQuestions,
  errorMessage,
  parseInputState,
  parseQuestionsJson,
  questionsFingerprint,
  questionsToDrafts,
  type InputMode,
  type InputState,
} from "@/lib/schema";
import { decodeShareHash, encodeShareHash } from "@/lib/share";
import { useDecisionOperations } from "@/lib/use-decision-operations";
import { AvailabilityStep } from "./availability-step";
import { BrowserNotice, useBrowserSupport } from "./browser-notice";
import { ConfigurationStep, type EditorMode } from "./configuration-step";
import { ExecutionStep } from "./execution-step";
import { InputStep } from "./input-step";
import { PlaygroundHeader } from "./playground-header";
import { SessionStep } from "./session-step";

export function DecisionsPlayground() {
  const support = useBrowserSupport();
  const [editorMode, setEditorMode] = useState<EditorMode>("visual");
  const [drafts, setDrafts] = useState(() =>
    questionsToDrafts(defaultQuestions),
  );
  const [questionsJson, setQuestionsJson] = useState(() =>
    JSON.stringify(defaultQuestions, null, 2),
  );
  const [inputMode, setInputMode] = useState<InputMode>("text");
  const [textInput, setTextInput] = useState(defaultTextInput);
  const [jsonInput, setJsonInput] = useState(defaultJsonInput);
  const [useAbort, setUseAbort] = useState(true);

  useEffect(() => {
    const shared = decodeShareHash(window.location.hash);
    if (!shared) return;
    setDrafts(questionsToDrafts(shared.questions));
    setQuestionsJson(JSON.stringify(shared.questions, null, 2));
    setInputMode(shared.inputMode);
    setTextInput(shared.textInput);
    setJsonInput(shared.jsonInput);
  }, []);

  const validation =
    editorMode === "visual"
      ? draftsToQuestions(drafts)
      : parseQuestionsJson(questionsJson);
  const questionError =
    "errors" in validation ? (validation.errors[0] ?? null) : validation.error;
  const { questions } = validation;
  const fingerprint = questions ? questionsFingerprint(questions) : null;
  const inputValue = inputMode === "text" ? textInput : jsonInput;
  let input: InputState | null = null;
  let inputError: string | null = null;
  try {
    input = parseInputState(inputMode, inputValue);
  } catch (error) {
    inputError = errorMessage(error);
  }

  const operations = useDecisionOperations({
    questions,
    fingerprint,
    input,
    inputKey: `${inputMode}:${inputValue}`,
    useAbort,
  });
  const stale = !!(
    operations.session &&
    fingerprint &&
    operations.session.fingerprint !== fingerprint
  );

  function changeEditor(mode: EditorMode) {
    if (!questions || mode === editorMode) return;
    if (mode === "visual") setDrafts(questionsToDrafts(questions));
    else setQuestionsJson(JSON.stringify(questions, null, 2));
    setEditorMode(mode);
  }

  return (
    <>
      <PlaygroundHeader
        getShareUrl={
          questions
            ? () => {
                const url = new URL(window.location.href);
                url.hash = encodeShareHash({
                  questions,
                  inputMode,
                  textInput,
                  jsonInput,
                });
                return url.href;
              }
            : undefined
        }
      />
      <main className="shell playground">
        <BrowserNotice support={support} />
        <div className="playground-grid">
          <ConfigurationStep
            mode={editorMode}
            onModeChange={changeEditor}
            drafts={drafts}
            setDrafts={setDrafts}
            json={questionsJson}
            setJson={setQuestionsJson}
            error={questionError}
            useAbort={useAbort}
            setUseAbort={setUseAbort}
          />
          <div className="workflow">
            <AvailabilityStep
              enabled={!!questions}
              state={operations.availability}
              code={questions ? generateAvailabilityCode(questions) : null}
              onCheck={operations.checkAvailability}
            />
            <SessionStep
              enabled={
                !!questions &&
                (support === "available" || support === "polyfill")
              }
              active={!!operations.session}
              stale={stale}
              invalid={!questions}
              sessionElapsed={operations.session?.elapsed}
              creation={operations.creation}
              code={questions ? generateSessionCode(questions, useAbort) : null}
              onCreate={operations.createSession}
              onAbort={operations.abortCreation}
              onDestroy={operations.destroySession}
            />
            <InputStep
              mode={inputMode}
              input={inputValue}
              error={inputError}
              setMode={setInputMode}
              setInput={inputMode === "text" ? setTextInput : setJsonInput}
            />
            <ExecutionStep
              enabled={
                !!operations.session && !!questions && !stale && input !== null
              }
              execution={operations.execution}
              code={
                questions && input !== null
                  ? generateExecutionCode(input, useAbort)
                  : null
              }
              onDecide={operations.decide}
              onAbort={operations.abortDecision}
            />
          </div>
        </div>
      </main>
    </>
  );
}
