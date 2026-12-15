"use client";

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { experimental_decide } from "ai";
import {
  createBrowserDecisionModel,
  getBrowserDecisionModelAvailability,
} from "@browser-ai/decisions/ai-sdk";
import type { DecisionResult } from "./result";
import { errorMessage, type InputState, type Questions } from "./schema";

type Model = Awaited<ReturnType<typeof createBrowserDecisionModel>>;
type Readiness = Awaited<
  ReturnType<typeof getBrowserDecisionModelAvailability>
>;

interface Configuration {
  questions: Questions | null;
  fingerprint: string | null;
  input: InputState | null;
  inputKey: string;
  useAbort: boolean;
}

interface Operation {
  startedAt: number;
  controller?: AbortController;
}

type Pending = { status: "pending"; startedAt: number; canAbort: boolean };
type Failure = { status: "error"; message: string; elapsed: number };
export type AvailabilityState =
  | Pending
  | Failure
  | { status: "done"; readiness: Readiness; elapsed: number };
export type CreationState = (Pending & { progress?: number | null }) | Failure;
export type ExecutionState =
  | Pending
  | Failure
  | {
      status: "done";
      questions: Questions;
      result: DecisionResult;
      elapsed: number;
    };

interface Session {
  model: Model;
  fingerprint: string;
  elapsed: number;
}

function startOperation(useAbort = false): Operation {
  return {
    startedAt: performance.now(),
    controller: useAbort ? new AbortController() : undefined,
  };
}

function pendingState(operation: Operation): Pending {
  return {
    status: "pending",
    startedAt: operation.startedAt,
    canAbort: !!operation.controller,
  };
}

function elapsed(operation: Operation) {
  return performance.now() - operation.startedAt;
}

function failed(operation: Operation, error: unknown): Failure {
  return {
    status: "error",
    message: errorMessage(error),
    elapsed: elapsed(operation),
  };
}

export function useDecisionOperations(configuration: Configuration) {
  const current = useRef(configuration);
  const sessionRef = useRef<Session | null>(null);
  const availabilityRef = useRef<Operation | null>(null);
  const creationRef = useRef<Operation | null>(null);
  const executionRef = useRef<Operation | null>(null);
  const outputRevision = useRef(0);
  const [session, setSession] = useState<Session | null>(null);
  const [availability, setAvailability] = useState<AvailabilityState | null>(
    null,
  );
  const [creation, setCreation] = useState<CreationState | null>(null);
  const [execution, setExecution] = useState<ExecutionState | null>(null);

  useLayoutEffect(() => {
    const previous = current.current;
    current.current = configuration;
    const questionsChanged = previous.fingerprint !== configuration.fingerprint;

    if (questionsChanged) {
      availabilityRef.current = null;
      setAvailability(null);
      const creating = creationRef.current;
      if (creating) {
        creationRef.current = null;
        creating.controller?.abort();
        setCreation(
          failed(creating, "Questions changed during session creation."),
        );
      }
    }
    if (questionsChanged || previous.inputKey !== configuration.inputKey) {
      outputRevision.current++;
      setExecution((previous) =>
        previous?.status === "pending" ? previous : null,
      );
    }
  }, [configuration]);

  useEffect(
    () => () => {
      const creating = creationRef.current;
      const deciding = executionRef.current;
      const active = sessionRef.current;
      availabilityRef.current = null;
      creationRef.current = null;
      executionRef.current = null;
      sessionRef.current = null;
      creating?.controller?.abort();
      deciding?.controller?.abort();
      active?.model.destroy();
    },
    [],
  );

  async function checkAvailability() {
    const { questions } = current.current;
    if (!questions || availabilityRef.current) return;
    const operation = startOperation();
    availabilityRef.current = operation;
    setAvailability(pendingState(operation));
    try {
      const readiness = await getBrowserDecisionModelAvailability(questions);
      if (availabilityRef.current === operation)
        setAvailability({
          status: "done",
          readiness,
          elapsed: elapsed(operation),
        });
    } catch (error) {
      if (availabilityRef.current === operation)
        setAvailability(failed(operation, error));
    } finally {
      if (availabilityRef.current === operation) availabilityRef.current = null;
    }
  }

  function destroySession() {
    const request = executionRef.current;
    const active = sessionRef.current;
    executionRef.current = null;
    sessionRef.current = null;
    request?.controller?.abort();
    active?.model.destroy();
    setSession(null);
    setCreation(null);
    setExecution(null);
  }

  async function createSession() {
    const { questions, fingerprint, useAbort } = current.current;
    if (
      !questions ||
      !fingerprint ||
      creationRef.current ||
      sessionRef.current?.fingerprint === fingerprint
    )
      return;
    destroySession();

    const operation = startOperation(useAbort);
    creationRef.current = operation;
    const pending = pendingState(operation);
    setCreation(pending);

    try {
      // Chrome requires this call in the original click's activation for first-time setup.
      const model = await createBrowserDecisionModel(questions, {
        signal: operation.controller?.signal,
        onDownloadProgress(event) {
          if (creationRef.current !== operation) return;
          const progress =
            event.lengthComputable && event.total > 0
              ? Math.max(0, Math.min(1, event.loaded / event.total))
              : null;
          setCreation({ ...pending, progress });
        },
      });
      if (creationRef.current !== operation) {
        model.destroy();
        return;
      }
      const active = { model, fingerprint, elapsed: elapsed(operation) };
      sessionRef.current = active;
      setSession(active);
      setCreation(null);
    } catch (error) {
      if (creationRef.current === operation)
        setCreation(failed(operation, error));
    } finally {
      if (creationRef.current === operation) creationRef.current = null;
    }
  }

  function abortCreation() {
    const operation = creationRef.current;
    if (!operation?.controller) return;
    creationRef.current = null;
    operation.controller.abort();
    setCreation(failed(operation, "Session creation cancelled."));
  }

  async function decide() {
    const { questions, fingerprint, input, useAbort } = current.current;
    const active = sessionRef.current;
    if (
      !questions ||
      input === null ||
      !active ||
      active.fingerprint !== fingerprint ||
      executionRef.current
    )
      return;

    const operation = startOperation(useAbort);
    executionRef.current = operation;
    const revision = outputRevision.current;
    setExecution(pendingState(operation));
    try {
      const result = await experimental_decide({
        model: active.model,
        questions,
        state: input,
        abortSignal: operation.controller?.signal,
      });
      if (executionRef.current === operation) {
        setExecution(
          revision === outputRevision.current
            ? { status: "done", questions, result, elapsed: elapsed(operation) }
            : null,
        );
      }
    } catch (error) {
      if (executionRef.current === operation)
        setExecution(
          revision === outputRevision.current ? failed(operation, error) : null,
        );
    } finally {
      if (executionRef.current === operation) executionRef.current = null;
    }
  }

  function abortDecision() {
    const operation = executionRef.current;
    if (!operation?.controller) return;
    executionRef.current = null;
    operation.controller.abort();
    setExecution(failed(operation, "Decision cancelled."));
  }

  return {
    session,
    availability,
    creation,
    execution,
    checkAvailability,
    createSession,
    destroySession,
    abortCreation,
    decide,
    abortDecision,
  };
}
