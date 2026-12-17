// @vitest-environment jsdom

import {
  createBrowserDecisionModel,
  getBrowserDecisionModelAvailability,
} from "@browser-ai/decisions/ai-sdk";
import { experimental_decide } from "ai";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import type { DecisionResult } from "./result";
import { defaultQuestions, questionsFingerprint } from "./schema";
import { useDecisionOperations } from "./use-decision-operations";

vi.mock("@browser-ai/decisions/ai-sdk", () => ({
  createBrowserDecisionModel: vi.fn(),
  getBrowserDecisionModelAvailability: vi.fn(),
}));
vi.mock("ai", () => ({ experimental_decide: vi.fn() }));

type Configuration = Parameters<typeof useDecisionOperations>[0];
type Model = Awaited<ReturnType<typeof createBrowserDecisionModel>>;

const configuration: Configuration = {
  questions: defaultQuestions,
  fingerprint: questionsFingerprint(defaultQuestions),
  input: "Support ticket",
  inputKey: "text:Support ticket",
  useAbort: true,
};
const editedQuestions = {
  ...defaultQuestions,
  is_urgent: {
    ...defaultQuestions.is_urgent,
    instructions: "Different instructions",
  },
};
const editedConfig = {
  ...configuration,
  questions: editedQuestions,
  fingerprint: questionsFingerprint(editedQuestions),
};
const sample: DecisionResult = {
  answers: {},
  providerMetadata: undefined,
  warnings: [],
  rounding: undefined,
  usage: {
    inputTokens: undefined,
    outputTokens: undefined,
    totalTokens: undefined,
  },
  response: { timestamp: new Date(0), modelId: "test" },
};

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((callback) => {
    resolve = callback;
  });
  return { promise, resolve };
}

function fakeModel(): Model {
  return {
    specificationVersion: "v4",
    provider: "test",
    modelId: "test",
    supportedQuestionTypes: ["boolean", "choice", "score"],
    doDecide: vi.fn(),
    destroy: vi.fn(),
  };
}

let root: Root | null;
let operations: ReturnType<typeof useDecisionOperations>;

function Harness({ config }: { readonly config: Configuration }) {
  operations = useDecisionOperations(config);
  return null;
}

function render(config: Configuration) {
  act(() => root?.render(<Harness config={config} />));
}

async function unmount() {
  await act(async () => root?.unmount());
  root = null;
}

beforeEach(() => {
  vi.resetAllMocks();
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  root = createRoot(document.createElement("div"));
});

afterEach(async () => {
  await unmount();
  vi.unstubAllGlobals();
});

test("destroys a model returned after questions change, even with cancellation off", async () => {
  const late = deferred<Model>();
  const model = fakeModel();
  vi.mocked(createBrowserDecisionModel).mockReturnValue(late.promise);
  render({ ...configuration, useAbort: false });

  act(() => {
    void operations.createSession();
  });
  expect(createBrowserDecisionModel).toHaveBeenCalledTimes(1);
  expect(
    vi.mocked(createBrowserDecisionModel).mock.calls[0][1]?.signal,
  ).toBeUndefined();
  render(editedConfig);
  await act(async () => late.resolve(model));
  expect(model.destroy).toHaveBeenCalledTimes(1);
  expect(operations.session).toBeNull();
});

test("discards a late model after creation is aborted or the page unmounts", async () => {
  const first = deferred<Model>();
  const second = deferred<Model>();
  const firstModel = fakeModel();
  const secondModel = fakeModel();
  vi.mocked(createBrowserDecisionModel)
    .mockReturnValueOnce(first.promise)
    .mockReturnValueOnce(second.promise);
  render(configuration);

  act(() => {
    void operations.createSession();
  });
  const creationSignal = vi.mocked(createBrowserDecisionModel).mock.calls[0][1]
    ?.signal;
  render({ ...configuration, useAbort: false });
  expect(operations.creation).toMatchObject({ canAbort: true });
  act(() => operations.abortCreation());
  expect(creationSignal?.aborted).toBe(true);
  await act(async () => first.resolve(firstModel));
  expect(firstModel.destroy).toHaveBeenCalledTimes(1);

  act(() => {
    void operations.createSession();
  });
  await unmount();
  await act(async () => second.resolve(secondModel));
  expect(secondModel.destroy).toHaveBeenCalledTimes(1);
});

test("restoring matching questions retains the model; a failed recreation leaves no active model", async () => {
  const model = fakeModel();
  vi.mocked(createBrowserDecisionModel)
    .mockResolvedValueOnce(model)
    .mockRejectedValueOnce(new Error("Creation failed"));
  render(configuration);
  await act(async () => operations.createSession());
  render(editedConfig);
  render(configuration);
  expect(operations.session?.model).toBe(model);
  expect(model.destroy).not.toHaveBeenCalled();
  render(editedConfig);
  await act(async () => operations.createSession());
  expect(model.destroy).toHaveBeenCalledTimes(1);
  expect(operations.session).toBeNull();
  expect(operations.creation).toMatchObject({
    status: "error",
    message: "Creation failed",
  });
});

test("discards availability that arrives after the questions change", async () => {
  const late = deferred<"available">();
  vi.mocked(getBrowserDecisionModelAvailability).mockReturnValue(late.promise);
  render(configuration);
  act(() => {
    void operations.checkAvailability();
  });
  render(editedConfig);
  await act(async () => late.resolve("available"));
  expect(operations.availability).toBeNull();
});

test("aborts an individual decision while preserving the session for the next request", async () => {
  const model = fakeModel();
  const late = deferred<DecisionResult>();
  vi.mocked(createBrowserDecisionModel).mockResolvedValue(model);
  vi.mocked(experimental_decide)
    .mockReturnValueOnce(late.promise)
    .mockResolvedValueOnce(sample);
  render(configuration);
  await act(async () => operations.createSession());
  act(() => {
    void operations.decide();
  });
  const signal = vi.mocked(experimental_decide).mock.calls[0][0].abortSignal;
  expect(signal).not.toBe(
    vi.mocked(createBrowserDecisionModel).mock.calls[0][1]?.signal,
  );
  act(() => operations.abortDecision());
  expect(signal?.aborted).toBe(true);
  await act(async () => operations.decide());
  await act(async () =>
    late.resolve({ ...sample, warnings: [{ type: "other", message: "late" }] }),
  );
  expect(operations.execution).toMatchObject({
    status: "done",
    result: sample,
  });
  expect(operations.session?.model).toBe(model);
  expect(model.destroy).not.toHaveBeenCalled();
});

test("ignores late decisions after an input edit or session destruction", async () => {
  const model = fakeModel();
  const afterEdit = deferred<DecisionResult>();
  const afterDestroy = deferred<DecisionResult>();
  vi.mocked(createBrowserDecisionModel).mockResolvedValue(model);
  vi.mocked(experimental_decide)
    .mockReturnValueOnce(afterEdit.promise)
    .mockReturnValueOnce(afterDestroy.promise);
  render(configuration);
  await act(async () => operations.createSession());
  act(() => {
    void operations.decide();
  });
  render({
    ...configuration,
    input: "Edited ticket",
    inputKey: "text:Edited ticket",
  });
  await act(async () => afterEdit.resolve(sample));
  expect(operations.execution).toBeNull();
  act(() => {
    void operations.decide();
  });
  act(() => operations.destroySession());
  await act(async () => afterDestroy.resolve(sample));
  expect(model.destroy).toHaveBeenCalledTimes(1);
  expect(operations.execution).toBeNull();
  expect(operations.session).toBeNull();
});
