import { createBrowserDecisionModel } from "@browser-ai/decisions/ai-sdk";
import { experimental_decide } from "ai";
import { afterEach, expect, test, vi } from "vitest";
import { normalizeResult, type DecisionResult } from "./result";
import { defaultQuestions, parseInputState } from "./schema";

afterEach(() => vi.unstubAllGlobals());

const answers = {
  is_urgent: { type: "boolean", probability: 0.8 },
  category: {
    type: "choice",
    choice: "billing",
    probabilities: { bug: 0.1, billing: 0.8, feature_request: 0.1 },
  },
  severity: {
    type: "score",
    score: 3.5,
    probabilities: { "0": 0, "1": 0, "2": 0, "3": 0.5, "4": 0.5 },
  },
} as const;

test("displays Boolean, choice, and score answers with probability bars and confidence", () => {
  const result: DecisionResult = {
    answers,
    providerMetadata: {
      "browser-ai": {
        confidence: { is_urgent: 0, category: 2, severity: 0.85 },
      },
    },
    response: { timestamp: new Date(0), modelId: "test" },
    warnings: [],
    rounding: undefined,
    usage: {
      inputTokens: undefined,
      outputTokens: undefined,
      totalTokens: undefined,
    },
  };
  const [urgent, category, severity] = normalizeResult(
    defaultQuestions,
    result,
  );
  expect(urgent).toMatchObject({
    winner: "true",
    probability: 0.8,
    confidence: 0,
  });
  expect(urgent.bars[1].probability).toBeCloseTo(0.2);
  expect(category.winner).toBe("billing");
  expect(category.bars.map(({ label }) => label)).toEqual([
    "bug",
    "billing",
    "feature_request",
  ]);
  expect(category.confidence).toBeUndefined();
  expect(severity).toMatchObject({
    winner: "3 · Major disruption of a core feature",
    score: { value: 3.5, max: 4 },
    confidence: 0.85,
  });
  expect(severity.bars).toHaveLength(5);
  const withoutDistributions = normalizeResult(defaultQuestions, {
    ...result,
    answers: {
      ...answers,
      category: { type: "choice", choice: "billing" },
      severity: { type: "score", score: 3.5 },
    },
  });
  expect(withoutDistributions[1]).toMatchObject({
    winner: "billing",
    bars: [],
  });
  expect(withoutDistributions[2]).toMatchObject({
    score: { value: 3.5, max: 4 },
    bars: [],
  });
  expect(withoutDistributions[2].winner).toBeUndefined();
});

test("the real SDK and adapter reuse the native session for Text, JSON, and a cancelled request", async () => {
  const nativeResult = {
    is_urgent: {
      label: "true",
      probabilities: { true: 0.8, false: 0.2 },
      confidence: 0.91,
    },
    category: {
      label: "billing",
      probabilities: answers.category.probabilities,
      confidence: 0.8,
    },
    severity: {
      label: "3",
      score: 3.5,
      probabilities: answers.severity.probabilities,
      confidence: 0.7,
    },
  };
  const nativeDecide = vi
    .fn<
      (
        state: string,
        options?: { signal?: AbortSignal },
      ) => Promise<typeof nativeResult>
    >()
    .mockResolvedValue(nativeResult);
  const nativeDestroy = vi.fn();
  const nativeCreate = vi.fn(async () => ({
    decide: nativeDecide,
    destroy: nativeDestroy,
  }));
  vi.stubGlobal("window", {
    DecisionModel: Object.assign(class {}, {
      create: nativeCreate,
      availability: async () => "available",
    }),
  });
  const model = await createBrowserDecisionModel(defaultQuestions);
  try {
    const run = (
      state: ReturnType<typeof parseInputState>,
      abortSignal?: AbortSignal,
    ) =>
      experimental_decide({
        model,
        state,
        questions: defaultQuestions,
        abortSignal,
      });
    await run(parseInputState("text", "Urgent ticket"));
    const json = await run(parseInputState("json", '["ticket"]'));
    expect(nativeDecide.mock.calls.slice(0, 2)).toEqual([
      ["Urgent ticket"],
      ['["ticket"]'],
    ]);
    expect(JSON.parse(JSON.stringify(json))).toMatchObject({
      answers,
      warnings: [],
      usage: {},
      response: { modelId: model.modelId },
      providerMetadata: { "browser-ai": { confidence: { severity: 0.7 } } },
    });

    const request = new AbortController();
    let started!: () => void;
    const didStart = new Promise<void>((resolve) => {
      started = resolve;
    });
    nativeDecide.mockImplementationOnce(
      (_state, options) =>
        new Promise((_resolve, reject) => {
          options?.signal?.addEventListener(
            "abort",
            () => reject(options.signal?.reason),
            { once: true },
          );
          started();
        }),
    );
    const cancelled = expect(
      run("Cancel this decision", request.signal),
    ).rejects.toMatchObject({ name: "AbortError" });
    await didStart;
    request.abort();
    await cancelled;
    await expect(run("Use the same session again")).resolves.toMatchObject({
      answers,
    });
    expect(nativeCreate).toHaveBeenCalledTimes(1);
  } finally {
    model.destroy();
  }
  expect(nativeDestroy).toHaveBeenCalledTimes(1);
});
