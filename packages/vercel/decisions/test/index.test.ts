import { afterEach, expect, test, vi } from "vitest";
import { createDecisionSession, getDecisionAvailability } from "../src/index";
import type { DecisionResult, DecisionSchema } from "../src/index";
import {
  supportTicketInput,
  supportTicketNativeResult,
  supportTicketSchema,
} from "./fixtures/support-ticket";

function stubDecisionModel() {
  const session = {
    decide: vi
      .fn<DecisionModel["decide"]>()
      .mockResolvedValue(supportTicketNativeResult),
    destroy: vi.fn<DecisionModel["destroy"]>(),
    preference: "auto",
  } satisfies DecisionModel;
  const model = Object.assign(class DecisionModel {}, {
    availability: vi
      .fn<typeof DecisionModel.availability>()
      .mockResolvedValue("available"),
    create: vi
      .fn<(options: DecisionModelCreateOptions) => Promise<DecisionModel>>()
      .mockResolvedValue(session),
  });
  vi.stubGlobal("window", { DecisionModel: model });
  return { model, session };
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

function progressEvent(loaded: number) {
  return Object.assign(new Event("downloadprogress"), {
    loaded,
    total: 1,
    lengthComputable: true,
  });
}

const booleanQuestion = supportTicketSchema.questions[0];
const choiceQuestion = supportTicketSchema.questions[1];
const scoreQuestion = supportTicketSchema.questions[2];

afterEach(() => vi.unstubAllGlobals());

test("imports the direct entry point in Node.js without a window", async () => {
  expect(typeof window).toBe("undefined");
  const entry = await import("../src/index");
  expect(entry.getDecisionAvailability).toBeTypeOf("function");
  expect(entry.createDecisionSession).toBeTypeOf("function");
});

test.each([
  ["no window", undefined],
  ["no DecisionModel", {}],
  [
    "an element exposed as DecisionModel",
    { DecisionModel: { id: "DecisionModel", tagName: "DIV" } },
  ],
  ["an unrelated DecisionModel function", { DecisionModel: class {} }],
])(
  "checks for support before validating when there is %s",
  async (_, browser) => {
    vi.stubGlobal("window", browser);
    const invalidSchema = null as unknown as DecisionSchema;

    for (const schema of [supportTicketSchema, invalidSchema]) {
      await expect(getDecisionAvailability(schema)).resolves.toBe(
        "unavailable",
      );
      const creation = createDecisionSession(schema);
      await expect(creation).rejects.toBeInstanceOf(DOMException);
      await expect(creation).rejects.toMatchObject({
        name: "NotSupportedError",
        message: expect.stringMatching(
          /Chrome's Decisions API.*unavailable.*current browser context/,
        ),
      });
    }

    stubDecisionModel();
    await expect(getDecisionAvailability(supportTicketSchema)).resolves.toBe(
      "available",
    );
    await expect(
      createDecisionSession(supportTicketSchema),
    ).resolves.toBeDefined();
  },
);

test.each(["unavailable", "downloadable", "downloading", "available"] as const)(
  "passes through native readiness %s",
  async (state) => {
    const { model } = stubDecisionModel();
    model.availability.mockResolvedValue(state);
    await expect(getDecisionAvailability(supportTicketSchema)).resolves.toBe(
      state,
    );
    expect(model.availability).toHaveBeenCalledExactlyOnceWith(
      supportTicketSchema,
    );
  },
);

test("creates on the same turn and translates equivalent fresh payloads", async () => {
  const { model } = stubDecisionModel();
  const schema = {
    questions: [
      {
        ...booleanQuestion,
        id: " ticket ",
        prompt: "  keep spacing  ",
        extra: true,
      },
      {
        ...choiceQuestion,
        id: "ticket",
        options: [
          { label: " billing ", description: "  first  ", extra: true },
          { label: "billing", description: "" },
          { label: "accounts", description: undefined },
        ],
      },
      scoreQuestion,
    ] as const,
    extra: true,
  };
  const expected = {
    questions: [
      { ...booleanQuestion, id: " ticket ", prompt: "  keep spacing  " },
      {
        ...choiceQuestion,
        id: "ticket",
        options: [
          { label: " billing ", description: "  first  " },
          { label: "billing", description: "" },
          { label: "accounts" },
        ],
      },
      scoreQuestion,
    ],
  };

  const creation = createDecisionSession(schema);
  expect(model.create).toHaveBeenCalledTimes(1);
  expect(model.availability).not.toHaveBeenCalled();
  await creation;
  await getDecisionAvailability(schema);

  const created = model.create.mock.calls[0][0];
  const checked = model.availability.mock.calls[0][0];
  expect(created).toStrictEqual(expected);
  expect(checked).toStrictEqual(expected);
  const createdQuestions = created.questions!;
  const checkedQuestions = checked!.questions!;
  expect(
    new Set([createdQuestions, checkedQuestions, schema.questions]).size,
  ).toBe(3);
  schema.questions.forEach((original, index) => {
    const createdQuestion = createdQuestions[index];
    const checkedQuestion = checkedQuestions[index];
    expect(new Set([createdQuestion, checkedQuestion, original]).size).toBe(3);
    if (original.type !== "boolean") {
      const createdOptions = createdQuestion.options!;
      const checkedOptions = checkedQuestion.options!;
      expect(
        new Set([createdOptions, checkedOptions, original.options]).size,
      ).toBe(3);
      original.options.forEach((option, optionIndex) => {
        expect(
          new Set([
            createdOptions[optionIndex],
            checkedOptions[optionIndex],
            option,
          ]).size,
        ).toBe(3);
      });
    }
  });
});

test.each(["asynchronous rejection", "synchronous throw"])(
  "surfaces a native %s as a promise rejection",
  async (mode) => {
    const { model, session } = stubDecisionModel();
    const wrapped = await createDecisionSession(supportTicketSchema);
    const reason = new Error("native failure");
    const fail = () => {
      if (mode === "synchronous throw") throw reason;
      return Promise.reject(reason);
    };
    model.availability.mockImplementation(fail);
    model.create.mockImplementation(fail);
    session.decide.mockImplementation(fail);

    await expect(getDecisionAvailability(supportTicketSchema)).rejects.toBe(
      reason,
    );
    await expect(createDecisionSession(supportTicketSchema)).rejects.toBe(
      reason,
    );
    await expect(wrapped.decide(supportTicketInput)).rejects.toBe(reason);
  },
);

function questionsWithCount(count: number) {
  return Array.from({ length: count }, (_, index) => ({
    ...booleanQuestion,
    id: String(index),
  }));
}

function questionWithOptionCount(
  question: typeof choiceQuestion | typeof scoreQuestion,
  count: number,
) {
  return {
    ...question,
    options: Array.from({ length: count }, (_, index) => ({
      label: String(index),
    })),
  };
}

function withInheritedGetter(entries: unknown[], index: number) {
  const prototype = Object.create(Array.prototype);
  Object.defineProperty(prototype, index, {
    get() {
      throw new RangeError("Read an inherited array slot");
    },
  });
  Object.setPrototypeOf(entries, prototype);
  return entries;
}

test.each([
  { field: "questions", schema: null },
  { field: "questions", schema: {} },
  { field: "questions", schema: { questions: {} } },
  { field: "questions", schema: { questions: questionsWithCount(0) } },
  { field: "questions", schema: { questions: questionsWithCount(17) } },
  { field: "questions[0]", schema: { questions: [null] } },
  { field: "questions[0]", schema: { questions: Array(1) } },
  {
    field: "questions[0]",
    schema: { questions: withInheritedGetter(Array(1), 0) },
  },
  {
    field: "questions[0].type",
    schema: { questions: [{ ...booleanQuestion, type: "text" }] },
  },
  {
    field: "questions[0].type",
    schema: {
      questions: [
        {
          ...booleanQuestion,
          type: "text",
          get options() {
            throw new RangeError(
              "Read options for an unsupported question type",
            );
          },
        },
      ],
    },
  },
  {
    field: "questions[0].id",
    schema: { questions: [{ ...booleanQuestion, id: "\u00a0" }] },
  },
  {
    field: "questions[0].id",
    schema: { questions: [{ ...booleanQuestion, id: "ticket\uD800" }] },
  },
  {
    field: "questions[0].id",
    schema: { questions: [{ ...booleanQuestion, id: 12 }] },
  },
  {
    field: "questions[1].id",
    schema: { questions: [booleanQuestion, booleanQuestion] },
  },
  {
    field: "questions[0].prompt",
    schema: { questions: [{ ...booleanQuestion, prompt: " \t" }] },
  },
  {
    field: "questions[0].prompt",
    schema: { questions: [{ ...booleanQuestion, prompt: undefined }] },
  },
  ...[null, "", [{ label: "yes" }]].map((options) => ({
    field: "questions[0].options",
    schema: { questions: [{ ...booleanQuestion, options }] },
  })),
  {
    field: "questions[0].options",
    schema: { questions: [{ ...choiceQuestion, options: undefined }] },
  },
  {
    field: "questions[0].options",
    schema: { questions: [{ ...scoreQuestion, options: {} }] },
  },
  ...[
    questionWithOptionCount(choiceQuestion, 1),
    questionWithOptionCount(choiceQuestion, 27),
    questionWithOptionCount(scoreQuestion, 1),
    questionWithOptionCount(scoreQuestion, 12),
  ].map((question) => ({
    field: "questions[0].options",
    schema: { questions: [question] },
  })),
  ...[
    { field: "", option: null },
    { field: ".label", option: { label: "\u00a0" } },
    { field: ".label", option: { label: "accounts\uDC00" } },
    { field: ".label", option: { label: 0 } },
    { field: ".label", option: { label: "billing" } },
    { field: ".description", option: { label: "accounts", description: null } },
    { field: ".description", option: { label: "accounts", description: 2 } },
  ].map(({ field, option }) => ({
    field: "questions[0].options[1]" + field,
    schema: {
      questions: [
        { ...choiceQuestion, options: [choiceQuestion.options[0], option] },
      ],
    },
  })),
  {
    field: "questions[0].options[1]",
    schema: {
      questions: [
        { ...scoreQuestion, options: Array(2).fill({ label: "low" }, 0, 1) },
      ],
    },
  },
  {
    field: "questions[0].options[1]",
    schema: {
      questions: [
        {
          ...choiceQuestion,
          options: withInheritedGetter(
            Array(2).fill({ label: "billing" }, 0, 1),
            1,
          ),
        },
      ],
    },
  },
])(
  "rejects invalid $field before invoking either native method (case %#)",
  async ({ field, schema }) => {
    const { model } = stubDecisionModel();

    for (const call of [getDecisionAvailability, createDecisionSession]) {
      const result = call(schema as unknown as DecisionSchema);
      await expect(result).rejects.toBeInstanceOf(TypeError);
      await expect(result).rejects.toThrow(field);
    }
    expect(model.availability).not.toHaveBeenCalled();
    expect(model.create).not.toHaveBeenCalled();
  },
);

test.each([
  ["1 question", questionsWithCount(1)],
  ["16 questions", questionsWithCount(16)],
  ["2 choice options", [questionWithOptionCount(choiceQuestion, 2)]],
  ["26 choice options", [questionWithOptionCount(choiceQuestion, 26)]],
  ["2 score options", [questionWithOptionCount(scoreQuestion, 2)]],
  ["11 score options", [questionWithOptionCount(scoreQuestion, 11)]],
] as const)("accepts %s", async (_, questions) => {
  const { model } = stubDecisionModel();
  const schema = { questions };
  await getDecisionAvailability(schema);
  await createDecisionSession(schema);
  expect(model.availability).toHaveBeenCalledExactlyOnceWith(schema);
  expect(model.create).toHaveBeenCalledExactlyOnceWith(schema);
});

test.each([
  ["an array-backed schema", Object.assign([], supportTicketSchema)],
  ["a callable schema", Object.assign(() => {}, supportTicketSchema)],
  [
    "an array-backed question",
    {
      questions: [
        Object.assign([], booleanQuestion),
        choiceQuestion,
        scoreQuestion,
      ],
    },
  ],
  [
    "callable options",
    {
      questions: [
        booleanQuestion,
        {
          ...choiceQuestion,
          options: choiceQuestion.options.map((option) =>
            Object.assign(() => {}, option),
          ),
        },
        scoreQuestion,
      ],
    },
  ],
] as const satisfies readonly (readonly [string, DecisionSchema])[])(
  "translates %s by its fields",
  async (_, schema) => {
    const { model } = stubDecisionModel();
    await getDecisionAvailability(schema);
    await createDecisionSession(schema);
    expect(model.availability.mock.calls[0][0]).toStrictEqual(
      supportTicketSchema,
    );
    expect(model.create.mock.calls[0][0]).toStrictEqual(supportTicketSchema);
  },
);

test("keeps the validated question count when a getter appends an entry", async () => {
  const { model } = stubDecisionModel();
  for (const call of [getDecisionAvailability, createDecisionSession]) {
    const questions = questionsWithCount(16);
    Object.defineProperty(questions[0], "prompt", {
      get() {
        questions.push({ ...booleanQuestion, id: "appended" });
        return booleanQuestion.prompt;
      },
    });
    await call({ questions });
    expect(questions).toHaveLength(17);
  }

  const expected = { questions: questionsWithCount(16) };
  expect(model.availability).toHaveBeenCalledExactlyOnceWith(expected);
  expect(model.create).toHaveBeenCalledExactlyOnceWith(expected);
});

test("rejects when a getter removes an option from the validated range", async () => {
  const { model } = stubDecisionModel();
  for (const call of [getDecisionAvailability, createDecisionSession]) {
    const question = questionWithOptionCount(choiceQuestion, 2);
    Object.defineProperty(question.options[0], "label", {
      get() {
        question.options.pop();
        return "0";
      },
    });
    const result = call({ questions: [question] });
    await expect(result).rejects.toBeInstanceOf(TypeError);
    await expect(result).rejects.toThrow("questions[0].options[1]");
  }

  expect(model.availability).not.toHaveBeenCalled();
  expect(model.create).not.toHaveBeenCalled();
});

test.each([{ options: undefined }, { options: [] }])(
  "omits optional boolean options ($options)",
  async ({ options }) => {
    const { model } = stubDecisionModel();
    const schema = {
      questions: [{ ...booleanQuestion, options }],
    } as DecisionSchema;
    await getDecisionAvailability(schema);
    await createDecisionSession(schema);
    expect(model.availability.mock.calls[0][0]).toStrictEqual({
      questions: [booleanQuestion],
    });
    expect(model.create.mock.calls[0][0]).toStrictEqual({
      questions: [booleanQuestion],
    });
  },
);

test.each([
  ["success", "with a signal"],
  ["success", "without a signal"],
  ["failure", "with a signal"],
  ["failure", "without a signal"],
  ["abort", "with a signal"],
  ["synchronous throw", "with a signal"],
  ["synchronous throw", "without a signal"],
] as const)(
  "forwards progress events and removes the listener after %s (%s)",
  async (outcome, setup) => {
    const { model, session } = stubDecisionModel();
    const controller = new AbortController();
    const signal = setup === "with a signal" ? controller.signal : undefined;
    const creation = deferred<DecisionModel>();
    const target = Object.assign(new EventTarget(), {
      ondownloadprogress: null,
    });
    const addListener = vi.spyOn(target, "addEventListener");
    const removeListener = vi.spyOn(target, "removeEventListener");
    const onDownloadProgress = vi.fn();
    const loadedValues = outcome === "synchronous throw" ? [0] : [0, 0.375, 1];
    const events = loadedValues.map(progressEvent);
    const reason = new Error(outcome);

    model.create.mockImplementation(({ monitor, signal }) => {
      monitor?.(target);
      target.dispatchEvent(events[0]);
      if (outcome === "synchronous throw") throw reason;
      signal?.addEventListener("abort", () => creation.reject(signal.reason), {
        once: true,
      });
      return creation.promise;
    });

    const pending = createDecisionSession(supportTicketSchema, {
      ...(signal === undefined ? {} : { signal }),
      onDownloadProgress,
    }).finally(() => {
      expect(addListener).toHaveBeenCalledTimes(1);
      expect(removeListener).toHaveBeenCalledTimes(1);
      const [eventName, listener] = addListener.mock.calls[0];
      const [removedEventName, removedListener] = removeListener.mock.calls[0];
      expect(eventName).toBe("downloadprogress");
      expect(removedEventName).toBe(eventName);
      expect(removedListener).toBe(listener);

      target.dispatchEvent(progressEvent(0.5));
      expect(onDownloadProgress).toHaveBeenCalledTimes(events.length);
    });
    const nativeOptions = model.create.mock.calls[0][0];
    if (signal === undefined) {
      expect(nativeOptions).not.toHaveProperty("signal");
    } else {
      expect(nativeOptions.signal).toBe(signal);
    }
    if (outcome !== "synchronous throw") {
      await Promise.resolve();
      expect(removeListener).not.toHaveBeenCalled();
      for (const event of events.slice(1)) target.dispatchEvent(event);
    }
    expect(onDownloadProgress).toHaveBeenCalledTimes(events.length);
    onDownloadProgress.mock.calls.forEach(([event], index) => {
      expect(event).toBe(events[index]);
      expect(event).toMatchObject({ loaded: loadedValues[index], total: 1 });
    });

    if (outcome === "success") {
      creation.resolve(session);
      await expect(pending).resolves.toBeDefined();
    } else {
      const rejection = expect(pending).rejects.toBe(reason);
      if (outcome === "abort") controller.abort(reason);
      if (outcome === "failure") creation.reject(reason);
      await rejection;
    }
  },
);

test("cleans up progress independently for overlapping session creations", async () => {
  const { model, session } = stubDecisionModel();

  const startCreation = () => {
    const target = Object.assign(new EventTarget(), {
      ondownloadprogress: null,
    });
    const removeListener = vi.spyOn(target, "removeEventListener");
    const onDownloadProgress = vi.fn();
    const creation = deferred<DecisionModel>();
    model.create.mockImplementationOnce(({ monitor }) => {
      monitor?.(target);
      return creation.promise;
    });
    const pending = createDecisionSession(supportTicketSchema, {
      onDownloadProgress,
    });
    return { target, removeListener, onDownloadProgress, creation, pending };
  };

  const first = startCreation();
  const second = startCreation();
  expect(model.create).toHaveBeenCalledTimes(2);

  first.creation.resolve(session);
  await first.pending;
  expect(first.removeListener).toHaveBeenCalledTimes(1);
  expect(second.removeListener).not.toHaveBeenCalled();

  first.target.dispatchEvent(progressEvent(0.5));
  const event = progressEvent(0.5);
  second.target.dispatchEvent(event);
  expect(first.onDownloadProgress).not.toHaveBeenCalled();
  expect(second.onDownloadProgress).toHaveBeenCalledExactlyOnceWith(event);

  second.creation.resolve(session);
  await second.pending;
  expect(second.removeListener).toHaveBeenCalledTimes(1);
  second.target.dispatchEvent(progressEvent(1));
  expect(second.onDownloadProgress).toHaveBeenCalledTimes(1);
});

test("passes a pre-aborted setup signal through to Chrome", async () => {
  const { model, session } = stubDecisionModel();
  const reason = new Error("pre-aborted");
  const signal = AbortSignal.abort(reason);
  model.create.mockImplementation(async (options) => {
    options.signal?.throwIfAborted();
    return session;
  });

  await expect(
    createDecisionSession(supportTicketSchema, { signal }),
  ).rejects.toBe(reason);
  expect(model.create.mock.calls[0][0]).toStrictEqual({
    ...supportTicketSchema,
    signal,
  });
});

test.each([1.7, 0])(
  "returns the native result with score %s",
  async (score) => {
    const { session } = stubDecisionModel();
    const expectedResult =
      score === 0
        ? {
            ...supportTicketNativeResult,
            urgency: {
              id: "urgency",
              label: "low",
              confidence: 1,
              probabilities: { low: 1, medium: 0, high: 0 },
              score,
            },
          }
        : supportTicketNativeResult;
    const nativeResult = structuredClone(expectedResult);
    session.decide.mockResolvedValue(nativeResult);
    const wrapped = await createDecisionSession(supportTicketSchema);

    const input = `  ${supportTicketInput}\n`;
    const actual = await wrapped.decide(input);
    expect(session.decide).toHaveBeenCalledExactlyOnceWith(input);
    expect(actual).toBe(nativeResult);
    expect(actual).toStrictEqual(expectedResult);
    expect(actual.urgency.score).toBe(score);
    expect(actual.customer_blocked).not.toHaveProperty("score");
    expect(actual.team).not.toHaveProperty("score");
  },
);

test("validates text type and delegates empty strings to Chrome", async () => {
  const { session } = stubDecisionModel();
  const wrapped = await createDecisionSession(supportTicketSchema);
  await expect(wrapped.decide(1 as unknown as string)).rejects.toThrow(
    TypeError,
  );
  expect(session.decide).not.toHaveBeenCalled();
  await wrapped.decide("");
  expect(session.decide).toHaveBeenCalledExactlyOnceWith("");
});

test("invokes decide and destroy with the native session as their receiver", async () => {
  const { session } = stubDecisionModel();
  session.decide.mockImplementation(async function (this: DecisionModel) {
    expect(this).toBe(session);
    return supportTicketNativeResult;
  });
  session.destroy.mockImplementation(function (this: DecisionModel) {
    expect(this).toBe(session);
  });

  const wrapped = await createDecisionSession(supportTicketSchema);
  await wrapped.decide(supportTicketInput);
  await wrapped.decide(supportTicketInput, {
    signal: new AbortController().signal,
  });
  wrapped.destroy();

  expect(session.decide).toHaveBeenCalledTimes(2);
  expect(session.destroy).toHaveBeenCalledExactlyOnceWith();
});

test("cancels only the decision using the aborted per-call signal and allows reuse", async () => {
  const { session } = stubDecisionModel();
  const wrapped = await createDecisionSession(supportTicketSchema);
  const cancelled = new AbortController();
  const independent = new AbortController();
  const nextResult = deferred<DecisionResult>();
  const reason = new Error("cancel decision");
  session.decide
    .mockImplementationOnce((_, options) => {
      const call = deferred<DecisionResult>();
      options?.signal?.addEventListener(
        "abort",
        () => call.reject(options.signal?.reason),
        { once: true },
      );
      return call.promise;
    })
    .mockReturnValueOnce(nextResult.promise);

  const first = wrapped.decide(supportTicketInput, {
    signal: cancelled.signal,
  });
  const second = wrapped.decide(supportTicketInput, {
    signal: independent.signal,
  });
  expect(session.decide).toHaveBeenNthCalledWith(1, supportTicketInput, {
    signal: cancelled.signal,
  });
  expect(session.decide).toHaveBeenNthCalledWith(2, supportTicketInput, {
    signal: independent.signal,
  });
  const rejection = expect(first).rejects.toBe(reason);
  cancelled.abort(reason);
  await rejection;
  nextResult.resolve(supportTicketNativeResult);
  await expect(second).resolves.toBe(supportTicketNativeResult);
  await expect(wrapped.decide(supportTicketInput)).resolves.toBe(
    supportTicketNativeResult,
  );
  expect(session.destroy).not.toHaveBeenCalled();
});

test.each(["creation signal", "destroy()"])(
  "delegates session cleanup through %s",
  async (cleanup) => {
    const { model, session } = stubDecisionModel();
    const controller = new AbortController();
    const destroyed = new DOMException(
      "native session destroyed",
      "InvalidStateError",
    );
    const interrupted = new DOMException(
      "native work interrupted",
      "AbortError",
    );
    const call = deferred<DecisionResult>();
    let closed = false;
    const close = (reason: unknown) => {
      closed = true;
      call.reject(reason);
    };
    model.create.mockImplementation(async ({ signal }) => {
      signal?.addEventListener("abort", () => close(signal.reason), {
        once: true,
      });
      return session;
    });
    session.decide.mockImplementation(() =>
      closed ? Promise.reject(destroyed) : call.promise,
    );
    session.destroy.mockImplementation(() => {
      close(interrupted);
    });

    const wrapped = await createDecisionSession(supportTicketSchema, {
      signal: controller.signal,
    });
    expect(model.create.mock.calls[0][0].signal).toBe(controller.signal);
    const inFlight = wrapped.decide(supportTicketInput);
    expect(session.decide).toHaveBeenCalledExactlyOnceWith(supportTicketInput);
    const abortReason = new Error("creation signal aborted");
    const rejection = expect(inFlight).rejects.toBe(
      cleanup === "creation signal" ? abortReason : interrupted,
    );
    if (cleanup === "creation signal") {
      controller.abort(abortReason);
      expect(session.destroy).not.toHaveBeenCalled();
    } else {
      wrapped.destroy();
      expect(session.destroy).toHaveBeenCalledExactlyOnceWith();
    }
    await rejection;
    await expect(wrapped.decide(supportTicketInput)).rejects.toBe(destroyed);
  },
);
