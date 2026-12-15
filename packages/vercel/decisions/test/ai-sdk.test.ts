import { experimental_decide, type Experimental_DecisionQuestion } from "ai";
import { afterEach, expect, expectTypeOf, test, vi } from "vitest";
import {
  createBrowserDecisionModel,
  getBrowserDecisionModelAvailability,
} from "../src/ai-sdk";
import {
  supportTicketInput,
  supportTicketNativeResult,
  supportTicketSchema,
} from "./fixtures/support-ticket";

const questions = {
  customer_blocked: {
    type: "boolean",
    instructions: supportTicketSchema.questions[0].prompt,
  },
  team: {
    type: "choice",
    instructions: supportTicketSchema.questions[1].prompt,
    criteria: {
      billing: null,
      accounts: "Sign-in and account access",
      product: null,
    },
  },
  urgency: {
    type: "score",
    instructions: supportTicketSchema.questions[2].prompt,
    criteria: ["Can wait", "Respond soon", "Respond immediately"],
  },
} as const satisfies Record<string, Experimental_DecisionQuestion>;

const nativeResult = {
  ...supportTicketNativeResult,
  customer_blocked: {
    id: "customer_blocked",
    label: "false",
    probabilities: { true: 0.2, false: 0.8 },
    confidence: 0.8,
  },
  urgency: {
    ...supportTicketNativeResult.urgency,
    label: "2",
    probabilities: { "0": 0.05, "1": 0.2, "2": 0.75 },
  },
};

function stubDecisionModel() {
  const session = {
    decide: vi.fn<DecisionModel["decide"]>().mockResolvedValue(nativeResult),
    destroy: vi.fn<DecisionModel["destroy"]>(),
    preference: "auto",
  } satisfies DecisionModel;
  const native = Object.assign(class DecisionModel {}, {
    availability: vi.fn<typeof DecisionModel.availability>(),
    create: vi
      .fn<(options: DecisionModelCreateOptions) => Promise<DecisionModel>>()
      .mockResolvedValue(session),
  });
  vi.stubGlobal("window", { DecisionModel: native });
  return { native, session };
}

afterEach(() => vi.unstubAllGlobals());

test.each([
  { context: "no window", browser: undefined },
  { context: "no native DecisionModel", browser: {} },
])(
  "checks browser support before translating questions with $context",
  async ({ browser }) => {
    vi.stubGlobal("window", browser);
    const unsupportedQuestions = {
      customer_blocked: {
        ...questions.customer_blocked,
        instructions: { task: "Classify the ticket" },
      },
    } as const;
    const invalidId = { ["blocked\uDC00"]: questions.customer_blocked };

    for (const input of [questions, unsupportedQuestions, invalidId]) {
      await expect(getBrowserDecisionModelAvailability(input)).resolves.toBe(
        "unavailable",
      );
      await expect(createBrowserDecisionModel(input)).rejects.toMatchObject({
        name: "NotSupportedError",
      });
    }
  },
);

test("checks readiness using the same SDK question map as setup", async () => {
  const { native } = stubDecisionModel();
  native.availability.mockResolvedValue("downloadable");
  const id = "team-🧭";
  const label = "accounts-🔑";
  const sdkQuestions = {
    [id]: {
      ...questions.team,
      criteria: { billing: null, [label]: "Sign-in" },
    },
    urgency: questions.urgency,
  };
  const expected = {
    questions: [
      {
        id,
        type: "choice",
        prompt: questions.team.instructions,
        options: [{ label: "billing" }, { label, description: "Sign-in" }],
      },
      {
        id: "urgency",
        type: "score",
        prompt: questions.urgency.instructions,
        options: [
          { label: "0", description: "Can wait" },
          { label: "1", description: "Respond soon" },
          { label: "2", description: "Respond immediately" },
        ],
      },
    ],
  };

  await expect(getBrowserDecisionModelAvailability(sdkQuestions)).resolves.toBe(
    "downloadable",
  );
  expect(native.availability).toHaveBeenCalledExactlyOnceWith(expected);
  expect(native.create).not.toHaveBeenCalled();

  await createBrowserDecisionModel(sdkQuestions);
  expect(native.create).toHaveBeenCalledExactlyOnceWith(expected);
});

test.each<{
  message: string;
  invalidQuestions: Record<string, Experimental_DecisionQuestion>;
}>([
  {
    message:
      'questions["blocked\\udc00"] key must not contain unpaired UTF-16 surrogates',
    invalidQuestions: { ["blocked\uDC00"]: questions.customer_blocked },
  },
  {
    message:
      'questions.team.criteria["accounts\\ud800"] key must not contain unpaired UTF-16 surrogates',
    invalidQuestions: {
      team: {
        ...questions.team,
        criteria: { ["accounts\uD800"]: "Sign-in", billing: null },
      },
    },
  },
  {
    message: "questions.routing.criteria must contain 2–26 choices",
    invalidQuestions: {
      customer_blocked: questions.customer_blocked,
      routing: { ...questions.team, criteria: { accounts: null } },
    },
  },
  {
    message:
      'questions["ticket.routing"].criteria[" "] key must be a nonblank string',
    invalidQuestions: {
      "ticket.routing": {
        ...questions.team,
        criteria: { " ": null, accounts: null },
      },
    },
  },
  {
    message: "questions.urgency.criteria must contain 2–11 score levels",
    invalidQuestions: {
      ...questions,
      urgency: { ...questions.urgency, criteria: Array(12).fill("Level") },
    },
  },
  {
    message: "questions must contain 1–16 questions",
    invalidQuestions: {},
  },
])(
  "reports '$message' before calling Chrome",
  async ({ message, invalidQuestions }) => {
    const { native } = stubDecisionModel();

    await expect(
      getBrowserDecisionModelAvailability(invalidQuestions),
    ).rejects.toThrow(message);
    await expect(createBrowserDecisionModel(invalidQuestions)).rejects.toThrow(
      message,
    );
    expect(native.availability).not.toHaveBeenCalled();
    expect(native.create).not.toHaveBeenCalled();
  },
);

test("reports the SDK criteria path for an invalid change at decision time", async () => {
  const { session } = stubDecisionModel();
  const model = await createBrowserDecisionModel(questions);

  await expect(
    experimental_decide({
      model,
      state: supportTicketInput,
      questions: {
        ...questions,
        team: { ...questions.team, criteria: { accounts: null } },
      },
    }),
  ).rejects.toThrow("questions.team.criteria must contain 2–26 choices");
  expect(session.decide).not.toHaveBeenCalled();
});

test("starts native creation immediately with ordered questions, progress, and a lifetime signal", async () => {
  const { native, session } = stubDecisionModel();
  const signal = new AbortController().signal;
  const onDownloadProgress = vi.fn();
  const progressEvents = [0, 1].map((loaded) =>
    Object.assign(new Event("downloadprogress"), {
      loaded,
      total: 1,
      lengthComputable: true,
    }),
  );
  native.create.mockImplementation(async ({ monitor }) => {
    const target = Object.assign(new EventTarget(), {
      ondownloadprogress: null,
    });
    monitor?.(target);
    for (const event of progressEvents) target.dispatchEvent(event);
    return session;
  });

  const creation = createBrowserDecisionModel(questions, {
    signal,
    onDownloadProgress,
  });
  expect(native.create).toHaveBeenCalledTimes(1);
  expect(native.availability).not.toHaveBeenCalled();
  const model = await creation;

  expect(native.create).toHaveBeenCalledWith({
    signal,
    monitor: expect.any(Function),
    questions: [
      supportTicketSchema.questions[0],
      supportTicketSchema.questions[1],
      {
        ...supportTicketSchema.questions[2],
        options: [
          { label: "0", description: "Can wait" },
          { label: "1", description: "Respond soon" },
          { label: "2", description: "Respond immediately" },
        ],
      },
    ],
  });
  expect(onDownloadProgress.mock.calls).toEqual(
    progressEvents.map((event) => [event]),
  );
  expect(model).toMatchObject({
    specificationVersion: "v4",
    provider: "browser-ai",
    modelId: "chrome-decisions",
    supportedQuestionTypes: ["boolean", "choice", "score"],
  });
});

test("decides all three answer types and preserves native confidence and choice types", async () => {
  const { session } = stubDecisionModel();
  const model = await createBrowserDecisionModel(questions);
  const state = `  ${supportTicketInput}\n`;
  const result = await experimental_decide({ model, state, questions });

  expect(session.decide).toHaveBeenCalledExactlyOnceWith(state);
  expect(result.answers).toEqual({
    customer_blocked: { type: "boolean", probability: 0.2 },
    team: {
      type: "choice",
      choice: "accounts",
      probabilities: nativeResult.team.probabilities,
    },
    urgency: {
      type: "score",
      score: 1.7,
      probabilities: nativeResult.urgency.probabilities,
    },
  });
  expect(result.providerMetadata).toEqual({
    "browser-ai": {
      confidence: { customer_blocked: 0.8, team: 0.85, urgency: 0.75 },
    },
  });
  expect(result.usage).toStrictEqual({
    inputTokens: undefined,
    outputTokens: undefined,
    totalTokens: undefined,
  });
  expect(result.warnings).toEqual([]);
  expectTypeOf(result.answers.team.choice).toEqualTypeOf<
    "billing" | "accounts" | "product"
  >();
  expectTypeOf(
    result.answers.customer_blocked.probability,
  ).toEqualTypeOf<number>();
  expectTypeOf(result.answers.urgency.score).toEqualTypeOf<number>();
});

test("preserves a zero native score and accepts a single explicit text part", async () => {
  const { session } = stubDecisionModel();
  const model = await createBrowserDecisionModel(questions);
  const urgency = {
    ...nativeResult.urgency,
    label: "0",
    probabilities: { "0": 1, "1": 0, "2": 0 },
    score: 0,
    confidence: 1,
  };
  session.decide.mockResolvedValueOnce({ ...nativeResult, urgency });
  const result = await experimental_decide({
    model,
    state: [{ type: "text", text: supportTicketInput }],
    questions,
  });

  expect(session.decide).toHaveBeenCalledExactlyOnceWith(supportTicketInput);
  expect(result.answers.urgency).toEqual({
    type: "score",
    score: 0,
    probabilities: urgency.probabilities,
  });
  expect(result.providerMetadata?.["browser-ai"].confidence).toMatchObject({
    urgency: 1,
  });
});

test("accepts equivalent questions with reordered keys and null Boolean criteria", async () => {
  const { native, session } = stubDecisionModel();
  const model = await createBrowserDecisionModel(questions);
  await experimental_decide({
    model,
    state: supportTicketInput,
    questions: {
      urgency: {
        ...questions.urgency,
        criteria: [...questions.urgency.criteria],
      },
      team: {
        ...questions.team,
        criteria: {
          product: null,
          accounts: "Sign-in and account access",
          billing: null,
        },
      },
      customer_blocked: { ...questions.customer_blocked, criteria: null },
    },
  });

  expect(native.create).toHaveBeenCalledTimes(1);
  expect(session.decide).toHaveBeenCalledTimes(1);
});

test.each<{
  id: string;
  changed: Record<string, Experimental_DecisionQuestion>;
}>([
  {
    id: "team",
    changed: {
      customer_blocked: questions.customer_blocked,
      routing: questions.team,
      urgency: questions.urgency,
    },
  },
  { id: "extra", changed: { ...questions, extra: questions.customer_blocked } },
  { id: "team", changed: { ...questions, team: questions.customer_blocked } },
  {
    id: "team",
    changed: {
      ...questions,
      team: {
        ...questions.team,
        instructions: questions.team.instructions + " ",
      },
    },
  },
  {
    id: "team",
    changed: {
      ...questions,
      team: {
        ...questions.team,
        criteria: { ...questions.team.criteria, accounts: "Identity" },
      },
    },
  },
  {
    id: "team",
    changed: {
      ...questions,
      team: {
        ...questions.team,
        criteria: {
          invoices: null,
          accounts: "Sign-in and account access",
          product: null,
        },
      },
    },
  },
  {
    id: "urgency",
    changed: {
      ...questions,
      urgency: {
        ...questions.urgency,
        criteria: [...questions.urgency.criteria].reverse(),
      },
    },
  },
])(
  "rejects a changed $id question before calling Chrome",
  async ({ id, changed }) => {
    const { session } = stubDecisionModel();
    const model = await createBrowserDecisionModel(questions);
    await expect(
      experimental_decide({
        model,
        state: supportTicketInput,
        questions: changed,
      }),
    ).rejects.toThrow(`questions.${id}`);
    expect(session.decide).not.toHaveBeenCalled();
  },
);

test("captures the setup schema before the caller can mutate the original map", async () => {
  const { session } = stubDecisionModel();
  const original = {
    ...questions,
    team: {
      ...questions.team,
      criteria: {
        ...questions.team.criteria,
        accounts: "Sign-in and account access",
      },
    },
  };
  const creation = createBrowserDecisionModel(original);
  original.team.criteria.accounts = "Different prompt";
  const model = await creation;

  await expect(
    experimental_decide({
      model,
      state: supportTicketInput,
      questions: original,
    }),
  ).rejects.toThrow("questions.team");
  expect(session.decide).not.toHaveBeenCalled();
  await expect(
    experimental_decide({ model, state: supportTicketInput, questions }),
  ).resolves.toBeDefined();
});

test.each<Experimental_DecisionQuestion>([
  { type: "boolean", instructions: { task: "Classify the ticket" } },
  { type: "boolean", instructions: "  " },
  { type: "boolean", instructions: "Classify", criteria: { true: "yes" } },
  {
    type: "choice",
    instructions: "Classify",
    criteria: { accounts: ["access"], product: null },
  },
  { type: "score", instructions: "Classify", criteria: ["Can wait", null] },
  { type: "box", instructions: "Locate the ticket" },
])(
  "rejects unsupported $type inputs during setup and on a decision",
  async (unsupported) => {
    const { native, session } = stubDecisionModel();
    const changed = { ...questions, team: unsupported };
    await expect(createBrowserDecisionModel(changed)).rejects.toThrow(/team/);
    expect(native.create).not.toHaveBeenCalled();

    const model = await createBrowserDecisionModel(questions);
    await expect(
      experimental_decide({
        model,
        state: supportTicketInput,
        questions: changed,
      }),
    ).rejects.toThrow(/team/);
    expect(session.decide).not.toHaveBeenCalled();
  },
);

test("rejects a score rubric with an inherited level before calling Chrome", async () => {
  const { native } = stubDecisionModel();
  const criteria = ["Can wait"];
  criteria.length = 2;
  const prototype = Object.create(Array.prototype);
  Object.defineProperty(prototype, "1", { value: "Respond immediately" });
  Object.setPrototypeOf(criteria, prototype);

  await expect(
    createBrowserDecisionModel({
      ...questions,
      urgency: { ...questions.urgency, criteria },
    }),
  ).rejects.toThrow("questions.urgency.criteria[1]");
  expect(native.create).not.toHaveBeenCalled();
});

test.each([
  { state: { ticket: supportTicketInput } },
  {
    state: [
      { type: "text", text: supportTicketInput },
      { type: "text", text: "Extra" },
    ],
  },
] as const)(
  "rejects state that does not contain a single text part",
  async ({ state }) => {
    const { session } = stubDecisionModel();
    const model = await createBrowserDecisionModel(questions);
    await expect(
      experimental_decide({ model, state, questions }),
    ).rejects.toThrow("state");
    expect(session.decide).not.toHaveBeenCalled();
  },
);

test("names the question and Chrome version when the native score is missing", async () => {
  const { session } = stubDecisionModel();
  const model = await createBrowserDecisionModel(questions);
  const { score, ...result } = nativeResult.urgency;
  const urgency = { ...result, expectedScore: score };
  session.decide.mockResolvedValueOnce({ ...nativeResult, urgency });
  await expect(
    experimental_decide({ model, state: supportTicketInput, questions }),
  ).rejects.toThrow(/urgency.*Chrome 160/);
});

test.each([
  {
    score: 1.6,
    probabilities: nativeResult.urgency.probabilities,
    error: /probability-weighted mean/,
  },
  {
    score: 1.7,
    probabilities: { "0": 0.05, "1": 0.1, "2": 0.75 },
    error: /must sum to 1/,
  },
])(
  "leaves inconsistent score and distribution validation to the SDK",
  async ({ score, probabilities, error }) => {
    const { session } = stubDecisionModel();
    const model = await createBrowserDecisionModel(questions);
    session.decide.mockResolvedValueOnce({
      ...nativeResult,
      urgency: { ...nativeResult.urgency, score, probabilities },
    });
    await expect(
      experimental_decide({ model, state: supportTicketInput, questions }),
    ).rejects.toThrow(error);
  },
);

test("warns about explicit generation settings and sends only text and the per-call signal", async () => {
  const { session } = stubDecisionModel();
  vi.stubGlobal("AI_SDK_LOG_WARNINGS", false);
  const model = await createBrowserDecisionModel(questions);
  const abortSignal = new AbortController().signal;
  const result = await experimental_decide({
    model,
    state: supportTicketInput,
    questions,
    abortSignal,
    headers: { "x-test": "header" },
    providerOptions: { "browser-ai": { unused: true } },
    maxOutputTokens: 20,
    reasoning: "none",
  });

  expect(result.warnings).toEqual([
    { type: "unsupported", feature: "maxOutputTokens" },
    { type: "unsupported", feature: "reasoning" },
  ]);
  expect(session.decide).toHaveBeenCalledExactlyOnceWith(supportTicketInput, {
    signal: abortSignal,
  });
});

test("keeps the session usable after aborting an in-flight SDK request", async () => {
  const { session } = stubDecisionModel();
  const model = await createBrowserDecisionModel(questions);
  const controller = new AbortController();
  const reason = new DOMException("Cancelled this request", "AbortError");
  session.decide.mockImplementationOnce(
    (_, options) =>
      new Promise((_, reject) => {
        options?.signal?.addEventListener(
          "abort",
          () => reject(options.signal?.reason),
          { once: true },
        );
      }),
  );

  const pending = experimental_decide({
    model,
    state: supportTicketInput,
    questions,
    abortSignal: controller.signal,
  });
  await vi.waitFor(() =>
    expect(session.decide).toHaveBeenCalledExactlyOnceWith(supportTicketInput, {
      signal: controller.signal,
    }),
  );
  const rejected = expect(pending).rejects.toBe(reason);
  controller.abort(reason);
  await rejected;
  await expect(
    experimental_decide({ model, state: supportTicketInput, questions }),
  ).resolves.toBeDefined();
  expect(session.destroy).not.toHaveBeenCalled();
});

test.each(["setup signal", "destroy"] as const)(
  "leaves session cleanup to Chrome through %s",
  async (cleanup) => {
    const { native, session } = stubDecisionModel();
    const lifetime = new AbortController();
    const reason = new DOMException("Session closed", "AbortError");
    native.create.mockImplementation(async ({ signal }) => {
      signal?.addEventListener("abort", session.destroy, { once: true });
      return session;
    });
    session.destroy.mockImplementation(() => {
      session.decide.mockRejectedValue(reason);
    });

    const model = await createBrowserDecisionModel(questions, {
      signal: lifetime.signal,
    });
    if (cleanup === "setup signal") lifetime.abort();
    else model.destroy();

    expect(session.destroy).toHaveBeenCalledTimes(1);
    await expect(
      experimental_decide({ model, state: supportTicketInput, questions }),
    ).rejects.toBe(reason);
  },
);

test("preserves question IDs that match inherited object properties", async () => {
  const { session } = stubDecisionModel();
  const specialQuestions = { ["__proto__"]: questions.customer_blocked };
  session.decide.mockResolvedValueOnce({
    ["__proto__"]: { ...nativeResult.customer_blocked, id: "__proto__" },
  });
  const model = await createBrowserDecisionModel(specialQuestions);
  const result = await experimental_decide({
    model,
    state: supportTicketInput,
    questions: specialQuestions,
  });

  expect(Object.keys(result.answers)).toEqual(["__proto__"]);
  expect(result.answers.__proto__).toEqual({
    type: "boolean",
    probability: 0.2,
  });
  expect(result.providerMetadata?.["browser-ai"].confidence).toStrictEqual({
    ["__proto__"]: 0.8,
  });
});
