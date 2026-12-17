import type {
  Experimental_DecisionModelV4,
  Experimental_DecisionModelV4Answer,
  Experimental_DecisionModelV4CallOptions,
  Experimental_DecisionModelV4Result,
  Experimental_DecisionModelV4State,
  SharedV4Warning,
} from "@ai-sdk/provider";
import {
  checkDecisionAvailability,
  createSessionFromModel,
  requireDecisionModel,
} from "./decision-session";
import {
  isValidCount,
  optionCountRanges,
  questionCountRange,
  requireDecisionKey,
  requireNonblankString,
} from "./schema";
import type {
  CreateDecisionSessionOptions,
  Decision,
  DecisionAvailability,
  DecisionQuestion,
  DecisionSchema,
  DecisionSession,
} from "./types";

function createDecisionModelInfo() {
  return {
    specificationVersion: "v4",
    provider: "browser-ai",
    modelId: "chrome-decisions",
    supportedQuestionTypes: ["boolean", "choice", "score"],
  } as const;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function propertyPath(path: string, key: string): string {
  return /^[A-Za-z_$][\w$]*$/.test(key)
    ? `${path}.${key}`
    : `${path}[${JSON.stringify(key)}]`;
}

function translateState(state: Experimental_DecisionModelV4State): string {
  if (!Array.isArray(state) || state.length === 0) {
    throw new TypeError("state must contain at least one text or JSON part");
  }

  const parts: string[] = [];
  for (const [index, part] of state.entries()) {
    if (part?.type === "text" && typeof part.text === "string") {
      parts.push(part.text);
    } else if (part?.type === "json") {
      const json = JSON.stringify(part.value);
      if (json === undefined) {
        throw new TypeError(`state[${index}] must contain a JSON value`);
      }
      parts.push(json);
    } else if (part?.type === "file") {
      throw new TypeError(
        `state[${index}] is a file part. Chrome's DecisionModel accepts only text input.`,
      );
    } else {
      throw new TypeError(`state[${index}] must be a text or JSON part`);
    }
  }
  return requireNonblankString(parts.join("\n\n"), "state after conversion");
}

function translateQuestions(
  questions: Experimental_DecisionModelV4CallOptions["questions"],
): DecisionSchema {
  if (!isRecord(questions)) {
    throw new TypeError("questions must be a question map");
  }

  const entries = Object.entries(questions);
  if (!isValidCount(entries.length, questionCountRange)) {
    throw new TypeError(
      `questions must contain ${questionCountRange.join("–")} questions`,
    );
  }

  return {
    questions: entries.map(([id, question]) => {
      const field = propertyPath("questions", id);
      requireDecisionKey(id, `${field} key`);
      if (!isRecord(question)) {
        throw new TypeError(`${field} must be a question object`);
      }
      const { type } = question;
      const prompt = requireNonblankString(
        question.instructions,
        `${field}.instructions`,
      );
      const criteriaField = `${field}.criteria`;

      switch (type) {
        case "boolean":
          if (question.criteria != null) {
            throw new TypeError(`${criteriaField} must be omitted or null`);
          }
          return { id, prompt, type };
        case "choice": {
          const { criteria } = question;
          if (!isRecord(criteria)) {
            throw new TypeError(`${criteriaField} must be a choice map`);
          }
          const entries = Object.entries(criteria);
          const range = optionCountRanges.choice;
          if (!isValidCount(entries.length, range)) {
            throw new TypeError(
              `${criteriaField} must contain ${range.join("–")} choices`,
            );
          }
          const options = entries.map(([label, description]) => {
            const optionField = propertyPath(criteriaField, label);
            requireDecisionKey(label, `${optionField} key`);
            if (description === null) return { label };
            if (typeof description !== "string") {
              throw new TypeError(`${optionField} must be a string or null`);
            }
            return { label, description };
          });
          return { id, prompt, type, options };
        }
        case "score": {
          const { criteria } = question;
          if (!Array.isArray(criteria)) {
            throw new TypeError(`${criteriaField} must be an ordered rubric`);
          }
          const range = optionCountRanges.score;
          const optionCount = criteria.length;
          if (!isValidCount(optionCount, range)) {
            throw new TypeError(
              `${criteriaField} must contain ${range.join("–")} score levels`,
            );
          }
          const options = Array.from({ length: optionCount }, (_, index) => {
            const description: unknown = Object.prototype.hasOwnProperty.call(
              criteria,
              index,
            )
              ? criteria[index]
              : undefined;
            if (typeof description !== "string") {
              throw new TypeError(
                `${criteriaField}[${index}] must be a string`,
              );
            }
            return { label: String(index), description };
          });
          return { id, prompt, type, options };
        }
        default:
          throw new TypeError(
            `${field}.type must be boolean, choice, or score`,
          );
      }
    }),
  };
}

function sameQuestion(expected: DecisionQuestion, received: DecisionQuestion) {
  if (expected.type !== received.type || expected.prompt !== received.prompt) {
    return false;
  }
  if (expected.type === "boolean" || received.type === "boolean") {
    return true;
  }
  if (expected.options.length !== received.options.length) {
    return false;
  }
  if (expected.type === "score") {
    return expected.options.every(
      (option, index) =>
        option.description === received.options[index].description,
    );
  }

  const byLabel = new Map(
    received.options.map((option) => [option.label, option]),
  );
  return expected.options.every(({ label, description }) => {
    const option = byLabel.get(label);
    return option !== undefined && option.description === description;
  });
}

function assertMatchingQuestions(
  expected: DecisionSchema,
  received: DecisionSchema,
) {
  const byId = new Map(
    received.questions.map((question) => [question.id, question]),
  );
  for (const question of expected.questions) {
    const candidate = byId.get(question.id);
    if (!candidate || !sameQuestion(question, candidate)) {
      throw new TypeError(
        `${propertyPath("questions", question.id)} must match the question used to create the model`,
      );
    }
    byId.delete(question.id);
  }
  for (const id of byId.keys()) {
    throw new TypeError(
      `${propertyPath("questions", id)} was not supplied when creating the model`,
    );
  }
}

function translateAnswer(
  question: DecisionQuestion,
  decision: Decision,
): Experimental_DecisionModelV4Answer {
  const { type, id } = question;
  const { label, probabilities, score } = decision;
  switch (type) {
    case "boolean":
      return { type, probability: probabilities.true };
    case "choice":
      return { type, choice: label, probabilities };
    case "score":
      if (score === undefined) {
        throw new Error(
          `Question "${id}" is missing a native score. The zero-based score contract requires Chrome 160 (verified on 160.0.8195.19).`,
        );
      }
      return { type, score, probabilities };
  }
}

async function decideWithSession(
  session: DecisionSession,
  schema: DecisionSchema,
  input: string,
  {
    abortSignal,
    maxOutputTokens,
    reasoning,
  }: Experimental_DecisionModelV4CallOptions,
): Promise<Experimental_DecisionModelV4Result> {
  const decisions = await session.decide(
    input,
    abortSignal === undefined ? undefined : { signal: abortSignal },
  );
  const answers: [string, Experimental_DecisionModelV4Answer][] = [];
  const confidence: [string, number][] = [];
  for (const question of schema.questions) {
    const { id } = question;
    if (!Object.prototype.hasOwnProperty.call(decisions, id)) {
      throw new Error(`Chrome returned no decision for question "${id}"`);
    }
    const decision = decisions[id];
    answers.push([id, translateAnswer(question, decision)]);
    confidence.push([id, decision.confidence]);
  }

  const warnings: SharedV4Warning[] = [];
  if (maxOutputTokens !== undefined) {
    warnings.push({ type: "unsupported", feature: "maxOutputTokens" });
  }
  if (reasoning !== undefined) {
    warnings.push({ type: "unsupported", feature: "reasoning" });
  }

  return {
    answers: Object.fromEntries(answers),
    providerMetadata: {
      "browser-ai": { confidence: Object.fromEntries(confidence) },
    },
    warnings,
  };
}

function wrapRetryableAbortReason(reason: unknown): DOMException | undefined {
  if (
    reason instanceof Error &&
    "isRetryable" in reason &&
    reason.isRetryable === true
  ) {
    // The SDK's retry loop only observes the request signal.
    return Object.assign(
      new DOMException("The browser decision was aborted.", "AbortError"),
      { cause: reason },
    );
  }
}

/** Creates a provider that opens and closes a Chrome session for each decision. */
export function createBrowserDecision({
  signal: defaultSignal,
  onDownloadProgress: defaultDownloadProgress,
}: CreateDecisionSessionOptions = {}): (
  options?: CreateDecisionSessionOptions,
) => Experimental_DecisionModelV4 {
  return ({
    signal: modelSignal = defaultSignal,
    onDownloadProgress = defaultDownloadProgress,
  } = {}) => ({
    ...createDecisionModelInfo(),
    async doDecide(options) {
      const native = requireDecisionModel();
      const input = translateState(options.state);
      const schema = translateQuestions(options.questions);
      const { abortSignal } = options;
      const signal =
        modelSignal && abortSignal
          ? AbortSignal.any([modelSignal, abortSignal])
          : (modelSignal ?? abortSignal);
      let session: DecisionSession | undefined;
      try {
        signal?.throwIfAborted();
        session = await createSessionFromModel(native, schema, {
          onDownloadProgress,
          signal,
        });
        const result = await decideWithSession(session, schema, input, {
          ...options,
          abortSignal: signal,
        });
        signal?.throwIfAborted();
        return result;
      } catch (error) {
        const modelAbortReason: unknown = modelSignal?.reason;
        if (signal?.reason === modelAbortReason) {
          throw wrapRetryableAbortReason(modelAbortReason) ?? error;
        }
        throw error;
      } finally {
        session?.destroy();
      }
    },
  });
}

/** The default provider. Pass `browserDecision()` to `experimental_decide`. */
export const browserDecision = createBrowserDecision();

/**
 * Reports Chrome's native readiness for the SDK questions without creating a
 * session. Chrome 159 can report `available` while still using the legacy
 * `expectedScore` field. The adapter targets Chrome 160 for score questions.
 */
export function getBrowserDecisionModelAvailability(
  questions: Experimental_DecisionModelV4CallOptions["questions"],
): Promise<DecisionAvailability> {
  return checkDecisionAvailability(() => translateQuestions(questions));
}

/**
 * Creates a decision model that translates text and JSON state to native text.
 * Call from a user gesture when Chrome needs to download the model. Use the
 * same questions with experimental_decide.
 */
export async function createBrowserDecisionModel(
  questions: Experimental_DecisionModelV4CallOptions["questions"],
  options?: CreateDecisionSessionOptions,
): Promise<Experimental_DecisionModelV4 & { destroy(): void }> {
  const native = requireDecisionModel();
  const schema = translateQuestions(questions);
  const lifetimeSignal = options?.signal;
  const session = await createSessionFromModel(native, schema, options);

  return {
    ...createDecisionModelInfo(),
    async doDecide(options) {
      const input = translateState(options.state);
      assertMatchingQuestions(schema, translateQuestions(options.questions));
      try {
        return await decideWithSession(session, schema, input, options);
      } catch (error) {
        if (error === lifetimeSignal?.reason) {
          throw wrapRetryableAbortReason(error) ?? error;
        }
        throw error;
      }
    },
    destroy() {
      session.destroy();
    },
  };
}
