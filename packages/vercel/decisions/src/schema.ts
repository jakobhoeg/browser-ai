import type { NativeDecisionCoreOptions } from "./native";
import type { DecisionOption } from "./types";

function isObject(value: unknown): value is Record<string, unknown> {
  // Object preserves identity for arrays, functions, and other objects.
  return Object(value) === value;
}

function requireNonblankString(value: unknown, field: string): string {
  if (typeof value !== "string" || value.trim() === "") {
    throw new TypeError(`${field} must be a nonblank string`);
  }
  return value;
}

function translateOptions(
  options: unknown,
  field: string,
  maxOptions: number,
): DecisionOption[] {
  const invalidOptions = `${field} must be an array of 2–${maxOptions} options`;
  if (!Array.isArray(options)) {
    throw new TypeError(invalidOptions);
  }
  const optionCount = options.length;
  if (
    !Number.isInteger(optionCount) ||
    optionCount < 2 ||
    optionCount > maxOptions
  ) {
    throw new TypeError(invalidOptions);
  }

  const labels = new Set<string>();
  const nativeOptions: DecisionOption[] = [];
  for (let index = 0; index < optionCount; index++) {
    const optionField = `${field}[${index}]`;
    const option: unknown = Object.prototype.hasOwnProperty.call(options, index)
      ? options[index]
      : undefined;
    if (!isObject(option)) {
      throw new TypeError(`${optionField} must be an option object`);
    }

    const label = requireNonblankString(option.label, `${optionField}.label`);
    if (labels.has(label)) {
      throw new TypeError(
        `${optionField}.label must be unique within the question`,
      );
    }
    labels.add(label);

    const { description } = option;
    if (description === undefined) {
      nativeOptions.push({ label });
    } else {
      if (typeof description !== "string") {
        throw new TypeError(`${optionField}.description must be a string`);
      }
      nativeOptions.push({ label, description });
    }
  }
  return nativeOptions;
}

export function translateSchema(schema: unknown): NativeDecisionCoreOptions {
  const questions = isObject(schema) ? schema.questions : undefined;
  const invalidQuestions = "questions must be an array of 1–16 questions";
  if (!Array.isArray(questions)) {
    throw new TypeError(invalidQuestions);
  }
  const questionCount = questions.length;
  if (
    !Number.isInteger(questionCount) ||
    questionCount < 1 ||
    questionCount > 16
  ) {
    throw new TypeError(invalidQuestions);
  }

  const ids = new Set<string>();
  const nativeQuestions: NativeDecisionCoreOptions["questions"][number][] = [];
  for (let index = 0; index < questionCount; index++) {
    const field = `questions[${index}]`;
    const question: unknown = Object.prototype.hasOwnProperty.call(
      questions,
      index,
    )
      ? questions[index]
      : undefined;
    if (!isObject(question)) {
      throw new TypeError(`${field} must be a question object`);
    }

    const { type } = question;
    if (type !== "boolean" && type !== "choice" && type !== "score") {
      throw new TypeError(`${field}.type must be boolean, choice, or score`);
    }

    const id = requireNonblankString(question.id, `${field}.id`);
    if (ids.has(id)) {
      throw new TypeError(`${field}.id must be unique within the schema`);
    }
    ids.add(id);
    const prompt = requireNonblankString(question.prompt, `${field}.prompt`);
    const { options } = question;

    if (type === "boolean") {
      if (
        options !== undefined &&
        !(Array.isArray(options) && options.length === 0)
      ) {
        throw new TypeError(
          `${field}.options must be omitted or empty for a boolean question`,
        );
      }
      nativeQuestions.push({ id, prompt, type });
    } else {
      nativeQuestions.push({
        id,
        prompt,
        type,
        options: translateOptions(
          options,
          `${field}.options`,
          type === "choice" ? 26 : 11,
        ),
      });
    }
  }
  return { questions: nativeQuestions };
}
