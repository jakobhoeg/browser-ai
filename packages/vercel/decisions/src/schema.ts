import type { NativeDecisionCoreOptions } from "./native";
import type { DecisionOption } from "./types";

export const questionCountRange = [1, 16] as const;
export const optionCountRanges = {
  choice: [2, 26],
  score: [2, 11],
} as const;

export function isValidCount(
  count: number,
  [min, max]: readonly [number, number],
): boolean {
  return Number.isInteger(count) && count >= min && count <= max;
}

function isObject(value: unknown): value is Record<string, unknown> {
  // Object preserves identity for arrays, functions, and other objects.
  return Object(value) === value;
}

export function requireNonblankString(value: unknown, field: string): string {
  if (typeof value !== "string" || value.trim() === "") {
    throw new TypeError(`${field} must be a nonblank string`);
  }
  return value;
}

export function requireDecisionKey(value: unknown, field: string): string {
  const key = requireNonblankString(value, field);
  // In Unicode mode, the range matches only unpaired surrogates.
  if (/[\uD800-\uDFFF]/u.test(key)) {
    throw new TypeError(`${field} must not contain unpaired UTF-16 surrogates`);
  }
  return key;
}

function translateOptions(
  options: unknown,
  field: string,
  type: keyof typeof optionCountRanges,
): DecisionOption[] {
  const range = optionCountRanges[type];
  const invalidOptions = `${field} must be an array of ${range.join("–")} options`;
  if (!Array.isArray(options)) {
    throw new TypeError(invalidOptions);
  }
  const optionCount = options.length;
  if (!isValidCount(optionCount, range)) {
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

    const label = requireDecisionKey(option.label, `${optionField}.label`);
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
  const invalidQuestions = `questions must be an array of ${questionCountRange.join("–")} questions`;
  if (!Array.isArray(questions)) {
    throw new TypeError(invalidQuestions);
  }
  const questionCount = questions.length;
  if (!isValidCount(questionCount, questionCountRange)) {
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

    const id = requireDecisionKey(question.id, `${field}.id`);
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
        options: translateOptions(options, `${field}.options`, type),
      });
    }
  }
  return { questions: nativeQuestions };
}
