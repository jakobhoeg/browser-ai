import type { JSONValue } from "ai";
import { parseTree, type Node, type ParseError } from "jsonc-parser";

export type Question =
  | { type: "boolean"; instructions: string; criteria?: null }
  | {
      type: "choice";
      instructions: string;
      criteria: Record<string, string | null>;
    }
  | { type: "score"; instructions: string; criteria: string[] };
export type Questions = Record<string, Question>;
export type DecisionQuestionType = Question["type"];

export interface ChoiceDraft {
  uid: string;
  label: string;
  description: string | null;
}

export interface ScoreLevelDraft {
  uid: string;
  description: string;
}

export interface QuestionDraft {
  uid: string;
  id: string;
  type: DecisionQuestionType;
  instructions: string;
  choices: ChoiceDraft[];
  scores: ScoreLevelDraft[];
}

export const defaultQuestions = {
  is_urgent: {
    type: "boolean",
    instructions: "Does this ticket require immediate incident response?",
  },
  category: {
    type: "choice",
    instructions: "Select the primary support department.",
    criteria: {
      bug: "A product defect or outage",
      billing: "A subscription, invoice, or payment issue",
      feature_request: "A request for new functionality",
    },
  },
  severity: {
    type: "score",
    instructions: "Rate the business impact from 0 (minimal) to 4 (critical).",
    criteria: [
      "Minimal impact",
      "Minor inconvenience with a workaround",
      "Disruption affecting a limited set of users",
      "Major disruption of a core feature",
      "Critical production outage",
    ],
  },
} satisfies Questions;

export const defaultTextInput =
  "Since the 09:10 deployment, customers on the Pro plan receive a 503 error at sign-in. Rolling back has not restored access.";

export const defaultJsonInput = JSON.stringify(
  {
    subject: "Sign-in returns a 503 error",
    body: defaultTextInput,
    plan: "Pro",
    affectedUsers: 180,
  },
  null,
  2,
);

export type InputMode = "text" | "json";
export type InputState = string | [{ type: "json"; value: JSONValue }];

export function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function validateKey(key: string, field: string) {
  if (!key.trim() || /[\uD800-\uDFFF]/u.test(key)) {
    throw new Error(`${field} must be nonblank and contain valid Unicode.`);
  }
}

function validateCount(count: number, min: number, max: number, field: string) {
  if (count < min || count > max) {
    throw new Error(`${field} must contain ${min}–${max} entries.`);
  }
}

function validateQuestion(value: unknown, path: string): Question {
  if (!isRecord(value)) throw new Error(`${path} must be a question object.`);
  const unknownField = Object.keys(value).find(
    (key) => !["type", "instructions", "criteria"].includes(key),
  );
  if (unknownField !== undefined)
    throw new Error(
      `${path} has an unsupported field ${JSON.stringify(unknownField)}.`,
    );

  const { type, instructions, criteria } = value;
  if (typeof instructions !== "string" || !instructions.trim()) {
    throw new Error(`${path}.instructions must be a nonblank string.`);
  }

  switch (type) {
    case "boolean":
      if (criteria === null) return { type, instructions, criteria };
      if (criteria === undefined) return { type, instructions };
      throw new Error(
        `${path}.criteria must be omitted or null for a Boolean question.`,
      );
    case "choice": {
      if (!isRecord(criteria))
        throw new Error(`${path}.criteria must be a choice map.`);
      const choices = Object.entries(criteria);
      validateCount(choices.length, 2, 26, `${path}.criteria`);
      return {
        type,
        instructions,
        criteria: Object.fromEntries(
          choices.map(([label, description]) => {
            const field = `${path}.criteria[${JSON.stringify(label)}]`;
            validateKey(label, field);
            if (description !== null && typeof description !== "string") {
              throw new Error(`${field} must be a string or null.`);
            }
            return [label, description];
          }),
        ),
      };
    }
    case "score":
      if (!Array.isArray(criteria))
        throw new Error(`${path}.criteria must be an ordered rubric.`);
      validateCount(criteria.length, 2, 11, `${path}.criteria`);
      return {
        type,
        instructions,
        criteria: Array.from(criteria, (description: unknown, index) => {
          if (typeof description !== "string")
            throw new Error(`${path}.criteria[${index}] must be a string.`);
          return description;
        }),
      };
    default:
      throw new Error(`${path}.type must be boolean, choice, or score.`);
  }
}

export function validateQuestions(value: unknown): Questions {
  if (!isRecord(value))
    throw new Error("Questions must be a map of question IDs to questions.");
  const entries = Object.entries(value);
  validateCount(entries.length, 1, 16, "Questions");
  return Object.fromEntries(
    entries.map(([id, question]) => {
      const path = `questions[${JSON.stringify(id)}]`;
      validateKey(id, path);
      return [id, validateQuestion(question, path)];
    }),
  );
}

export function questionsToDrafts(questions: Questions): QuestionDraft[] {
  return Object.entries(questions).map(([id, question], index) => ({
    uid: `question-${index}`,
    id,
    type: question.type,
    instructions: question.instructions,
    choices:
      question.type === "choice"
        ? Object.entries(question.criteria).map(
            ([label, description], index) => ({
              uid: `choice-${index}`,
              label,
              description,
            }),
          )
        : [],
    scores:
      question.type === "score"
        ? question.criteria.map((description, index) => ({
            uid: `score-${index}`,
            description,
          }))
        : [],
  }));
}

export function draftsToQuestions(drafts: QuestionDraft[]): {
  questions: Questions | null;
  errors: string[];
} {
  try {
    const ids = new Set<string>();
    const entries = drafts.map(
      ({ id, type, instructions, choices, scores }) => {
        const path = `questions[${JSON.stringify(id)}]`;
        if (ids.has(id)) throw new Error(`Duplicate question ID at ${path}.`);
        ids.add(id);

        if (type === "choice") {
          const options = new Map<string, string | null>();
          for (const { label, description } of choices) {
            if (options.has(label))
              throw new Error(
                `Duplicate choice label at ${path}.criteria[${JSON.stringify(label)}].`,
              );
            options.set(label, description);
          }
          return [
            id,
            { type, instructions, criteria: Object.fromEntries(options) },
          ];
        }
        if (type === "score")
          return [
            id,
            {
              type,
              instructions,
              criteria: scores.map(({ description }) => description),
            },
          ];
        return [id, { type, instructions }];
      },
    );
    return {
      questions: validateQuestions(Object.fromEntries(entries)),
      errors: [],
    };
  } catch (error) {
    return { questions: null, errors: [errorMessage(error)] };
  }
}

function checkDuplicateProperties(node: Node, path: string) {
  if (node.type === "object") {
    const keys = new Set<string>();
    for (const property of node.children ?? []) {
      const [key, value] = property.children ?? [];
      const childPath = `${path}[${JSON.stringify(key.value)}]`;
      if (keys.has(key.value))
        throw new Error(`Duplicate property at ${childPath}.`);
      keys.add(key.value);
      checkDuplicateProperties(value, childPath);
    }
  } else if (node.type === "array") {
    node.children?.forEach((child, index) =>
      checkDuplicateProperties(child, `${path}[${index}]`),
    );
  }
}

export function parseQuestionsJson(
  text: string,
):
  | { questions: Questions; drafts: QuestionDraft[]; error: null }
  | { questions: null; drafts: null; error: string } {
  try {
    const errors: ParseError[] = [];
    const tree = parseTree(text, errors, {
      disallowComments: true,
      allowTrailingComma: false,
    });
    if (!tree || errors.length)
      throw new Error("Enter a valid JSON question map.");
    checkDuplicateProperties(tree, "questions");
    const questions = validateQuestions(JSON.parse(text));
    return { questions, drafts: questionsToDrafts(questions), error: null };
  } catch (error) {
    return { questions: null, drafts: null, error: errorMessage(error) };
  }
}

export function questionsFingerprint(questions: Questions): string {
  return JSON.stringify(
    Object.keys(questions)
      .sort()
      .map((id) => {
        const question = questions[id];
        const criteria =
          question.type === "choice"
            ? Object.keys(question.criteria)
                .sort()
                .map((label) => [label, question.criteria[label]])
            : (question.criteria ?? null);
        return [id, question.type, question.instructions, criteria];
      }),
  );
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export function parseInputState(mode: InputMode, input: string): InputState {
  if (mode === "text") {
    if (!input.trim()) throw new Error("Enter text before running a decision.");
    return input;
  }

  const value = JSON.parse(input, (_, value: unknown) => {
    if (typeof value === "number" && !Number.isFinite(value)) {
      throw new Error("JSON numbers must be finite.");
    }
    return value;
  }) as JSONValue;

  return [{ type: "json", value }];
}
