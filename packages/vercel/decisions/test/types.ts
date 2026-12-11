import type { DecisionQuestion } from "../src/index";

const question = { id: "blocked", prompt: "Is the customer blocked?" };
const options = [{ label: "yes" }, { label: "no" }];

// @ts-expect-error Choice questions require options.
({ ...question, type: "choice" }) satisfies DecisionQuestion;

// @ts-expect-error Score questions require options.
({ ...question, type: "score" }) satisfies DecisionQuestion;

// @ts-expect-error Boolean questions cannot declare options.
({ ...question, type: "boolean", options }) satisfies DecisionQuestion;

const booleanWithOptions = { ...question, type: "boolean", options } as const;

// @ts-expect-error Declaring the question first still disallows boolean options.
booleanWithOptions satisfies DecisionQuestion;

function changeQuestionType(question: DecisionQuestion) {
  // @ts-expect-error Changing the type can leave a boolean question with options.
  question.type = "boolean";
}

function replaceQuestionOptions(question: DecisionQuestion) {
  // @ts-expect-error Assigning through the union can add options to a boolean question.
  question.options = options;
}
