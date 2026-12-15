import { expect, test } from "vitest";
import {
  defaultQuestions,
  draftsToQuestions,
  parseInputState,
  parseQuestionsJson,
  questionsFingerprint,
  questionsToDrafts,
  validateQuestions,
} from "@/lib/schema";

test("passes text through unchanged and rejects blank text", () => {
  expect(parseInputState("text", "  Sign-in failed.  ")).toBe(
    "  Sign-in failed.  ",
  );
  expect(() => parseInputState("text", " \n ")).toThrow("Enter text");
});

test.each([
  ["[]", []],
  ['["billing", "bug"]', ["billing", "bug"]],
  ['"Sign-in failed."', "Sign-in failed."],
  ['{"affectedUsers":180}', { affectedUsers: 180 }],
  ["false", false],
  ["0", 0],
  ["null", null],
])("passes %s as an explicit JSON part", (input, value) => {
  expect(parseInputState("json", input)).toEqual([{ type: "json", value }]);
});

test("rejects malformed JSON and non-finite numbers", () => {
  expect(() => parseInputState("json", "[1,")).toThrow(SyntaxError);
  expect(() => parseInputState("json", '{"affectedUsers":1e400}')).toThrow(
    "finite",
  );
});

test.each([
  defaultQuestions,
  {
    is_urgent: defaultQuestions.is_urgent,
    category: defaultQuestions.category,
  },
])("round-trips the support-ticket fixtures", (fixture) => {
  const parsed = parseQuestionsJson(JSON.stringify(fixture));
  expect(parsed.questions).toEqual(fixture);
  expect(draftsToQuestions(parsed.drafts ?? []).questions).toEqual(fixture);
});

test("preserves imported descriptions and literal property names", () => {
  const parsed = parseQuestionsJson(
    '{"__proto__":{"type":"choice","instructions":"Classify","criteria":{"__proto__":" ","constructor":"","ok":null}}}',
  );
  expect(parsed.error).toBeNull();
  const roundTrip = draftsToQuestions(parsed.drafts ?? []).questions;
  expect(roundTrip).toEqual(parsed.questions);
  expect(Object.hasOwn(roundTrip ?? {}, "__proto__")).toBe(true);
});

test.each([
  '{"ticket":{},"tic\\u006bet":{}}',
  '{"route":{"type":"choice","instructions":"Pick","criteria":{"billing":null,"billing":""}}}',
])("reports duplicate JSON properties before parsing the map", (text) => {
  expect(parseQuestionsJson(text).error).toContain("Duplicate property");
});

test("reports duplicate IDs and choices before converting drafts to a map", () => {
  const [urgent, category] = questionsToDrafts(defaultQuestions);
  expect(
    draftsToQuestions([urgent, { ...urgent, uid: "different" }]).errors[0],
  ).toContain("Duplicate question ID");
  category.choices[1].label = category.choices[0].label;
  expect(draftsToQuestions([category]).errors[0]).toContain(
    "Duplicate choice label",
  );
});

test.each([
  [{}, /1–16/],
  [
    Object.fromEntries(
      Array.from({ length: 17 }, (_, index) => [
        index,
        defaultQuestions.is_urgent,
      ]),
    ),
    /1–16/,
  ],
  [
    { route: { ...defaultQuestions.category, criteria: { one: null } } },
    /2–26/,
  ],
  [
    {
      route: { ...defaultQuestions.category, criteria: { one: 4, two: null } },
    },
    /string or null/,
  ],
  [{ severity: { ...defaultQuestions.severity, criteria: ["Low"] } }, /2–11/],
  [
    {
      severity: {
        ...defaultQuestions.severity,
        criteria: Array(12).fill("High"),
      },
    },
    /2–11/,
  ],
  [
    { urgent: { ...defaultQuestions.is_urgent, instructions: "  " } },
    /nonblank string/,
  ],
  [
    { urgent: { ...defaultQuestions.is_urgent, extra: "unknown" } },
    /unsupported field/,
  ],
  [
    { urgent: { ...defaultQuestions.is_urgent, criteria: { true: "Yes" } } },
    /omitted or null/,
  ],
  [{ "\uD800": defaultQuestions.is_urgent }, /valid Unicode/],
  [
    {
      route: {
        ...defaultQuestions.category,
        criteria: { "\uDFFF": null, two: null },
      },
    },
    /valid Unicode/,
  ],
])("validates the adapter's limits and question shape", (value, message) => {
  expect(() => validateQuestions(value)).toThrow(message);
});

test("ignores map order and null Boolean criteria but preserves rubric order", () => {
  const initial = questionsFingerprint(defaultQuestions);
  const { severity, category, is_urgent } = defaultQuestions;
  expect(
    questionsFingerprint({
      severity,
      category: {
        ...category,
        criteria: Object.fromEntries(
          Object.entries(category.criteria).reverse(),
        ),
      },
      is_urgent: { ...is_urgent, criteria: null },
    }),
  ).toBe(initial);
  expect(
    questionsFingerprint({
      ...defaultQuestions,
      severity: { ...severity, criteria: [...severity.criteria].reverse() },
    }),
  ).not.toBe(initial);
  expect(
    questionsFingerprint({
      ...defaultQuestions,
      is_urgent: { ...is_urgent, instructions: "changed" },
    }),
  ).not.toBe(initial);
});
