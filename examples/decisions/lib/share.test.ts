import { expect, test } from "vitest";
import { defaultQuestions } from "./schema";
import { decodeShareHash, encodeShareHash } from "./share";

test("round-trips both input buffers and Unicode in a URL-safe hash", () => {
  const state = {
    questions: defaultQuestions,
    inputMode: "json",
    textInput: "Facturación 🔧",
    jsonInput: '{"unfinished":',
  } as const;
  const hash = encodeShareHash(state);
  expect(hash).toMatch(/^#playground=[\w-]+$/);
  expect(decodeShareHash(hash)).toEqual(state);
});

test.each([
  "#other=hello",
  "#playground=%broken",
  "#playground=_w",
  "#playground=" +
    btoa(
      JSON.stringify({
        version: 2,
        inputMode: "json",
        textInput: "",
        jsonInput: "",
        questions: defaultQuestions,
      }),
    ),
  encodeShareHash({
    questions: {},
    inputMode: "json",
    textInput: "",
    jsonInput: "",
  }),
])("ignores invalid or unsupported hashes", (hash) => {
  expect(decodeShareHash(hash)).toBeNull();
});
