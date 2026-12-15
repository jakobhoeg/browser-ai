// @vitest-environment jsdom

import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import type { Questions } from "@/lib/schema";
import { DecisionsPlayground } from "./decisions-playground";

let container: HTMLDivElement;
let root: Root;
const questionsEditor = '[aria-labelledby="configuration"] .editor';

beforeEach(() => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
  act(() => root.render(<DecisionsPlayground />));
});

afterEach(() => {
  act(() => root.unmount());
  container.remove();
  vi.unstubAllGlobals();
});

function switchEditor(name: "Visual Builder" | "Questions JSON") {
  const button = [...container.querySelectorAll("button")].find(
    (candidate) => candidate.textContent === name,
  );
  expect(button?.disabled).toBe(false);
  act(() => button?.click());
}

function getField(selector: string) {
  const field = container.querySelector<HTMLInputElement | HTMLTextAreaElement>(
    selector,
  );
  if (!field) throw new Error(`Missing field for ${selector}`);
  return field;
}

function edit(field: HTMLInputElement | HTMLTextAreaElement, text: string) {
  const prototype =
    field instanceof HTMLInputElement
      ? HTMLInputElement.prototype
      : HTMLTextAreaElement.prototype;
  act(() => {
    Object.getOwnPropertyDescriptor(prototype, "value")?.set?.call(field, text);
    field.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

function clipboard(
  field: HTMLInputElement | HTMLTextAreaElement,
  type: "paste" | "copy" | "cut",
  text = "",
) {
  const event = new Event(type, { bubbles: true, cancelable: true });
  const setData = vi.fn();
  Object.defineProperty(event, "clipboardData", {
    value: { getData: () => text, setData },
  });
  act(() => field.dispatchEvent(event));
  expect(event.defaultPrevented).toBe(true);
  return setData;
}

test("keeps question IDs, choice labels, and descriptions lossless through visual edits", () => {
  const initial: Questions = {
    "urgent\ncase": {
      type: "choice",
      instructions: "Review these:\r\nFirst line\rSecond line\nLast line\\n",
      criteria: {
        "bill\r\ning": "Details\r\nfor this choice\\n",
        billing: null,
      },
    },
    urgentcase: { type: "boolean", instructions: "Is it urgent?" },
    score: {
      type: "score",
      instructions: "How severe?",
      criteria: ["Low\nimpact", "High"],
    },
  };
  switchEditor("Questions JSON");
  edit(getField(questionsEditor), JSON.stringify(initial));
  switchEditor("Visual Builder");

  const [id, otherId] = container.querySelectorAll<HTMLInputElement>(
    ".question-fields input",
  );
  const instructions = getField(".question-editor textarea");
  const choice = getField('[aria-label="Choice 1 label"]');
  const description = getField('[aria-label="Choice 1 description"]');
  const score = getField('[aria-label="Score 0 description"]');

  expect(id.value).toBe("urgent\\ncase");
  expect(otherId.value).toBe("urgentcase");
  expect(instructions.value).toBe(
    "Review these:\\r\nFirst line\\rSecond line\nLast line\\\\n",
  );
  expect(choice.value).toBe("bill\\r\\ning");
  expect(description.value).toBe("Details\\r\\nfor this choice\\\\n");
  expect(score.value).toBe("Low\\nimpact");

  for (const field of [id, instructions, choice, description, score]) {
    edit(field, `${field.value}!`);
  }

  switchEditor("Questions JSON");
  expect(JSON.parse(getField(questionsEditor).value)).toEqual({
    "urgent\ncase!": {
      type: "choice",
      instructions: "Review these:\r\nFirst line\rSecond line\nLast line\\n!",
      criteria: {
        "bill\r\ning!": "Details\r\nfor this choice\\n!",
        billing: null,
      },
    },
    urgentcase: initial.urgentcase,
    score: {
      type: "score",
      instructions: "How severe?",
      criteria: ["Low\nimpact!", "High"],
    },
  });
});

test("keeps literal backslashes in plain fields and preserves pasted line breaks", () => {
  const id = getField(".question-fields input");
  edit(id, "urgent\\ncase");
  expect(id.value).toBe("urgent\\ncase");
  expect(id.hasAttribute("aria-describedby")).toBe(false);

  id.setSelectionRange(id.value.length, id.value.length);
  clipboard(id, "paste", "\r\nFollow-up");
  expect(id.value).toBe("urgent\\\\ncase\\r\\nFollow-up");
  expect(id.getAttribute("aria-describedby")).toBe("question-text-escapes");

  edit(id, `${id.value}\\`);
  expect(id.value).toBe("urgent\\\\ncase\\r\\nFollow-up\\");
  edit(id, `${id.value}nnext`);

  switchEditor("Questions JSON");
  const questions = JSON.parse(getField(questionsEditor).value);
  expect(Object.keys(questions)).toContain("urgent\\ncase\r\nFollow-up\nnext");
});

test("pastes literal text into escaped fields even when the selection touches an escape", () => {
  const initial: Questions = {
    "urgent\ncase": {
      type: "choice",
      instructions: "Title\rBody",
      criteria: { "bill\r\ning": "abc\r\n", other: null },
    },
  };
  switchEditor("Questions JSON");
  edit(getField(questionsEditor), JSON.stringify(initial));
  switchEditor("Visual Builder");

  const id = getField(".question-fields input");
  // Insert between the two visible characters of the newline escape.
  id.setSelectionRange(7, 7);
  clipboard(id, "paste", "\nX\r\nY\\r");
  edit(id, `${id.value}\\`);
  id.setSelectionRange(id.value.length, id.value.length);
  clipboard(id, "paste", "\nend");

  const instructions = getField(".question-editor textarea");
  instructions.setSelectionRange(
    instructions.value.length,
    instructions.value.length,
  );
  clipboard(instructions, "paste", "\n" + String.raw`\new\root\\end`);

  const label = getField('[aria-label="Choice 1 label"]');
  // Replace only the visible r and backslash inside the CRLF representation.
  label.setSelectionRange(5, 7);
  clipboard(label, "paste", String.raw`\n\r\\`);
  const description = getField('[aria-label="Choice 1 description"]');
  edit(description, String.raw`\r\n`);

  switchEditor("Questions JSON");
  expect(JSON.parse(getField(questionsEditor).value)).toEqual({
    "urgent\n\nX\r\nY\\rcase\\\nend": {
      type: "choice",
      instructions: "Title\rBody\n" + String.raw`\new\root\\end`,
      criteria: { ["bill" + String.raw`\n\r\\` + "ing"]: "\r\n", other: null },
    },
  });
});

test("copies and cuts the underlying text of escaped fields", () => {
  switchEditor("Questions JSON");
  edit(
    getField(questionsEditor),
    JSON.stringify({
      "one\r\ntwo": { type: "boolean", instructions: "First" },
      three: { type: "boolean", instructions: "Second" },
    }),
  );
  switchEditor("Visual Builder");
  const [first, second] = container.querySelectorAll<HTMLInputElement>(
    ".question-fields input",
  );
  first.setSelectionRange(0, first.value.length);
  expect(clipboard(first, "copy")).toHaveBeenCalledWith(
    "text/plain",
    "one\r\ntwo",
  );
  first.setSelectionRange(4, 6);
  expect(clipboard(first, "cut")).toHaveBeenCalledWith("text/plain", "\r\n");
  second.setSelectionRange(second.value.length, second.value.length);
  clipboard(second, "paste", "\r\n");

  switchEditor("Questions JSON");
  expect(Object.keys(JSON.parse(getField(questionsEditor).value))).toEqual([
    "onetwo",
    "three\r\n",
  ]);
});
