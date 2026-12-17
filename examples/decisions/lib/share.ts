import {
  isRecord,
  validateQuestions,
  type InputMode,
  type Questions,
} from "./schema";

interface ShareState {
  questions: Questions;
  inputMode: InputMode;
  textInput: string;
  jsonInput: string;
}

const prefix = "#playground=";

export function encodeShareHash(state: ShareState): string {
  const bytes = new TextEncoder().encode(
    JSON.stringify({ version: 1, ...state }),
  );
  // Encode bytes as binary characters for btoa without a large spread argument.
  const binary = Array.from(bytes, (byte) => String.fromCharCode(byte)).join(
    "",
  );
  return (
    prefix +
    btoa(binary).replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/, "")
  );
}

export function decodeShareHash(hash: string): ShareState | null {
  if (!hash.startsWith(prefix)) return null;
  const payload = hash.slice(prefix.length);
  if (!/^[\w-]+$/.test(payload)) return null;

  try {
    const binary = atob(payload.replaceAll("-", "+").replaceAll("_", "/"));
    const bytes = Uint8Array.from(binary, (character) =>
      character.charCodeAt(0),
    );
    const state: unknown = JSON.parse(
      new TextDecoder("utf-8", { fatal: true }).decode(bytes),
    );
    if (!isRecord(state) || state.version !== 1) return null;
    const { inputMode, textInput, jsonInput } = state;
    if (
      (inputMode !== "text" && inputMode !== "json") ||
      typeof textInput !== "string" ||
      typeof jsonInput !== "string"
    )
      return null;
    return {
      questions: validateQuestions(state.questions),
      inputMode,
      textInput,
      jsonInput,
    };
  } catch {
    return null;
  }
}
