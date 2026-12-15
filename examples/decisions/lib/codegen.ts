import type { InputState, Questions } from "./schema";

function literal(value: Questions | InputState): string {
  // The JSON formatter only emits literal newlines outside strings.
  return JSON.stringify(value, null, 2).replace(
    /^(\s*)"__proto__":/gm,
    '$1["__proto__"]:',
  );
}

export function generateAvailabilityCode(questions: Questions): string {
  return `import { getBrowserDecisionModelAvailability } from "@browser-ai/decisions/ai-sdk";
import type { Experimental_DecisionQuestion } from "ai";

const questions = ${literal(questions)} satisfies Record<string, Experimental_DecisionQuestion>;

const availability = await getBrowserDecisionModelAvailability(questions);
console.log("Availability:", availability);`;
}

export function generateSessionCode(
  questions: Questions,
  useAbort: boolean,
): string {
  return `import { createBrowserDecisionModel } from "@browser-ai/decisions/ai-sdk";
import type { Experimental_DecisionQuestion } from "ai";

export const questions = ${literal(questions)} satisfies Record<string, Experimental_DecisionQuestion>;

let model: Awaited<ReturnType<typeof createBrowserDecisionModel>> | undefined;
let pendingCreation: ${useAbort ? "AbortController" : "object"} | undefined;

// Bind directly to the Create Decision Model button.
export async function createSession() {
  if (model || pendingCreation) return;
  const creation = ${useAbort ? "new AbortController()" : "{}"};
  pendingCreation = creation;
  try {
    const createdModel = await createBrowserDecisionModel(questions, {${useAbort ? "\n      signal: creation.signal," : ""}
      onDownloadProgress(event) {
        if (pendingCreation === creation && event.lengthComputable && event.total > 0) {
          console.log(\`Downloaded \${Math.round(100 * event.loaded / event.total)}%\`);
        }
      },
    });
    if (pendingCreation !== creation) {
      createdModel.destroy();
      return;
    }
    model = createdModel;
  } catch (error) {
    if (pendingCreation === creation) throw error;
  } finally {
    if (pendingCreation === creation) pendingCreation = undefined;
  }
}${useAbort ? "\n\nexport function abortCreation() {\n  const creation = pendingCreation;\n  pendingCreation = undefined;\n  creation?.abort();\n}" : ""}

export function getSession() {
  return model;
}

export function destroySession() {
  ${useAbort ? "abortCreation();" : "pendingCreation = undefined;"}
  const activeModel = model;
  model = undefined;
  activeModel?.destroy();
}`;
}

export function generateExecutionCode(
  state: InputState,
  useAbort: boolean,
): string {
  return `import { experimental_decide, type Experimental_DecisionState } from "ai";
import { getSession, questions } from "./session";

const state: Experimental_DecisionState = ${literal(state)};
let deciding = false;${useAbort ? "\nlet requestController: AbortController | undefined;" : ""}

export async function decide() {
  const model = getSession();
  if (!model || deciding) return;
  deciding = true;${useAbort ? "\n  requestController = new AbortController();" : ""}
  try {
    const result = await experimental_decide({
      model,
      state,
      questions,${useAbort ? "\n      abortSignal: requestController.signal," : ""}
    });
    console.log(result.answers);
    console.log(result.providerMetadata?.["browser-ai"]?.confidence);
    return result;
  } finally {
    deciding = false;${useAbort ? "\n    requestController = undefined;" : ""}
  }
}${useAbort ? "\n\nexport function abortDecision() {\n  requestController?.abort();\n}" : ""}`;
}
