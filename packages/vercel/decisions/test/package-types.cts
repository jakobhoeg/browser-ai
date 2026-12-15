import { browserDecision } from "@browser-ai/decisions";
import {
  createBrowserDecision,
  createBrowserDecisionModel,
  getBrowserDecisionModelAvailability,
} from "@browser-ai/decisions/ai-sdk";
import adapter = require("@browser-ai/decisions/ai-sdk");
import type {} from "@browser-ai/decisions/native";

const questions = {
  team: {
    type: "choice",
    instructions: "Choose a team",
    criteria: { billing: null, accounts: null },
  },
} as const;

const availability: Promise<
  "unavailable" | "downloadable" | "downloading" | "available"
> = getBrowserDecisionModelAvailability(questions);

void availability;
void browserDecision();
void browserDecision({ signal: new AbortController().signal });
void adapter.browserDecision();
void createBrowserDecision({
  onDownloadProgress: (event) => void event.loaded,
})();
void createBrowserDecisionModel(questions);
void adapter.getBrowserDecisionModelAvailability(questions);

async function checkNativeDecisionModel(signal: AbortSignal) {
  if (typeof window.DecisionModel !== "function") return;

  const readiness: typeof availability = DecisionModel.availability();
  const options: DecisionModelCreateOptions = {
    questions: [{ id: "team", prompt: "Needs routing?", type: "boolean" }],
    preference: "speed",
    devTrialBackend: "embedding-gemma-v1",
    expectedInputs: [{ type: "text", languages: ["en"] }],
    signal,
    monitor(target) {
      target.addEventListener("downloadprogress", (event) => {
        const loaded: number = event.loaded;
        void loaded;
      });
    },
  };
  const session: DecisionModel = await window.DecisionModel.create(options);
  const preference: "auto" | "speed" | "capability" = session.preference;
  const result: DecisionModelResult = await session.decide("Support ticket", {
    signal,
  });
  const score: number | undefined = result.team.score;
  const destroyed: undefined = session.destroy();

  // @ts-expect-error The browser exposes preference as a read-only attribute.
  session.preference = "auto";
  // @ts-expect-error Native instances are created through the static factory.
  new DecisionModel();

  return { readiness, preference, score, destroyed };
}
