import {
  createBrowserDecisionModel,
  getBrowserDecisionModelAvailability,
} from "@browser-ai/decisions/ai-sdk";
import adapter = require("@browser-ai/decisions/ai-sdk");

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
void createBrowserDecisionModel(questions);
void adapter.getBrowserDecisionModelAvailability(questions);
