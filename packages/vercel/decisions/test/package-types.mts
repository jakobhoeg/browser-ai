import { experimental_decide } from "ai";
import { browserDecision } from "@browser-ai/decisions/ai-sdk";

const result = await experimental_decide({
  model: browserDecision(),
  state: "The customer cannot sign in.",
  questions: {
    blocked: {
      type: "boolean",
      instructions: "Is the customer blocked?",
    },
  },
});

const probability: number = result.answers.blocked.probability;
void probability;
