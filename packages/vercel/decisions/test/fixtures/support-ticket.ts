import type { DecisionSchema } from "../../src/index";
import type { NativeDecisionSession } from "../../src/native";

export const supportTicketInput =
  "Customers can’t sign in after the latest deployment";

export const supportTicketSchema = {
  questions: [
    {
      id: "customer_blocked",
      type: "boolean",
      prompt: "Are customers unable to use a required feature?",
    },
    {
      id: "team",
      type: "choice",
      prompt: "Which team should handle the ticket?",
      options: [
        { label: "billing" },
        { label: "accounts", description: "Sign-in and account access" },
        { label: "product" },
      ],
    },
    {
      id: "urgency",
      type: "score",
      prompt: "How urgently should the team respond?",
      options: [{ label: "low" }, { label: "medium" }, { label: "high" }],
    },
  ],
} as const satisfies DecisionSchema;

export const supportTicketNativeResult = {
  customer_blocked: {
    id: "customer_blocked",
    label: "true",
    probabilities: { true: 0.95, false: 0.05 },
    confidence: 0.95,
  },
  team: {
    id: "team",
    label: "accounts",
    probabilities: { billing: 0.05, accounts: 0.85, product: 0.1 },
    confidence: 0.85,
  },
  urgency: {
    id: "urgency",
    label: "high",
    probabilities: { low: 0.05, medium: 0.2, high: 0.75 },
    confidence: 0.75,
    score: 1.7,
  },
} satisfies Awaited<ReturnType<NativeDecisionSession["decide"]>>;
