# @browser-ai/decisions

Use `@browser-ai/decisions` to classify text, select a category, or score an input against a rubric. Chrome runs the decision on your device. Use the direct package API for native results or the Vercel AI SDK adapter for typed answers.

## Install and enable Decisions in Chrome

Use Node.js 22 or later to install the package. Install `ai@~7.1.0` alongside Decisions because every entry point requires this peer dependency.

```sh
npm install @browser-ai/decisions 'ai@~7.1.0'
```

### Type-check the SDK example

The AI SDK’s TypeScript declarations use Node.js types. If your project lacks them, install the types for your Node.js version. This command installs the Node.js 22 types.

```sh
npm install -D @types/node@22
```

If your `tsconfig.json` sets `compilerOptions.types`, include `"node"` in that list.

### Enable the native model in Chrome

Run decisions in a secure Chrome context, such as an HTTPS page or `http://localhost:3000`. The [Decisions API status](https://chromestatus.com/feature/5155080092385280) lists it as proposed, with no desktop shipping milestone. Chrome Beta `160.0.8195.19` and `161.0.8219.4` passed native tests for the zero-based score field.

1. Open `chrome://flags/#decisions-api` and select **Enabled with EmbeddingGemma V1**.
2. Relaunch Chrome and enable **On-device AI** in Chrome settings.
3. Disable the WebAI Studio extension and open your app on the secure URL.

Availability reports whether the model is ready. Chrome `159.0.8154.58` can report `available` and return the legacy `expectedScore` field in the raw result. The direct API preserves Chrome’s result. The adapter requires the zero-based `score` field for score questions.

Use Chrome’s native API. WebAI Studio `0.12.11` returned probability arrays during testing. The adapter expects probabilities keyed by label.

## Set up the support-ticket example

Run either client entry point below with these shared controls and ticket details. Use a TypeScript browser build that resolves npm imports.

Add the controls to your HTML and load your app’s client entry point after them. Keep the action disabled until the availability check finishes.

```html
<button type="button" id="route-ticket" disabled>Route ticket</button>
<button type="button" id="end-session" disabled>End session</button>
<output id="decision-status" aria-live="polite">Checking availability…</output>
```

In `ui.ts`, define the messages and show Chrome’s download progress as a percentage.

```ts
const start = document.querySelector<HTMLButtonElement>("#route-ticket")!;
const stop = document.querySelector<HTMLButtonElement>("#end-session")!;
const output = document.querySelector<HTMLOutputElement>("#decision-status")!;

const messages = {
  unavailable: "Decisions are unavailable in this browser.",
  downloadable: "Chrome will download the model when you click Route ticket.",
  downloading: "Chrome is downloading the model.",
  available: "The model is ready. Click Route ticket.",
};

export function show(message: string) {
  output.textContent = message;
}

export function onDownloadProgress({ loaded }: ProgressEvent) {
  show(`Downloading model: ${Math.round(loaded * 100)}%`);
}
```

Add the click handler to the same file. It starts setup from the click and gives **End session** a signal that cancels setup or ends the session.

```ts
export async function runFromClick(
  readiness: Promise<keyof typeof messages>,
  run: (signal: AbortSignal) => Promise<void>,
) {
  const state = await readiness;
  show(messages[state]);
  if (state === "unavailable") return;

  start.disabled = false;
  start.onclick = () => {
    const setup = new AbortController();
    start.disabled = true;
    stop.disabled = false;
    stop.onclick = () => setup.abort();

    void run(setup.signal)
      .catch((error: unknown) => show(String(error)))
      .finally(() => {
        start.disabled = false;
        stop.disabled = true;
        stop.onclick = null;
      });
  };
}
```

In `ticket.ts`, define the shared ticket, question prompts, team labels, and ordered urgency rubric.

```ts
export const ticketText =
  "Customers can’t sign in after the latest deployment.";

export const prompts = {
  customer_blocked: "Are customers unable to use a required feature?",
  team: "Which team should handle the ticket?",
  urgency: "How urgently should the team respond?",
};

export const teams = {
  billing: "Invoices and payments",
  accounts: "Sign-in and account access",
  product: "Product defects and feature requests",
};

export const rubric = ["Can wait", "Handle today", "Respond now"];
```

In the same file, map each team label to a queue ID. Both examples use this lookup to select a support queue.

```ts
const supportQueues = new Map([
  ["billing", "billing-support"],
  ["accounts", "account-access"],
  ["product", "product-support"],
]);

export function getSupportQueue(team: string) {
  const queue = supportQueues.get(team);
  if (queue === undefined) throw new Error(`No support queue for ${team}.`);
  return queue;
}
```

## Route a ticket with the direct API

Create `direct.ts` as the client entry point. Use the question IDs from `ticket.ts` and assign the score options in order from lowest to highest.

```ts
import {
  createDecisionSession,
  getDecisionAvailability,
  type DecisionSchema,
} from "@browser-ai/decisions";
import { getSupportQueue, prompts, rubric, teams, ticketText } from "./ticket";
import { onDownloadProgress, runFromClick, show } from "./ui";

const teamOptions = Object.entries(teams).map(([label, description]) => ({
  label,
  description,
}));
const urgencyOptions = rubric.map((description, index) => ({
  label: String(index),
  description,
}));
```

Add the schema in the same file.

```ts
const schema: DecisionSchema = {
  questions: [
    {
      id: "customer_blocked",
      type: "boolean",
      prompt: prompts.customer_blocked,
    },
    { id: "team", type: "choice", prompt: prompts.team, options: teamOptions },
    {
      id: "urgency",
      type: "score",
      prompt: prompts.urgency,
      options: urgencyOptions,
    },
  ],
};
```

Add the availability check and request to the same file. Look up the queue ID for the winning team label. Use that ID to send the ticket to a queue in your app.

```ts
void runFromClick(getDecisionAvailability(schema), async (signal) => {
  const session = await createDecisionSession(schema, {
    onDownloadProgress,
    signal,
  });

  try {
    const result = await session.decide(ticketText);
    const team = result.team;
    if (!team) throw new Error("Chrome returned no team for this ticket.");
    show(`Route to ${getSupportQueue(team.label)}`);
    console.log(result);
  } finally {
    if (!signal.aborted) session.destroy();
  }
}).catch((error: unknown) => show(String(error)));
```

Chrome returns results keyed by question ID. Each result includes the winning `label`, label-keyed `probabilities`, and `confidence`. For three score levels, `urgency.score` can be any number from `0` to `2`, including fractions.

## Route a ticket with the AI SDK

Use `ai-sdk.ts` as the client entry point to try the adapter. Define the same questions by ID, with the team labels as keys and the urgency descriptions in rubric order.

```ts
import { experimental_decide } from "ai";
import {
  createBrowserDecisionModel,
  getBrowserDecisionModelAvailability,
} from "@browser-ai/decisions/ai-sdk";
import { getSupportQueue, prompts, rubric, teams, ticketText } from "./ticket";
import { onDownloadProgress, runFromClick, show } from "./ui";

const questions = {
  customer_blocked: { type: "boolean", instructions: prompts.customer_blocked },
  team: { type: "choice", instructions: prompts.team, criteria: teams },
  urgency: { type: "score", instructions: prompts.urgency, criteria: rubric },
} as const;
```

Add the model setup and the two requests. Use the same model for a text ticket and a JSON object that adds context about the ticket.

```ts
void runFromClick(
  getBrowserDecisionModelAvailability(questions),
  async (signal) => {
    const model = await createBrowserDecisionModel(questions, {
      onDownloadProgress,
      signal,
    });

    try {
      const { answers } = await experimental_decide({
        model,
        state: ticketText,
        questions,
      });
      show(`Route to ${getSupportQueue(answers.team.choice)}`);
      console.log(answers.customer_blocked.probability, answers.urgency.score);

      const state = { message: ticketText, affectedUsers: 180 };
      const followUp = await experimental_decide({ model, state, questions });
      console.log(followUp.answers);
    } finally {
      if (!signal.aborted) model.destroy();
    }
  },
).catch((error: unknown) => show(String(error)));
```

The typed choice is `"billing" | "accounts" | "product"`. An `accounts` result selects the `account-access` queue in either version. The Boolean answer gives the probability of `true`, and the score uses the same `0` to `2` scale as the direct API.

Reuse the model while the question definitions match. If a question ID, prompt, type, choice label, choice description, or ordered rubric changes, destroy the model and recreate it from a click.

## Choose a session lifecycle

Use `browserDecision()` from the root or `@browser-ai/decisions/ai-sdk` for one session per request. Use `createBrowserDecision(options)` from `/ai-sdk` to set provider defaults. When the model needs a first download, call `createBrowserDecisionModel()` directly from a click to start setup with user activation.

The direct `decide()` option `signal` and the SDK’s `abortSignal` can cancel one decision while a reusable session stays open. Pass a separate signal at session creation to cancel setup or end the session. For the per-request provider, either signal cancels the request and the provider closes its session.

## Check inputs and results

Ask 1–16 questions. Use 2–26 options for each choice question and 2–11 ordered levels for each score question. Use nonblank question IDs and option labels with well-formed Unicode.

Pass a string, JSON object, or ordered array of text and JSON parts to `experimental_decide()`. The adapter serializes JSON to text and joins parts with blank lines. File parts raise an error.

After `experimental_decide()` returns `result`, check the metadata before reading confidence. This example reads a numeric value for the `team` question when one is present.

```ts
const confidence = result.providerMetadata?.["browser-ai"]?.confidence;

if (
  confidence &&
  typeof confidence === "object" &&
  "team" in confidence &&
  typeof confidence.team === "number"
) {
  console.log(confidence.team);
}
```

To use Chrome’s global `DecisionModel` directly, add the following type-only import.

```ts
import type {} from "@browser-ai/decisions/native";
```

Follow the [support-ticket walkthrough](https://browser-ai.dev/docs/ai-sdk-v7/decisions/usage) for the complete browser flow. For the playground’s local setup and the full API surface, see the [Decisions Playground](https://github.com/jakobhoeg/browser-ai/tree/main/examples/decisions) and the [Decisions API reference](https://browser-ai.dev/docs/ai-sdk-v7/decisions/api-reference).
