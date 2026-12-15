# @browser-ai/decisions

`getDecisionAvailability(schema)` returns Chrome's native readiness for the supplied questions. Call `createDecisionSession(schema, options)` directly from a user gesture when setup requires activation, such as downloading the model. The session returns decisions keyed by question ID. Question IDs and option labels must be well-formed Unicode so Chrome can return them verbatim.

The zero-based `score` contract targets Chrome Beta `160.0.8195.19`. The score ranges from `0` to the number of score options minus one. Chrome `159.0.8154.58` can report `available` and create a session, then return `expectedScore` in the raw result and leave `score` undefined. [Chrome 160 Web IDL](https://github.com/chromium/chromium/blob/160.0.8195.19/third_party/blink/renderer/modules/ai/decision_model.idl#L54-L70) · [Chrome 159 Web IDL](https://github.com/chromium/chromium/blob/159.0.8154.58/third_party/blink/renderer/modules/ai/decision_model.idl#L55-L94)

## Native Chrome types

In TypeScript, add `import type {} from "@browser-ai/decisions/native"` to use Chrome's global `DecisionModel` directly. The declarations follow the Chrome 160 Web IDL and can be used alongside `@types/dom-chromium-ai`. Check `typeof DecisionModel === "function"` before calling the API.

## AI SDK adapter

In a Chrome page with the model available, pass `browserDecision()` to `experimental_decide`. The adapter creates and closes a native session for each request using the questions you pass to the SDK.

```ts
import { experimental_decide } from "ai";
import { browserDecision } from "@browser-ai/decisions/ai-sdk";

const result = await experimental_decide({
  model: browserDecision(),
  state: "The inspector found a crack along the rim of the vase.",
  questions: {
    damaged: {
      type: "boolean",
      instructions: "Did the inspector report damage to the product?",
    },
  },
});

console.log(result.answers.damaged.probability);
```

`browserDecision` is the default provider returned by `createBrowserDecision()`. Use `browserDecision({ onDownloadProgress, signal })` to configure the model. You can also set defaults with `createBrowserDecision(options)` and override them on a model with `provider(options)`. Both the model's `signal` and the SDK call's `abortSignal` can cancel the request, including session creation. If the model signal's reason is a retryable SDK error, the adapter returns an `AbortError` with that reason as its `cause`.

To check readiness, call `getBrowserDecisionModelAvailability(questions)`. It returns `unavailable`, `downloadable`, `downloading`, or `available`. When Chrome needs a user gesture for first-time setup, call `createBrowserDecisionModel(questions, options)` directly in that gesture. This factory also lets you reuse a session across requests with the same questions.

If Chrome's Decisions API is absent, the readiness check returns `unavailable` and the factory rejects with `NotSupportedError`. Readiness reflects Chrome's native model status. Chrome 159 can report `available` while returning the legacy `expectedScore` field. Score decisions through the adapter require the zero-based `score` contract in Chrome 160.

The adapter accepts plain text, a JSON object, or an ordered array of text and JSON parts. It serializes JSON as text and joins parts with a blank line before passing them to Chrome. The combined text must contain at least one non-whitespace character. File parts, including images, are rejected because Chrome's native `DecisionModel` takes text input.

The model supports Boolean, choice, and score questions with nonblank string instructions. Use string or `null` choice descriptions, ordered string score descriptions, and omitted or `null` Boolean criteria. With `createBrowserDecisionModel`, create a new model if the questions change.

Call `model.destroy()` when finished with a session from `createBrowserDecisionModel`. Its `signal` controls the session lifetime, and `experimental_decide`'s `abortSignal` cancels one request. Confidence values are available by question ID in `providerMetadata["browser-ai"].confidence`.

The direct entry point can be imported on Node.js 18 or later. The SDK adapter uses `ai@~7.1.0` and its Node.js 22 or later tooling requirement. The `ai` peer dependency is optional for direct API consumers. When `ai` is installed, npm checks that range for the whole package, including projects that import only the root entry point.

## Verification on December 11, 2026

- The packed package ran in Chrome Beta `160.0.8195.19` on macOS `27.2.1` (`26B131`, arm64) on secure loopback with extensions disabled. Both isolated profiles had **On-device AI** enabled and `#decisions-api` set to **Enabled with EmbeddingGemma V1** (`decisions-api@2`). Chrome startup timed out in the workspace sandbox and succeeded outside it.
- The cached profile reported `available` and the fresh profile reported `downloadable`. Trusted clicks created sessions in both profiles. Progress started at `loaded = 0` and ended at `loaded = 1`, with `total = 1` throughout. The fresh profile reported intermediate values while downloading the model.
- The support-ticket fixture returned `urgency.score = 0.7879966497421265`, within `2.98 × 10⁻⁸` of `P(medium) + 2 × P(high)`. The boolean and choice entries omitted `score`.
- Aborting a decision returned its original abort reason. A concurrent decision and a later call on the same session both succeeded. Aborting the creation signal and calling `destroy()` on a separate session each rejected pending and subsequent decisions with `AbortError`.
- The package type check, all 64 tests, build, and formatting check passed. The tarball loaded through ESM and CommonJS on Node.js `18.20.8` without `ai`. Both consumer entry points type-checked with the standard DOM library and ambient `@types` packages disabled.
