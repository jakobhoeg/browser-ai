# Decisions Playground

Create an on-device browser decision model and reuse it to classify a support ticket in Text and JSON modes. The example calls `createBrowserDecisionModel` from `@browser-ai/decisions/ai-sdk` and runs each request through `experimental_decide`.

See the [Decisions support-ticket walkthrough](https://browser-ai.dev/docs/ai-sdk-v7/decisions/usage) for the direct API and AI SDK examples.

## Run locally

Use Node.js 24 and run these commands from the repository root. The playground uses the Decisions workspace package.

```sh
npm ci
npm run -w packages/vercel/decisions build
npm run -w examples/decisions dev
```

To preview the static export, stop the dev server and run these commands.

```sh
npm run -w examples/decisions build
npm run -w examples/decisions start
```

## Browser setup

Use a Chrome build that exposes the zero-based `score` field. The playground passed native tests in Chrome Beta `160.0.8195.19` and `161.0.8219.4`.

1. Open `chrome://flags/#decisions-api` and select **Enabled with EmbeddingGemma V1**.
2. Relaunch Chrome and enable **On-device AI** in Chrome settings.
3. Open the local server URL on `localhost`.

Disable the WebAI Studio extension to use the native API. In compatibility testing, WebAI Studio `0.12.11` returned Boolean and choice probabilities as arrays. The adapter expects probabilities keyed by label.

Click **Check Availability**, then **Create Decision Model**. Chrome may download the model during creation. Run **Decide** in Text mode, switch the input format to JSON, and run **Decide** again on the same session. Click **Destroy Session** when finished.

Edit the questions in the Visual Builder or in Questions JSON. Use **Recreate Session** when the schema changes. The code drawers show the calls for the current questions and input. **Share** copies a URL containing the questions and both input buffers.
