# Decisions Playground

Create an on-device browser decision model and reuse it to classify a support ticket in Text and JSON modes. The example calls `createBrowserDecisionModel` from `@browser-ai/decisions/ai-sdk` and runs each request through `experimental_decide`.

## Run locally

Use Node.js 24 and run these commands from the repository root.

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

Use Chrome Beta `160.0.8195.19` or a newer build that supports the zero-based `score` field. In `chrome://flags/#decisions-api`, select **Enabled with EmbeddingGemma V1** and relaunch Chrome. Enable **On-device AI** in Chrome settings and open the local server URL.

Use the native API for this example. In compatibility testing, WebAI Studio `0.12.11` created a session and returned Boolean and choice probabilities as arrays. The adapter expects probabilities keyed by label.

Click **Check Availability**, then **Create Decision Model**. Chrome may download the model during creation. Run **Decide** in Text mode, switch the input format to JSON, and run **Decide** again on the same session. Click **Destroy Session** when finished.

Edit the questions in the Visual Builder or in Questions JSON. Use **Recreate Session** when the schema changes. The code drawers show the calls for the current questions and input. **Share** copies a URL containing the questions and both input buffers.
