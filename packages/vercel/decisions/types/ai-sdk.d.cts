// Use the generated ESM declarations so type resolution follows AI SDK's ESM exports.
import type * as adapterModule from "../dist/ai-sdk.mjs" with {
  "resolution-mode": "import",
};

declare const adapter: typeof adapterModule;

export = adapter;
