# Browser AI model providers for Vercel AI SDK

<div align="center">

<br />

<a href="https://vercel.com/oss">
  <img alt="Vercel OSS Program" src="https://vercel.com/oss/program-badge-2026.svg" />
</a>

<br />
  
<img src="npm-header.gif">
</div>

<div align="center">

[![NPM Downloads](https://img.shields.io/npm/dm/%40browser-ai%2Fcore)](https://www.npmjs.com/package/@browser-ai/core)
[![NPM Downloads](https://img.shields.io/npm/dm/%40browser-ai%2Fweb-llm)](https://www.npmjs.com/package/@browser-ai/web-llm)
[![NPM Downloads](https://img.shields.io/npm/dm/%40browser-ai%2Ftransformers-js)](https://www.npmjs.com/package/@browser-ai/transformers-js)
[![NPM Downloads](https://img.shields.io/npm/dm/%40browser-ai%2Fwllama)](https://www.npmjs.com/package/@browser-ai/wllama)

</div>

TypeScript libraries that provide access to in-browser AI model providers with seamless fallback to using server-side models.

## Documentation

For detailed documentation, browser requirements and advanced usage, refer to the [official documentation site](https://browser-ai.dev/docs).

### Package Versions

| Package                       | AI SDK v5 | AI SDK v6 |  AI SDK v7  |
| ----------------------------- | :-------: | :-------: | :---------: |
| `@browser-ai/core`            | ✓ `1.0.0` |  ✓ `2.x`  | ✓ `≥ 3.0.0` |
| `@browser-ai/decisions`       |     -     |     -     |  ✓ `0.5.1`  |
| `@browser-ai/transformers-js` | ✓ `1.0.0` |  ✓ `2.x`  | ✓ `≥ 3.0.0` |
| `@browser-ai/web-llm`         | ✓ `1.0.0` |  ✓ `2.x`  | ✓ `≥ 3.0.0` |
| `@browser-ai/wllama`          |     -     |     -     | ✓ `≥ 3.0.0` |

Use `ai@~7.1.0` with Decisions. See [Decisions setup and browser compatibility](https://browser-ai.dev/docs/ai-sdk-v7/decisions/installation).

```bash
# For Chrome/Edge built-in browser AI models
npm i @browser-ai/core

# For open-source models via WebLLM
npm i @browser-ai/web-llm

# For 🤗 Transformers.js models
npm i @browser-ai/transformers-js

# For GGUF models via wllama (llama.cpp)
npm i @browser-ai/wllama
```

### Basic Usage with Chrome/Edge AI

```typescript
import { streamText } from "ai";
import { browserAI } from "@browser-ai/core";

const result = streamText({
  model: browserAI(),
  prompt: "Invent a new holiday and describe its traditions.",
});

for await (const chunk of result.textStream) {
  console.log(chunk);
}
```

### Basic Usage with WebLLM

```typescript
import { streamText } from "ai";
import { webLLM } from "@browser-ai/web-llm";

const result = streamText({
  model: webLLM("Llama-3.2-3B-Instruct-q4f16_1-MLC"),
  prompt: "Invent a new holiday and describe its traditions.",
});

for await (const chunk of result.textStream) {
  console.log(chunk);
}
```

### Basic Usage with Transformers.js

```typescript
import { streamText } from "ai";
import { transformersJS } from "@browser-ai/transformers-js";

const result = streamText({
  model: transformersJS("HuggingFaceTB/SmolLM2-360M-Instruct"),
  prompt: "Invent a new holiday and describe its traditions.",
});

for await (const chunk of result.textStream) {
  console.log(chunk);
}
```

### Basic Usage with wllama (llama.cpp)

```typescript
import { streamText } from "ai";
import { wllama } from "@browser-ai/wllama";

const result = streamText({
  model: wllama("hf:ggml-org/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf"),
  prompt: "Invent a new holiday and describe its traditions.",
});

for await (const chunk of result.textStream) {
  console.log(chunk);
}
```

## Resources

### Articles & guides

- Chrome for Developers: [Use the Prompt API with the Vercel AI SDK](https://developer.chrome.com/blog/prompt-api-with-vercel-ai?hl=en)
- Chrome for Developers: [Use the Vercel AI SDK UI and AI Elements with the Prompt API](https://developer.chrome.com/blog/prompt-ui-ai-elements-with-vercel-ai?hl=en)
- Hugging Face: [Building a Next.js application with the AI SDK](https://huggingface.co/docs/transformers.js/tutorials/next-ai-sdk)
- Hugging Face: [Transformers.js × Vercel AI SDK integration](https://huggingface.co/docs/transformers.js/integrations/vercel-ai-sdk)

### Example applications

- [Decisions Playground](./examples/decisions/README.md) to route a support ticket in Chrome with text and JSON input
- Huggingface Transformers.js AI SDK v5: [next-vercel-ai-sdk-v5-transformers-js-example](https://github.com/huggingface/transformers.js-examples/tree/main/next-vercel-ai-sdk-v5)
- Huggingface Transformers.js AI SDK v6: [next-vercel-ai-sdk-v6-transformers-js-example](https://github.com/huggingface/transformers.js-examples/blob/main/next-vercel-ai-sdk-v6-tool-calling)

## Sponsors

This project is part of the [Vercel OSS Program](https://vercel.com/open-source-program), and was previously sponsored by [Chrome for Developers](https://developer.chrome.com/).

## Contributing

Contributions are more than welcome! However, please make sure to check out the [contribution guidelines](https://github.com/jakobhoeg/browser-ai/blob/main/CONTRIBUTING.md) before contributing.

## Why?

If you've ever built apps with local language models, you're likely familiar with the challenges: creating custom hooks, UI components and state management (lots of it), while also building complex integration layers to fall back to server-side models when compatibility is an issue.

Read more about this [here](https://www.browser-ai.dev/docs/ai-sdk-v7).

## Author

2025 © Jakob Hoeg Mørk
