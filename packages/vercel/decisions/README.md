# @browser-ai/decisions

`getDecisionAvailability(schema)` returns Chrome's native readiness for the supplied questions. Call `createDecisionSession(schema, options)` directly from a user gesture when setup requires activation, such as downloading the model. The session returns decisions keyed by question ID.

The zero-based `score` contract targets Chrome Beta `160.0.8195.19`. The score ranges from `0` to the number of score options minus one. Chrome `159.0.8154.58` can report `available` and create a session, then return `expectedScore` in the raw result and leave `score` undefined. [Chrome 160 Web IDL](https://github.com/chromium/chromium/blob/160.0.8195.19/third_party/blink/renderer/modules/ai/decision_model.idl#L54-L70) · [Chrome 159 Web IDL](https://github.com/chromium/chromium/blob/159.0.8154.58/third_party/blink/renderer/modules/ai/decision_model.idl#L55-L94)

## Verification on December 11, 2026

- The packed package ran in Chrome Beta `160.0.8195.19` on macOS `27.2.1` (`26B131`, arm64) on secure loopback with extensions disabled. Both isolated profiles had **On-device AI** enabled and `#decisions-api` set to **Enabled with EmbeddingGemma V1** (`decisions-api@2`). Chrome startup timed out in the workspace sandbox and succeeded outside it.
- The cached profile reported `available` and the fresh profile reported `downloadable`. Trusted clicks created sessions in both profiles. Progress started at `loaded = 0` and ended at `loaded = 1`, with `total = 1` throughout. The fresh profile reported intermediate values while downloading the model.
- The support-ticket fixture returned `urgency.score = 0.7879966497421265`, within `2.98 × 10⁻⁸` of `P(medium) + 2 × P(high)`. The boolean and choice entries omitted `score`.
- Aborting a decision returned its original abort reason. A concurrent decision and a later call on the same session both succeeded. Aborting the creation signal and calling `destroy()` on a separate session each rejected pending and subsequent decisions with `AbortError`.
- The package type check, all 64 tests, build, and formatting check passed. The tarball loaded through ESM and CommonJS on Node.js `18.20.8` without `ai`. Both consumer entry points type-checked with the standard DOM library and ambient `@types` packages disabled.
