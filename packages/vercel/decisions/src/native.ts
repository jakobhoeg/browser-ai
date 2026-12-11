import type {
  DecideOptions,
  DecisionAvailability,
  DecisionOption,
  DecisionQuestion,
  DecisionResult,
} from "./types";

// Wrapper-used subset of the Chromium 160.0.8195.19 DecisionModel Web IDL.
// https://github.com/chromium/chromium/blob/160.0.8195.19/third_party/blink/renderer/modules/ai/decision_model.idl
interface NativeDecisionQuestion {
  id: string;
  prompt: string;
  type: DecisionQuestion["type"];
  options?: readonly DecisionOption[];
}

export interface NativeDecisionCoreOptions {
  questions: readonly NativeDecisionQuestion[];
}

interface NativeDecisionCreateOptions extends NativeDecisionCoreOptions {
  signal?: AbortSignal;
  monitor?: (monitor: EventTarget) => void;
}

export interface NativeDecisionModel {
  availability(
    options: NativeDecisionCoreOptions,
  ): Promise<DecisionAvailability>;
  create(options: NativeDecisionCreateOptions): Promise<NativeDecisionSession>;
}

export interface NativeDecisionSession {
  decide(text: string, options?: DecideOptions): Promise<DecisionResult>;
  destroy(): void;
}
