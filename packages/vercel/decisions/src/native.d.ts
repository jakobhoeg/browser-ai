// Chromium 160.0.8195.19 DecisionModel Web IDL.
// https://github.com/chromium/chromium/blob/160.0.8195.19/third_party/blink/renderer/modules/ai/decision_model.idl

// Keep shared Chromium types scoped to this module so these declarations can
// coexist with @types/dom-chromium-ai.
type Availability =
  | "unavailable"
  | "downloadable"
  | "downloading"
  | "available";
type PerformancePreference = "auto" | "speed" | "capability";

interface LanguageModelExpected {
  type: "text" | "image" | "audio" | "tool-call" | "tool-response";
  languages?: readonly string[];
}

interface CreateMonitor extends EventTarget {
  ondownloadprogress:
    | ((this: CreateMonitor, event: ProgressEvent) => void)
    | null;
  addEventListener<K extends keyof CreateMonitorEventMap>(
    type: K,
    listener: (this: CreateMonitor, event: CreateMonitorEventMap[K]) => void,
    options?: boolean | AddEventListenerOptions,
  ): void;
  addEventListener(
    type: string,
    listener: EventListenerOrEventListenerObject | null,
    options?: boolean | AddEventListenerOptions,
  ): void;
  removeEventListener<K extends keyof CreateMonitorEventMap>(
    type: K,
    listener: (this: CreateMonitor, event: CreateMonitorEventMap[K]) => void,
    options?: boolean | EventListenerOptions,
  ): void;
  removeEventListener(
    type: string,
    listener: EventListenerOrEventListenerObject | null,
    options?: boolean | EventListenerOptions,
  ): void;
}

interface CreateMonitorEventMap {
  downloadprogress: ProgressEvent;
}

declare global {
  type DecisionModelQuestionType = "boolean" | "choice" | "score";

  interface DecisionModelOption {
    label: string;
    description?: string;
  }

  interface DecisionModelQuestion {
    id: string;
    prompt: string;
    type: DecisionModelQuestionType;
    options?: readonly DecisionModelOption[];
  }

  type DecisionModelBackend =
    | "embedding-gemma-v1"
    | "language-model"
    | "laya-en-wint8"
    | "laya-ml-wint8";

  interface DecisionModelCreateCoreOptions {
    /** Temporary backend selection for the Chrome Dev Trial. */
    devTrialBackend?: DecisionModelBackend;
    /** The IDL accepts LanguageModelExpected entries. Chrome 160 supports text inputs for decisions. */
    expectedInputs?: readonly LanguageModelExpected[];
    questions?: readonly DecisionModelQuestion[];
    /** Defaults to `"auto"`. */
    preference?: PerformancePreference;
  }

  interface DecisionModelCreateOptions extends DecisionModelCreateCoreOptions {
    signal?: AbortSignal;
    monitor?: (monitor: CreateMonitor) => void;
  }

  interface DecisionModelDecideOptions {
    signal?: AbortSignal;
  }

  interface DecisionModelDecision {
    id?: string;
    label?: string;
    score?: number;
    confidence?: number;
    probabilities?: Record<string, number>;
  }

  type DecisionModelResult = Record<string, DecisionModelDecision>;

  /** Chrome's built-in Decisions API, available in supported secure contexts. */
  class DecisionModel {
    private constructor();

    static availability(
      options?: DecisionModelCreateCoreOptions,
    ): Promise<Availability>;
    /** Chrome requires a non-empty questions array at runtime. */
    static create(options?: DecisionModelCreateOptions): Promise<DecisionModel>;

    readonly preference: PerformancePreference;
    decide(
      input: string,
      options?: DecisionModelDecideOptions,
    ): Promise<DecisionModelResult>;
    destroy(): undefined;
  }

  interface Window {
    DecisionModel?: typeof DecisionModel;
  }
}

export {};
