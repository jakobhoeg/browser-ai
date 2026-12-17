export interface DecisionSchema {
  /** Questions in declaration order. */
  questions: readonly DecisionQuestion[];
}

interface DecisionQuestionBase {
  id: string;
  prompt: string;
}

export type DecisionQuestion = DecisionQuestionBase &
  (
    | { readonly type: "boolean"; readonly options?: never }
    | { readonly type: "choice"; readonly options: readonly DecisionOption[] }
    | {
        readonly type: "score";
        /** Options define score levels from lowest to highest. */
        readonly options: readonly DecisionOption[];
      }
  );

export interface DecisionOption {
  label: string;
  description?: string;
}

export type DecisionAvailability =
  | "unavailable"
  | "downloadable"
  | "downloading"
  | "available";

/** Decision entries keyed by question ID. */
export type DecisionResult = Record<string, Decision>;

export interface Decision {
  id: string;
  /** The winning label. Boolean questions use "true" and "false". */
  label: string;
  confidence: number;
  /** Probabilities keyed by option label. */
  probabilities: Record<string, number>;
  /** Present for score questions. The value ranges continuously from zero to the option count minus one. */
  score?: number;
}

export interface CreateDecisionSessionOptions {
  /** Cancels session creation or destroys the session once created. */
  signal?: AbortSignal;
  /** Receives download progress with `loaded` between zero and one and `total` set to one. */
  onDownloadProgress?: (event: ProgressEvent) => void;
}

export interface DecideOptions {
  /** Cancels this call while leaving the session usable. */
  signal?: AbortSignal;
}

export interface DecisionSession {
  decide(text: string, options?: DecideOptions): Promise<DecisionResult>;
  destroy(): void;
}
