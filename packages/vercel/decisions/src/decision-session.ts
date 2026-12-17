import type {} from "./native";
import { translateSchema } from "./schema";
import type {
  CreateDecisionSessionOptions,
  DecisionAvailability,
  DecisionResult,
  DecisionSchema,
  DecisionSession,
} from "./types";

function getDecisionModel(): typeof DecisionModel | undefined {
  if (typeof window === "undefined") return undefined;
  const model = window.DecisionModel;

  // A named page element can also appear as window.DecisionModel.
  if (
    typeof model !== "function" ||
    typeof model.availability !== "function" ||
    typeof model.create !== "function"
  ) {
    return undefined;
  }
  return model;
}

/**
 * Reports Chrome's native readiness for the schema, or `unavailable` if the API is absent.
 * Chrome 159.0.8154.58 can report `available` and create a session whose raw results
 * have `expectedScore` in place of `score`.
 */
export function getDecisionAvailability(
  schema: DecisionSchema,
): Promise<DecisionAvailability> {
  return checkDecisionAvailability(() => translateSchema(schema));
}

export async function checkDecisionAvailability(
  readOptions: () => DecisionModelCreateCoreOptions,
): Promise<DecisionAvailability> {
  const model = getDecisionModel();
  if (!model) return "unavailable";
  return model.availability(readOptions());
}

/**
 * Creates a session directly. Call from a user gesture when setup requires activation.
 * The zero-based `score` contract targets Chrome Beta 160.0.8195.19.
 */
export async function createDecisionSession(
  schema: DecisionSchema,
  options?: CreateDecisionSessionOptions,
): Promise<DecisionSession> {
  return createSessionFromModel(
    requireDecisionModel(),
    translateSchema(schema),
    options,
  );
}

export function requireDecisionModel(): typeof DecisionModel {
  const model = getDecisionModel();
  if (!model) {
    throw new DOMException(
      "Chrome's Decisions API is unavailable in the current browser context.",
      "NotSupportedError",
    );
  }
  return model;
}

export async function createSessionFromModel(
  model: typeof DecisionModel,
  nativeOptions: DecisionModelCreateCoreOptions,
  options?: CreateDecisionSessionOptions,
): Promise<DecisionSession> {
  const { signal, onDownloadProgress } = options ?? {};
  let removeProgressListener: (() => void) | undefined;
  const monitor: DecisionModelCreateOptions["monitor"] =
    onDownloadProgress &&
    ((target) => {
      const listener = (event: ProgressEvent) => onDownloadProgress(event);
      target.addEventListener("downloadprogress", listener);
      removeProgressListener = () =>
        target.removeEventListener("downloadprogress", listener);
    });

  let nativeSession: DecisionModel;
  try {
    nativeSession = await model.create({
      ...nativeOptions,
      ...(signal === undefined ? {} : { signal }),
      ...(monitor === undefined ? {} : { monitor }),
    });
  } finally {
    removeProgressListener?.();
  }

  return {
    async decide(text, options) {
      if (typeof text !== "string") {
        throw new TypeError("text must be a string");
      }
      const signal = options?.signal;
      // Chromium fills every result field except score, which depends on the question.
      return (
        signal === undefined
          ? nativeSession.decide(text)
          : nativeSession.decide(text, { signal })
      ) as Promise<DecisionResult>;
    },
    destroy() {
      nativeSession.destroy();
    },
  };
}
