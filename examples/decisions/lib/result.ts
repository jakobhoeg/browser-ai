import type { Experimental_DecisionResult } from "ai";
import { isRecord, type Questions } from "./schema";

export type DecisionResult = Experimental_DecisionResult<Questions>;

interface ProbabilityBar {
  label: string;
  description?: string | null;
  probability: number;
}

interface DecisionDisplay {
  id: string;
  type: "boolean" | "choice" | "score";
  instructions: string;
  confidence?: number;
  winner?: string;
  probability?: number;
  score?: { value: number; max: number };
  bars: ProbabilityBar[];
}

export function normalizeResult(
  questions: Questions,
  result: DecisionResult,
): DecisionDisplay[] {
  const confidenceMap = result.providerMetadata?.["browser-ai"]?.confidence;
  const display: DecisionDisplay[] = [];

  for (const [id, question] of Object.entries(questions)) {
    if (!Object.hasOwn(result.answers, id)) continue;
    const answer = result.answers[id];
    const confidence =
      isRecord(confidenceMap) && Object.hasOwn(confidenceMap, id)
        ? confidenceMap[id]
        : undefined;
    const info = {
      id,
      type: question.type,
      instructions: question.instructions,
      confidence:
        typeof confidence === "number" && confidence >= 0 && confidence <= 1
          ? confidence
          : undefined,
    };

    if (question.type === "boolean" && answer.type === "boolean") {
      const probability = answer.probability;
      display.push({
        ...info,
        winner: probability >= 0.5 ? "true" : "false",
        probability,
        bars: [
          { label: "true", probability },
          { label: "false", probability: 1 - probability },
        ],
      });
    } else if (question.type === "choice" && answer.type === "choice") {
      const { probabilities } = answer;
      const bars = probabilities
        ? Object.entries(question.criteria).map(([label, description]) => ({
            label,
            description,
            probability: probabilities[label],
          }))
        : [];
      display.push({ ...info, winner: answer.choice, bars });
    } else if (question.type === "score" && answer.type === "score") {
      const { probabilities } = answer;
      const bars = probabilities
        ? question.criteria.map((description, index) => ({
            label: String(index),
            description,
            probability: probabilities[index],
          }))
        : [];
      const best = bars.reduce<ProbabilityBar | undefined>(
        (winner, bar) =>
          !winner || bar.probability > winner.probability ? bar : winner,
        undefined,
      );
      const winner = best?.description
        ? `${best.label} · ${best.description}`
        : best?.label;
      display.push({
        ...info,
        winner,
        score: { value: answer.score, max: question.criteria.length - 1 },
        bars,
      });
    }
  }
  return display;
}
