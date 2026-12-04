import { isSteeringStatus, requestSteering, type SteeringRelevanceResult } from "../llm/steering.ts"
import type { RelevanceSource } from "./keyword-relevance.ts"
import { simulatedRelevance } from "./simulated-relevance.ts"

/** Reads keyword-to-tip relevance from the steering model's live attention weights, falling back if a minimal server lacks `/relevance`. */
export const steeredRelevance: RelevanceSource = async function* (request, signal) {
  try {
    const response = await requestSteering("/relevance", request, signal)
    const { relevances } = (await response.json()) as SteeringRelevanceResult
    yield* relevances
  } catch (error) {
    if (isSteeringStatus(error, 404)) {
      yield* simulatedRelevance(request, signal)
      return
    }
    throw error
  }
}
