import { isSteeringStatus, requestSteering, type SteeringInfluenceResult } from "../llm/steering.ts"
import type { InfluenceSource } from "./influence.ts"
import { simulatedInfluence } from "./simulated-influence.ts"

/** Reads cross-sentence connection strengths from the steering model's live attention weights, falling back if a minimal server lacks `/influence`. */
export const steeredInfluence: InfluenceSource = async function* (sentences, focus, signal) {
  try {
    const response = await requestSteering("/influence", { sentences, focus }, signal)
    const { influences } = (await response.json()) as SteeringInfluenceResult
    yield* influences
  } catch (error) {
    if (isSteeringStatus(error, 404)) {
      yield* simulatedInfluence(sentences, focus, signal)
      return
    }
    throw error
  }
}
