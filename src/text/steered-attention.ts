import { isSteeringStatus, requestSteering, type SteeringAttentionResult } from "../llm/steering.ts"
import type { AttentionSource } from "./attention.ts"
import { simulatedAttention } from "./simulated-attention.ts"

/** Reads key phrases driving the next token from the steering model's live attention weights, falling back if a minimal server lacks `/attention`. */
export const steeredAttention: AttentionSource = async function* (text, signal) {
  try {
    const response = await requestSteering("/attention", { text }, signal)
    const { boxes } = (await response.json()) as SteeringAttentionResult
    yield* boxes
  } catch (error) {
    if (isSteeringStatus(error, 404)) {
      yield* simulatedAttention(text, signal)
      return
    }
    throw error
  }
}
