import { requestSteering } from "../llm/steering.ts"
import type { Dimension, DimensionSource } from "./dimension.ts"

/** The steering service offers the menu, since it knows which dimensions it has vectors for. */
export const steeredDimension: DimensionSource = async function* ({ text, leads, taken }, signal) {
  const response = await requestSteering("/dimensions", { text, leads, taken }, signal)
  const { dimensions } = (await response.json()) as { dimensions: Dimension[] }
  yield* dimensions
}
