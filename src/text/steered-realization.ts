import { requestSteering } from "../llm/steering.ts"
import type { Realization, RealizationSource } from "./realization.ts"

/** The steering service scores the sentences against the control's own vector, so no second model judges them. */
export const steeredRealization: RealizationSource = async function* (request, signal) {
  const response = await requestSteering("/realize", request, signal)
  const { realizations } = (await response.json()) as { realizations: Realization[] }
  yield* realizations
}
