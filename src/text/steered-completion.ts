import { requestSteering } from "../llm/steering.ts"
import { expandToOpening } from "../story/openings.ts"
import type { Steering, TextSource } from "./text-stream.ts"

/** The steering service continues the text itself, so its chunks are appended as they come: no prompt to build and no echo to strip. */
export const steeredSource: TextSource = { expand: expandToOpening, complete }

async function* complete(prefix: string, { leads, controls }: Steering, signal: AbortSignal) {
  const response = await requestSteering("/complete", { prefix, leads, controls }, signal)
  if (!response.body) throw new Error("no response body")

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  while (true) {
    const { done, value } = await reader.read()
    if (done) return
    if (value) yield value
  }
}
