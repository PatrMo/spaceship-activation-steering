import type { AttentionBox, Lead } from "../text/attention.ts"
import type { Control, Dimension } from "../text/dimension.ts"
import type { Focus, Influence } from "../text/influence.ts"
import type { Relevance, RelevanceRequest } from "../text/keyword-relevance.ts"

export const ENDPOINT_STORAGE = "steering-endpoint"
export const KEY_STORAGE = "steering-api-key"
export const DEFAULT_ENDPOINT = "http://127.0.0.1:8787"

/**
 * The steering protocol: what any service that writes the text by steering a model's activations answers, at these paths under its endpoint.
 * `server/steering_server.py` and `modal_app/serve.py` implement the full protocol including neuron steering and live attention hooks.
 */
export type SteeringProtocol = {
  /** Answers with the continuation of `prefix` as streamed plain text. `controls` steer MLP neurons and `leads` bias attention logits, never written into a prompt. */
  "/complete": { prefix: string; leads: Lead[]; controls: Control[] }
  /** Answers `{ dimensions: Dimension[] }`: what the service can steer next, most relevant first, none of them in `taken`. */
  "/dimensions": { text: string; leads: Lead[]; taken: Dimension[] }
  /** Answers `{ realizations: { index: number; confidence: number }[] }`: how surely each sentence at an `asked` index delivers `control`. */
  "/realize": { context: string; sentences: string[]; asked: number[]; control: Control }
  /** Answers `{ boxes: AttentionBox[] }`: key phrases driving the next token, read from live attention weights. */
  "/attention": { text: string }
  /** Answers `{ influences: Influence[] }`: how strongly each sentence connects to `focus`, read from live attention weights. */
  "/influence": { sentences: string[]; focus: Focus }
  /** Answers `{ relevances: Relevance[] }`: how relevant each attention box's keyword is to the tip sentence. */
  "/relevance": RelevanceRequest
}

export type SteeringAttentionResult = { boxes: AttentionBox[] }
export type SteeringInfluenceResult = { influences: Influence[] }
export type SteeringRelevanceResult = { relevances: Relevance[] }

type HttpStatusError = Error & { status: number }

/** Posts `body` to `path` of the steering service kept in local storage, with its key as a bearer token when one is set. Rejects unless the service answers OK. */
export async function requestSteering<Path extends keyof SteeringProtocol>(path: Path, body: SteeringProtocol[Path], signal: AbortSignal) {
  const endpoint = (localStorage.getItem(ENDPOINT_STORAGE)?.trim() || DEFAULT_ENDPOINT).replace(/\/+$/, "")
  const apiKey = localStorage.getItem(KEY_STORAGE)?.trim()
  const response = await fetch(endpoint + path, {
    method: "POST",
    signal,
    headers: { "Content-Type": "application/json", ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}) },
    body: JSON.stringify(body),
  })
  if (!response.ok) throw Object.assign(new Error(`steering service: ${response.status} ${await response.text()}`), { status: response.status })
  return response
}

export function isSteeringStatus(error: unknown, status: number): error is HttpStatusError {
  return error instanceof Error && "status" in error && (error as HttpStatusError).status === status
}
