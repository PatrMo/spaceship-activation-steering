/**
 * Checks that a steering service answers the protocol the app speaks (`src/llm/steering.ts`), including neuron
 * steering, multi-knob composition, attention-bias lock, and live attention endpoints:
 *   `node scripts/check-steering-service.mjs [endpoint]`
 * Set `STEERING_API_KEY` if the service requires a bearer token.
 */
const ENDPOINT = (process.argv[2] ?? "http://127.0.0.1:8787").replace(/\/+$/, "")
const API_KEY = process.env.STEERING_API_KEY
const STORY = "The alarm went off, but it was not the one on her phone. Mara lay still and"
const SAMPLE_CHARS = 420

const failures = []

const health = await getJson("/health")
check("/health reports model and blocks", typeof health?.model === "string" && typeof health?.blocks === "number")
console.log(`health: ${health.model} (${health.device}, mode=${health.mode ?? "residual"}, manipulation=${health.manipulation ?? "additive"})\n`)

const neuronsResp = await getOptionalJson("/neurons")
if (neuronsResp) {
  check("/neurons answers dimensions array", Array.isArray(neuronsResp.dimensions))
  console.log(`neurons: ${neuronsResp.dimensions.length} dimensions loaded (mlp_width=${neuronsResp.mlp_width})\n`)
}

const { dimensions } = await postJson("/dimensions", { text: STORY, leads: [], taken: [] })
check("/dimensions answers a non-empty list", Array.isArray(dimensions) && dimensions.length > 0)
check("every dimension is a scale with two poles or a choice with options", dimensions.every(isDimension))
console.log(`dimensions: ${dimensions.map(({ name }) => name).join(", ")}\n`)

const plain = await complete([])
check("/complete streams text", plain.text.trim().length > 0)
console.log(`plain (${plain.firstChunkMs} ms to first chunk, ${plain.wordsPerSecond} words/s)\n  ${plain.text.trim()}\n`)

for (const dimension of dimensions) {
  const settings = dimension.kind === "scale" ? [0, 1] : dimension.options.map((_, i) => (i + 0.5) / dimension.options.length)
  for (const position of settings) {
    const control = { dimension, position, strength: 1 }
    const steered = await complete([control])
    check(`/complete streams text steered by ${labelOf(control)}`, steered.text.trim().length > 0)
    const realized = await confidenceOf(steered.text, control)
    const unsteered = await confidenceOf(plain.text, control)
    console.log(`${labelOf(control)} (${steered.firstChunkMs} ms, ${steered.wordsPerSecond} words/s, realized ${realized} vs ${unsteered} unsteered)`)
    console.log(`  ${steered.text.trim()}\n`)
  }
}

if (dimensions.length >= 2) {
  const pair = [
    { dimension: dimensions[0], position: 1, strength: 0.85 },
    { dimension: dimensions[1], position: 0.1, strength: 0.85 },
  ]
  const combined = await complete(pair)
  check("/complete streams text under 2 simultaneous knobs", combined.text.trim().length > 0)
  console.log(`2-knob [${pair.map(labelOf).join(" + ")}] (${combined.firstChunkMs} ms, ${combined.wordsPerSecond} words/s)`)
  console.log(`  ${combined.text.trim()}\n`)
}

const locked = await complete([], [{ before: "the ", keyword: "alarm", after: " went off" }])
check("/complete streams text with attention-bias lead lock", locked.text.trim().length > 0)
console.log(`attention lock [alarm] (${locked.firstChunkMs} ms, ${locked.wordsPerSecond} words/s)\n  ${locked.text.trim()}\n`)

const attnResp = await postOptionalJson("/attention", { text: STORY })
if (attnResp) {
  check("/attention returns boxes", Array.isArray(attnResp.boxes))
  console.log(`/attention boxes: ${JSON.stringify(attnResp.boxes)}`)
}
const inflResp = await postOptionalJson("/influence", {
  sentences: ["The alarm went off, but it was not the one on her phone.", "Mara lay still and listened to the hallway."],
  focus: { kind: "next sentence", text: "Someone was turning the brass handle downstairs." },
})
if (inflResp) {
  check(
    "/influence returns normalized strengths",
    Array.isArray(inflResp.influences) && inflResp.influences.every(({ strength }) => strength >= 0 && strength <= 1),
  )
  console.log(`/influence: ${JSON.stringify(inflResp.influences)}`)
}
const relResp = await postOptionalJson("/relevance", {
  story: "The alarm went off, but it was not the one on her phone.",
  tip: "Mara lay still and listened for the sound again.",
  leads: [{ before: "The ", keyword: "alarm", after: " went off" }],
})
if (relResp) {
  check(
    "/relevance returns scores in [0, 1]",
    Array.isArray(relResp.relevances) && relResp.relevances.every(({ relevance }) => relevance >= 0 && relevance <= 1),
  )
  console.log(`/relevance: ${JSON.stringify(relResp.relevances)}\n`)
}

const interrupted = new AbortController()
const first = await openCompletion([], [], interrupted.signal)
await first.read()
interrupted.abort()
const takeover = await complete([])
check("a new /complete takes over from one that was abandoned", takeover.text.trim().length > 0)
console.log(`takeover after an abandoned request: ${takeover.firstChunkMs} ms to first chunk`)

if (failures.length) {
  console.error(`\n${failures.length} failed:\n${failures.map((failure) => `  ${failure}`).join("\n")}`)
  process.exit(1)
}
console.log("\nthe service speaks the protocol")

/** Streams a continuation of the story for a while, then abandons it, as the app does when the knob moves. */
async function complete(controls, leads = []) {
  const controller = new AbortController()
  const startedAt = performance.now()
  const reader = await openCompletion(controls, leads, controller.signal)
  let text = ""
  let firstChunkAt
  while (text.length < SAMPLE_CHARS) {
    const { done, value } = await reader.read()
    if (done) break
    firstChunkAt ??= performance.now()
    text += value
  }
  const seconds = (performance.now() - (firstChunkAt ?? startedAt)) / 1000
  controller.abort()
  return {
    text,
    firstChunkMs: Math.round((firstChunkAt ?? performance.now()) - startedAt),
    wordsPerSecond: Math.round(text.trim().split(/\s+/).length / Math.max(seconds, 0.001)),
  }
}

async function openCompletion(controls, leads, signal) {
  const response = await post("/complete", { prefix: STORY, leads, controls }, signal)
  return response.body.pipeThrough(new TextDecoderStream()).getReader()
}

/** The mean confidence that the complete sentences of `text` deliver `control`, to two decimals. */
async function confidenceOf(text, control) {
  const sentences = (STORY + text).match(/[^.!?]+[.!?]+["”’]?/g)?.map((sentence) => sentence.trim()) ?? []
  const asked = sentences.map((_, i) => i).slice(1)
  if (!asked.length) return "—"
  const { realizations } = await postJson("/realize", { context: "", sentences, asked, control })
  const isValid = Array.isArray(realizations) && realizations.every(({ index, confidence }) => asked.includes(index) && confidence >= 0 && confidence <= 1)
  check(`/realize scores sentences against ${labelOf(control)}`, isValid && realizations.length > 0)
  return (realizations.reduce((sum, { confidence }) => sum + confidence, 0) / realizations.length).toFixed(2)
}

async function getJson(path) {
  const response = await fetch(ENDPOINT + path, { headers: API_KEY ? { Authorization: `Bearer ${API_KEY}` } : {} })
  if (!response.ok) throw new Error(`${path}: ${response.status} ${await response.text()}`)
  return response.json()
}

async function getOptionalJson(path) {
  const response = await fetch(ENDPOINT + path, { headers: API_KEY ? { Authorization: `Bearer ${API_KEY}` } : {} })
  if (response.status === 404) return null
  if (!response.ok) throw new Error(`${path}: ${response.status} ${await response.text()}`)
  return response.json()
}

async function postJson(path, body) {
  return (await post(path, body)).json()
}

async function postOptionalJson(path, body) {
  const response = await fetch(ENDPOINT + path, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...(API_KEY ? { Authorization: `Bearer ${API_KEY}` } : {}) },
    body: JSON.stringify(body),
  })
  if (response.status === 404) return null
  if (!response.ok) throw new Error(`${path}: ${response.status} ${await response.text()}`)
  return response.json()
}

async function post(path, body, signal) {
  const response = await fetch(ENDPOINT + path, {
    method: "POST",
    signal,
    headers: { "Content-Type": "application/json", ...(API_KEY ? { Authorization: `Bearer ${API_KEY}` } : {}) },
    body: JSON.stringify(body),
  })
  if (!response.ok) throw new Error(`${path}: ${response.status} ${await response.text()}`)
  return response
}

function check(claim, isTrue) {
  if (!isTrue) failures.push(claim)
}

function isDimension(dimension) {
  if (typeof dimension?.name !== "string") return false
  if (dimension.kind === "scale") return typeof dimension.low === "string" && typeof dimension.high === "string"
  return dimension.kind === "choice" && Array.isArray(dimension.options) && dimension.options.length >= 2
}

function labelOf({ dimension, position }) {
  if (dimension.kind === "scale") return `${dimension.name}: ${position < 0.5 ? dimension.low : dimension.high}`
  return `${dimension.name}: ${dimension.options[Math.min(dimension.options.length - 1, Math.floor(position * dimension.options.length))]}`
}
