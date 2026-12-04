"""Identifies the steering vectors of whatever model is plugged in, with no knowledge of its architecture or its scale.

For a dimension such as "tension: relaxed .. strained", the model reads the same neutral passages twice, once told the story is
relaxed and once told it is strained. Three things are then measured rather than assumed:

1. the direction: the difference between the passages' mean hidden states under the two instructions, after one block;
2. the block: the one where adding that difference to the uninstructed model best reproduces what the instruction did to its
   next-token predictions, found once per model on two probe dimensions;
3. the scale: the multiple of the difference that reproduces the instruction best (lowest KL divergence from the instructed model).

`fidelity` is the share of the instruction's effect on the predictions that the vector alone recovers: 1 is all of it, 0 is none.
Identified vectors are kept on disk per model, so a model is only measured once.

Run it to see what a model's vectors are:  python server/identify.py --model Qwen/Qwen2.5-0.5B-Instruct
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import torch

from catalog import CATALOG, NEUTRAL_PASSAGES, describe, labels_of
from hooked_model import HookedModel

STORY_SYSTEM = "You are a novelist. You write vivid, concrete fiction in plain prose."
STORY_REQUEST = "Write a story."
VECTOR_DIRECTORY = Path(__file__).parent / "vectors"
TOP_PREDICTIONS = 256
COARSE_SCALES = [0.5, 1.0, 2.0, 4.0, 8.0]
LAYER_SCALES = [1.0, 2.0, 4.0]
"""The share of the model's depth searched for the block to steer: before it, the model has not yet formed what the passage is like; after it, a vector only shifts word frequencies."""
SEARCHED_DEPTH = (0.2, 0.65)
MAX_CANDIDATE_LAYERS = 8
SHOWN_TOKENS = 8
"""A token predicted less often than this, on average, counts as hardly predicted at all, so going from never to rarely is not read as a big change."""
RARE_USAGE = 3e-5


@dataclass
class Condition:
    """The neutral passages as read under one instruction: mean hidden state after each block, the likeliest next tokens at every position with their log probabilities, and how often each token of the vocabulary is predicted."""

    system: str
    means: torch.Tensor
    indices: torch.Tensor
    log_probs: torch.Tensor
    usage: torch.Tensor


@dataclass
class Identified:
    """A dimension's vectors: one for a scale, from its low pole to its high one; one per option for a choice, away from the other options."""

    dimension: dict
    layer: int
    vectors: torch.Tensor
    scales: list[float]
    fidelity: list[float]
    promotes: list[list[str]]
    suppresses: list[list[str]]

    def summary(self) -> dict:
        units = ["high"] if self.dimension["kind"] == "scale" else self.dimension["options"]
        return {
            "dimension": self.dimension,
            "layer": self.layer,
            "units": [
                {
                    "toward": unit,
                    "norm": round(float(self.vectors[i].norm()), 3),
                    "scale": self.scales[i],
                    "fidelity": round(self.fidelity[i], 3),
                    "promotes": self.promotes[i],
                    "suppresses": self.suppresses[i],
                }
                for i, unit in enumerate(units)
            ],
        }


class VectorBank:
    """Identifies each dimension's vectors on first use and keeps them, in memory and on disk under `directory`."""

    def __init__(self, model: HookedModel, directory: Path | None = VECTOR_DIRECTORY, layer: int | None = None):
        self.model = model
        self.directory = directory and directory / re.sub(r"[^\w.-]+", "_", model.name)
        self.fixed_layer = layer
        self.conditions: dict[str, Condition] = {}
        self.identified: dict[str, Identified] = {}
        self.busy = threading.Lock()

    def identify(self, dimension: dict) -> Identified:
        with self.busy:
            layer = self._layer()
            key = _key_of(dimension, layer)
            if key not in self.identified:
                self.identified[key] = self._load(key) or self._save(key, self._measure(dimension, layer))
            return self.identified[key]

    def report(self) -> list[dict]:
        return [identified.summary() for identified in self.identified.values()]

    def _measure(self, dimension: dict, layer: int) -> Identified:
        labels = labels_of(dimension)
        conditions = [self._condition(f"{STORY_SYSTEM} {describe(dimension, label)}") for label in labels]
        if dimension["kind"] == "scale":
            low, high = conditions
            fits = [self._fit(layer, high.means[layer] - low.means[layer], start=low, target=high)]
        else:
            neutral = self._condition(STORY_SYSTEM)
            total = torch.stack([condition.means[layer] for condition in conditions]).sum(0)
            fits = [
                self._fit(layer, option.means[layer] - (total - option.means[layer]) / (len(conditions) - 1), start=neutral, target=option)
                for option in conditions
            ]
        return Identified(
            dimension=dimension,
            layer=layer,
            vectors=torch.stack([fit["vector"] for fit in fits]).cpu(),
            scales=[fit["scale"] for fit in fits],
            fidelity=[fit["fidelity"] for fit in fits],
            promotes=[fit["promotes"] for fit in fits],
            suppresses=[fit["suppresses"] for fit in fits],
        )

    def _layer(self) -> int:
        """The block to steer, measured once per model: where two probe dimensions' vectors recover the most of their instructions' effect."""
        if self.fixed_layer is not None:
            return self.fixed_layer
        stored = self.directory and self.directory / "layer.json"
        if stored and stored.exists():
            self.fixed_layer = json.loads(stored.read_text())["layer"]
            return self.fixed_layer

        first, last = (round(share * self.model.depth) for share in SEARCHED_DEPTH)
        step = max(1, -(-(last - first + 1) // MAX_CANDIDATE_LAYERS))
        candidates = list(range(first, last + 1, step))
        probes = [entry["dimension"] for entry in CATALOG if entry["dimension"]["kind"] == "scale"][:2]
        fidelity = {layer: 0.0 for layer in candidates}
        for dimension in probes:
            low, high = (self._condition(f"{STORY_SYSTEM} {describe(dimension, label)}") for label in labels_of(dimension))
            unsteered = self._divergence(high, low.system, None)
            for layer in candidates:
                vector = high.means[layer] - low.means[layer]
                best = min(self._divergence(high, low.system, {layer: vector * scale}) for scale in LAYER_SCALES)
                fidelity[layer] += (1 - best / unsteered) / len(probes)
        self.fixed_layer = max(candidates, key=lambda layer: fidelity[layer])
        if stored:
            stored.parent.mkdir(parents=True, exist_ok=True)
            stored.write_text(json.dumps({"layer": self.fixed_layer, "depth": self.model.depth, "fidelity": fidelity}, indent=2))
        return self.fixed_layer

    def _fit(self, layer: int, vector: torch.Tensor, start: Condition, target: Condition) -> dict:
        """The multiple of `vector` that, added to the model reading under `start`, best matches its predictions under `target`: a coarse sweep, then one refinement to each side of the best."""
        losses = {0.0: self._divergence(target, start.system, None)}
        for scale in COARSE_SCALES:
            losses[scale] = self._divergence(target, start.system, {layer: vector * scale})
        best = min(COARSE_SCALES, key=lambda scale: losses[scale])
        for scale in (best / 2**0.5, best * 2**0.5):
            losses[scale] = self._divergence(target, start.system, {layer: vector * scale})
        best = min((scale for scale in losses if scale), key=lambda scale: losses[scale])

        steered = self.model.read([self.model.chat(start.system, STORY_REQUEST)] * len(NEUTRAL_PASSAGES), NEUTRAL_PASSAGES, {layer: vector * best}, layers=[])
        usage = torch.softmax(steered.logits, dim=-1).mean(0)
        shift = torch.log((usage + RARE_USAGE) / (start.usage + RARE_USAGE))
        return {
            "vector": vector,
            "scale": round(best, 3),
            "fidelity": 1 - losses[best] / losses[0.0],
            "promotes": self._tokens(shift),
            "suppresses": self._tokens(-shift),
        }

    def _condition(self, system: str) -> Condition:
        if system not in self.conditions:
            reading = self.model.read([self.model.chat(system, STORY_REQUEST)] * len(NEUTRAL_PASSAGES), NEUTRAL_PASSAGES)
            log_probs = torch.log_softmax(reading.logits, dim=-1)
            top = log_probs.topk(TOP_PREDICTIONS, dim=-1)
            self.conditions[system] = Condition(system, reading.means.mean(0), top.indices, top.values, log_probs.exp().mean(0))
        return self.conditions[system]

    def _divergence(self, target: Condition, system: str, addition) -> float:
        """KL divergence, per token, from the predictions under `target` to those under `system` with `addition`, over the target's likeliest tokens."""
        reading = self.model.read([self.model.chat(system, STORY_REQUEST)] * len(NEUTRAL_PASSAGES), NEUTRAL_PASSAGES, addition, layers=[])
        log_probs = torch.log_softmax(reading.logits, dim=-1).gather(1, target.indices)
        return float((target.log_probs.exp() * (target.log_probs - log_probs)).sum(1).mean())

    def _tokens(self, shift: torch.Tensor) -> list[str]:
        """The words whose predicted share grows the most under `shift`, the change in its logarithm."""
        shift = shift.masked_fill(~self.model.allowed, -math.inf)
        words: list[str] = []
        for token in shift.topk(4 * SHOWN_TOKENS).indices.tolist():
            word = self.model.decode([token]).strip().lower()
            if len(word) > 1 and word not in words:
                words.append(word)
        return words[:SHOWN_TOKENS]

    def _load(self, key: str) -> Identified | None:
        path = self.directory and self.directory / f"{key}.pt"
        return Identified(**torch.load(path, weights_only=True)) if path and path.exists() else None

    def _save(self, key: str, identified: Identified) -> Identified:
        if self.directory:
            self.directory.mkdir(parents=True, exist_ok=True)
            torch.save(vars(identified), self.directory / f"{key}.pt")
        return identified


def _key_of(dimension: dict, layer: int) -> str:
    """Names a dimension's vectors by everything they were measured from, so changing a label, a description or the passages measures them again."""
    labels = labels_of(dimension)
    measured_from = json.dumps([dimension["kind"], labels, [describe(dimension, label) for label in labels], NEUTRAL_PASSAGES, STORY_SYSTEM, layer])
    return f"{re.sub(r'[^a-z0-9]+', '-', dimension['name'].lower())}-{hashlib.sha1(measured_from.encode()).hexdigest()[:10]}"


def parse_dimension(text: str) -> dict:
    """Reads "name: low .. high" as a scale and "name: a | b | c" as a choice."""
    name, _, rest = text.partition(":")
    if ".." in rest:
        low, high = (label.strip() for label in rest.split("..", 1))
        return {"name": name.strip(), "kind": "scale", "low": low, "high": high}
    return {"name": name.strip(), "kind": "choice", "options": [label.strip() for label in rest.split("|")]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Identify a model's steering vectors and say what each one does.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--device")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--layer", type=int, help="steer this block instead of measuring which is best")
    parser.add_argument("--dimension", action="append", help='e.g. "humor: dry .. slapstick" or "weather: rain | snow | sun"; default: the whole catalog')
    arguments = parser.parse_args()

    bank = VectorBank(HookedModel(arguments.model, arguments.device, arguments.dtype), layer=arguments.layer)
    dimensions = [parse_dimension(text) for text in arguments.dimension] if arguments.dimension else [entry["dimension"] for entry in CATALOG]
    for dimension in dimensions:
        summary = bank.identify(dimension).summary()
        print(f"\n{dimension['name']}  (block {summary['layer']} of {bank.model.depth})")
        for unit in summary["units"]:
            print(f"  toward {unit['toward']}: scale {unit['scale']}, norm {unit['norm']}, fidelity {unit['fidelity']:.0%}")
            print(f"    promotes   {', '.join(unit['promotes'])}")
            print(f"    suppresses {', '.join(unit['suppresses'])}")
    print(f"\nvectors kept in {bank.directory}")


if __name__ == "__main__":
    main()
