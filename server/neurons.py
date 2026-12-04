"""Identifies, causally verifies, persists, and composes sparse MLP neuron interventions per narrative dimension.

Unlike dense residual-stream vectors at a single global block (`identify.py`), this module hooks each block's SwiGLU
post-activations (the inputs to `mlp.down_proj`) and selects a small set of high-specificity, passage-consistent,
output-weighted neurons at each dimension's own optimal layer(s). Every discovered neuron set is validated on a
disjoint held-out corpus for KL fidelity, perplexity safety, causal ablation necessity, and cross-dimension
orthogonality.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from catalog import CATALOG, labels_of
from corpus import DISCOVERY_PASSAGES, VALIDATION_PASSAGES, catalog_dimensions, describe_variants
from hooked_model import HookedModel, Intervention, MlpStats, NeuronAblation, NeuronEdit
from identify import RARE_USAGE, SHOWN_TOKENS, STORY_REQUEST, STORY_SYSTEM, TOP_PREDICTIONS, VectorBank

NEURON_DIRECTORY = Path(__file__).parent / "neurons"
SEARCHED_DEPTH = (0.2, 0.75)
MAX_CANDIDATE_LAYERS = 10
LAYER_PROBE_K = 256
LAYER_PROBE_SCALES = [1.0, 2.5, 5.0]
SPARSITY_CANDIDATES = [32, 64, 128, 256, 512]
COARSE_SCALES = [0.5, 1.0, 2.0, 4.0, 8.0]
SPECIFICITY_PENALTY = 0.35
MIN_CONSISTENCY = 0.65
MAX_PPL_RATIO = 1.65
CLAMP_SIGMAS = 6.0
FULL_STRENGTH = 3.0


@dataclass
class NeuronLayerSlice:
    """Identified sparse MLP neurons and calibration stats at one transformer block."""

    layer: int
    indices: torch.Tensor
    deltas: torch.Tensor
    base_means: torch.Tensor
    target_means: torch.Tensor
    stds: torch.Tensor
    cohen_d: torch.Tensor
    consistency: torch.Tensor


@dataclass
class NeuronUnit:
    """One directional steering unit (e.g. `tension -> high` or `tone -> wry`) across its chosen layer(s)."""

    toward: str
    slices: list[NeuronLayerSlice]
    scale: float
    fidelity: float
    ablation_drop: float
    perplexity_ratio: float
    promotes: list[str]
    suppresses: list[str]

    @property
    def total_neurons(self) -> int:
        return sum(int(s.indices.numel()) for s in self.slices)

    @property
    def layers(self) -> list[int]:
        return [s.layer for s in self.slices]

    def summary(self) -> dict:
        return {
            "toward": self.toward,
            "layers": self.layers,
            "neurons": self.total_neurons,
            "scale": self.scale,
            "fidelity": round(self.fidelity, 3),
            "ablation_drop": round(self.ablation_drop, 3),
            "perplexity_ratio": round(self.perplexity_ratio, 3),
            "norm": round(float(math.sqrt(sum(float((s.deltas * s.deltas).sum()) for s in self.slices))), 3),
            "promotes": self.promotes,
            "suppresses": self.suppresses,
            "top_neurons": [
                {
                    "layer": s.layer,
                    "indices": s.indices[:8].tolist(),
                    "cohen_d": [round(float(v), 2) for v in s.cohen_d[:8].tolist()],
                }
                for s in self.slices
            ],
        }


@dataclass
class IdentifiedNeurons:
    """All steering units for one Spaceship dimension."""

    dimension: dict
    units: list[NeuronUnit]

    def summary(self) -> dict:
        primary_layer = self.units[0].layers[0] if self.units and self.units[0].layers else 0
        return {
            "dimension": self.dimension,
            "layer": primary_layer,
            "layers": sorted({layer for unit in self.units for layer in unit.layers}),
            "units": [unit.summary() for unit in self.units],
        }


class NeuronBank:
    """Discovers, validates, persists, and composes sparse MLP neuron profiles per model."""

    def __init__(self, model: HookedModel, directory: Path | None = NEURON_DIRECTORY, batch_size: int = 8):
        self.model = model
        self.directory = directory and directory / re.sub(r"[^\w.-]+", "_", model.name)
        self.batch_size = batch_size
        self.identified: dict[str, IdentifiedNeurons] = {}
        self._disc_cache: dict[str, MlpStats] = {}
        self._val_cache: dict[str, MlpStats] = {}
        self._busy = threading.Lock()
        self._device_slices: dict[tuple[str, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def load_all_cached(self, dimensions: list[dict] | None = None) -> int:
        """Preloads any already-discovered dimensions from disk without running discovery."""
        loaded = 0
        for dimension in dimensions or catalog_dimensions():
            key = _key_of(dimension)
            if key in self.identified:
                loaded += 1
                continue
            item = self._load(key)
            if item is not None:
                self.identified[key] = item
                loaded += 1
        return loaded

    def identify(self, dimension: dict, force: bool = False) -> IdentifiedNeurons:
        """Returns the identified neurons for `dimension`, loading from disk or discovering on-the-fly."""
        with self._busy:
            key = _key_of(dimension)
            if not force and key in self.identified:
                return self.identified[key]
            if not force:
                cached = self._load(key)
                if cached is not None:
                    self.identified[key] = cached
                    return cached
            measured = self._discover_dimension(dimension, peer_effect_sizes=None)
            self._save(key, measured)
            self.identified[key] = measured
            return measured

    def discover_all(
        self,
        dimensions: list[dict] | None = None,
        force: bool = False,
        run_benchmark: bool = True,
        run_interference: bool = True,
    ) -> dict:
        """Runs full cross-dimension discovery (with specificity penalty), causal ablation, interference, and A/B benchmark."""
        dims = dimensions or catalog_dimensions()
        with self._busy:
            # First pass: collect discovery stats and Cohen's d across every unit so specificity penalizes shared neurons.
            raw_effects: dict[tuple[str, str], torch.Tensor] = {}
            unit_specs: list[tuple[dict, str, MlpStats, MlpStats]] = []

            for dimension in dims:
                key = _key_of(dimension)
                if not force and self._load(key) is not None and not run_interference:
                    continue
                specs = self._unit_discovery_specs(dimension)
                for toward, base_stats, target_stats in specs:
                    effect = _cohen_d(base_stats, target_stats)
                    raw_effects[(dimension["name"].lower(), toward)] = effect
                    unit_specs.append((dimension, toward, base_stats, target_stats))

            # Second pass: select layers/neurons/scales per dimension with cross-dimension specificity.
            for dimension in dims:
                key = _key_of(dimension)
                if not force:
                    cached = self._load(key)
                    if cached is not None:
                        self.identified[key] = cached
                        continue
                peer_map = {k: v for k, v in raw_effects.items() if k[0] != dimension["name"].lower()}
                measured = self._discover_dimension(dimension, peer_effect_sizes=peer_map)
                self._save(key, measured)
                self.identified[key] = measured

            report: dict = {
                "model": self.model.name,
                "depth": self.model.depth,
                "mlp_width": self.model.mlp_width,
                "dtype": self.model.dtype_name,
                "discovery_passages": len(DISCOVERY_PASSAGES),
                "validation_passages": len(VALIDATION_PASSAGES),
                "dimensions": [self.identified[_key_of(d)].summary() for d in dims],
            }
            if run_interference:
                report["interference"] = self._interference_matrix(dims)
            if run_benchmark:
                report["benchmark_vs_residual"] = self._benchmark_vs_residual(dims)

            if self.directory:
                self.directory.mkdir(parents=True, exist_ok=True)
                (self.directory / "report.json").write_text(json.dumps(report, indent=2))
            return report

    def report(self) -> list[dict]:
        return [item.summary() for item in self.identified.values()]

    def compose_intervention(
        self,
        controls: list[dict],
        gain: float = 1.0,
        manipulation: str = "clamped_additive",
        toward_pole: bool = False,
        attention_bias: dict[int, float] | None = None,
    ) -> Intervention | None:
        """Builds a GPU-ready sparse `Intervention` from active frontend `controls`."""
        per_layer_terms: dict[int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
        for control in controls:
            identified = self.identify(control["dimension"])
            unit_idx, amount = unit_and_amount(control, toward_pole)
            if abs(amount) < 1e-3:
                continue
            unit = identified.units[unit_idx]
            strength_factor = amount * unit.scale * FULL_STRENGTH * gain
            dim_key = _key_of(control["dimension"])
            for slice_idx, layer_slice in enumerate(unit.slices):
                indices, deltas, bounds = self._to_device(dim_key, unit_idx, slice_idx, layer_slice)
                scaled_delta = deltas * strength_factor
                per_layer_terms.setdefault(layer_slice.layer, []).append((indices, scaled_delta, bounds))

        neuron_edits: dict[int, NeuronEdit] = {}
        for layer, terms in per_layer_terms.items():
            if len(terms) == 1:
                indices, delta, bounds = terms[0]
                neuron_edits[layer] = NeuronEdit(
                    indices=indices,
                    delta=delta,
                    mode="additive" if manipulation == "additive" else "clamped_additive",
                    bounds=bounds,
                )
            else:
                indices, delta, bounds = _merge_layer_terms(terms, orthogonalize=(manipulation == "orthogonalized"))
                neuron_edits[layer] = NeuronEdit(
                    indices=indices,
                    delta=delta,
                    mode="additive" if manipulation == "additive" else "clamped_additive",
                    bounds=bounds,
                )

        intervention = Intervention(neuron_edits=neuron_edits, attention_bias=attention_bias or None)
        return None if intervention.is_empty() else intervention

    def _to_device(self, dim_key: str, unit_idx: int, slice_idx: int, layer_slice: NeuronLayerSlice) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cache_key = (dim_key, unit_idx, slice_idx)
        cached = self._device_slices.get(cache_key)
        if cached is not None:
            return cached
        indices = layer_slice.indices.to(self.model.device, dtype=torch.long)
        deltas = layer_slice.deltas.to(self.model.device, dtype=torch.float32)
        bounds = (layer_slice.stds.to(self.model.device, dtype=torch.float32) * CLAMP_SIGMAS).clamp_min(0.25)
        self._device_slices[cache_key] = (indices, deltas, bounds)
        return indices, deltas, bounds

    def _unit_discovery_specs(self, dimension: dict) -> list[tuple[str, MlpStats, MlpStats]]:
        labels = labels_of(dimension)
        disc_stats = [self._stats(dimension, label, validation=False) for label in labels]
        if dimension["kind"] == "scale":
            return [("high", disc_stats[0], disc_stats[1])]
        neutral = self._neutral_stats(validation=False)
        specs: list[tuple[str, MlpStats, MlpStats]] = []
        for i, label in enumerate(labels):
            others = [s for j, s in enumerate(disc_stats) if j != i]
            base = _average_stats(others, fallback=neutral)
            specs.append((label, base, disc_stats[i]))
        return specs

    def _discover_dimension(self, dimension: dict, peer_effect_sizes: dict[tuple[str, str], torch.Tensor] | None) -> IdentifiedNeurons:
        labels = labels_of(dimension)
        disc_specs = self._unit_discovery_specs(dimension)
        val_stats = [self._stats(dimension, label, validation=True) for label in labels]
        val_neutral = self._neutral_stats(validation=True)

        other_max: torch.Tensor | None = None
        if peer_effect_sizes:
            stacked = torch.stack([t.abs() for t in peer_effect_sizes.values()], dim=0)
            other_max = stacked.max(dim=0).values

        units: list[NeuronUnit] = []
        for idx, (toward, disc_base, disc_target) in enumerate(disc_specs):
            if dimension["kind"] == "scale":
                val_base, val_target = val_stats[0], val_stats[1]
                start_label, target_label = labels[0], labels[1]
            else:
                val_base, val_target = val_neutral, val_stats[idx]
                start_label, target_label = None, labels[idx]
            unit = self._fit_unit(
                dimension=dimension,
                toward=toward,
                start_label=start_label,
                target_label=target_label,
                disc_base=disc_base,
                disc_target=disc_target,
                val_base=val_base,
                val_target=val_target,
                other_max=other_max,
            )
            units.append(unit)
        return IdentifiedNeurons(dimension=dimension, units=units)

    def _fit_unit(
        self,
        dimension: dict,
        toward: str,
        start_label: str | None,
        target_label: str,
        disc_base: MlpStats,
        disc_target: MlpStats,
        val_base: MlpStats,
        val_target: MlpStats,
        other_max: torch.Tensor | None,
    ) -> NeuronUnit:
        cohen_d = _cohen_d(disc_base, disc_target)  # [depth, d_mlp]
        deltas_all = disc_target.token_means - disc_base.token_means  # [depth, d_mlp]
        pooled_stds = ((disc_base.token_stds**2 + disc_target.token_stds**2) * 0.5).sqrt().clamp_min(1e-4)
        consistency = _passage_consistency(disc_base.passage_means, disc_target.passage_means, deltas_all)  # [depth, d_mlp]
        down_norms = torch.stack(self.model.down_proj_norms, dim=0)  # [depth, d_mlp]

        scores = _specificity_scores(cohen_d, consistency, down_norms, other_max)

        start_prefixes = self._validation_prefixes(dimension, start_label)
        target_prefixes = self._validation_prefixes(dimension, target_label)
        unsteered_eval = self.model.eval_passages(
            start_prefixes,
            VALIDATION_PASSAGES,
            intervention=None,
            target_indices=val_target.top_indices,
            target_log_probs=val_target.top_log_probs,
            batch_size=self.batch_size,
        )
        kl_zero = max(unsteered_eval.kl or 1e-6, 1e-6)
        base_nll = unsteered_eval.nll

        # 1. Rank candidate layers in [0.2*L, 0.75*L] by held-out KL fidelity at probe K.
        first = round(SEARCHED_DEPTH[0] * self.model.depth)
        last = min(self.model.depth - 1, round(SEARCHED_DEPTH[1] * self.model.depth))
        step = max(1, -(-(last - first + 1) // MAX_CANDIDATE_LAYERS))
        candidate_layers = list(range(first, last + 1, step))

        layer_scores: dict[int, float] = {}
        for layer in candidate_layers:
            layer_slice = _top_k_slice(layer, LAYER_PROBE_K, scores[layer], deltas_all[layer], disc_base.token_means[layer], disc_target.token_means[layer], pooled_stds[layer], cohen_d[layer], consistency[layer])
            best_layer_fid = -math.inf
            for probe_scale in LAYER_PROBE_SCALES:
                intervention = _single_unit_intervention([layer_slice], probe_scale, self.model.device)
                ev = self.model.eval_passages(
                    start_prefixes,
                    VALIDATION_PASSAGES,
                    intervention=intervention,
                    target_indices=val_target.top_indices,
                    target_log_probs=val_target.top_log_probs,
                    batch_size=self.batch_size,
                )
                ppl_ratio = math.exp(max(-5.0, min(5.0, ev.nll - base_nll)))
                if ppl_ratio <= MAX_PPL_RATIO * 1.15:
                    fid = 1.0 - (ev.kl or kl_zero) / kl_zero
                    best_layer_fid = max(best_layer_fid, fid)
            layer_scores[layer] = best_layer_fid

        ranked_layers = sorted(candidate_layers, key=lambda l: layer_scores[l], reverse=True)
        layer_configs = [[ranked_layers[0]]]
        if len(ranked_layers) >= 2:
            layer_configs.append(sorted(ranked_layers[:2]))

        # 2. Sweep sparsity K and layer config (1-layer vs 2-layer band) + scale with perplexity guard.
        best_result: dict | None = None
        for layers in layer_configs:
            per_layer_k_options = [max(16, k // len(layers)) for k in SPARSITY_CANDIDATES]
            for k_per_layer in per_layer_k_options:
                slices = [
                    _top_k_slice(
                        layer,
                        k_per_layer,
                        scores[layer],
                        deltas_all[layer],
                        disc_base.token_means[layer],
                        disc_target.token_means[layer],
                        pooled_stds[layer],
                        cohen_d[layer],
                        consistency[layer],
                    )
                    for layer in layers
                ]
                fit = self._sweep_scale(slices, start_prefixes, val_target, kl_zero, base_nll)
                total_k = sum(int(s.indices.numel()) for s in slices)
                # Slight parsimony preference (~0.008 fidelity per 4x fewer neurons) keeps sets crisp and orthogonal.
                objective = fit["fidelity"] - 0.004 * math.log2(max(total_k / 64.0, 1.0))
                if best_result is None or objective > best_result["objective"]:
                    best_result = {**fit, "slices": slices, "objective": objective}

        assert best_result is not None
        chosen_slices: list[NeuronLayerSlice] = best_result["slices"]
        best_scale: float = best_result["scale"]

        # 3. Evaluate vocab shift (`promotes` / `suppresses`) at chosen scale.
        final_eval = self.model.eval_passages(
            start_prefixes,
            VALIDATION_PASSAGES,
            intervention=_single_unit_intervention(chosen_slices, best_scale, self.model.device),
            target_indices=val_target.top_indices,
            target_log_probs=val_target.top_log_probs,
            batch_size=self.batch_size,
        )
        shift = torch.log((final_eval.usage + RARE_USAGE) / (val_base.usage + RARE_USAGE))

        # 4. Causal ablation necessity check: mean-ablate these exact neurons under the instructed target prompt.
        ablation = Intervention(
            neuron_ablations={
                s.layer: NeuronAblation(
                    indices=s.indices.to(self.model.device, dtype=torch.long),
                    baseline=s.base_means.to(self.model.device, dtype=torch.float32),
                )
                for s in chosen_slices
            }
        )
        ablated_eval = self.model.eval_passages(
            target_prefixes,
            VALIDATION_PASSAGES,
            intervention=ablation,
            target_indices=val_target.top_indices,
            target_log_probs=val_target.top_log_probs,
            batch_size=self.batch_size,
        )
        ablation_drop = float((ablated_eval.kl or 0.0) / kl_zero)

        return NeuronUnit(
            toward=toward,
            slices=chosen_slices,
            scale=round(best_scale, 3),
            fidelity=float(1.0 - (final_eval.kl or kl_zero) / kl_zero),
            ablation_drop=ablation_drop,
            perplexity_ratio=float(math.exp(max(-5.0, min(5.0, final_eval.nll - base_nll)))),
            promotes=self._tokens(shift),
            suppresses=self._tokens(-shift),
        )

    def _sweep_scale(
        self,
        slices: list[NeuronLayerSlice],
        start_prefixes: list[str],
        val_target: MlpStats,
        kl_zero: float,
        base_nll: float,
    ) -> dict:
        evaluated: dict[float, tuple[float, float]] = {}

        def measure(scale: float) -> tuple[float, float]:
            if scale not in evaluated:
                ev = self.model.eval_passages(
                    start_prefixes,
                    VALIDATION_PASSAGES,
                    intervention=_single_unit_intervention(slices, scale, self.model.device),
                    target_indices=val_target.top_indices,
                    target_log_probs=val_target.top_log_probs,
                    batch_size=self.batch_size,
                )
                fid = 1.0 - (ev.kl or kl_zero) / kl_zero
                ppl = math.exp(max(-5.0, min(5.0, ev.nll - base_nll)))
                evaluated[scale] = (fid, ppl)
            return evaluated[scale]

        for scale in COARSE_SCALES:
            measure(scale)

        safe_scales = [s for s, (_, ppl) in evaluated.items() if ppl <= MAX_PPL_RATIO]
        pool = safe_scales or list(evaluated.keys())
        best = max(pool, key=lambda s: evaluated[s][0])

        for neighbor in (best / math.sqrt(2.0), best * math.sqrt(2.0)):
            measure(neighbor)

        safe_scales = [s for s, (_, ppl) in evaluated.items() if ppl <= MAX_PPL_RATIO]
        pool = safe_scales or list(evaluated.keys())
        best = max(pool, key=lambda s: evaluated[s][0])
        fid, ppl = evaluated[best]
        return {"scale": best, "fidelity": fid, "perplexity_ratio": ppl}

    def _interference_matrix(self, dimensions: list[dict]) -> dict:
        """Measures how much steering unit A shifts held-out KL toward unit B's target distribution (B != A)."""
        unit_entries: list[tuple[str, NeuronUnit, list[str], MlpStats, float]] = []
        val_neutral = self._neutral_stats(validation=True)
        neutral_prefixes = [self.model.chat(STORY_SYSTEM, STORY_REQUEST)] * len(VALIDATION_PASSAGES)

        for dim in dimensions:
            identified = self.identified[_key_of(dim)]
            labels = labels_of(dim)
            for idx, unit in enumerate(identified.units):
                target_label = labels[1] if dim["kind"] == "scale" else labels[idx]
                val_target = self._stats(dim, target_label, validation=True)
                base_eval = self.model.eval_passages(
                    neutral_prefixes,
                    VALIDATION_PASSAGES,
                    intervention=None,
                    target_indices=val_target.top_indices,
                    target_log_probs=val_target.top_log_probs,
                    batch_size=self.batch_size,
                )
                unit_entries.append((f"{dim['name']}:{unit.toward}", unit, neutral_prefixes, val_target, max(base_eval.kl or 1e-6, 1e-6)))

        names = [e[0] for e in unit_entries]
        matrix: list[list[float]] = []
        for src_name, src_unit, _, _, _ in unit_entries:
            intervention = _single_unit_intervention(src_unit.slices, src_unit.scale, self.model.device)
            row: list[float] = []
            for dst_name, _, prefixes, dst_target, dst_kl0 in unit_entries:
                ev = self.model.eval_passages(
                    prefixes,
                    VALIDATION_PASSAGES,
                    intervention=intervention,
                    target_indices=dst_target.top_indices,
                    target_log_probs=dst_target.top_log_probs,
                    batch_size=self.batch_size,
                )
                shift = round(float(1.0 - (ev.kl or dst_kl0) / dst_kl0), 3)
                row.append(shift)
            matrix.append(row)

        off_diag = [abs(matrix[i][j]) for i in range(len(names)) for j in range(len(names)) if i != j]
        return {
            "units": names,
            "matrix": matrix,
            "mean_abs_off_diagonal": round(sum(off_diag) / max(len(off_diag), 1), 3),
        }

    def _benchmark_vs_residual(self, dimensions: list[dict]) -> list[dict]:
        """Head-to-head held-out comparison of sparse MLP neuron steering vs dense residual-stream vectors (`identify.py`)."""
        residual_bank = VectorBank(self.model, directory=None)
        results: list[dict] = []
        for dim in dimensions:
            neuron_id = self.identified[_key_of(dim)]
            res_id = residual_bank.identify(dim)
            labels = labels_of(dim)
            for idx, n_unit in enumerate(neuron_id.units):
                start_label = labels[0] if dim["kind"] == "scale" else None
                target_label = labels[1] if dim["kind"] == "scale" else labels[idx]
                start_prefixes = self._validation_prefixes(dim, start_label)
                val_target = self._stats(dim, target_label, validation=True)
                base_ev = self.model.eval_passages(
                    start_prefixes,
                    VALIDATION_PASSAGES,
                    intervention=None,
                    target_indices=val_target.top_indices,
                    target_log_probs=val_target.top_log_probs,
                    batch_size=self.batch_size,
                )
                kl0 = max(base_ev.kl or 1e-6, 1e-6)
                res_vec = res_id.vectors[idx].to(self.model.device) * res_id.scales[idx]
                res_ev = self.model.eval_passages(
                    start_prefixes,
                    VALIDATION_PASSAGES,
                    intervention=Intervention(residual={res_id.layer: res_vec}),
                    target_indices=val_target.top_indices,
                    target_log_probs=val_target.top_log_probs,
                    batch_size=self.batch_size,
                )
                res_fid = float(1.0 - (res_ev.kl or kl0) / kl0)
                res_ppl = float(math.exp(max(-5.0, min(5.0, res_ev.nll - base_ev.nll))))
                results.append(
                    {
                        "unit": f"{dim['name']}:{n_unit.toward}",
                        "neuron_layers": n_unit.layers,
                        "neuron_count": n_unit.total_neurons,
                        "neuron_fidelity": round(n_unit.fidelity, 3),
                        "neuron_ablation_drop": round(n_unit.ablation_drop, 3),
                        "neuron_ppl_ratio": round(n_unit.perplexity_ratio, 3),
                        "residual_layer": res_id.layer,
                        "residual_fidelity": round(res_fid, 3),
                        "residual_ppl_ratio": round(res_ppl, 3),
                    }
                )
        return results

    def _stats(self, dimension: dict, label: str, validation: bool) -> MlpStats:
        cache = self._val_cache if validation else self._disc_cache
        cache_key = f"{dimension['name'].lower()}::{label}"
        if cache_key not in cache:
            passages = VALIDATION_PASSAGES if validation else DISCOVERY_PASSAGES
            prefixes = self._validation_prefixes(dimension, label) if validation else self._discovery_prefixes(dimension, label)
            cache[cache_key] = self.model.record_mlp_stats(prefixes, passages, top_k=TOP_PREDICTIONS, batch_size=self.batch_size)
        return cache[cache_key]

    def _neutral_stats(self, validation: bool) -> MlpStats:
        cache = self._val_cache if validation else self._disc_cache
        if "__neutral__" not in cache:
            passages = VALIDATION_PASSAGES if validation else DISCOVERY_PASSAGES
            prefixes = [self.model.chat(STORY_SYSTEM, STORY_REQUEST)] * len(passages)
            cache["__neutral__"] = self.model.record_mlp_stats(prefixes, passages, top_k=TOP_PREDICTIONS, batch_size=self.batch_size)
        return cache["__neutral__"]

    def _discovery_prefixes(self, dimension: dict, label: str) -> list[str]:
        variants = describe_variants(dimension, label)
        return [self.model.chat(f"{STORY_SYSTEM} {variants[i % len(variants)]}", STORY_REQUEST) for i in range(len(DISCOVERY_PASSAGES))]

    def _validation_prefixes(self, dimension: dict, label: str | None) -> list[str]:
        if label is None:
            return [self.model.chat(STORY_SYSTEM, STORY_REQUEST)] * len(VALIDATION_PASSAGES)
        primary = describe_variants(dimension, label)[0]
        return [self.model.chat(f"{STORY_SYSTEM} {primary}", STORY_REQUEST)] * len(VALIDATION_PASSAGES)

    def _tokens(self, shift: torch.Tensor) -> list[str]:
        shift = shift.to(self.model.allowed.device).masked_fill(~self.model.allowed, -math.inf)
        words: list[str] = []
        for token in shift.topk(4 * SHOWN_TOKENS).indices.tolist():
            word = self.model.decode([token]).strip().lower()
            if len(word) > 1 and word not in words:
                words.append(word)
        return words[:SHOWN_TOKENS]

    def _save(self, key: str, identified: IdentifiedNeurons) -> None:
        if not self.directory:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, torch.Tensor] = {}
        meta_units: list[dict] = []
        for u_idx, unit in enumerate(identified.units):
            slice_layers: list[int] = []
            for s_idx, sl in enumerate(unit.slices):
                prefix = f"u{u_idx}_s{s_idx}"
                tensors[f"{prefix}_indices"] = sl.indices.to(torch.int64).contiguous().cpu()
                tensors[f"{prefix}_deltas"] = sl.deltas.to(torch.float32).contiguous().cpu()
                tensors[f"{prefix}_base_means"] = sl.base_means.to(torch.float32).contiguous().cpu()
                tensors[f"{prefix}_target_means"] = sl.target_means.to(torch.float32).contiguous().cpu()
                tensors[f"{prefix}_stds"] = sl.stds.to(torch.float32).contiguous().cpu()
                tensors[f"{prefix}_cohen_d"] = sl.cohen_d.to(torch.float32).contiguous().cpu()
                tensors[f"{prefix}_consistency"] = sl.consistency.to(torch.float32).contiguous().cpu()
                slice_layers.append(sl.layer)
            meta_units.append(
                {
                    "toward": unit.toward,
                    "slice_layers": slice_layers,
                    "scale": unit.scale,
                    "fidelity": unit.fidelity,
                    "ablation_drop": unit.ablation_drop,
                    "perplexity_ratio": unit.perplexity_ratio,
                    "promotes": unit.promotes,
                    "suppresses": unit.suppresses,
                }
            )
        save_safetensors(tensors, str(self.directory / f"{key}.safetensors"))
        (self.directory / f"{key}.json").write_text(json.dumps({"dimension": identified.dimension, "units": meta_units}, indent=2))

    def _load(self, key: str) -> IdentifiedNeurons | None:
        if not self.directory:
            return None
        meta_path = self.directory / f"{key}.json"
        tensor_path = self.directory / f"{key}.safetensors"
        if not meta_path.exists() or not tensor_path.exists():
            return None
        meta = json.loads(meta_path.read_text())
        tensors = load_safetensors(str(tensor_path))
        units: list[NeuronUnit] = []
        for u_idx, u_meta in enumerate(meta["units"]):
            slices = []
            for s_idx, layer in enumerate(u_meta["slice_layers"]):
                prefix = f"u{u_idx}_s{s_idx}"
                slices.append(
                    NeuronLayerSlice(
                        layer=int(layer),
                        indices=tensors[f"{prefix}_indices"],
                        deltas=tensors[f"{prefix}_deltas"],
                        base_means=tensors[f"{prefix}_base_means"],
                        target_means=tensors[f"{prefix}_target_means"],
                        stds=tensors[f"{prefix}_stds"],
                        cohen_d=tensors[f"{prefix}_cohen_d"],
                        consistency=tensors[f"{prefix}_consistency"],
                    )
                )
            units.append(
                NeuronUnit(
                    toward=u_meta["toward"],
                    slices=slices,
                    scale=float(u_meta["scale"]),
                    fidelity=float(u_meta["fidelity"]),
                    ablation_drop=float(u_meta["ablation_drop"]),
                    perplexity_ratio=float(u_meta["perplexity_ratio"]),
                    promotes=list(u_meta["promotes"]),
                    suppresses=list(u_meta["suppresses"]),
                )
            )
        return IdentifiedNeurons(dimension=meta["dimension"], units=units)


def unit_and_amount(control: dict, toward_pole: bool = False) -> tuple[int, float]:
    """Maps a frontend control `{dimension, position, strength}` to `(unit_index, signed_amount)`."""
    dimension, position, strength = control["dimension"], control["position"], control["strength"]
    if dimension["kind"] == "scale":
        lean = 2.0 * position - 1.0
        return 0, strength * (math.copysign(1.0, lean) if toward_pole else lean)
    return min(len(dimension["options"]) - 1, math.floor(position * len(dimension["options"]))), strength


def _cohen_d(base: MlpStats, target: MlpStats) -> torch.Tensor:
    pooled = ((base.token_stds**2 + target.token_stds**2) * 0.5).sqrt().clamp_min(1e-4)
    return (target.token_means - base.token_means) / pooled


def _passage_consistency(base_passages: torch.Tensor, target_passages: torch.Tensor, mean_delta: torch.Tensor) -> torch.Tensor:
    diff = target_passages - base_passages  # [N, depth, d_mlp]
    same_sign = (diff * mean_delta.unsqueeze(0)) > 0
    return same_sign.float().mean(dim=0)


def _specificity_scores(
    cohen_d: torch.Tensor,
    consistency: torch.Tensor,
    down_norms: torch.Tensor,
    other_max: torch.Tensor | None,
) -> torch.Tensor:
    abs_d = cohen_d.abs()
    if other_max is not None:
        specific = (abs_d - SPECIFICITY_PENALTY * other_max).clamp_min(0.0)
        # Fall back softly if a layer had heavy overlap.
        if float(specific.max()) < 1e-4:
            specific = (abs_d - 0.1 * other_max).clamp_min(0.0)
    else:
        specific = abs_d
    consistent_gate = torch.where(consistency >= MIN_CONSISTENCY, consistency, consistency * 0.25)
    return specific * consistent_gate * down_norms


def _top_k_slice(
    layer: int,
    k: int,
    layer_scores: torch.Tensor,
    deltas: torch.Tensor,
    base_means: torch.Tensor,
    target_means: torch.Tensor,
    stds: torch.Tensor,
    cohen_d: torch.Tensor,
    consistency: torch.Tensor,
) -> NeuronLayerSlice:
    k = min(k, int(layer_scores.numel()))
    top = torch.topk(layer_scores, k=k, largest=True)
    idx = top.indices
    return NeuronLayerSlice(
        layer=layer,
        indices=idx.cpu(),
        deltas=deltas[idx].cpu(),
        base_means=base_means[idx].cpu(),
        target_means=target_means[idx].cpu(),
        stds=stds[idx].cpu(),
        cohen_d=cohen_d[idx].cpu(),
        consistency=consistency[idx].cpu(),
    )


def _single_unit_intervention(slices: list[NeuronLayerSlice], scale: float, device: str) -> Intervention:
    edits = {}
    for sl in slices:
        edits[sl.layer] = NeuronEdit(
            indices=sl.indices.to(device, dtype=torch.long),
            delta=(sl.deltas * scale).to(device, dtype=torch.float32),
            mode="clamped_additive",
            bounds=(sl.stds * CLAMP_SIGMAS).clamp_min(0.25).to(device, dtype=torch.float32),
        )
    return Intervention(neuron_edits=edits)


def _merge_layer_terms(
    terms: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    orthogonalize: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merges multiple sparse neuron edits targeting the same layer, optionally orthogonalizing via Gram-Schmidt."""
    device = terms[0][0].device
    union_indices = torch.unique(torch.cat([idx for idx, _, _ in terms], dim=0), sorted=True)
    m = union_indices.numel()

    vectors: list[torch.Tensor] = []
    max_bounds = torch.zeros(m, device=device, dtype=torch.float32)
    for idx, delta, bounds in terms:
        pos = torch.searchsorted(union_indices, idx)
        dense = torch.zeros(m, device=device, dtype=torch.float32)
        dense.index_add_(0, pos, delta)
        vectors.append(dense)
        b_dense = torch.zeros(m, device=device, dtype=torch.float32)
        b_dense.index_copy_(0, pos, bounds)
        max_bounds = torch.maximum(max_bounds, b_dense)

    if orthogonalize and len(vectors) > 1:
        basis: list[torch.Tensor] = []
        ortho_vectors: list[torch.Tensor] = []
        for vec in vectors:
            orig_norm = float(vec.norm().item())
            proj = vec.clone()
            for b in basis:
                proj = proj - torch.dot(proj, b) * b
            proj_norm = float(proj.norm().item())
            if proj_norm > 1e-6:
                unit_b = proj / proj_norm
                basis.append(unit_b)
                ortho_vectors.append(unit_b * orig_norm)
            else:
                ortho_vectors.append(vec * 0.0)
        combined = torch.stack(ortho_vectors, dim=0).sum(dim=0)
    else:
        combined = torch.stack(vectors, dim=0).sum(dim=0)

    return union_indices, combined, max_bounds.clamp_min(0.25)


def _average_stats(stats_list: list[MlpStats], fallback: MlpStats) -> MlpStats:
    if not stats_list:
        return fallback
    return MlpStats(
        passage_means=torch.stack([s.passage_means for s in stats_list], dim=0).mean(dim=0),
        token_means=torch.stack([s.token_means for s in stats_list], dim=0).mean(dim=0),
        token_stds=torch.stack([s.token_stds**2 for s in stats_list], dim=0).mean(dim=0).sqrt(),
        top_indices=fallback.top_indices,
        top_log_probs=fallback.top_log_probs,
        usage=torch.stack([s.usage for s in stats_list], dim=0).mean(dim=0),
        nll=sum(s.nll for s in stats_list) / len(stats_list),
    )


def _key_of(dimension: dict) -> str:
    labels = labels_of(dimension)
    variants = [describe_variants(dimension, label) for label in labels]
    measured_from = json.dumps([dimension["kind"], labels, variants, DISCOVERY_PASSAGES, VALIDATION_PASSAGES, STORY_SYSTEM, "mlp_v1"])
    return f"{re.sub(r'[^a-z0-9]+', '-', dimension['name'].lower())}-{hashlib.sha1(measured_from.encode()).hexdigest()[:10]}"
