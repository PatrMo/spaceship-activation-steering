"""Modal GPU batch job to discover, causally verify, and benchmark sparse MLP neurons for Spaceship.

Usage:
  modal run modal_app/identify_neurons.py
  modal run modal_app/identify_neurons.py --model Qwen/Qwen2.5-7B-Instruct --force
  modal run modal_app/identify_neurons.py --dimension "humor: dry .. slapstick"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modal_app.common import (
    CONTAINER_CPU,
    CONTAINER_MEMORY,
    DEFAULT_DEVICE,
    DEFAULT_DTYPE,
    DEFAULT_MODEL,
    HF_MOUNT,
    MODAL_GPU,
    NEURON_MOUNT,
    app,
    hf_volume,
    modal_secrets,
    neuron_volume,
)

SAMPLE_STORY = "The alarm went off, but it was not the one on her phone. Mara lay still and"


@app.function(
    gpu=MODAL_GPU,
    cpu=CONTAINER_CPU,
    memory=CONTAINER_MEMORY,
    volumes={HF_MOUNT: hf_volume, NEURON_MOUNT: neuron_volume},
    secrets=modal_secrets(),
    timeout=1200,
)
def run_discovery(
    model_name: str = DEFAULT_MODEL,
    dtype: str = DEFAULT_DTYPE,
    custom_dimensions: list[str] | None = None,
    force: bool = False,
    run_benchmark: bool = True,
    run_interference: bool = True,
) -> dict:
    from corpus import catalog_dimensions
    from engine import Engine
    from hooked_model import HookedModel
    from identify import parse_dimension
    from neurons import NeuronBank

    neuron_volume.reload()
    hf_volume.reload()

    print(f"Loading {model_name} ({dtype}) on {DEFAULT_DEVICE}...", flush=True)
    model = HookedModel(model_name, device=DEFAULT_DEVICE, dtype=dtype)
    bank = NeuronBank(model, directory=Path(NEURON_MOUNT), batch_size=8)

    dimensions = [parse_dimension(spec) for spec in custom_dimensions] if custom_dimensions else catalog_dimensions()
    print(f"Discovering sparse MLP neurons across {len(dimensions)} dimensions...", flush=True)
    report = bank.discover_all(
        dimensions=dimensions,
        force=force,
        run_benchmark=run_benchmark,
        run_interference=run_interference,
    )
    hf_volume.commit()
    neuron_volume.commit()

    # Generate quick qualitative sanity samples (plain, 1-knob, and 2-knob joint steering).
    engine = Engine(model, neuron_bank=bank, mode="neuron", manipulation="orthogonalized")
    samples: dict[str, str] = {}
    samples["plain"] = "".join(engine.complete(SAMPLE_STORY, [], []))[:320].strip()

    tension_dim = next((d for d in dimensions if d["name"] == "tension"), None)
    mode_dim = next((d for d in dimensions if d["name"] == "mode"), None)
    if tension_dim:
        samples["tension:relaxed"] = "".join(engine.complete(SAMPLE_STORY, [], [{"dimension": tension_dim, "position": 0.0, "strength": 0.85}]))[:320].strip()
        samples["tension:strained"] = "".join(engine.complete(SAMPLE_STORY, [], [{"dimension": tension_dim, "position": 1.0, "strength": 0.85}]))[:320].strip()
    if tension_dim and mode_dim:
        samples["tension:strained + mode:dialogue"] = "".join(
            engine.complete(
                SAMPLE_STORY,
                [],
                [
                    {"dimension": tension_dim, "position": 1.0, "strength": 0.8},
                    {"dimension": mode_dim, "position": 0.1, "strength": 0.8},
                ],
            )
        )[:320].strip()

    report["samples"] = samples
    if bank.directory:
        (bank.directory / "report.json").write_text(json.dumps(report, indent=2))

    hf_volume.commit()
    neuron_volume.commit()
    return report


@app.local_entrypoint()
def main(
    model: str = DEFAULT_MODEL,
    dtype: str = DEFAULT_DTYPE,
    dimension: str = "",
    force: bool = False,
    skip_benchmark: bool = False,
    skip_interference: bool = False,
) -> None:
    custom = [part.strip() for part in dimension.split(";") if part.strip()] if dimension else None
    report = run_discovery.remote(
        model_name=model,
        dtype=dtype,
        custom_dimensions=custom,
        force=force,
        run_benchmark=not skip_benchmark,
        run_interference=not skip_interference,
    )

    print(f"\n=== Neuron Discovery Report: {report['model']} ({report['depth']} blocks x {report['mlp_width']} MLP neurons) ===")
    for dim in report["dimensions"]:
        name = dim["dimension"]["name"]
        print(f"\n{name}  (layers {dim['layers']})")
        for unit in dim["units"]:
            print(
                f"  -> {unit['toward']:14s} | layers={unit['layers']} K={unit['neurons']:4d} "
                f"scale={unit['scale']:5.2f} fidelity={unit['fidelity']:5.1%} "
                f"ablation_drop={unit['ablation_drop']:5.1%} ppl_ratio={unit['perplexity_ratio']:.2f}"
            )
            print(f"     promotes:   {', '.join(unit['promotes'])}")
            print(f"     suppresses: {', '.join(unit['suppresses'])}")

    if "benchmark_vs_residual" in report:
        print("\n=== Sparse MLP Neurons vs Dense Residual Vectors (Held-Out Validation) ===")
        for row in report["benchmark_vs_residual"]:
            print(
                f"  {row['unit']:24s} | neuron fid={row['neuron_fidelity']:5.1%} (K={row['neuron_count']:3d}, ppl={row['neuron_ppl_ratio']:.2f}) "
                f"vs residual fid={row['residual_fidelity']:5.1%} (L={row['residual_layer']:2d}, ppl={row['residual_ppl_ratio']:.2f})"
            )

    if "interference" in report:
        print(f"\n=== Cross-Dimension Interference: mean |off-diagonal| = {report['interference']['mean_abs_off_diagonal']:.3f} ===")

    if "samples" in report:
        print("\n=== Qualitative Steered Continuations ===")
        for label, text in report["samples"].items():
            print(f"\n[{label}]\n  {text}")
