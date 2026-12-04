"""Shared Modal App, container image, persistent volumes, and runtime configuration for Spaceship steering."""

from __future__ import annotations

import os
from pathlib import Path

import modal

APP_NAME = os.environ.get("SPACESHIP_MODAL_APP", "spaceship-neuron-steering")
DEFAULT_GPU = os.environ.get("SPACESHIP_GPU", "L40S").strip()
MODAL_GPU: str | None = None if DEFAULT_GPU.lower() in ("", "none", "cpu") else DEFAULT_GPU
DEFAULT_DEVICE = "cpu" if MODAL_GPU is None else "cuda"


def _default_dtype() -> str:
    explicit = os.environ.get("SPACESHIP_DTYPE", "").strip()
    if explicit:
        return explicit
    if MODAL_GPU is None:
        return "float32"
    if MODAL_GPU.upper().startswith("T4"):
        return "float16"
    return "bfloat16"


def _default_model() -> str:
    explicit = os.environ.get("SPACESHIP_MODEL", "").strip()
    if explicit:
        return explicit
    if MODAL_GPU is None:
        return "Qwen/Qwen2.5-1.5B-Instruct"
    return "Qwen/Qwen2.5-7B-Instruct"


DEFAULT_MODEL = _default_model()
DEFAULT_DTYPE = _default_dtype()
DEFAULT_MODE = os.environ.get("SPACESHIP_MODE", "neuron")
DEFAULT_MANIPULATION = os.environ.get("SPACESHIP_MANIPULATION", "orthogonalized")
DEFAULT_GAIN = float(os.environ.get("SPACESHIP_GAIN", "1.0"))
MIN_CONTAINERS = int(os.environ.get("SPACESHIP_MIN_CONTAINERS", "0"))
SCALEDOWN_WINDOW = int(os.environ.get("SPACESHIP_SCALEDOWN_WINDOW", "120"))
CONTAINER_CPU = 8.0 if MODAL_GPU is None else 4.0
CONTAINER_MEMORY = 16384 if MODAL_GPU is None else 16384

HF_MOUNT = "/cache/hf"
NEURON_MOUNT = "/cache/neurons"
SERVER_REMOTE_PATH = "/app/server"
REPO_ROOT = Path(__file__).resolve().parent.parent

hf_volume = modal.Volume.from_name("spaceship-hf-cache", create_if_missing=True)
neuron_volume = modal.Volume.from_name("spaceship-neuron-bank", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5",
        "transformers>=4.46",
        "accelerate>=0.34",
        "safetensors>=0.4",
        "fastapi[standard]>=0.115",
    )
    .env(
        {
            "HF_HOME": HF_MOUNT,
            "PYTHONPATH": f"/app:{SERVER_REMOTE_PATH}",
            "TOKENIZERS_PARALLELISM": "false",
            "SPACESHIP_GPU": DEFAULT_GPU,
            "SPACESHIP_MODEL": DEFAULT_MODEL,
            "SPACESHIP_DTYPE": DEFAULT_DTYPE,
            "SPACESHIP_MODE": DEFAULT_MODE,
            "SPACESHIP_MANIPULATION": DEFAULT_MANIPULATION,
            "SPACESHIP_GAIN": str(DEFAULT_GAIN),
        }
    )
    .add_local_dir(str(REPO_ROOT / "server"), remote_path=SERVER_REMOTE_PATH)
    .add_local_dir(str(REPO_ROOT / "modal_app"), remote_path="/app/modal_app")
)


def modal_secrets() -> list[modal.Secret]:
    """Builds optional Modal secrets from a named secret or local deploy-time env vars."""
    secrets: list[modal.Secret] = []
    named = os.environ.get("SPACESHIP_SECRET_NAME", "").strip()
    if named:
        secrets.append(modal.Secret.from_name(named))
    inline: dict[str, str] = {}
    for key in ("STEERING_API_KEY", "HF_TOKEN"):
        value = os.environ.get(key, "").strip()
        if value:
            inline[key] = value
    if inline:
        secrets.append(modal.Secret.from_dict(inline))
    return secrets


app = modal.App(APP_NAME, image=image)
