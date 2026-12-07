"""Registry of the open-source VLMs evaluated in the paper.

Every model is pinned to the exact Hugging Face revision that produced the
reported numbers. `resolve_model_path()` downloads (or re-uses from the HF cache)
that snapshot and returns its local path.

To use local copies instead, point FACS_BENCH_MODEL_PATHS at a JSON file mapping
model keys to directories, e.g. {"qwen2.5-vl-7b": "/models/Qwen2.5-VL-7B-Instruct"}.
"""

import json
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str        # display name used in the paper
    repo_id: str     # Hugging Face repository
    revision: str    # pinned commit
    family: str


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "llama-4-scout":   ModelSpec("Llama-4-Scout",   "meta-llama/Llama-4-Scout-17B-16E-Instruct", "92f3b1597a195b523d8d9e5700e57e4fbb8f20d3", "llama"),
    "medgemma-4b":     ModelSpec("MedGemma-4B",     "google/medgemma-1.5-4b-it",                 "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b", "medgemma"),
    "medgemma-27b":    ModelSpec("MedGemma-27B",    "google/medgemma-27b-it",                    "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f", "medgemma"),
    "internvl3.5-8b":  ModelSpec("InternVL3.5-8B",  "OpenGVLab/InternVL3_5-8B-Instruct",         "27506812aa9914804018996329e895977ee2d0c8", "internvl"),
    "internvl3.5-14b": ModelSpec("InternVL3.5-14B", "OpenGVLab/InternVL3_5-14B-Instruct",        "72c82460a2c05a3bc2b47be230c44edc88e86ed4", "internvl"),
    "internvl3.5-38b": ModelSpec("InternVL3.5-38B", "OpenGVLab/InternVL3_5-38B-Instruct",        "526f5654fa1fd98391ae8819a14dfba465a308e3", "internvl"),
    "gemma-3-4b":      ModelSpec("Gemma-3-4B",      "google/gemma-3-4b-it",                      "093f9f388b31de276ce2de164bdc2081324b9767", "gemma"),
    "gemma-3-12b":     ModelSpec("Gemma-3-12B",     "google/gemma-3-12b-it",                     "96b6f1eccf38110c56df3a15bffe176da04bfd80", "gemma"),
    "gemma-4-e4b":     ModelSpec("Gemma-4-E4B",     "google/gemma-4-E4B-it",                     "292a7e278a400932df35f9fd4b1501edd04133a5", "gemma"),
    "qwen2.5-vl-7b":   ModelSpec("Qwen2.5-VL-7B",   "Qwen/Qwen2.5-VL-7B-Instruct",               "cc594898137f460bfe9f0759e9844b3ce807cfb5", "qwen"),
    "qwen2.5-vl-32b":  ModelSpec("Qwen2.5-VL-32B",  "Qwen/Qwen2.5-VL-32B-Instruct",              "7cfb30d71a1f4f49a57592323337a4a4727301da", "qwen"),
    "qwen2.5-vl-72b":  ModelSpec("Qwen2.5-VL-72B",  "Qwen/Qwen2.5-VL-72B-Instruct",              "89c86200743eec961a297729e7990e8f2ddbc4c5", "qwen"),
    "qwen3-vl-8b":     ModelSpec("Qwen3-VL-8B",     "Qwen/Qwen3-VL-8B-Instruct",                 "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b", "qwen"),
    "qwen3.5-35b-a3b": ModelSpec("Qwen3.5-35B-A3B", "Qwen/Qwen3.5-35B-A3B",                      "ec2d4ece1ffb563322cbee9a48fe0e3fcbce0307", "qwen"),
    "qwen3.6-27b":     ModelSpec("Qwen3.6-27B",     "Qwen/Qwen3.6-27B",                          "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9", "qwen"),
}

# Closed-source models, evaluated through their official APIs (facs_bench/api/).
API_MODELS = {
    "gemini-3.5-flash": "Gemini-3.5-Flash",
    "gpt-5.4-mini":     "GPT-5.4-mini",
}

OPEN_MODELS = list(MODEL_REGISTRY)
ALL_MODELS = OPEN_MODELS + list(API_MODELS)

# InternVL: loaded with AutoModel + trust_remote_code and queried through model.chat().
INTERNVL_MODELS: set[str] = {k for k, v in MODEL_REGISTRY.items() if v.family == "internvl"}

# Models whose chat template supports a thinking mode. Thinking is disabled for
# them in every task, so that all models answer directly.
NO_THINKING_MODELS: set[str] = {"qwen3.5-35b-a3b", "qwen3.6-27b"}

# Model pairs that share a byte-identical frozen vision tower (identical probe features).
SHARED_VISION_TOWER = {"gemma-3-12b": "gemma-3-4b", "medgemma-27b": "medgemma-4b"}


def display_name(model_key: str) -> str:
    if model_key in MODEL_REGISTRY:
        return MODEL_REGISTRY[model_key].name
    return API_MODELS.get(model_key, model_key)


def resolve_model_path(model_key: str) -> str:
    """Local directory of the pinned checkpoint for `model_key`."""
    if model_key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model '{model_key}'. Available: {OPEN_MODELS}")

    override_file = os.environ.get("FACS_BENCH_MODEL_PATHS")
    if override_file:
        with open(override_file) as f:
            overrides = json.load(f)
        if model_key in overrides:
            return overrides[model_key]

    from huggingface_hub import snapshot_download

    spec = MODEL_REGISTRY[model_key]
    return snapshot_download(repo_id=spec.repo_id, revision=spec.revision)
