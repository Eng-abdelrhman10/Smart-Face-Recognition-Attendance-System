"""ArcFace-based face registration and recognition helpers for Streamlit.

Frames passed as NumPy arrays must be in OpenCV BGR color order.
"""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Any

# TensorFlow may otherwise create many CPU worker threads on modest Windows PCs.
# Set these before DeepFace/TensorFlow is imported (DeepFace is loaded lazily below).
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np


ROOT = Path(__file__).resolve().parent
ARCFACE_DIR = ROOT / "arcface"
CONFIG_PATH = ARCFACE_DIR / "arcface_config.json"

def _embeddings_path() -> Path:
    filename = _load_config().get("registry_file", "registered_embeddings.pkl")
    path = (ARCFACE_DIR / filename).resolve()
    if ARCFACE_DIR.resolve() not in path.parents:
        raise ValueError("The registry file must be stored inside the arcface folder.")
    return path


def _load_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
        return json.load(config_file)


def _load_registry() -> dict[str, list[list[float]]]:
    """Load saved vectors, accepting a few simple legacy registry layouts."""
    embeddings_path = _embeddings_path()
    if not embeddings_path.exists():
        return {}

    # This file is a local project artifact. Only load pickle files created by
    # this project; untrusted pickle files can execute code when opened.
    with embeddings_path.open("rb") as registry_file:
        raw = pickle.load(registry_file)

    if isinstance(raw, dict) and "embeddings" in raw and "names" in raw:
        registry: dict[str, list[list[float]]] = {}
        for name, vector in zip(raw["names"], raw["embeddings"]):
            registry.setdefault(str(name), []).append(_validate_vector(vector).tolist())
        return registry

    if isinstance(raw, dict):
        registry = {}
        for name, vectors in raw.items():
            if isinstance(vectors, dict) and "embedding" in vectors:
                vectors = vectors["embedding"]
            array = np.asarray(vectors, dtype=np.float32)
            if array.ndim == 1:
                array = array.reshape(1, -1)
            if array.ndim == 2:
                registry[str(name)] = [
                    _validate_vector(vector).tolist() for vector in array
                ]
        return registry

    if isinstance(raw, list):
        registry = {}
        for item in raw:
            if isinstance(item, dict) and "name" in item and "embedding" in item:
                registry.setdefault(str(item["name"]), []).append(
                    _validate_vector(item["embedding"]).tolist()
                )
        return registry

    raise ValueError("Unsupported registered_embeddings.pkl format.")


def _save_registry(registry: dict[str, list[list[float]]]) -> None:
    ARCFACE_DIR.mkdir(parents=True, exist_ok=True)
    embeddings_path = _embeddings_path()
    temp_path = embeddings_path.with_suffix(".tmp")
    with temp_path.open("wb") as registry_file:
        pickle.dump(registry, registry_file, protocol=pickle.HIGHEST_PROTOCOL)
    temp_path.replace(embeddings_path)


def _validate_vector(vector: Any) -> np.ndarray:
    result = np.asarray(vector, dtype=np.float32).reshape(-1)
    expected_size = int(_load_config().get("embedding_size", 512))
    if result.size != expected_size or not np.isfinite(result).all():
        raise ValueError(
            f"Embedding must contain {expected_size} finite values; got {result.size}."
        )
    return result


def _get_embedding(image: Any) -> np.ndarray:
    """Detect one face and return its ArcFace vector."""
    try:
        from deepface import DeepFace
    except ImportError as exc:
        raise ImportError(
            "ArcFace needs DeepFace. Install it with: pip install deepface"
        ) from exc

    config = _load_config()
    representations = DeepFace.represent(
        img_path=image,
        model_name=config.get("model_name", "ArcFace"),
        detector_backend=config.get("detector_backend", "retinaface"),
        enforce_detection=True,
        align=True,
    )
    if len(representations) != 1:
        raise ValueError(
            f"Expected exactly one face in the image; found {len(representations)}."
        )
    return _validate_vector(representations[0]["embedding"])


def register_person(name: str, image: Any) -> int:
    """Register one face image for a person; returns their saved image count."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Person name cannot be empty.")

    vector = _get_embedding(image)
    registry = _load_registry()
    registry.setdefault(clean_name, []).append(vector.tolist())
    _save_registry(registry)
    return len(registry[clean_name])


def registered_names() -> list[str]:
    """Return the names currently present in the local face registry."""
    return sorted(_load_registry())


def recognize_face(image: Any) -> dict[str, Any]:
    """Recognize one face, returning a Streamlit-friendly result dictionary.

    `image` may be an image path or an OpenCV BGR NumPy frame. The reported
    similarity is a score, not a calibrated probability.
    """
    registry = _load_registry()
    if not registry:
        return {
            "name": None,
            "known": False,
            "similarity": 0.0,
            "message": "No people are registered yet.",
        }

    try:
        query = _get_embedding(image)
    except ValueError as exc:
        return {
            "name": None,
            "known": False,
            "similarity": 0.0,
            "message": str(exc),
        }

    config = _load_config()
    threshold = float(config.get("threshold", 0.37))
    query_norm = np.linalg.norm(query)
    if query_norm == 0:
        raise ValueError("ArcFace returned a zero-length embedding.")

    best_name = None
    best_distance = float("inf")
    for name, vectors in registry.items():
        for saved_vector in vectors:
            candidate = _validate_vector(saved_vector)
            denominator = query_norm * np.linalg.norm(candidate)
            if denominator == 0:
                continue
            distance = 1.0 - float(np.dot(query, candidate) / denominator)
            if distance < best_distance:
                best_distance = distance
                best_name = name

    if best_name is None:
        return {
            "name": None,
            "known": False,
            "similarity": 0.0,
            "message": "No valid registered face vectors were found.",
        }

    is_known = best_distance <= threshold
    return {
        "name": best_name if is_known else None,
        "known": is_known,
        "similarity": round(max(0.0, 1.0 - best_distance), 4),
        "distance": round(best_distance, 4),
        "threshold": threshold,
        "message": "Match found." if is_known else "Unknown face.",
    }
