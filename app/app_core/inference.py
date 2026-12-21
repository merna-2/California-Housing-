"""Prediction wrappers. Saved models are complete pipelines (preprocessing + estimator): they receive the RAW
validated columns and must never be fed already-transformed data (that would preprocess twice)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .registry import ModelSpec, load_pipeline

LABELS = {0: "low", 1: "medium", 2: "high"}


class ModelUnavailable(RuntimeError):
    pass


def _model(spec: ModelSpec):
    model, error, _ = load_pipeline(spec)
    if model is None:
        raise ModelUnavailable(f"{spec.label} could not be loaded: {error}")
    return model


def predict_regression(spec: ModelSpec, X: pd.DataFrame) -> pd.DataFrame:
    pred = _model(spec).predict(X)
    return pd.DataFrame({"predicted_price": np.round(np.asarray(pred, dtype=float), 0)}, index=X.index)


def predict_classification(spec: ModelSpec, X: pd.DataFrame) -> pd.DataFrame:
    model = _model(spec)
    if not hasattr(model, "predict_proba"):
        raise ModelUnavailable(f"{spec.label} has no predict_proba.")
    proba = np.asarray(model.predict_proba(X), dtype=float)
    classes = [int(c) for c in model.classes_]
    out = pd.DataFrame(index=X.index)
    out["price_class"] = [LABELS[classes[i]] for i in proba.argmax(axis=1)]   # label always matches the probabilities
    for j, c in enumerate(classes):
        out[f"prob_{LABELS[c]}"] = np.round(proba[:, j], 4)
    return out


def predict_cluster(spec: ModelSpec, X: pd.DataFrame, names: dict[int, str] | None = None) -> pd.DataFrame:
    model = _model(spec)
    labels = np.asarray(model.predict(X), dtype=int)
    out = pd.DataFrame({"cluster": labels}, index=X.index)
    out["cluster_name"] = [(names or {}).get(int(c), f"Cluster {c}") for c in labels]
    return out
