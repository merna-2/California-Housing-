"""Model registry: discovers saved pipelines in models/ and keeps the model-loading interface in one place.

Adding a model never needs a code change: drop `<task>_<name>.joblib` into models/ (task = reg | clf | cluster)
and it is listed automatically. Known models get a readable label and owner from CATALOG; files that are
still undelivered are listed in EXPECTED so the app can show what is pending (never faked).
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import joblib
import streamlit as st

from .paths import MODELS, RESULTS, ROOT, TEMP_MODELS

TASK_NAMES = {"reg": "Regression", "clf": "Classification", "cluster": "Clustering"}

# (task, key) -> label, owner, name used in the results CSVs
CATALOG = {
    ("clf", "logreg"): ("Logistic Regression", "Aya Hassan", "LogisticRegression"),
    ("clf", "decision_tree"): ("Decision Tree", "Aya Hassan", "DecisionTree"),
    ("clf", "adaboost"): ("AdaBoost", "Aya Hassan", "AdaBoost"),
    ("clf", "rf"): ("Random Forest", "Merna Karam", "rf"),
    ("clf", "xgboost"): ("XGBoost", "Merna Karam", "xgboost"),
    ("reg", "linear_regression"): ("Linear Regression", "Amina Mohamed", "linear_regression"),
    ("reg", "decision_tree"): ("Decision Tree (default)", "Amina Mohamed", "decision_tree"),
    ("reg", "decision_tree_tuned"): ("Decision Tree (tuned)", "Amina Mohamed", "decision_tree_tuned"),
    ("reg", "adaboost"): ("AdaBoost (default)", "Amina Mohamed", "adaboost"),
    ("reg", "adaboost_tuned"): ("AdaBoost (tuned)", "Amina Mohamed", "adaboost_tuned"),
    ("reg", "rf"): ("Random Forest", "Merna Karam", "rf"),
    ("reg", "xgboost"): ("XGBoost", "Merna Karam", "xgboost"),
    ("cluster", "kmeans"): ("K-Means++ (k=4)", "Ethar Mohsen", "kmeans++"),
    ("reg", "temp_linear"): ("Linear Regression (TEMPORARY baseline)", "Nada Mohamed (placeholder)", "temp"),
}

# Files promised by the team plan / agreed hand-over that have not been integrated yet.
EXPECTED = [
    ("reg", "linear_regression", "Amina Mohamed"), ("reg", "decision_tree", "Amina Mohamed"),
    ("reg", "decision_tree_tuned", "Amina Mohamed"), ("reg", "adaboost", "Amina Mohamed"),
    ("reg", "adaboost_tuned", "Amina Mohamed"),
    ("reg", "rf", "Merna Karam"), ("reg", "xgboost", "Merna Karam"),
    ("clf", "rf", "Merna Karam"), ("clf", "xgboost", "Merna Karam"),
]


@dataclass(frozen=True)
class ModelSpec:
    task: str
    key: str
    label: str
    owner: str
    status: str            # "final" or "temporary"
    path: Path
    results_name: str

    @property
    def uid(self) -> str:
        return f"{self.task}:{self.key}"

    @property
    def display(self) -> str:
        return f"{self.label} [{self.owner}]" if self.status == "final" else f"{self.label}"


def _spec(path: Path, status: str) -> ModelSpec | None:
    task, _, key = path.stem.partition("_")
    if task not in TASK_NAMES or not key:
        return None
    if status == "temporary" and key.startswith("temp_") is False:
        key = f"temp_{key}"
    label, owner, rname = CATALOG.get((task, key), (key.replace("_", " ").title(), "unknown owner", key))
    return ModelSpec(task, key, label, owner, status, path, rname)


def discover() -> list[ModelSpec]:
    """All saved models found on disk (final ones in models/, placeholders in models/temp/)."""
    specs = []
    for path in sorted(MODELS.glob("*.joblib")):
        s = _spec(path, "final")
        if s:
            specs.append(s)
    for path in sorted(TEMP_MODELS.glob("*.joblib")):
        s = _spec(path, "temporary")
        if s:
            specs.append(s)
    return specs


def list_models(task: str) -> list[ModelSpec]:
    """Models offered to the user for a task. Temporary placeholders appear only while no final model exists."""
    found = [s for s in discover() if s.task == task]
    final = [s for s in found if s.status == "final"]
    return final if final else found


def get_model(task: str, key: str) -> ModelSpec | None:
    return next((s for s in discover() if s.task == task and s.key == key), None)


def pending_models() -> list[dict]:
    have = {(s.task, s.key) for s in discover() if s.status == "final"}
    return [{"task": TASK_NAMES[t], "model": CATALOG[(t, k)][0], "owner": o, "file": f"models/{t}_{k}.joblib"}
            for t, k, o in EXPECTED if (t, k) not in have]


def read_best_json() -> dict:
    """models/best.json is READ ONLY here. The app never runs select_best.py (a one-time team script)."""
    p = MODELS / "best.json"
    if p.exists():
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError:
            return {}
    return {}


def best_info(task: str) -> dict | None:
    """Selected best model of a task, with the source of that choice."""
    best = read_best_json().get(task)
    if best and get_model(task, best["model"]):
        return {"key": best["model"], "source": "models/best.json (Merna, selected by CV)",
                "metric": best.get("metric"), "value": best.get("value")}
    if task == "clf":
        p = RESULTS / "classification_best.json"
        if p.exists():
            info = json.loads(p.read_text())
            key = info["best_file"].replace("clf_", "").replace(".joblib", "")
            if get_model("clf", key):
                return {"key": key, "source": "results/classification_best.json (Aya, selected by CV)",
                        "metric": "cv_f1_macro", "value": info["models"][info["best_model"]]["cv_f1_macro"]}
    return None


def default_key(task: str) -> str | None:
    info = best_info(task)
    if info:
        return info["key"]
    models = list_models(task)
    return models[0].key if models else None


@st.cache_resource(show_spinner="Loading saved model…")
def _load(path: str, mtime: float):
    """Load a saved pipeline. Returns (pipeline | None, error | None, version_warnings)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model = joblib.load(path)
        except Exception as exc:  # noqa: BLE001 - shown to the user, never crashes the page
            return None, f"{type(exc).__name__}: {exc}", []
    notes = sorted({str(w.message).split(" when using")[0] for w in caught
                    if "version" in str(w.message).lower()})
    return model, None, notes


def load_pipeline(spec: ModelSpec):
    return _load(str(spec.path), spec.path.stat().st_mtime)
