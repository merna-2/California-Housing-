"""Adapters that turn every team member's result file into ONE comparison table per task.

Only numbers that exist in submitted result files are used; nothing is computed or estimated here.
Supported sources (all optional, picked up automatically when the file is present in results/):
  classification.csv      Aya   (team schema)
  advanced.csv            Merna (team schema, regression + classification)
  regression_results.csv  Amina (own schema: model_name, MAE, MSE, RMSE, R2, ... test split only)
  regression.csv          team-schema regression results, if Amina converts them
"""
from __future__ import annotations

import pandas as pd

from .data import result_file
from .registry import CATALOG, best_info

CLF_METRICS = ["accuracy", "precision_macro", "recall_macro", "specificity_macro", "f1_macro", "roc_auc_ovr"]
REG_METRICS = ["mae", "mse", "rmse", "r2"]
METRICS = {"clf": CLF_METRICS, "reg": REG_METRICS}
PRIMARY = {"clf": ("f1_macro", True), "reg": ("rmse", False)}      # metric, higher_is_better
PRETTY = {"accuracy": "Accuracy", "precision_macro": "Precision (macro)", "recall_macro": "Recall (macro)",
          "specificity_macro": "Specificity (macro)", "f1_macro": "F1 (macro)", "roc_auc_ovr": "ROC-AUC (OvR)",
          "mae": "MAE ($)", "mse": "MSE", "rmse": "RMSE ($)", "r2": "R²",
          "train_time": "Train time (s)", "infer_time": "Inference time (s)", "size_kb": "Size (KB)"}

_KEY_BY_RESULT_NAME = {(task, rn): k for (task, k), (_, _, rn) in CATALOG.items()}


def _key(task: str, result_name: str) -> str:
    return _KEY_BY_RESULT_NAME.get((task, result_name), result_name)


def _label(task: str, key: str) -> tuple[str, str]:
    label, owner, _ = CATALOG.get((task, key), (key, "unknown", key))
    return label, owner


def _team_schema(df: pd.DataFrame, task: str, source: str) -> list[dict]:
    """Rows of a team-schema file: final test results of the E06 'tuned' (or 'default') models."""
    rows = []
    t = df[(df["task"] == task) & (df["split"] == "test") & df["experiment"].isin(["E06", "final"])]
    for (model, setting), g in t.groupby(["model", "setting"]):
        setting = str(setting)
        version = "tuned" if setting.startswith("tuned") else "default"
        key = _key(task, model)
        label, owner = _label(task, key)
        m = g.drop_duplicates("metric").set_index("metric")["value"]
        row = {"model_key": key, "Model": label, "Owner": owner, "Version": version, "Source": source}
        row.update({k: float(m[k]) for k in METRICS[task] if k in m})
        first = g.iloc[0]
        for c in ("train_time", "infer_time", "size_kb"):
            row[c] = float(first[c]) if pd.notna(first[c]) else None
        # cross-validation score of the same model/setting (used by the team to choose models)
        main = PRIMARY[task][0]
        cv = df[(df["task"] == task) & (df["model"] == model) & (df["experiment"] == "E06")
                & (df["metric"] == main) & df["split"].astype(str).str.startswith("cv")
                & (df["setting"].astype(str).str.startswith("tuned") == (version == "tuned"))]
        row["cv_" + main] = float(cv["value"].iloc[0]) if len(cv) else None
        rows.append(row)
    return rows


def _amina(df: pd.DataFrame) -> list[dict]:
    rows = []
    for _, r in df.iterrows():
        name = str(r["model_name"])
        key = name
        label, owner = _label("reg", key)
        rows.append({"model_key": key, "Model": label, "Owner": owner,
                     "Version": "tuned" if name.endswith("_tuned") else "default", "Source": "regression_results.csv",
                     "mae": r["MAE"], "mse": r["MSE"], "rmse": r["RMSE"], "r2": r["R2"],
                     "train_time": r.get("training_time"), "infer_time": r.get("inference_time"),
                     "size_kb": float(r["model_size_mb"]) * 1024 if "model_size_mb" in r else None,
                     "cv_rmse": None})
    return rows


def task_table(task: str) -> pd.DataFrame:
    """Unified test-set comparison for 'reg' or 'clf' (empty frame if nothing was delivered yet)."""
    rows: list[dict] = []
    if task == "clf":
        df = result_file("classification.csv")
        if df is not None:
            rows += _team_schema(df, "clf", "classification.csv")
    if task == "reg":
        df = result_file("regression.csv")
        if df is not None and {"task", "model", "split", "metric", "value"} <= set(df.columns):
            rows += _team_schema(df, "reg", "regression.csv")
        elif (a := result_file("regression_results.csv")) is not None:
            rows += _amina(a)
    adv = result_file("advanced.csv")
    if adv is not None:
        rows += _team_schema(adv, task, "advanced.csv")
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    if (b := best_info(task)) is not None:
        table["Selected"] = (table["model_key"] == b["key"]) & (table["Version"] == "tuned")
    else:
        table["Selected"] = False
    metric, higher = PRIMARY[task]
    return table.sort_values(metric, ascending=not higher).reset_index(drop=True)


def clustering_tables() -> dict[str, pd.DataFrame]:
    """Ethar's clustering.csv split into the views the page needs."""
    df = result_file("clustering.csv")
    if df is None:
        return {}
    out = {"raw": df}
    out["k_selection"] = _k_selection(df)
    out["final"] = df[df["experiment"] == "final"].drop_duplicates("metric")[["model", "setting", "metric", "value"]]
    e09 = df[df["experiment"] == "E09_same_sample"]
    out["e09"] = e09.pivot_table(index="model", columns="metric", values="value", aggfunc="first").reset_index()
    return out


def _k_selection(df: pd.DataFrame) -> pd.DataFrame:
    k = df[df["experiment"] == "k_selection"].copy()
    parts = k["setting"].str.extract(r"outliers=(?P<outliers>[^;]+);k=(?P<k>\d+)")
    k = pd.concat([k, parts], axis=1)
    k["k"] = k["k"].astype(int)
    return k.pivot_table(index=["outliers", "k"], columns="metric", values="value", aggfunc="first").reset_index()
