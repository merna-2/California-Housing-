"""Helpers for the application: load saved models, validate raw input, predict.

Usage from the repository root (or add the root to sys.path first):
    from src.serving import load_model, validate_input, predict
    clean, errors, warnings = validate_input(df)
    if not errors: result = predict('clf', clean)      # uses models/best.json
Models are complete pipelines (feature engineering + preprocessing + model), so they take
RAW columns and need no retraining.
"""
import json

import numpy as np
import pandas as pd
import joblib

from src.preprocessing import FEATURES, NUMERIC, ROOT

CATEGORIES = ["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"]
LABELS = {0: "low", 1: "medium", 2: "high"}
REQUIRED = ["latitude", "longitude", "median_income", "households", "population"]  # prediction is unreliable without these
LIMITS = {"latitude": (32, 42.5), "longitude": (-125, -114), "housing_median_age": (0, 100),
          "median_income": (0, 20), "total_rooms": (1, 100000), "total_bedrooms": (0, 20000),
          "population": (1, 50000), "households": (1, 15000)}


def available_models(task):
    """Names of the saved models for a task, e.g. ['rf', 'xgboost']."""
    return sorted(p.stem.split("_", 1)[1] for p in (ROOT / "models").glob(f"{task}_*.joblib"))


def best_model_name(task):
    best = json.loads((ROOT / "models" / "best.json").read_text())
    return best[task]["model"]


def load_model(task, name=None):
    name = name or best_model_name(task)
    return joblib.load(ROOT / "models" / f"{task}_{name}.joblib")


def validate_input(df):
    """Return (clean_df, errors, warnings). clean_df has exactly the raw FEATURES, in the right order."""
    errors, warnings = [], []
    if df is None or len(df) == 0:
        return None, ["The input has no rows."], warnings
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    for col in FEATURES:
        if col not in df.columns:
            if col in REQUIRED:
                errors.append(f"Missing required column: {col}")
            else:
                warnings.append(f"Column '{col}' is missing; it will be estimated by the model.")
                df[col] = np.nan if col != "ocean_proximity" else None
    if errors:
        return None, errors, warnings
    df = df[FEATURES]                      # drops extra columns and fixes the order
    for col in NUMERIC:
        converted = pd.to_numeric(df[col], errors="coerce")
        bad = converted.isna() & df[col].notna()
        if bad.any():
            errors.append(f"'{col}' must be numeric; invalid values in rows {list(df.index[bad][:5])}")
        df[col] = converted
        low, high = LIMITS[col]
        outside = df[col].notna() & ((df[col] < low) | (df[col] > high))
        if outside.any():
            warnings.append(f"'{col}': {int(outside.sum())} value(s) outside the usual range {low} to {high}.")
        if col != "longitude" and (df[col] < 0).any():   # longitude is negative in California
            errors.append(f"'{col}' cannot be negative (rows {list(df.index[df[col] < 0][:5])}).")
    for col in REQUIRED:
        if df[col].isna().any():
            errors.append(f"'{col}' has empty values in rows {list(df.index[df[col].isna()][:5])}; it is required.")
    missing = int(df[NUMERIC].isna().sum().sum())
    if missing:
        warnings.append(f"{missing} empty value(s) will be filled with typical values (median).")
    unknown = ~df["ocean_proximity"].isin(CATEGORIES) & df["ocean_proximity"].notna()
    if unknown.any():
        warnings.append(f"{int(unknown.sum())} row(s) have an unknown ocean_proximity "
                        f"({sorted(set(df.loc[unknown, 'ocean_proximity'].astype(str)))[:3]}); treated as no known area.")
    return (None if errors else df), errors, warnings


def predict(task, df, name=None):
    """df: validated raw input. Returns a DataFrame with the prediction columns."""
    model = load_model(task, name)
    if task == "reg":
        return pd.DataFrame({"predicted_price": np.round(model.predict(df), 0)}, index=df.index)
    proba = model.predict_proba(df)
    out = pd.DataFrame({"price_class": [LABELS[int(i)] for i in model.predict(df)]}, index=df.index)
    for i, label in LABELS.items():
        out[f"prob_{label}"] = np.round(proba[:, i].astype(float), 4)
    return out
