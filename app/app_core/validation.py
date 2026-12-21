"""Input validation for raw district records (manual entry and CSV upload).

Contract follows MODELS_README.md: `validate_input(df) -> (clean_df | None, errors, warnings)`.
  errors   -> prediction is blocked and the message is shown to the user
  warnings -> prediction continues (missing values are imputed by the saved pipeline)
`clean_df` has exactly the nine raw columns, in the right order; extra columns are dropped.
The saved pipelines do the imputing/scaling/encoding themselves, so nothing is preprocessed here.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.preprocessing import FEATURES, NUMERIC

CATEGORIES = ["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"]
REQUIRED = ["latitude", "longitude", "median_income", "households", "population"]
LIMITS = {"latitude": (32, 42.5), "longitude": (-125, -114), "housing_median_age": (0, 100),
          "median_income": (0, 20), "total_rooms": (1, 100000), "total_bedrooms": (0, 20000),
          "population": (1, 50000), "households": (1, 15000)}
MAX_ROWS = 200_000


def validate_input(df: pd.DataFrame | None, line_numbers: bool = True):
    """line_numbers=False hides CSV line references (used for the single-record form)."""
    errors: list[str] = []
    warnings: list[str] = []
    if df is None or len(df) == 0:
        return None, ["The input has no rows."], warnings
    if len(df) > MAX_ROWS:
        return None, [f"The file has {len(df):,} rows; the limit is {MAX_ROWS:,}."], warnings
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    dupes = sorted({c for c in df.columns if list(df.columns).count(c) > 1})
    if dupes:
        return None, [f"Duplicate column name(s): {', '.join(dupes)}."], warnings

    for col in list(df.columns):                      # pandas renames repeated headers to name.1, name.2 ...
        m = re.fullmatch(r"(.+)\.\d+", col)
        if m and m.group(1) in df.columns and m.group(1) in FEATURES:
            warnings.append(f"Column '{col}' looks like a repeated '{m.group(1)}' column; only the first one is used.")
    for col in FEATURES:
        if col not in df.columns:
            if col in REQUIRED:
                errors.append(f"Missing required column: {col}")
            else:
                warnings.append(f"Column '{col}' is missing; the model will estimate it.")
                df[col] = np.nan if col != "ocean_proximity" else None
    if errors:
        return None, errors, warnings

    df = df[FEATURES]                                   # drops extra columns, fixes the order
    for col in NUMERIC:
        converted = pd.to_numeric(df[col], errors="coerce")
        bad = converted.isna() & df[col].notna() & (df[col].astype(str).str.strip() != "")
        infinite = np.isinf(converted)
        if bad.any():
            errors.append(f"'{col}' must be numeric; invalid values{_where(df, bad, line_numbers)}")
        if infinite.any():
            errors.append(f"'{col}' contains infinite values{_where(df, infinite, line_numbers)}")
            converted = converted.mask(infinite)
        df[col] = converted
        low, high = LIMITS[col]
        outside = df[col].notna() & ((df[col] < low) | (df[col] > high))
        if outside.any():
            warnings.append(f"'{col}': {int(outside.sum())} value(s) outside the usual range {low} to {high}.")
        if col != "longitude" and (df[col] < 0).any():  # longitude is negative in California
            errors.append(f"'{col}' cannot be negative{_where(df, df[col] < 0, line_numbers)}.")
    for col in REQUIRED:
        if df[col].isna().any() and not any(col in e for e in errors if "numeric" in e):
            errors.append(f"'{col}' has empty values{_where(df, df[col].isna(), line_numbers)}; it is required.")
    missing = int(df[NUMERIC].isna().sum().sum())
    if missing and not errors:
        warnings.append(f"{missing} empty value(s) will be filled with typical (median) values.")
    cat = df["ocean_proximity"]
    unknown = cat.notna() & ~cat.astype(str).str.strip().isin(CATEGORIES)
    if unknown.any():
        examples = sorted(set(cat[unknown].astype(str)))[:3]
        warnings.append(f"{int(unknown.sum())} row(s) have an unknown ocean_proximity {examples}; "
                        f"it is treated as 'no known area'. Valid values: {', '.join(CATEGORIES)}.")
    df["ocean_proximity"] = cat.where(cat.isna(), cat.astype(str).str.strip())
    return (None if errors else df), errors, warnings


def _where(df: pd.DataFrame, mask, show: bool) -> str:
    return f" on CSV line(s) {_rows(df, mask)}" if show else ""


def _rows(df: pd.DataFrame, mask) -> list:
    return [int(i) + 2 if isinstance(i, (int, np.integer)) else i for i in df.index[mask][:5]]  # +2: header line + 1-based line numbers (CSV line numbers, as in a spreadsheet)
