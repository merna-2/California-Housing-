"""Shared data split and preprocessing for the California Housing project.

Run once from the repository root:   python -m src.preprocessing
Use from notebooks / app:            from src.preprocessing import load_data, build_preprocessor
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler,
                                   OneHotEncoder, OrdinalEncoder, StandardScaler)

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

TARGET_REG = "median_house_value"
TARGET_CLF = "price_class"          # 0 = low, 1 = medium, 2 = high
CATEGORICAL = ["ocean_proximity"]
NUMERIC = ["longitude", "latitude", "housing_median_age", "total_rooms",
           "total_bedrooms", "population", "households", "median_income"]
ENGINEERED = ["rooms_per_household", "bedrooms_per_room", "population_per_household"]
FEATURES = NUMERIC + CATEGORICAL    # raw columns the app must receive

# Same folds for everyone
CV_REG = KFold(n_splits=5, shuffle=True, random_state=SEED)
CV_CLF = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def make_split():
    """80/20 split, stratified on income bins. Class limits come from train only."""
    df = pd.read_csv(DATA / "housing.csv")
    income_bin = pd.cut(df["median_income"], [0, 1.5, 3, 4.5, 6, np.inf], labels=False)
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=income_bin)
    low, high = train[TARGET_REG].quantile([1 / 3, 2 / 3])
    for part, name in ((train, "train"), (test, "test")):
        part = part.copy()
        part[TARGET_CLF] = np.digitize(part[TARGET_REG], [low, high], right=True)
        part.to_csv(DATA / f"{name}.csv", index=False)
    print(f"Saved train ({len(train)}) and test ({len(test)}). Class limits: {low:.0f}, {high:.0f}")


def load_data(task="reg"):
    """Return X_train, X_test, y_train, y_test. task = 'reg' or 'clf'."""
    target = TARGET_REG if task == "reg" else TARGET_CLF
    train, test = pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "test.csv")
    return train[FEATURES], test[FEATURES], train[target], test[target]


def add_features(X):
    X = X.copy()
    households = X["households"].replace(0, np.nan)
    X["rooms_per_household"] = X["total_rooms"] / households
    X["bedrooms_per_room"] = X["total_bedrooms"] / X["total_rooms"].replace(0, np.nan)
    X["population_per_household"] = X["population"] / households
    return X


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Clip (never drop) extreme values using limits learned from training data."""

    def __init__(self, method="iqr", factor=1.5, z=3.0):
        self.method = method
        self.factor = factor
        self.z = z

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if self.method == "iqr":
            q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
            spread = self.factor * (q3 - q1)
            self.low_, self.high_ = q1 - spread, q3 + spread
        else:
            mean, std = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
            self.low_, self.high_ = mean - self.z * std, mean + self.z * std
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)


def build_preprocessor(imputer="median", scaler="standard", outliers=None,
                       engineered=True, encoder="onehot"):
    """imputer: median | mean | knn      (E01)
    outliers: None | 'iqr' | 'zscore'    (E02)
    scaler: standard | minmax | None     (E03)
    engineered: True | False             (E04)
    encoder: onehot | ordinal
    """
    columns = NUMERIC + (ENGINEERED if engineered else [])
    steps = []
    if outliers:
        steps.append(("clip", OutlierClipper(method=outliers)))
    if scaler:
        steps.append(("scale", {"standard": StandardScaler, "minmax": MinMaxScaler}[scaler]()))
    steps.append(("impute", KNNImputer() if imputer == "knn" else SimpleImputer(strategy=imputer)))

    if encoder == "onehot":
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    else:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", enc)])

    transform = ColumnTransformer([("num", Pipeline(steps), columns), ("cat", cat, CATEGORICAL)])
    first = FunctionTransformer(add_features) if engineered else "passthrough"
    return Pipeline([("features", first), ("columns", transform)])


if __name__ == "__main__":
    make_split()
