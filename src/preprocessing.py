"""
Shared preprocessing interface for the California Housing team project.
Raw columns are retained in this order. Target: median_house_value.
"""
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import KFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TARGET = "median_house_value"
RAW_INPUT_FEATURES = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
    "ocean_proximity",
]
NUMERIC_FEATURES = RAW_INPUT_FEATURES[:-1]
CATEGORICAL_FEATURES = ["ocean_proximity"]
RANDOM_STATE = 42
N_SPLITS = 5

CV_REG = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
CV_CLF = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

def load_data(task="reg", data_dir=None):
    """
    Load the shared train/test CSV files.

    Expected CSVs: train.csv and test.csv, each containing all raw input
    features and median_house_value. `task='reg'` returns the numeric target.
    `task='clf'` maps target to 3 roughly balanced classes using TRAIN target
    tertiles only: inexpensive=0, middle=1, expensive=2. Test labels use the
    same train-derived cut points.
    Returns X_train, X_test, y_train, y_test.
    """
    task = str(task).lower()
    if task not in {"reg", "clf"}:
        raise ValueError("task must be 'reg' or 'clf'")
    directory = Path(data_dir) if data_dir is not None else DATA_DIR
    train_path, test_path = directory / "train.csv", directory / "test.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Missing {train_path} or {test_path}. First place housing.csv in data/ "
            "and run `python -m src.preprocessing` to create the shared split."
        )
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    required = RAW_INPUT_FEATURES + [TARGET]
    for name, frame in (("train.csv", train_df), ("test.csv", test_df)):
        missing = [c for c in required if c not in frame.columns]
        if missing:
            raise ValueError(f"{name} is missing required columns: {missing}")
    X_train = train_df[RAW_INPUT_FEATURES].copy()
    X_test = test_df[RAW_INPUT_FEATURES].copy()
    y_train = train_df[TARGET].copy()
    y_test = test_df[TARGET].copy()
    if task == "clf":
        cut1, cut2 = y_train.quantile([1/3, 2/3]).to_numpy()
        if cut1 >= cut2:
            raise ValueError("Cannot form 3 classification classes from train target quantiles.")
        y_train = pd.cut(y_train, bins=[-np.inf, cut1, cut2, np.inf], labels=[0, 1, 2]).astype(int)
        y_test = pd.cut(y_test, bins=[-np.inf, cut1, cut2, np.inf], labels=[0, 1, 2]).astype(int)
    return X_train, X_test, y_train, y_test

def build_preprocessor():
    """
    Return an unfitted transformer for raw feature input.
    Numeric: median imputation then StandardScaler.
    Categorical: most-frequent imputation then OneHotEncoder(handle_unknown='ignore').
    Fit this only inside training folds or fit it as part of a full model Pipeline.
    """
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ], remainder="drop")


if __name__ == "__main__":
    from src.make_split import main
    main()
