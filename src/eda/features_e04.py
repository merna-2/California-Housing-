"""E04: feature engineering and feature selection (Nayera Maged).

Questions answered (all on 5-fold CV of the training split; the test split is touched once,
at the end, only for the settings CV picked):
  1. Do the three engineered ratios help?   build_preprocessor(engineered=False) vs (engineered=True)
  2. Do new candidate features help more?   + distance to the five largest cities, + log of skewed counts
  3. Which features matter, and can we drop some?
       ranking by Spearman correlation, mutual information and permutation importance,
       then SelectKBest inside the pipeline (fit per fold, so no leakage) for k = 3 ... all.

Run from the repo root:   python -m src.features_e04
Writes results/features.csv (team schema), results/feature_ranking.csv,
results/feature_selection_curve.csv.
"""
import io
import pickle
import time
import warnings
from functools import partial

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, mutual_info_classif, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, r2_score,
                             roc_auc_score, root_mean_squared_error)
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.preprocessing import (CATEGORICAL, CV_CLF, CV_REG, ENGINEERED, NUMERIC, ROOT, SEED,
                               add_features, build_preprocessor, load_data)

warnings.filterwarnings("ignore", category=FutureWarning)
RESULTS = ROOT / "results"
N_JOBS = 5           # one process per fold; keeps the laptop below full CPU load

CITIES = {"la": (34.05, -118.24), "sf": (37.77, -122.42), "sd": (32.72, -117.16),
          "sj": (37.34, -121.89), "sac": (38.58, -121.49)}
GEO = [f"dist_{c}_km" for c in CITIES] + ["dist_nearest_city_km"]
SKEWED = ["total_rooms", "total_bedrooms", "population", "households"] + ENGINEERED


# ---------------------------------------------------------------- candidate features
def add_geo(X):
    """Great-circle distance (km) from each district to the five largest Californian cities.

    Row-level only (uses the district's own latitude/longitude), so it cannot leak."""
    X = X.copy()
    lat, lon = np.radians(X["latitude"]), np.radians(X["longitude"])
    for name, (clat, clon) in CITIES.items():
        clat, clon = np.radians(clat), np.radians(clon)
        a = np.sin((lat - clat) / 2) ** 2 + np.cos(lat) * np.cos(clat) * np.sin((lon - clon) / 2) ** 2
        X[f"dist_{name}_km"] = 6371 * 2 * np.arcsin(np.sqrt(a))
    X["dist_nearest_city_km"] = X[[f"dist_{c}_km" for c in CITIES]].min(axis=1)
    return X


def _engineer_all(X):
    return add_geo(add_features(X))


def _log_columns(A, cols):
    """log(1 + x) on the given column positions (counts and ratios are right-skewed)."""
    A = np.array(A, dtype=float)
    A[:, cols] = np.log1p(np.clip(A[:, cols], 0, None))
    return A


def build_extended(geo=True, log=False):
    """Same steps as build_preprocessor() (standard scaling, median imputing, one-hot),
    plus the candidate features. Kept separate so the shared file stays unchanged."""
    numeric = NUMERIC + ENGINEERED + (GEO if geo else [])
    num_steps = []
    if log:
        cols = [numeric.index(c) for c in SKEWED]
        num_steps.append(("log", FunctionTransformer(_log_columns, kw_args={"cols": cols},
                                                    feature_names_out="one-to-one")))
    num_steps += [("scale", StandardScaler()), ("impute", SimpleImputer(strategy="median"))]
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    cols = ColumnTransformer([("num", Pipeline(num_steps), numeric), ("cat", cat, CATEGORICAL)])
    return Pipeline([("features", FunctionTransformer(_engineer_all)), ("columns", cols)])


SETTINGS = {
    "original (8 numeric + 1 categorical)": lambda: build_preprocessor(engineered=False),
    "engineered=True (+3 ratios)": lambda: build_preprocessor(engineered=True),
    "+3 ratios + city distances": lambda: build_extended(geo=True),
    "+3 ratios + city distances + log counts": lambda: build_extended(geo=True, log=True),
}


def feature_names(setting):
    """Column names after the preprocessor of a setting (numeric first, then one-hot)."""
    X = load_data("reg")[0]
    return list(SETTINGS[setting]().fit(X).named_steps["columns"].get_feature_names_out())


# ---------------------------------------------------------------- models and scoring
MODELS = {
    "reg": {"LinearRegression": lambda: LinearRegression(),
            "DecisionTree": lambda: DecisionTreeRegressor(max_depth=10, min_samples_leaf=20,
                                                          random_state=SEED)},
    "clf": {"LogisticRegression": lambda: LogisticRegression(max_iter=3000),
            "DecisionTree": lambda: DecisionTreeClassifier(max_depth=10, min_samples_leaf=20,
                                                           random_state=SEED)},
}
SCORING = {"reg": {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error",
                   "r2": "r2"},
           "clf": {"accuracy": "accuracy", "f1_macro": "f1_macro", "roc_auc_ovr": "roc_auc_ovr"}}
MAIN_METRIC = {"reg": "rmse", "clf": "f1_macro"}


def _size_kb(model):
    buf = io.BytesIO()
    pickle.dump(model, buf)
    return round(buf.tell() / 1024, 1)


def _cv_rows(task, model_name, setting, pipe, X, y, experiment="E04"):
    cv = CV_REG if task == "reg" else CV_CLF
    out = cross_validate(pipe, X, y, cv=cv, scoring=SCORING[task], n_jobs=N_JOBS)
    size = _size_kb(pipe.fit(X, y))
    rows = []
    for metric in SCORING[task]:
        vals = out[f"test_{metric}"]
        vals = -vals if metric in ("rmse", "mae") else vals
        for stat, value in (("", vals.mean()), ("_std", vals.std())):
            rows.append({"task": task, "model": model_name, "experiment": experiment,
                         "setting": setting, "split": "cv5_train", "metric": metric + stat,
                         "value": round(float(value), 4),
                         "train_time": round(float(out["fit_time"].mean()), 4),
                         "infer_time": round(float(out["score_time"].mean()), 4),
                         "size_kb": size})
    return rows


def _test_rows(task, model_name, setting, pipe, X, y, X_test, y_test):
    t0 = time.perf_counter()
    pipe.fit(X, y)
    train_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = pipe.predict(X_test)
    infer_time = time.perf_counter() - t0
    if task == "reg":
        scores = {"rmse": root_mean_squared_error(y_test, pred),
                  "mae": mean_absolute_error(y_test, pred), "r2": r2_score(y_test, pred)}
    else:
        scores = {"accuracy": accuracy_score(y_test, pred),
                  "f1_macro": f1_score(y_test, pred, average="macro"),
                  "roc_auc_ovr": roc_auc_score(y_test, pipe.predict_proba(X_test),
                                               multi_class="ovr")}
    return [{"task": task, "model": model_name, "experiment": "E04", "setting": setting,
             "split": "test", "metric": m, "value": round(float(v), 4),
             "train_time": round(train_time, 4), "infer_time": round(infer_time, 4),
             "size_kb": _size_kb(pipe)} for m, v in scores.items()]


# ---------------------------------------------------------------- 1 + 2: feature sets
def run_feature_sets():
    rows = []
    for task in ("reg", "clf"):
        X, _, y, _ = load_data(task)
        for model_name, make_model in MODELS[task].items():
            for setting, make_prep in SETTINGS.items():
                pipe = Pipeline([("prep", make_prep()), ("model", make_model())])
                rows += _cv_rows(task, model_name, setting, pipe, X, y)
                print(f"  {task} {model_name:18s} {setting}", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3: ranking
def feature_ranking():
    """Three views of feature importance on the training split, one row per feature
    (original, engineered ratios, city distances, and ocean_proximity as one feature).

    spearman_r: rank correlation with the house value (numeric features only).
    mutual_info: mutual information with the house value (catches non-linear links).
    permutation_rmse_increase_usd: how much a Random Forest's RMSE on the held-out fold
    rises when the feature is shuffled, averaged over the 5 CV folds. The forest never
    sees the fold it is scored on, so this measures real predictive use, not memorising."""
    X, _, y, _ = load_data("reg")
    numeric = NUMERIC + ENGINEERED + GEO
    names = numeric + CATEGORICAL
    E = _engineer_all(X)[names]
    spearman = E[numeric].corrwith(y, method="spearman")
    M = E[numeric].fillna(E[numeric].median()).assign(
        ocean_proximity=E["ocean_proximity"].astype("category").cat.codes)
    mi = mutual_info_regression(M, y, random_state=SEED,
                                discrete_features=[False] * len(numeric) + [True])

    perm = np.zeros(len(names))
    for tr, va in CV_REG.split(E):
        cols = ColumnTransformer([("num", SimpleImputer(strategy="median"), numeric),
                                  ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
        rf = Pipeline([("cols", cols), ("rf", RandomForestRegressor(
            n_estimators=150, min_samples_leaf=3, n_jobs=8, random_state=SEED))])
        rf.fit(E.iloc[tr], y.iloc[tr])
        r = permutation_importance(rf, E.iloc[va], y.iloc[va], n_repeats=5, random_state=SEED,
                                   scoring="neg_root_mean_squared_error", n_jobs=1)
        perm += r.importances_mean / CV_REG.get_n_splits()
    table = pd.DataFrame({"feature": names, "spearman_r": spearman.reindex(names).values,
                          "mutual_info": mi, "permutation_rmse_increase_usd": perm})
    table["group"] = table["feature"].map(
        lambda f: "engineered ratio" if f in ENGINEERED else "city distance" if f in GEO
        else "categorical" if f in CATEGORICAL else "original")
    table["rank_permutation"] = table["permutation_rmse_increase_usd"].rank(ascending=False).astype(int)
    return table.sort_values("rank_permutation").round(4).reset_index(drop=True)


# ---------------------------------------------------------------- 3: selection curve
def selection_curve(setting="+3 ratios + city distances", ks=None):
    """CV score when only the k best features are kept. SelectKBest (mutual information)
    sits inside the pipeline, so the choice of features is redone on every training fold."""
    n = len(feature_names(setting))
    ks = ks or [3, 5, 7, 9, 11, 13, 15, n]
    rows = []
    for task in ("reg", "clf"):
        X, _, y, _ = load_data(task)
        score = mutual_info_regression if task == "reg" else mutual_info_classif
        for model_name, make_model in MODELS[task].items():
            for k in ks:
                select = SelectKBest(partial(score, random_state=SEED), k=min(k, n))
                pipe = Pipeline([("prep", SETTINGS[setting]()), ("select", select),
                                 ("model", make_model())])
                part = _cv_rows(task, model_name, f"top-{k} of {n} (mutual info)", pipe, X, y)
                for r in part:
                    r["k"] = k
                rows += part
                print(f"  select {task} {model_name:18s} k={k}", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- final test check
def best_settings(sets):
    """Setting with the best CV main metric for each task and model."""
    picks = {}
    for (task, model), g in sets.groupby(["task", "model"]):
        g = g[g["metric"] == MAIN_METRIC[task]]
        best = g.loc[g["value"].idxmin() if task == "reg" else g["value"].idxmax(), "setting"]
        picks[(task, model)] = best
    return picks


def run_test(picks):
    rows = []
    for (task, model_name), setting in picks.items():
        X, X_test, y, y_test = load_data(task)
        for s in dict.fromkeys(["original (8 numeric + 1 categorical)", setting]):
            pipe = Pipeline([("prep", SETTINGS[s]()), ("model", MODELS[task][model_name]())])
            rows += _test_rows(task, model_name, s, pipe, X, y, X_test, y_test)
    return pd.DataFrame(rows)


def main():
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    print("E04 feature sets (CV)")
    sets = run_feature_sets()
    print("Feature ranking")
    ranking = feature_ranking()
    ranking.to_csv(RESULTS / "feature_ranking.csv", index=False)
    print("Selection curve")
    curve = selection_curve()
    curve.to_csv(RESULTS / "feature_selection_curve.csv", index=False)
    print("Test check for the CV-picked settings")
    test = run_test(best_settings(sets))
    cols = ["task", "model", "experiment", "setting", "split", "metric", "value",
            "train_time", "infer_time", "size_kb"]
    pd.concat([sets, curve[cols], test])[cols].to_csv(RESULTS / "features.csv", index=False)
    print(f"Saved results/features.csv in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
