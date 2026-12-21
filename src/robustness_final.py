"""Robustness of the FINAL saved models under perturbed TEST data (training stays clean, no retraining).

Run from the repository root:   python -m src.robustness_final
Output: results/robustness_final.csv

Protocol: the models listed in models/best.json are loaded; only the test split is perturbed
(missing values, Gaussian noise, extreme values) at three severity levels; severity 0 is the clean reference.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_squared_error

from src.preprocessing import NUMERIC, ROOT
from src.serving import load_model

SEED = 42
LEVELS = [0.0, 0.10, 0.20, 0.30]               # 0.0 = clean reference


def perturb(X, kind, level):
    X = X.copy()
    rng = np.random.default_rng(SEED)
    if level == 0:
        return X
    if kind == "missing":                       # blank out `level` of the values in every numeric column
        for c in NUMERIC:
            X.loc[rng.random(len(X)) < level, c] = np.nan
    elif kind == "noise":                       # Gaussian noise with std = level x column std
        for c in NUMERIC:
            X[c] = X[c] + rng.normal(0, level * X[c].std(), len(X))
    elif kind == "extreme":                     # level/10 of the rows get median_income x 5
        idx = rng.random(len(X)) < level / 10
        X.loc[idx, "median_income"] *= 5
    return X


def main():
    test = pd.read_csv(ROOT / "data" / "test.csv")
    X = test.drop(columns=["median_house_value", "price_class"])
    y_reg, y_clf = test["median_house_value"], test["price_class"]
    reg, clf = load_model("reg"), load_model("clf")      # best models from best.json
    rows = []
    for kind in ["missing", "noise", "extreme"]:
        for lv in LEVELS:
            Xp = perturb(X, kind, lv)
            rmse = mean_squared_error(y_reg, reg.predict(Xp)) ** 0.5
            f1 = f1_score(y_clf, clf.predict(Xp), average="macro")
            rows.append({"perturbation": kind, "severity": lv, "reg_rmse": round(rmse, 1),
                         "clf_f1_macro": round(f1, 4)})
    out = pd.DataFrame(rows)
    for col in ["reg_rmse", "clf_f1_macro"]:
        ref = out.loc[out.severity == 0, col].iloc[0]
        out[col + "_change_pct"] = ((out[col] - ref) / ref * 100).round(2)
    out.to_csv(ROOT / "results" / "robustness_final.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
