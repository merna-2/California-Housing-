"""Pick the best regression and classification model from the CV results.
Run from the repository root:  python -m src.select_best

Reads every results file that follows the team format
(task, model, experiment, setting, split, metric, value) and only considers
tuned models (experiment E06) scored by cross-validation on the training data.
The test split is never used to choose.
"""
import json

import pandas as pd

from src.preprocessing import ROOT

RULES = {"reg": ("rmse", "min"), "clf": ("f1_macro", "max")}
FILES = ["advanced.csv", "regression.csv", "classification.csv"]
NEEDED = {"task", "model", "experiment", "setting", "split", "metric", "value"}
ALIASES = {"logisticregression": "logreg", "decisiontree": "decision_tree",
           "linearregression": "linear", "randomforest": "rf", "xgboost": "xgboost"}


def model_file(task, name):
    key = name.lower().replace(" ", "").replace("_", "")
    for stem in (name, name.lower(), key, ALIASES.get(key, key)):
        if (ROOT / "models" / f"{task}_{stem}.joblib").exists():
            return f"models/{task}_{stem}.joblib"
    return None


def main():
    frames = []
    for name in FILES:
        path = ROOT / "results" / name
        if path.exists():
            df = pd.read_csv(path)
            if NEEDED <= set(df.columns):
                frames.append(df)
            else:
                print(f"Skipped {name}: it does not use the team format")
    data = pd.concat(frames, ignore_index=True)
    best = {}
    for task, (metric, direction) in RULES.items():
        rows = data[(data.task == task) & (data.experiment == "E06") & (data.metric == metric)
                    & data.split.astype(str).str.startswith("cv")
                    & data.setting.astype(str).str.startswith("tuned")].copy()
        rows["file"] = [model_file(task, m) for m in rows.model]
        rows = rows.dropna(subset=["file"])      # only models that were actually saved
        if rows.empty:
            continue
        row = rows.loc[rows.value.idxmin() if direction == "min" else rows.value.idxmax()]
        best[task] = {"model": row.model, "file": row.file,
                      "metric": f"cv_{metric}", "value": round(float(row.value), 4)}
    (ROOT / "models" / "best.json").write_text(json.dumps(best, indent=2))
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
