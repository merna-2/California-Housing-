"""Create SHAP plots and importance tables from the SAVED models (no retraining).
Run from the repository root:  python -m src.make_shap
Outputs: results/shap/*.png and results/shap_importance.csv
"""
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.preprocessing import ROOT, SEED, load_data

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "shap"
CLASSES = ["low", "medium", "high"]
SAMPLE = {"xgboost": 300, "rf": 150}


def explain(task, name):
    pipe = joblib.load(ROOT / "models" / f"{task}_{name}.joblib")
    X_test = load_data(task)[1]
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    names = [n.split("__", 1)[1].replace("<", "under ")
             for n in prep.named_steps["columns"].get_feature_names_out()]
    sample = X_test.sample(SAMPLE[name], random_state=SEED)
    data = pd.DataFrame(prep.transform(sample), columns=names)
    values = shap.TreeExplainer(model)(data, check_additivity=False)
    tag = f"{task}_{name}"
    rows = []

    def save(fig_name):
        plt.tight_layout()
        plt.savefig(OUT / f"{tag}_{fig_name}.png", dpi=130, bbox_inches="tight")
        plt.close()

    if task == "reg":
        views = {"all": values}
    else:  # one explanation per price class
        views = {c: values[:, :, i] for i, c in enumerate(CLASSES)}
        views["all"] = None
    for label, v in views.items():
        if v is None:
            importance = np.mean([np.abs(values.values[:, :, i]).mean(0) for i in range(3)], axis=0)
        else:
            importance = np.abs(v.values).mean(0)
        rows += [dict(task=task, model=name, view=label, feature=f, mean_abs_shap=round(float(i), 4))
                 for f, i in zip(names, importance)]
        if v is None:
            continue
        shap.plots.beeswarm(v, show=False, max_display=12); plt.title(f"{tag}: {label}"); save(f"beeswarm_{label}")
        shap.plots.bar(v, show=False, max_display=12); plt.title(f"{tag}: {label}"); save(f"bar_{label}")
    # one single-prediction example
    shap.plots.waterfall(views["all"][0] if task == "reg" else views["high"][0], show=False, max_display=10)
    save("waterfall_example")
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for task, name in (("reg", "xgboost"), ("reg", "rf"), ("clf", "xgboost"), ("clf", "rf")):
        rows += explain(task, name)
        print("done", task, name)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "shap_importance.csv", index=False)


if __name__ == "__main__":
    main()
