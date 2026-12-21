"""Overview page: project, data, pipeline workflow, live status of every integrated component."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app_core import registry
from app_core.data import dataset
from app_core.results import task_table
from app_core.ui import money

TEAM = [("Merna Karam", "Advanced models (Random Forest, XGBoost), SHAP, automatic model selection", "advanced"),
        ("Eiad Wasim", "Data audit, preprocessing experiments E01-E03, robustness", "prep"),
        ("Nayera Maged", "EDA, visualisation, feature engineering E04, report", "eda"),
        ("Amina Mohamed", "Regression: Linear, Decision Tree, AdaBoost (E06, E07)", "reg"),
        ("Aya Hassan", "Classification: Logistic, Decision Tree, AdaBoost (E06, E07)", "clf"),
        ("Ethar Mohsen", "Clustering and PCA (E05, E08, E09)", "cluster"),
        ("Nada Mohamed", "Streamlit application and testing", "app")]


def render():
    st.title("🏠 California Housing: price, class and segment of a district")
    st.write("This application lets a non-programmer use the team's trained machine-learning system on the "
             "1990 California census districts. Enter one district or upload a CSV and get an estimated "
             "**median house value** (regression), a **price class** with probabilities (classification) and the "
             "district's **segment** (clustering).")
    train, test, full = dataset("train"), dataset("test"), dataset("housing")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Districts (all data)", f"{len(full):,}")
    c2.metric("Training / test split", f"{len(train):,} / {len(test):,}")
    c3.metric("Raw input columns", 9, help="8 numeric + ocean_proximity")
    c4.metric("Median house value", money(full['median_house_value'].median()))

    st.subheader("How a prediction is made")
    st.markdown("`New data` → **input validation** → **saved pipeline** (feature engineering, imputing, scaling, "
                "encoding, model; no retraining) → **prediction** → results and download.")
    st.caption("Each saved model is a complete scikit-learn Pipeline that accepts the raw columns "
               "`longitude, latitude, housing_median_age, total_rooms, total_bedrooms, population, households, "
               "median_income, ocean_proximity`.")

    st.subheader("What the three tasks mean")
    t1, t2, t3 = st.columns(3)
    t1.markdown("**Regression**  \nPredict `median_house_value` in dollars. Source prices are capped at $500,001.")
    t2.markdown("**Classification**  \nPredict a price class: low (≤ $141,600), medium (≤ $230,000) or high. "
                "Limits are terciles of the training prices.")
    t3.markdown("**Clustering**  \nGroup districts into four segments with K-Means++, using only the nine input "
                "columns (never the price).")

    st.subheader("Component status")
    check = st.toggle("Check that every model loads (takes a few seconds; the largest file is about 22 MB)",
                      key="check_models")
    rows = []
    for task, name in registry.TASK_NAMES.items():
        for m in registry.discover():
            if m.task == task:
                row = {"Task": name, "Model": m.label, "Owner": m.owner,
                       "Status": "final" if m.status == "final" else "TEMPORARY placeholder", "File": m.path.name}
                if check:
                    _, err, notes = registry.load_pipeline(m)
                    row["Loads"] = "yes" if err is None else f"no: {err[:60]}"
                    row["Note"] = "saved with another scikit-learn version; metrics re-verified" if notes else ""
                rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    pending = registry.pending_models()
    if pending:
        with st.expander(f"Pending hand-overs ({len(pending)} models not delivered yet)", expanded=False):
            st.dataframe(pd.DataFrame(pending), hide_index=True, width="stretch")
            st.caption("These appear automatically in the Predict, Batch CSV and Model Comparison pages once their "
                       "files are placed in `models/` and `results/`.")

    best = {t: registry.best_info(t) for t in ("reg", "clf")}
    if any(best.values()):
        st.subheader("Selected best models")
        for t, b in best.items():
            if b:
                m = registry.get_model(t, b["key"])
                st.write(f"**{registry.TASK_NAMES[t]}:** {m.label}; chosen by {b['metric']} = {b['value']:.4f}. "
                         f"Source: {b['source']}.")
    clf = task_table("clf")
    if not clf.empty:
        top = clf.iloc[0]
        st.caption(f"Best classification result submitted so far: {top['Model']} ({top['Version']}), "
                   f"test macro-F1 {top['f1_macro']:.3f}.")

    st.subheader("Team")
    st.dataframe(pd.DataFrame(TEAM, columns=["Member", "Responsibility", "id"]).drop(columns="id"),
                 hide_index=True, width="stretch")
    st.subheader("Limitations")
    st.markdown("- Data is from the **1990** census; prices and neighbourhoods have changed since.\n"
                "- House values are capped at $500,001, so predictions for the most expensive districts are "
                "biased downwards.\n- A record describes a *district*, not a single house.\n"
                "- Cluster overlap is high (silhouette about 0.20), so segments are broad descriptions, not sharp groups.")
