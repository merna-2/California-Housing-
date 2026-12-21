"""Data Exploration page: dataset statistics + Nayera's EDA charts (unchanged) + preprocessing and E04 evidence."""
from __future__ import annotations

import re

import pandas as pd
import plotly.express as px
import streamlit as st

from app_core.data import dataset, result_file
from app_core.paths import ROOT

NUMERIC = ["longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms",
           "population", "households", "median_income", "median_house_value"]


def _stats():
    which = st.radio("Data", ["Training split", "Test split", "All districts"], horizontal=True)
    df = dataset({"Training split": "train", "Test split": "test", "All districts": "housing"}[which])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing values", int(df.isna().sum().sum()), help="Only total_bedrooms has missing values")
    c4.metric("Duplicate rows", int(df.duplicated().sum()))
    st.markdown("**Column summary**")
    desc = df[[c for c in NUMERIC if c in df]].describe().T
    desc.insert(0, "missing", df[desc.index].isna().sum())
    st.dataframe(desc.round(2), width="stretch")
    left, right = st.columns(2)
    with left:
        counts = df["ocean_proximity"].value_counts().rename_axis("ocean_proximity").reset_index(name="districts")
        st.plotly_chart(px.bar(counts, x="ocean_proximity", y="districts", text="districts",
                               title="Districts by ocean proximity"), width="stretch")
    with right:
        if "price_class" in df:
            pc = df["price_class"].map({0: "low", 1: "medium", 2: "high"}).value_counts().reindex(
                ["low", "medium", "high"]).rename_axis("price class").reset_index(name="districts")
            st.plotly_chart(px.bar(pc, x="price class", y="districts", text="districts",
                                   title="Price-class balance (terciles)"), width="stretch")
        else:
            st.info("The full file has no price_class column (it is added when the data is split).")
    col = st.selectbox("Distribution of", [c for c in NUMERIC if c in df], index=len(NUMERIC) - 1)
    st.plotly_chart(px.histogram(df, x=col, nbins=60, title=f"Distribution of {col}"), width="stretch")
    st.caption("Capped values in the source data: house value at $500,001, house age at 52, income at 15.")


def _eda():
    from eda_page import render_eda           # Nayera's page, used as submitted
    render_eda()
    md = ROOT / "report" / "parts" / "03_eda_features.md"
    if md.exists():
        with st.expander("Read Nayera's full written analysis (10 questions, insights, E04)"):
            text = re.sub(r"!\[[^\]]*\]\([^)]*\)\n*", "", md.read_text(encoding="utf-8"))   # figures are shown above
            st.markdown(text)


def _before_after():
    from src import feature_plots
    from src.eda_plots import load_train
    st.markdown("Distribution of the numeric inputs **before** and **after** the shared preprocessing "
                "(median imputing, ratios, IQR clipping, standard scaling), as submitted by Nayera.")
    st.plotly_chart(feature_plots.before_after_hist(load_train()), width="stretch")
    st.plotly_chart(feature_plots.before_after_box(), width="stretch")


def _e04():
    from src import feature_plots
    st.markdown("**E04: original vs engineered vs selected features** (5-fold CV on the training split).")
    st.plotly_chart(feature_plots.e04_bar(), width="stretch")
    st.plotly_chart(feature_plots.ranking_bar(), width="stretch")
    st.plotly_chart(feature_plots.selection_line(), width="stretch")


def _prep_experiments():
    df = result_file("preprocessing.csv")
    if df is None:
        st.info("No preprocessing results file found.")
        return
    st.caption("Eiad's results (full 20,640-row dataset, Ridge model, 5-fold CV). They are shown as submitted and are "
               "not directly comparable with the train-split experiments of the other members.")
    for exp, title in (("E01_Missing_Values_CV5", "E01: missing-value treatment (CV RMSE)"),
                       ("E02_Outlier_CV5", "E02: outlier treatment (CV RMSE)"),
                       ("E03_Scaling_CV5", "E03: scaling (CV RMSE)")):
        part = df[df["Experiment"] == exp].copy()
        part["Method"] = part["Method"].fillna("None")
        st.plotly_chart(px.bar(part, x="Method", y="Mean_RMSE", error_y="Std_RMSE", text_auto=",.0f", title=title),
                        width="stretch")
    rob = df[df["Experiment"].astype(str).str.startswith("Robustness")]
    rob = rob[rob["Experiment"] != "Robustness_Baseline_CV5"].copy()
    if not rob.empty:
        rob["Test"] = rob["Experiment"].str.replace("Robustness_", "").str.replace("_", " ")
        st.plotly_chart(px.line(rob, x="Level", y="Mean_RMSE", color="Test", markers=True,
                                title="Robustness: CV RMSE as missing values / noise / extreme values increase"),
                        width="stretch")


def render():
    st.title("📊 Data Exploration")
    tabs = st.tabs(["Dataset statistics", "EDA questions", "Before / after preprocessing",
                    "Feature engineering (E04)", "Preprocessing experiments (E01-E03, robustness)"])
    with tabs[0]:
        _stats()
    with tabs[1]:
        _eda()
    with tabs[2]:
        _before_after()
    with tabs[3]:
        _e04()
    with tabs[4]:
        _prep_experiments()
