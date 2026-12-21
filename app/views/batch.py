"""Batch CSV page: upload -> validate -> predict -> download."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from app_core import registry
from app_core.data import cluster_names, dataset
from app_core.inference import ModelUnavailable, predict_classification, predict_cluster, predict_regression
from app_core.ui import CLASS_COLORS, load_or_explain, temp_banner
from app_core.validation import CATEGORIES, validate_input

PRED_COLS = ["predicted_price", "price_class", "prob_low", "prob_medium", "prob_high", "cluster", "cluster_name"]


def read_upload(file) -> tuple[pd.DataFrame | None, str | None]:
    """Read an uploaded CSV; returns (df, error message). Never raises."""
    raw = file.getvalue()
    if not raw.strip():
        return None, "The uploaded file is empty."
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python", encoding=enc)
            break
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError:
            return None, "The file has no columns."
        except (pd.errors.ParserError, csv_error()) as exc:
            return None, f"The file could not be read as CSV ({exc})."
    else:
        return None, "The file encoding is not supported. Save it as UTF-8 CSV."
    return df, None


def csv_error():
    import csv
    return csv.Error


def _template() -> bytes:
    test = dataset("test").drop(columns=["median_house_value", "price_class"]).head(20)
    return test.to_csv(index=False).encode()


def render():
    st.title("📁 Batch CSV")
    st.write("Upload a CSV of districts. Columns may be in any order; extra columns are kept in the output but "
             "ignored by the models.")
    with st.expander("Required format"):
        st.markdown("**Required:** `latitude, longitude, median_income, households, population`  \n"
                    "**Optional:** `housing_median_age, total_rooms, total_bedrooms, ocean_proximity` "
                    f"(one of {', '.join(CATEGORIES)}). Empty optional values are filled by the saved pipeline.")
        st.download_button("Download a valid template (20 districts)", _template(), "template_districts.csv", "text/csv")

    file = st.file_uploader("CSV file", type=["csv", "txt"])
    if file is None:
        st.info("Waiting for a file. Sample files for every error case are in `tests/samples/`.")
        return
    df, err = read_upload(file)
    if err:
        st.error(err)
        return
    st.write(f"**{file.name}**: {len(df):,} rows × {df.shape[1]} columns")
    st.dataframe(df.head(10), width="stretch")

    clean, errors, warnings = validate_input(df)
    cols = [str(c).strip() for c in df.columns]
    ignored = [c for c in cols if c not in ("longitude", "latitude", "housing_median_age", "total_rooms",
                                            "total_bedrooms", "population", "households", "median_income",
                                            "ocean_proximity")]
    if ignored:
        st.info(f"Ignored by the models (kept in the output): {', '.join(ignored)}")
    for e in errors:
        st.error(e)
    for w in warnings:
        st.warning(w)
    if errors:
        st.stop()
    st.success("Validation passed. Choose the models and run the predictions.")

    c1, c2, c3 = st.columns(3)
    with c1:
        reg = st.selectbox("Regression model", registry.list_models("reg"), format_func=lambda m: m.display,
                           index=_idx("reg"), key="batch_reg")
    with c2:
        clf = st.selectbox("Classification model", registry.list_models("clf"), format_func=lambda m: m.display,
                           index=_idx("clf"), key="batch_clf")
    with c3:
        do_cluster = st.checkbox("Add cluster assignment", value=True)
    if reg is not None:
        temp_banner(reg)

    key = f"{file.name}:{file.size}"
    if st.button("Run predictions", type="primary"):
        out = pd.DataFrame(index=clean.index)
        try:
            with st.spinner("Predicting…"):
                if reg and load_or_explain(reg, "regression"):
                    out = out.join(predict_regression(reg, clean))
                if clf and load_or_explain(clf, "classification"):
                    out = out.join(predict_classification(clf, clean))
                cl = registry.get_model("cluster", "kmeans")
                if do_cluster and cl and load_or_explain(cl, "clustering"):
                    out = out.join(predict_cluster(cl, clean, cluster_names()))
        except (ModelUnavailable, ValueError) as exc:
            st.error(f"Prediction failed: {exc}")
            return
        base = df.copy()
        base.columns = [str(c).strip() for c in base.columns]
        base = base.rename(columns={c: f"{c}_input" for c in base.columns if c in PRED_COLS})
        st.session_state["batch_result"] = {"key": key, "result": pd.concat([base, out], axis=1), "original": df}
    saved = st.session_state.get("batch_result")      # kept so the download button does not wipe the table
    if saved and saved["key"] == key:
        _show(saved["result"], clean, saved["original"])


def _idx(task):
    models = registry.list_models(task)
    keys = [m.key for m in models]
    d = registry.default_key(task)
    return keys.index(d) if d in keys else 0


def _show(result, clean, original):
    st.subheader("Results")
    st.dataframe(result, width="stretch", height=320)
    st.download_button("⬇️ Download predictions (CSV)", result.to_csv(index=False).encode(),
                       "predictions.csv", "text/csv", type="primary")
    a, b, c = st.columns(3)
    if "predicted_price" in result:
        a.plotly_chart(px.histogram(result, x="predicted_price", nbins=40, title="Predicted prices",
                                    labels={"predicted_price": "Predicted price ($)", "count": "Districts"}),
                       width="stretch")
    if "price_class" in result:
        counts = result["price_class"].value_counts().reindex(["low", "medium", "high"]).fillna(0).reset_index()
        counts.columns = ["price_class", "districts"]
        b.plotly_chart(px.bar(counts, x="price_class", y="districts", color="price_class", title="Predicted classes",
                              color_discrete_map=CLASS_COLORS, labels={"price_class": "Price class"}),
                       width="stretch")
    if "cluster_name" in result:
        cc = result.groupby(["cluster", "cluster_name"]).size().reset_index(name="districts")
        cc["Cluster"] = "Cluster " + cc["cluster"].astype(str)
        c.plotly_chart(px.bar(cc, x="Cluster", y="districts", color="cluster_name", title="Clusters",
                              labels={"cluster_name": "Segment"}).update_layout(legend=dict(orientation="h", y=-0.35)),
                       width="stretch")
    _evaluate(result, original)


def _evaluate(result, original):
    """If the upload carries the true labels, report how well the chosen models did on it."""
    cols = {str(c).strip(): c for c in original.columns}
    notes = []
    if "median_house_value" in cols and "predicted_price" in result:
        y = pd.to_numeric(original[cols["median_house_value"]], errors="coerce")
        ok = y.notna()
        if ok.any():
            err = result.loc[ok, "predicted_price"] - y[ok]
            r2 = 1 - (err ** 2).sum() / ((y[ok] - y[ok].mean()) ** 2).sum()
            notes.append(f"Regression vs `median_house_value`: RMSE {np.sqrt((err ** 2).mean()):,.0f}, "
                         f"MAE {err.abs().mean():,.0f}, R² {r2:.3f}")
    if "price_class_input" in result and "price_class" in result:
        truth = result["price_class_input"]
        if truth is not None:
            t = pd.to_numeric(truth, errors="coerce").map({0: "low", 1: "medium", 2: "high"})
            ok = t.notna()
            if ok.any():
                notes.append(f"Classification vs `price_class`: accuracy {(t[ok] == result.loc[ok, 'price_class']).mean():.3f}")
    if notes:
        st.info("The file contains true labels, so the models can be checked on it:\n\n- " + "\n- ".join(notes))
