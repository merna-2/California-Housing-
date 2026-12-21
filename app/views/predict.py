"""Predict page: manual entry of one district -> price, price class with probabilities, and cluster."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_core import registry
from app_core.data import cluster_names, dataset, result_file
from app_core.inference import ModelUnavailable, predict_classification, predict_cluster, predict_regression
from app_core.ui import CLASS_COLORS, load_or_explain, money, temp_banner
from app_core.validation import CATEGORIES, validate_input

OPTIONAL = {"housing_median_age": "House age (years)", "total_rooms": "Total rooms", "total_bedrooms": "Total bedrooms"}
NONE_OPTION = "(not specified)"


def _defaults() -> dict:
    train = dataset("train")
    med = train.median(numeric_only=True)
    return {"longitude": float(med["longitude"]), "latitude": float(med["latitude"]),
            "median_income": float(med["median_income"]), "households": float(med["households"]),
            "population": float(med["population"]), "housing_median_age": float(med["housing_median_age"]),
            "total_rooms": float(med["total_rooms"]), "total_bedrooms": float(med["total_bedrooms"]),
            "ocean_proximity": "<1H OCEAN"}


def _init_state():
    d = _defaults()
    for k, v in d.items():
        st.session_state.setdefault(f"in_{k}", v)
    for k in OPTIONAL:
        st.session_state.setdefault(f"use_{k}", True)


def _load_sample():
    """Callback: fill the form with a real district from the held-out test split."""
    test = dataset("test")
    row = test.iloc[int(st.session_state["sample_idx"])]
    for k in ("longitude", "latitude", "median_income", "households", "population"):
        st.session_state[f"in_{k}"] = float(row[k])
    for k in OPTIONAL:
        known = pd.notna(row[k])
        st.session_state[f"use_{k}"] = bool(known)
        st.session_state[f"in_{k}"] = float(row[k]) if known else _defaults()[k]
    st.session_state["in_ocean_proximity"] = row["ocean_proximity"]
    st.session_state["truth"] = {"price": float(row["median_house_value"]), "cls": int(row["price_class"]),
                                 "row": int(st.session_state["sample_idx"]),
                                 "values": {k: (None if pd.isna(row[k]) else row[k]) for k in
                                            ["longitude", "latitude", "median_income", "households", "population",
                                             *OPTIONAL, "ocean_proximity"]}}
    st.session_state.pop("record", None)


def _form():
    st.subheader("1. Describe the district")
    with st.expander("Or load a real district from the held-out test set", expanded=False):
        c1, c2 = st.columns([3, 1])
        c1.number_input("Test-set row", 0, len(dataset("test")) - 1, 0, key="sample_idx",
                        help="The true price is shown next to the prediction.")
        c2.write("")
        c2.button("Load district", on_click=_load_sample, width="stretch")
    with st.form("manual_input"):
        a, b, c = st.columns(3)
        a.number_input("Longitude", key="in_longitude", format="%.2f", step=0.01)
        b.number_input("Latitude", key="in_latitude", format="%.2f", step=0.01)
        c.number_input("Median income (×$10,000)", key="in_median_income", format="%.4f", step=0.1)
        a.number_input("Households", key="in_households", step=10.0, format="%.0f")
        b.number_input("Population", key="in_population", step=10.0, format="%.0f")
        options = CATEGORIES + [NONE_OPTION]
        if st.session_state["in_ocean_proximity"] not in options:
            st.session_state["in_ocean_proximity"] = NONE_OPTION
        c.selectbox("Ocean proximity", options, key="in_ocean_proximity")
        st.caption("Optional values: untick a box if the value is unknown; the saved pipeline fills it with a typical value.")
        cols = st.columns(3)
        for col, (key, label) in zip(cols, OPTIONAL.items()):
            col.checkbox(f"I know the {label.lower()}", key=f"use_{key}")
            col.number_input(label, key=f"in_{key}", step=1.0, format="%.0f", disabled=not st.session_state[f"use_{key}"])
        submitted = st.form_submit_button("Predict", type="primary")
    if submitted:
        record = {k: st.session_state[f"in_{k}"] for k in
                  ("longitude", "latitude", "median_income", "households", "population")}
        for k in OPTIONAL:
            record[k] = st.session_state[f"in_{k}"] if st.session_state[f"use_{k}"] else None
        cat = st.session_state["in_ocean_proximity"]
        record["ocean_proximity"] = None if cat == NONE_OPTION else cat
        clean, errors, warnings = validate_input(pd.DataFrame([record]), line_numbers=False)
        st.session_state["record"] = {"clean": clean, "errors": errors, "warnings": warnings}
        truth = st.session_state.get("truth")
        if truth and not _same_record(record, truth["values"]):
            st.session_state.pop("truth", None)       # the user edited the district: the stored truth no longer applies


def _same_record(a: dict, b: dict) -> bool:
    for k, v in b.items():
        w = a.get(k)
        if v is None or w is None:
            if v is not w:
                return False
        elif isinstance(v, str) or isinstance(w, str):
            if v != w:
                return False
        elif abs(float(v) - float(w)) > 1e-9:
            return False
    return True


def _model_picker(task: str, label: str):
    models = registry.list_models(task)
    if not models:
        return None
    keys = [m.key for m in models]
    default = registry.default_key(task)
    idx = keys.index(default) if default in keys else 0
    spec = st.selectbox(label, models, index=idx, format_func=lambda m: m.display, key=f"pick_{task}")
    best = registry.best_info(task)
    if best:
        st.caption(f"Best by cross-validation: **{registry.get_model(task, best['key']).label}** — {best['source']}")
    return spec


def _results(record: dict):
    clean = record["clean"]
    st.subheader("2. Results")
    if record["errors"]:
        for e in record["errors"]:
            st.error(e)
        st.stop()
    for w in record["warnings"]:
        st.warning(w)
    truth = st.session_state.get("truth")
    if truth:
        st.info(f"Test-set district #{truth['row']}: true median house value **{money(truth['price'])}**, "
                f"true price class **{['low', 'medium', 'high'][truth['cls']]}**.")

    col_reg, col_clf, col_cl = st.columns(3)
    with col_reg:
        st.markdown("#### 💵 Price (regression)")
        spec = _model_picker("reg", "Regression model")
        if spec and load_or_explain(spec, "regression"):
            temp_banner(spec)
            try:
                price = float(predict_regression(spec, clean)["predicted_price"].iloc[0])
                delta = f"{price - truth['price']:+,.0f} vs true" if truth else None
                st.metric("Predicted median house value", money(price), delta, delta_color="off")
                if price >= 480_000:
                    st.caption("Prices in the source data are capped at $500,001, so very high predictions are less reliable.")
            except ModelUnavailable as exc:
                st.error(str(exc))
    with col_clf:
        st.markdown("#### 🏷️ Price class (classification)")
        spec = _model_picker("clf", "Classification model")
        if spec and load_or_explain(spec, "classification"):
            try:
                out = predict_classification(spec, clean).iloc[0]
                label = out["price_class"]
                st.markdown(f"<div style='font-size:2rem;font-weight:700;color:{CLASS_COLORS[label]}'>{label.upper()}</div>",
                            unsafe_allow_html=True)
                probs = {c: float(out[f"prob_{c}"]) for c in ("low", "medium", "high")}
                fig = go.Figure(go.Bar(x=list(probs.values()), y=[c.title() for c in probs], orientation="h",
                                       marker_color=[CLASS_COLORS[c] for c in probs],
                                       text=[f"{v:.1%}" for v in probs.values()], textposition="auto"))
                fig.update_layout(height=200, margin=dict(l=0, r=0, t=10, b=0),
                                  xaxis=dict(range=[0, 1], tickformat=".0%", title="Probability"))
                st.plotly_chart(fig, width="stretch")
                st.caption("low ≤ $141,600 < medium ≤ $230,000 < high (terciles of the training prices).")
            except ModelUnavailable as exc:
                st.error(str(exc))
    with col_cl:
        st.markdown("#### 🧭 Cluster (K-Means++)")
        spec = registry.get_model("cluster", "kmeans")
        if spec and load_or_explain(spec, "clustering"):
            out = predict_cluster(spec, clean, cluster_names()).iloc[0]
            st.caption("Assigned segment")
            st.markdown(f"### {int(out['cluster'])}: {out['cluster_name']}")
            prof = result_file("cluster_profiles.csv")
            if prof is not None:
                p = prof[prof["cluster"] == int(out["cluster"])].iloc[0]
                st.caption(f"Typical district in this cluster: income {p['median_income']:.2f} (×$10k), "
                           f"age {p['housing_median_age']:.0f} years, {int(p['rows']):,} training districts.")

    if len(registry.list_models("clf")) > 1:
        with st.expander("Compare all classification models on this record"):
            rows = []
            for m in registry.list_models("clf"):
                if load_or_explain(m, "classification"):
                    r = predict_classification(m, clean).iloc[0]
                    rows.append({"Model": m.label, "Predicted class": r["price_class"], "P(low)": r["prob_low"],
                                 "P(medium)": r["prob_medium"], "P(high)": r["prob_high"]})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render():
    st.title("Predict")
    st.write("Enter one district. The saved pipelines apply their own preprocessing, so raw values go in directly.")
    _init_state()
    _form()
    record = st.session_state.get("record")
    if record is not None:
        _results(record)
