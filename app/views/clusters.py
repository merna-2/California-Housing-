"""Clusters page: Ethar's K-Means++ segmentation (model, profiles, selection of k, method comparison)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app_core import registry
from app_core.data import cluster_names, dataset, result_file
from app_core.inference import ModelUnavailable, predict_cluster
from app_core.paths import ASSETS, RESULTS
from app_core.results import clustering_tables
from app_core.ui import load_or_explain
from src.preprocessing import FEATURES


@st.cache_data(show_spinner="Assigning clusters with the saved model…")
def _train_clusters(mtime: float) -> pd.DataFrame:
    spec = registry.get_model("cluster", "kmeans")
    train = dataset("train")
    out = predict_cluster(spec, train[FEATURES], cluster_names())
    return pd.concat([train.reset_index(drop=True), out.reset_index(drop=True)], axis=1)


def _profiles():
    prof = result_file("cluster_profiles.csv")
    if prof is None:
        st.info("cluster_profiles.csv was not found.")
        return
    st.markdown("Each cluster is described by the **median** of its districts. House value is shown for description only; "
                "it was not used to form the clusters.")
    show = prof.rename(columns={"name": "Segment", "rows": "Districts", "median_income": "Income (×$10k)",
                                "housing_median_age": "House age", "population": "Population",
                                "total_rooms": "Rooms", "rooms_per_household": "Rooms / household",
                                "people_per_household": "People / household", "house_value": "House value ($)"})
    keep = ["cluster", "Segment", "Districts", "Income (×$10k)", "House age", "Population", "Rooms",
            "Rooms / household", "People / household", "House value ($)"]
    st.dataframe(show[keep].round(2), hide_index=True, width="stretch")
    share = prof[["cluster", "name"] + [c for c in prof.columns if c.startswith("share_")]].copy()
    share = share.melt(id_vars=["cluster", "name"], var_name="ocean_proximity", value_name="share")
    share["ocean_proximity"] = share["ocean_proximity"].str.replace("share_", "")
    share["Segment"] = share["cluster"].astype(str) + ": " + share["name"]
    st.plotly_chart(px.bar(share, x="share", y="Segment", color="ocean_proximity", orientation="h",
                           title="Ocean proximity mix of each segment", labels={"share": "Share of districts"}),
                    width="stretch")
    st.plotly_chart(px.bar(prof, x="name", y="rows", text="rows", title="Districts per segment (training split)",
                           labels={"name": "Segment", "rows": "Districts"}), width="stretch")


def _map():
    spec = registry.get_model("cluster", "kmeans")
    if not load_or_explain(spec, "clustering"):
        return
    df = _train_clusters(spec.path.stat().st_mtime)
    sample = df.sample(min(8000, len(df)), random_state=42)
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]          # same colours as Ethar's static map
    cmap = {name: palette[i % 4] for i, name in sorted(cluster_names().items())}
    fig = px.scatter(sample, x="longitude", y="latitude", color="cluster_name", opacity=0.6, color_discrete_map=cmap,
                     hover_data=["median_income", "housing_median_age", "ocean_proximity"],
                     title="K-Means++ segments across California (8,000 sampled training districts)",
                     labels={"longitude": "Longitude (degrees)", "latitude": "Latitude (degrees)",
                             "cluster_name": "Segment"})
    fig.update_traces(marker=dict(size=4))
    fig.update_layout(height=620, xaxis=dict(range=[-124.6, -114.0]), yaxis=dict(range=[32.3, 42.2], scaleanchor="x"),
                      legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, width="stretch")
    st.caption("Drawn live from the saved model's assignments. Ethar's original static map:")
    st.image(str(RESULTS / "cluster_map.png"), width=520)


def _choose_k():
    tabs = clustering_tables()
    ks = tabs.get("k_selection")
    if ks is None:
        st.info("clustering.csv was not found.")
        return
    st.markdown("K-Means++ was run for k = 2 to 10, with and without IQR clipping of outliers. Without clipping, every "
                "k ≥ 4 produced a cluster of only 1-3 districts, so the final model uses IQR clipping and **k = 4**.")
    metric = st.selectbox("Metric", ["inertia", "silhouette", "davies_bouldin", "calinski_harabasz"], format_func=lambda m: {
        "inertia": "Inertia (elbow)", "silhouette": "Silhouette (higher is better)",
        "davies_bouldin": "Davies-Bouldin (lower is better)", "calinski_harabasz": "Calinski-Harabasz (higher is better)"}[m])
    ks = ks.rename(columns={"outliers": "Outliers"})
    st.plotly_chart(px.line(ks, x="k", y=metric, color="Outliers", markers=True, title=f"{metric} vs number of clusters"),
                    width="stretch")
    final = tabs["final"]
    st.markdown("**Final model (k = 4, IQR clipping), training set**")
    st.dataframe(final.assign(metric=final["metric"].str.replace("_", " ")).drop(columns=["setting"]).rename(
        columns={"model": "Model", "metric": "Metric", "value": "Value"}), hide_index=True, width="stretch")
    img = ASSETS / "ethar_notebook" / "cell07_0.png"
    if img.exists():
        with st.expander("Ethar's original elbow / silhouette figure (from her notebook output)"):
            st.image(str(img))


def _compare():
    raw = clustering_tables().get("raw")
    if raw is None:
        return
    st.markdown("**E09: K-Means++ vs hierarchical clustering** on the same 2,000 sampled districts (k = 4). "
                "ARI measures agreement with the K-Means++ labels.")
    e09 = raw[raw["experiment"] == "E09_same_sample"].pivot_table(index="model", columns="metric", values="value", aggfunc="first")
    st.dataframe(e09.round(3), width="stretch")
    st.markdown("**E08: random vs K-Means++ initialisation** (10 runs each)")
    e08 = raw[raw["experiment"] == "E08_init"]
    if not e08.empty:
        summary = e08.groupby(["model", "metric"])["value"].agg(["mean", "std", "min", "max"]).round(3).reset_index()
        st.dataframe(summary, hide_index=True, width="stretch")
    st.markdown("**E05: effect of PCA**")
    e05 = raw[raw["experiment"] == "E05_pca"]
    if not e05.empty:
        st.dataframe(e05.pivot_table(index=["model", "setting"], columns="metric", values="value", aggfunc="first").round(3),
                     width="stretch")
    for name, cap in (("cell12_0.png", "Dendrograms: Ward, complete and average linkage (from Ethar's notebook output)"),
                      ("cell18_1.png", "E08 inertia per run (from Ethar's notebook output)"),
                      ("cell21_0.png", "PCA cumulative explained variance (from Ethar's notebook output)")):
        img = ASSETS / "ethar_notebook" / name
        if img.exists():
            with st.expander(cap):
                st.image(str(img))


def render():
    st.title("🧭 Clusters")
    spec = registry.get_model("cluster", "kmeans")
    if spec is None:
        st.warning("The clustering model `models/cluster_kmeans.joblib` is not available. Cluster results from "
                   "`results/` are shown where possible.")
    else:
        st.caption(f"Model: {spec.label}, by {spec.owner}. It assigns new records to the nearest of four centres.")
    tabs = st.tabs(["Segment profiles", "Map", "Choosing k", "Method comparison"])
    with tabs[0]:
        _profiles()
    with tabs[1]:
        _map()
    with tabs[2]:
        _choose_k()
    with tabs[3]:
        _compare()
    st.info("To assign a cluster to your own records, use the **Predict** page (one district) or **Batch CSV** (many).")
