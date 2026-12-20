"""Figures for the preprocessing view and experiment E04 (Nayera Maged).

before_after_*: what build_preprocessor() does to the data (fit on the training split only).
e04_*: the feature-set comparison, feature ranking and feature-selection curve, read from the
CSV files that `python -m src.features_e04` writes.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.eda_plots import UNITS, _style
from src.preprocessing import ENGINEERED, NUMERIC, ROOT, build_preprocessor, load_data

RESULTS = ROOT / "results"
SETTING_SHORT = {
    "original (8 numeric + 1 categorical)": "Original",
    "engineered=True (+3 ratios)": "+ 3 ratios",
    "+3 ratios + city distances": "+ ratios + distances",
    "+3 ratios + city distances + log counts": "+ ratios + distances + log",
}
SETTING_COLORS = ["#9DA5B0", "#4C78A8", "#59A14F", "#C8553D"]


def _transformed(outliers=None):
    """Training features after build_preprocessor(engineered=True), as a named DataFrame."""
    X = load_data("reg")[0]
    prep = build_preprocessor(outliers=outliers).fit(X)
    Z = prep.transform(X)
    numeric = NUMERIC + ENGINEERED          # the ColumnTransformer puts numeric columns first
    return pd.DataFrame(Z[:, :len(numeric)], columns=numeric)


def before_after_hist(df, cols=("median_income", "population_per_household")):
    """Raw distribution vs after scaling vs after IQR clipping + scaling."""
    scaled, clipped = _transformed(), _transformed(outliers="iqr")
    titles = []
    for c in cols:
        titles += [f"{c}: raw", f"{c}: standard-scaled", f"{c}: IQR-clipped + scaled"]
    fig = make_subplots(rows=len(cols), cols=3, subplot_titles=titles,
                        horizontal_spacing=0.07, vertical_spacing=0.2)
    for i, c in enumerate(cols, start=1):
        for j, (data, color) in enumerate(((df[c], "#9DA5B0"), (scaled[c], "#4C78A8"),
                                           (clipped[c], "#59A14F")), start=1):
            fig.add_trace(go.Histogram(x=data, nbinsx=60, marker_color=color, showlegend=False),
                          row=i, col=j)
            fig.update_xaxes(title_text=UNITS.get(c, c) if j == 1 else "z-score (standard units)",
                             row=i, col=j, title_font=dict(size=11))
            fig.update_yaxes(title_text="Districts" if j == 1 else None, row=i, col=j)
    for i, c in enumerate(cols, start=1):
        n = 3 * (i - 1) + 1
        axis = "" if n == 1 else str(n)
        fig.add_annotation(text=f"max = {df[c].max():,.1f}", xref=f"x{axis} domain",
                           yref=f"y{axis} domain", x=0.98, y=0.95, showarrow=False)
    fig.update_layout(title="Before vs after preprocessing (training split; limits learned on train only)")
    fig.update_annotations(font_size=12)
    return _style(fig, height=330 * len(cols))


def before_after_box():
    """All numeric features on one axis: raw scales differ by 1000x, after scaling they line up."""
    X = load_data("reg")[0]
    from src.preprocessing import add_features
    raw = add_features(X)[NUMERIC + ENGINEERED]
    scaled = _transformed()[NUMERIC + ENGINEERED]
    fig = make_subplots(rows=1, cols=2, subplot_titles=(
        "Raw values (log axis, own units)", "After build_preprocessor() (z-scores)"),
        horizontal_spacing=0.12)
    for c in NUMERIC + ENGINEERED:
        r = raw[c].dropna()
        fig.add_trace(go.Box(y=r[r > 0], name=c, marker_color="#9DA5B0", boxpoints=False,
                             showlegend=False), row=1, col=1)
        fig.add_trace(go.Box(y=scaled[c], name=c, marker_color="#4C78A8", boxpoints=False,
                             showlegend=False), row=1, col=2)
    fig.update_yaxes(type="log", title_text="Value (each feature in its own unit, log scale)",
                     row=1, col=1)
    fig.update_yaxes(title_text="z-score (standard units)", range=[-4, 8], row=1, col=2)
    fig.update_xaxes(tickangle=45, title_text="Feature")
    fig.update_layout(title="Feature scales before and after standard scaling")
    return _style(fig, height=560)


# ---------------------------------------------------------------- E04
def _sets():
    d = pd.read_csv(RESULTS / "features.csv")
    return d[(d["split"] == "cv5_train") & d["setting"].isin(SETTING_SHORT)]


def e04_bar():
    """CV score of each feature set, per model, with ±1 std error bars."""
    d = _sets()
    panels = [("reg", "rmse", "Regression: CV RMSE (USD, lower is better)"),
              ("clf", "f1_macro", "Classification: CV macro-F1 (0-1, higher is better)")]
    fig = make_subplots(rows=1, cols=2, subplot_titles=[p[2] for p in panels],
                        horizontal_spacing=0.1)
    for col, (task, metric, _) in enumerate(panels, start=1):
        part = d[d["task"] == task]
        for i, (setting, short) in enumerate(SETTING_SHORT.items()):
            m = part[(part["setting"] == setting) & (part["metric"] == metric)]
            s = part[(part["setting"] == setting) & (part["metric"] == metric + "_std")]
            fig.add_trace(go.Bar(x=m["model"], y=m["value"], name=short,
                                 marker_color=SETTING_COLORS[i], showlegend=col == 1,
                                 error_y=dict(type="data", array=s["value"].values),
                                 text=[f"{v:,.0f}" if task == "reg" else f"{v:.3f}"
                                       for v in m["value"]], textposition="inside",
                                 insidetextanchor="start", textangle=-90,
                                 textfont=dict(color="white", size=12)),
                          row=1, col=col)
    fig.update_yaxes(title_text="RMSE (USD)", range=[50_000, 72_000], row=1, col=1)
    fig.update_yaxes(title_text="Macro-F1", range=[0.70, 0.78], row=1, col=2)
    fig.update_xaxes(title_text="Model")
    fig.update_layout(title="E04. Which feature set works best? (5-fold CV on the training split)",
                      barmode="group", legend=dict(orientation="h", y=-0.2, title="Feature set"))
    return _style(fig, height=560)


def ranking_bar():
    t = pd.read_csv(RESULTS / "feature_ranking.csv").sort_values("permutation_rmse_increase_usd")
    colors = {"original": "#4C78A8", "engineered ratio": "#C8553D",
              "city distance": "#59A14F", "categorical": "#F2A541"}
    fig = px.bar(t, x="permutation_rmse_increase_usd", y="feature", color="group",
                 orientation="h", color_discrete_map=colors,
                 text=t["permutation_rmse_increase_usd"].map(lambda v: f"{v:,.0f}"))
    fig.update_layout(title="Feature importance: RMSE increase when the feature is shuffled "
                            "(Random Forest, held-out folds)",
                      xaxis_title="Increase in held-out RMSE (USD)", yaxis_title="Feature",
                      legend_title="Feature type",
                      yaxis=dict(categoryorder="array", categoryarray=list(t["feature"])))
    return _style(fig, height=620)


def selection_line():
    c = pd.read_csv(RESULTS / "feature_selection_curve.csv")
    panels = [("reg", "rmse", "Regression: CV RMSE (USD)"), ("clf", "f1_macro", "Classification: CV macro-F1")]
    fig = make_subplots(rows=1, cols=2, subplot_titles=[p[2] for p in panels],
                        horizontal_spacing=0.1)
    colors = {"LinearRegression": "#4C78A8", "LogisticRegression": "#4C78A8",
              "DecisionTree": "#C8553D"}
    for col, (task, metric, _) in enumerate(panels, start=1):
        part = c[c["task"] == task]
        for model, g in part.groupby("model"):
            m = g[g["metric"] == metric].sort_values("k")
            s = g[g["metric"] == metric + "_std"].sort_values("k")
            fig.add_trace(go.Scatter(x=m["k"], y=m["value"], mode="lines+markers", name=model,
                                     line=dict(color=colors[model], width=2.5),
                                     error_y=dict(type="data", array=s["value"].values,
                                                  thickness=1),
                                     showlegend=not (col == 2 and model == "DecisionTree")),
                          row=1, col=col)
    fig.update_xaxes(title_text="Features kept (k, ranked by mutual information)")
    fig.update_yaxes(title_text="RMSE (USD, lower is better)", range=[50_000, 120_000], row=1, col=1)
    fig.update_yaxes(title_text="Macro-F1 (higher is better)", row=1, col=2)
    fig.update_layout(title="Feature selection: how many features do we need? (5-fold CV, ±1 std)",
                      legend=dict(orientation="h", y=-0.2))
    return _style(fig, height=520)
