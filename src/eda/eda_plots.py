"""EDA figures for the California Housing project (Nayera Maged).

Every function takes a DataFrame (normally data/train.csv) and returns a Plotly figure
with a title and axis labels that carry units. The notebook (02_eda.ipynb), the report
and the Streamlit app all use these functions, so the plots look the same everywhere.

    from src.eda_plots import load_train, FIGURES, INSIGHTS
    df = load_train()
    fig = FIGURES["q1_value_hist"](df)
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.preprocessing import DATA, ENGINEERED, NUMERIC, TARGET_CLF, TARGET_REG, add_features

TEMPLATE = "plotly_white"
CLASS_NAMES = {0: "Low", 1: "Medium", 2: "High"}
CLASS_COLORS = {"Low": "#4C78A8", "Medium": "#F2A541", "High": "#C8553D"}
OCEAN_ORDER = ["INLAND", "<1H OCEAN", "NEAR OCEAN", "NEAR BAY", "ISLAND"]
OCEAN_COLORS = {"INLAND": "#B07AA1", "<1H OCEAN": "#4C78A8", "NEAR OCEAN": "#59A14F",
                "NEAR BAY": "#F2A541", "ISLAND": "#C8553D"}
CAP_VALUE = 500_001          # house values were top-coded at this number in the 1990 census
CAP_AGE = 52                 # house age was top-coded at 52 years

# Units used in axis labels (the dataset stores income in tens of thousands of USD)
UNITS = {
    "median_house_value": "Median house value (USD)",
    "median_income": "Median income (×10,000 USD / year)",
    "housing_median_age": "Median house age (years)",
    "total_rooms": "Total rooms (count per district)",
    "total_bedrooms": "Total bedrooms (count per district)",
    "population": "Population (people per district)",
    "households": "Households (count per district)",
    "longitude": "Longitude (°)",
    "latitude": "Latitude (°)",
    "rooms_per_household": "Rooms per household",
    "bedrooms_per_room": "Bedrooms per room (ratio)",
    "population_per_household": "People per household",
}

# Five largest cities in California (lat, lon). Used for the distance features tested in E04.
CITIES = {"Los Angeles": (34.05, -118.24), "San Francisco": (37.77, -122.42),
          "San Diego": (32.72, -117.16), "San Jose": (37.34, -121.89),
          "Sacramento": (38.58, -121.49)}


def load_train():
    """Training split with engineered features and readable class names added."""
    df = add_features(pd.read_csv(DATA / "train.csv"))
    df["price_label"] = df[TARGET_CLF].map(CLASS_NAMES)
    return df


def _style(fig, height=480):
    fig.update_layout(template=TEMPLATE, height=height, title_x=0.02,
                      font=dict(size=13), margin=dict(l=70, r=30, t=70, b=60))
    return fig


# ---------- Q1 histogram -----------------------------------------------------------
def q1_value_hist(df):
    capped = (df[TARGET_REG] >= CAP_VALUE).mean()
    fig = px.histogram(df, x=TARGET_REG, nbins=60, color_discrete_sequence=["#4C78A8"])
    fig.add_vline(x=df[TARGET_REG].median(), line_dash="dash", line_color="#333",
                  annotation_text=f"median ${df[TARGET_REG].median():,.0f}")
    fig.add_annotation(x=CAP_VALUE, y=0.96, yref="paper", showarrow=True, ax=-80, ay=0,
                       text=f"cap at $500,001<br>{capped:.1%} of districts")
    fig.update_layout(title="Q1. How are house values distributed?",
                      xaxis_title=UNITS[TARGET_REG], yaxis_title="Number of districts",
                      bargap=0.03)
    return _style(fig)


# ---------- Q2 scatter -------------------------------------------------------------
def q2_income_scatter(df, sample=6000):
    part = df.sample(min(sample, len(df)), random_state=42)
    r = df[["median_income", TARGET_REG]].corr().iloc[0, 1]
    fig = px.scatter(part, x="median_income", y=TARGET_REG, opacity=0.35,
                     color_discrete_sequence=["#4C78A8"])
    slope, intercept = np.polyfit(df["median_income"], df[TARGET_REG], 1)
    xs = np.array([df["median_income"].min(), df["median_income"].max()])
    fig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines",
                             line=dict(color="#C8553D", width=3),
                             name=f"least-squares line: +${slope * 1:,.0f} per +$10k income"))
    fig.add_hline(y=CAP_VALUE, line_dash="dot", line_color="#555",
                  annotation_text="$500,001 cap", annotation_position="bottom right")
    fig.update_layout(legend=dict(orientation="h", y=1.02, x=0.0))
    fig.update_layout(title=f"Q2. Does income drive house value? (Pearson r = {r:.2f})",
                      xaxis_title=UNITS["median_income"], yaxis_title=UNITS[TARGET_REG])
    return _style(fig)


# ---------- Q3 box -----------------------------------------------------------------
def q3_ocean_box(df):
    fig = px.box(df, x="ocean_proximity", y=TARGET_REG, color="ocean_proximity",
                 category_orders={"ocean_proximity": OCEAN_ORDER},
                 color_discrete_map=OCEAN_COLORS, points=False)
    fig.update_layout(title="Q3. Does being close to the ocean raise house value?",
                      xaxis_title="Ocean proximity (category)", yaxis_title=UNITS[TARGET_REG],
                      showlegend=False)
    return _style(fig)


# ---------- Q4 pie -----------------------------------------------------------------
def q4_ocean_pie(df):
    counts = df["ocean_proximity"].value_counts().reindex(OCEAN_ORDER).reset_index()
    counts.columns = ["ocean_proximity", "districts"]
    fig = px.pie(counts, names="ocean_proximity", values="districts", hole=0.35,
                 color="ocean_proximity", color_discrete_map=OCEAN_COLORS)
    fig.update_traces(textinfo="label+percent", sort=False)
    fig.update_layout(title="Q4. What share of districts falls in each ocean-proximity group? "
                            "(% of 16,512 districts)", showlegend=False)
    return _style(fig)


# ---------- Q5 bubble (map drawn on longitude / latitude) --------------------------
def q5_location_bubble(df):
    fig = px.scatter(df.sort_values(TARGET_REG), x="longitude", y="latitude",
                     size="population", size_max=22, color=TARGET_REG,
                     color_continuous_scale="Turbo", opacity=0.55)
    fig.update_traces(marker=dict(line=dict(width=0)))
    for city, (lat, lon) in CITIES.items():
        fig.add_annotation(x=lon, y=lat, text=city, showarrow=True, arrowhead=0, ax=35,
                           ay=-25, font=dict(size=12, color="black"), bgcolor="white")
    fig.update_layout(title="Q5. Where are the expensive districts? "
                            "(bubble size = population, colour = house value)",
                      xaxis_title=UNITS["longitude"], yaxis_title=UNITS["latitude"],
                      coloraxis_colorbar=dict(title="USD"))
    fig.update_xaxes(range=[-124.7, -113.9])
    fig.update_yaxes(scaleanchor="x", scaleratio=1.2)
    return _style(fig, height=640)


# ---------- Q6 line ----------------------------------------------------------------
def q6_age_line(df):
    g = df.groupby("housing_median_age")[TARGET_REG]
    stats = pd.DataFrame({"median": g.median(), "q25": g.quantile(0.25),
                          "q75": g.quantile(0.75), "n": g.size()}).reset_index()
    stats = stats[stats["n"] >= 30]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=stats["housing_median_age"], y=stats["q75"], line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=stats["housing_median_age"], y=stats["q25"], fill="tonexty",
                             fillcolor="rgba(76,120,168,0.18)", line=dict(width=0),
                             name="middle 50% of districts"))
    fig.add_trace(go.Scatter(x=stats["housing_median_age"], y=stats["median"], mode="lines+markers",
                             line=dict(color="#4C78A8", width=2.5), name="median value"))
    fig.update_layout(title="Q6. Do older neighbourhoods cost more? (ages with ≥ 30 districts)",
                      xaxis_title=UNITS["housing_median_age"], yaxis_title=UNITS[TARGET_REG],
                      legend=dict(orientation="h", y=1.02, x=0.6))
    return _style(fig)


# ---------- Q7 area ----------------------------------------------------------------
def q7_class_area(df):
    part = df.assign(income_bin=pd.cut(df["median_income"], [0, 1.5, 2, 2.5, 3, 3.5, 4, 4.5,
                                                             5, 6, 7, 8, 16]))
    share = (part.groupby("income_bin", observed=True)["price_label"]
             .value_counts(normalize=True).rename("share").reset_index())
    share["income"] = share["income_bin"].map(lambda b: b.mid).astype(float)
    share["share"] *= 100
    fig = px.area(share, x="income", y="share", color="price_label",
                  category_orders={"price_label": ["Low", "Medium", "High"]},
                  color_discrete_map=CLASS_COLORS, markers=True)
    fig.update_layout(title="Q7. How does the price-class mix change as income rises?",
                      xaxis_title=UNITS["median_income"] + " (bin centre)",
                      yaxis_title="Share of districts in the income bin (%)",
                      legend_title="Price class")
    return _style(fig)


# ---------- Q8 bar -----------------------------------------------------------------
def q8_correlation_bar(df):
    cols = NUMERIC + ENGINEERED
    corr = df[cols + [TARGET_REG]].corr(method="spearman")[TARGET_REG].drop(TARGET_REG)
    corr = corr.reindex(corr.abs().sort_values().index)
    kind = ["engineered" if c in ENGINEERED else "original" for c in corr.index]
    fig = px.bar(x=corr.values, y=corr.index, orientation="h", color=kind,
                 color_discrete_map={"original": "#4C78A8", "engineered": "#C8553D"},
                 text=[f"{v:+.2f}" for v in corr.values])
    fig.update_layout(title="Q8. Which features move with house value? (Spearman correlation)",
                      xaxis_title="Spearman correlation with median house value (−1 to +1)",
                      yaxis_title="Feature", legend_title="Feature type")
    return _style(fig, height=520)


# ---------- Q9 bar -----------------------------------------------------------------
def quality_table(df):
    """Missing values, top-coded values and IQR outliers per raw numeric column."""
    rows = []
    for c in NUMERIC + [TARGET_REG]:
        x = df[c]
        q1, q3 = x.quantile([0.25, 0.75])
        spread = 1.5 * (q3 - q1)
        out = ((x < q1 - spread) | (x > q3 + spread)).mean() * 100
        cap = {"median_house_value": CAP_VALUE, "housing_median_age": CAP_AGE,
               "median_income": 15.0001}.get(c)
        rows.append({"column": c, "missing_%": x.isna().mean() * 100,
                     "top_coded_%": (x >= cap).mean() * 100 if cap else 0.0,
                     "iqr_outliers_%": out})
    return pd.DataFrame(rows)


def q9_quality_bar(df):
    t = quality_table(df).melt(id_vars="column", var_name="problem", value_name="pct")
    t["problem"] = t["problem"].map({"missing_%": "missing", "top_coded_%": "top-coded (capped)",
                                     "iqr_outliers_%": "outlier (1.5 × IQR rule)"})
    fig = px.bar(t, x="column", y="pct", color="problem", barmode="group",
                 color_discrete_sequence=["#C8553D", "#F2A541", "#4C78A8"])
    fig.update_layout(title="Q9. What data-quality problems does the training data have?",
                      xaxis_title="Column", yaxis_title="Share of districts affected (%)",
                      legend_title="Problem")
    return _style(fig)


# ---------- Q10 bar ----------------------------------------------------------------
def q10_ratio_vs_raw(df):
    pairs = [("total_rooms", "rooms_per_household"),
             ("total_bedrooms", "bedrooms_per_room"),
             ("population", "population_per_household")]
    rows = []
    for raw, ratio in pairs:
        for col, kind in ((raw, "raw count"), (ratio, "engineered ratio")):
            r = df[[col, TARGET_REG]].corr(method="spearman").iloc[0, 1]
            rows.append({"pair": f"{raw}<br>→ {ratio}", "feature": col, "kind": kind, "abs_r": abs(r)})
    t = pd.DataFrame(rows)
    fig = px.bar(t, x="pair", y="abs_r", color="kind", barmode="group", text="feature",
                 color_discrete_map={"raw count": "#4C78A8", "engineered ratio": "#C8553D"})
    fig.update_traces(texttemplate="%{y:.2f}", textposition="outside")
    fig.update_layout(title="Q10. Do per-household ratios carry more signal than raw counts?",
                      xaxis_title="Raw count → engineered ratio",
                      yaxis_title="|Spearman r| with house value",
                      legend_title="Feature", yaxis_range=[0, 0.4])
    return _style(fig)


# ---------- extra: correlation heatmap ---------------------------------------------
def correlation_heatmap(df):
    cols = NUMERIC + ENGINEERED + [TARGET_REG]
    corr = df[cols].corr(method="spearman").round(2)
    fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    aspect="auto")
    fig.update_layout(title="Spearman correlation between all numeric features",
                      xaxis_title="Feature", yaxis_title="Feature",
                      coloraxis_colorbar=dict(title="r"))
    return _style(fig, height=640)


FIGURES = {
    "q1_value_hist": q1_value_hist, "q2_income_scatter": q2_income_scatter,
    "q3_ocean_box": q3_ocean_box, "q4_ocean_pie": q4_ocean_pie,
    "q5_location_bubble": q5_location_bubble, "q6_age_line": q6_age_line,
    "q7_class_area": q7_class_area, "q8_correlation_bar": q8_correlation_bar,
    "q9_quality_bar": q9_quality_bar, "q10_ratio_vs_raw": q10_ratio_vs_raw,
    "correlation_heatmap": correlation_heatmap,
}


def save_all(figs, folder=None, scale=2):
    """Write {name: figure} as PNGs for the report in one batch (needs kaleido).

    One batch call starts the headless browser once; calling write_image per figure
    starts it again every time and is slow and flaky on Windows."""
    import plotly.io as pio
    from src.preprocessing import ROOT
    folder = folder or ROOT / "report" / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"{name}.png" for name in figs]
    pio.write_images(list(figs.values()), paths, width=1000, scale=scale)
    return paths


# Two-line "what we learned" captions, shown under each chart in the app and the report.
INSIGHTS = {
    "q1_value_hist": "House values are right-skewed (median $179,500) and 4.8% of districts sit at the "
                     "$500,001 cap. Models cannot learn prices above the cap.",
    "q2_income_scatter": "Income is the strongest single driver (r = 0.69): +$10k income ≈ +$41.7k value. "
                         "The cap forms a flat ceiling at the top.",
    "q3_ocean_box": "Inland districts cost about half as much as coastal ones (median $109k vs $215k–$233k). "
                    "ISLAND has only 2 districts, so it is not a reliable signal.",
    "q4_ocean_pie": "<1H OCEAN (44%) and INLAND (32%) make up three quarters of the data; ISLAND is 0.01%. "
                    "Rare categories are why the encoder ignores unknown values.",
    "q5_location_bubble": "Expensive districts sit on the coast around the Bay Area and LA–San Diego: 86% of the "
                          "500 most expensive are within 50 km of a big city. Location acts non-linearly.",
    "q6_age_line": "Age matters little (r = 0.11). The jump at 52 years is a cap that groups old city "
                   "centres, so it reflects location more than age.",
    "q7_class_area": "Below $20k income 78% of districts are Low; above $60k 93% are High. Middle incomes are "
                     "mixed, so Medium needs location and housing features too.",
    "q8_correlation_bar": "After income, the strongest features are the engineered ratios (|r| 0.26–0.33). "
                          "Raw counts such as population are almost unrelated to price.",
    "q9_quality_bar": "total_bedrooms is 0.96% missing, three columns are top-coded and count columns have ~6% "
                      "outliers. Outliers are real districts, so they are clipped, not dropped.",
    "q10_ratio_vs_raw": "Every ratio beats the raw count it is built from (0.20→0.26, 0.08→0.33, 0.00→0.26). "
                        "Counts measure district size; ratios describe how people live.",
    "correlation_heatmap": "The four count columns are near-duplicates (ρ 0.81–0.97). Latitude and longitude "
                           "are strongly related (ρ = −0.88) because California runs diagonally.",
}
