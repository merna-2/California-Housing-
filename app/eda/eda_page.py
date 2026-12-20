"""Drop-in EDA page for the Streamlit app (Nayera Maged).

In app/app.py:
    from eda_page import render_eda
    render_eda()          # inside the "EDA" page / tab
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))   # repo root
from src.eda_plots import FIGURES, INSIGHTS, load_train  # noqa: E402

LABELS = {
    "q1_value_hist": "Q1. How are house values distributed?",
    "q2_income_scatter": "Q2. Does income drive house value?",
    "q3_ocean_box": "Q3. Does being close to the ocean raise value?",
    "q4_ocean_pie": "Q4. Share of districts by ocean proximity",
    "q5_location_bubble": "Q5. Where are the expensive districts?",
    "q6_age_line": "Q6. Do older neighbourhoods cost more?",
    "q7_class_area": "Q7. Price-class mix as income rises",
    "q8_correlation_bar": "Q8. Which features move with house value?",
    "q9_quality_bar": "Q9. Data-quality problems",
    "q10_ratio_vs_raw": "Q10. Ratios vs raw counts",
    "correlation_heatmap": "Extra: correlation heatmap",
}


@st.cache_data
def _data():
    return load_train()


def render_eda():
    st.header("Exploratory data analysis")
    st.caption("Training split only (16,512 districts). Each chart answers one question.")
    df = _data()
    choice = st.selectbox("Question", list(LABELS), format_func=LABELS.get)
    st.plotly_chart(FIGURES[choice](df), width="stretch")
    st.info(INSIGHTS[choice])


if __name__ == "__main__":       # streamlit run app/eda_page.py  (to try the page alone)
    st.set_page_config(page_title="EDA", layout="wide")
    render_eda()
