"""California Housing: Streamlit application (Nada Mohamed).

Run from the project root:   streamlit run app/app.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                 # app_core, views, eda_page
sys.path.insert(0, str(HERE.parent))          # project root: saved models point to code inside src/

import streamlit as st  # noqa: E402

import app_core.paths  # noqa: E402,F401  (makes sure the project root is importable)
from views import batch, clusters, comparison, exploration, overview, predict  # noqa: E402

st.set_page_config(page_title="California Housing ML", page_icon="🏠", layout="wide")

PAGES = {"🏠 Overview": overview, "📊 Data Exploration": exploration, "🔮 Predict": predict,
         "📁 Batch CSV": batch, "🧭 Clusters": clusters, "⚖️ Model Comparison": comparison}


def main():
    with st.sidebar:
        st.header("California Housing")
        page = st.radio("Page", list(PAGES), label_visibility="collapsed")
        st.divider()
        from app_core import registry
        final = [m for m in registry.discover() if m.status == "final"]
        temp = [m for m in registry.list_models("reg") if m.status != "final"]   # only shown while no final model exists
        st.caption(f"{len(final)} final models found in models/ (loaded on demand, no training)")
        if temp:
            st.caption("🟠 Temporary placeholder in use: " + ", ".join(m.label for m in temp))
        st.caption("Advanced ML course project · Benha National University")
    PAGES[page].render()


main()
