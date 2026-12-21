"""Cached loading of the dataset files and the small result files the pages need."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .paths import DATA, RESULTS


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame | None:
    from pathlib import Path
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


def dataset(name: str) -> pd.DataFrame:
    """name = housing (all 20,640 rows) | train | test"""
    return load_csv(str(DATA / f"{name}.csv"))


def result_file(name: str) -> pd.DataFrame | None:
    return load_csv(str(RESULTS / name))


def cluster_names() -> dict[int, str]:
    prof = result_file("cluster_profiles.csv")
    if prof is None:
        return {}
    return {int(r.cluster): str(r["name"]) for _, r in prof.iterrows()}
