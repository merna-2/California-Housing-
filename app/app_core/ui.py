"""Small shared UI helpers."""
from __future__ import annotations

import streamlit as st

from .registry import ModelSpec, load_pipeline

CLASS_COLORS = {"low": "#2a9d8f", "medium": "#e9c46a", "high": "#e76f51"}


def status_badge(spec: ModelSpec) -> str:
    return "🟢 final" if spec.status == "final" else "🟠 TEMPORARY placeholder"


def temp_banner(spec: ModelSpec):
    if spec.status != "final":
        st.warning(f"**{spec.label}** is a temporary placeholder built by the app team. It is NOT one of the "
                   "evaluated team models and will be replaced when the final regression models are delivered.",
                   icon="⚠️")


def load_or_explain(spec: ModelSpec | None, what: str):
    """Load a model or show a readable message; returns the pipeline or None."""
    if spec is None:
        st.info(f"No {what} model is available yet.")
        return None
    model, error, _ = load_pipeline(spec)
    if model is None:
        st.error(f"Could not load **{spec.label}**: {error}")
    return model


def money(x) -> str:
    return f"${x:,.0f}"
