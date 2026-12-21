"""Model Comparison page: one interface for regression, classification and clustering results."""
from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from app_core import registry
from app_core.data import result_file
from app_core.paths import FIGURES, RESULTS, TEMP_MODELS
from app_core.results import PRETTY, PRIMARY, METRICS, clustering_tables, task_table

CLF_FIGS = [("clf_cm_best_test", "Confusion matrix: best model on the test split"),
            ("clf_cm_logreg", "Confusion matrix: Logistic Regression"),
            ("clf_roc_ovr", "ROC curves, one-vs-rest"),
            ("clf_e06_default_vs_tuned", "E06: default vs tuned"),
            ("clf_threshold_high", "Decision-threshold discussion (class High vs rest)"),
            ("clf_tree_structure", "Decision tree (depth 3)"),
            ("clf_tree_depth", "Tree: effect of depth"), ("clf_tree_pruning", "Tree: effect of pruning"),
            ("clf_ada_n_estimators", "AdaBoost: effect of n_estimators"),
            ("clf_ada_learning_rate", "AdaBoost: effect of learning_rate"),
            ("clf_errors_by_value", "Errors by price level"), ("clf_errors_by_ocean", "Errors by ocean proximity"),
            ("clf_error_map", "Where the errors are"), ("clf_class_balance", "Class balance")]


def _gallery(folder, known=None, title="Figures from the team"):
    files = sorted(folder.glob("*.png")) if folder.exists() else []
    if not files:
        return
    cap = dict(known or [])
    with st.expander(f"{title} ({len(files)})"):
        order = [f for k, _ in (known or []) for f in files if f.stem == k] or files
        order += [f for f in files if f not in order]
        cols = st.columns(2)
        for i, f in enumerate(order):
            cols[i % 2].image(str(f), caption=cap.get(f.stem, f.stem.replace("_", " ")), width="stretch")


def _fmt(table: pd.DataFrame, task: str) -> pd.DataFrame:
    cols = ["Model", "Version", "Owner"] + [m for m in METRICS[task] if m in table] + \
           [c for c in table if c.startswith("cv_")] + ["train_time", "infer_time", "size_kb", "Selected"]
    view = table[[c for c in cols if c in table]].copy()
    view["Selected"] = view["Selected"].map({True: "✅ best.json", False: ""})
    return view.rename(columns={**PRETTY, "cv_f1_macro": "CV F1 (macro)", "cv_rmse": "CV RMSE ($)"})


def _task_tab(task: str):
    name = registry.TASK_NAMES[task]
    table = task_table(task)
    best = registry.best_info(task)
    if best:
        m = registry.get_model(task, best["key"])
        st.success(f"Selected best {name.lower()} model: **{m.label}** ({best['metric']} = {best['value']:.4f}). "
                   f"Source: {best['source']}. Selection uses cross-validation on the training split, never the test split.")
    if table.empty:
        st.warning(f"No final {name.lower()} results have been delivered yet. This table fills in automatically when "
                   "the result files are placed in `results/`.")
        _pending(task)
        return
    metric, higher = PRIMARY[task]
    options = [m for m in METRICS[task] if m in table]
    chosen = st.selectbox("Metric", options, index=options.index(metric), format_func=lambda m: PRETTY[m], key=f"m_{task}")
    plot = table.assign(Variant=table["Model"] + " · " + table["Version"])
    higher_better = chosen == "r2" or task == "clf"
    plot = plot.sort_values(chosen, ascending=higher_better)      # best model ends up at the top of the chart
    fig = px.bar(plot, x=chosen, y="Variant", color="Owner", orientation="h",
                 text_auto=".3f" if task == "clf" or chosen == "r2" else ",.0f",
                 title=f"{name}: {PRETTY[chosen]} on the test split ({'higher' if higher_better else 'lower'} is better)",
                 labels={chosen: PRETTY[chosen]})
    fig.update_layout(height=120 + 34 * len(plot), yaxis_title=None, yaxis=dict(categoryorder="array",
                                                                              categoryarray=list(plot["Variant"])))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(_fmt(table, task), hide_index=True, width="stretch")
    st.caption("Test-split numbers are for reporting. Models were chosen on cross-validation. "
               "Times are in seconds; tuned models' training time includes the hyper-parameter search where reported. "
               "An empty CV column means the owner did not submit cross-validation numbers for that model (Amina's "
               "results file contains test metrics only), so it is not filled in. Times were measured by each owner "
               "on their own machine and are indicative, not a like-for-like benchmark.")
    sc = table.dropna(subset=["infer_time"]) if "infer_time" in table else table.iloc[0:0]
    if len(sc) > 1:
        fig2 = px.scatter(sc.assign(Variant=sc["Model"] + " · " + sc["Version"]), x="infer_time", y=metric, color="Owner",
                          text="Variant", hover_name="Variant", log_x=True,
                          title=f"Cost vs quality: inference time (log scale) vs {PRETTY[metric]}",
                          labels={"infer_time": "Inference time on the test split (s)", metric: PRETTY[metric]})
        fig2.update_traces(textposition="top center", marker=dict(size=10))
        fig2.update_layout(height=480)
        st.plotly_chart(fig2, width="stretch")
    _pending(task)
    if task == "clf":
        _gallery(FIGURES / "classification", CLF_FIGS, "Aya's classification figures")
    else:
        _gallery(FIGURES / "regression", REG_FIGS, "Amina's regression figures")


REG_FIGS = [("model_comparison", "Model comparison"), ("actual_vs_predicted", "Actual vs predicted"),
            ("residual_plots", "Residual plots"), ("residual_distributions", "Residual distributions"),
            ("decision_tree", "Decision tree structure"), ("tree_max_depth_curve", "Tree: effect of max_depth"),
            ("tree_pruning_curve", "Tree: effect of pruning"), ("adaboost_param_effects", "AdaBoost: parameter effects")]


def _shap_tab():
    """Explainability from Merna's SHAP outputs (computed offline on the saved models; nothing is recomputed here)."""
    imp = result_file("shap_importance.csv")
    folder = RESULTS / "shap"
    if imp is None or not folder.exists():
        st.warning("No SHAP outputs were found (results/shap_importance.csv and results/shap/*.png).")
        return
    st.markdown("Which inputs push a prediction up or down. Values come from `shap_importance.csv` and the plots in "
                "`results/shap/`, produced by Merna Karam from the saved models.")
    st.caption("How to read: SHAP was computed on a random sample of test districts (300 for XGBoost, 150 for Random "
               "Forest) after the pipeline's preprocessing, so feature values in the waterfall are standardised. "
               "Units: dollars for regression, probability for Random Forest and log-odds for XGBoost "
               "classification, so bar sizes are comparable within a model, not across models. "
               "SHAP describes what the model uses, not causes in the housing market.")
    c1, c2, c3 = st.columns(3)
    task = c1.radio("Task", ["reg", "clf"], format_func=lambda t: registry.TASK_NAMES[t], horizontal=True, key="shap_task")
    models = sorted(imp[imp["task"] == task]["model"].unique())
    best = registry.best_info(task)
    model = c2.selectbox("Model", models, index=models.index(best["key"]) if best and best["key"] in models else 0,
                         format_func=lambda m: registry.CATALOG.get((task, m), (m,))[0], key="shap_model")
    views = list(imp[(imp["task"] == task) & (imp["model"] == model)]["view"].unique())
    view = c3.selectbox("Price class" if task == "clf" else "View", views,
                        index=views.index("high") if "high" in views else 0, key="shap_view",
                        help="'all' averages the three classes.") if len(views) > 1 else views[0]
    d = imp[(imp.task == task) & (imp.model == model) & (imp.view == view)].sort_values("mean_abs_shap")
    top = d.tail(12)
    fig = px.bar(top, x="mean_abs_shap", y="feature", orientation="h", title=f"Mean |SHAP|: {model}, {view} (top 12)")
    fig.update_layout(yaxis_title=None, xaxis_title="mean |SHAP value|")
    st.plotly_chart(fig, width="stretch")
    tag = f"{task}_{model}"
    kinds = [("beeswarm", "Beeswarm: direction of each feature's effect"), ("bar", "Bar: average importance")]
    cols = st.columns(2)
    for col, (kind, cap) in zip(cols, kinds):
        f = folder / f"{tag}_{kind}_{view}.png"
        if f.exists():
            col.image(str(f), caption=cap, width="stretch")
        else:
            col.info(f"{f.name} was not delivered.")
    w = folder / f"{tag}_waterfall_example.png"
    if w.exists():
        with st.expander("Waterfall: one example prediction"):
            st.image(str(w), width=600, caption="One test district, as submitted"
                     + (" (explains the 'high' class)" if task == "clf" else ""))
    st.dataframe(d.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True).rename(
        columns={"mean_abs_shap": "Mean |SHAP|"})[["feature", "Mean |SHAP|"]], hide_index=True, width="stretch")


def _pending(task: str):
    missing = [p for p in registry.pending_models() if p["task"] == registry.TASK_NAMES[task]]
    if missing:
        with st.expander(f"Not delivered yet ({len(missing)})"):
            st.dataframe(pd.DataFrame(missing), hide_index=True, width="stretch")


def _regression_extras():
    """Evidence that exists today for regression before the final models arrive (clearly separated)."""
    info = TEMP_MODELS / "reg_temp_linear.json"
    if info.exists() and not registry.list_models("reg")[0].status == "final":
        d = json.loads(info.read_text())["test_metrics"]
        with st.container(border=True):
            st.markdown("**🟠 Temporary placeholder (not a team result)**")
            st.write(f"Linear Regression baseline built by the app team: test RMSE {d['rmse']:,.0f}, "
                     f"MAE {d['mae']:,.0f}, R² {d['r2']:.3f}.")
    feats = result_file("features.csv")
    if feats is not None:
        part = feats[(feats["task"] == "reg") & (feats["split"] == "test") & (feats["metric"] == "rmse")]
        if not part.empty:
            with st.expander("Regression numbers from Nayera's E04 experiment (feature sets, not final models)"):
                st.dataframe(part[["model", "setting", "value"]].rename(
                    columns={"model": "Model", "setting": "Feature set", "value": "Test RMSE ($)"}).round(0),
                    hide_index=True, width="stretch")


def _clustering_tab():
    tabs = clustering_tables()
    if not tabs:
        st.warning("clustering.csv was not found.")
        return
    st.markdown("Clustering has no target, so models are compared with internal indices.")
    final = tabs["final"].set_index("metric")["value"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Silhouette (higher is better)", f"{final['silhouette']:.3f}")
    c2.metric("Davies-Bouldin (lower is better)", f"{final['davies_bouldin']:.3f}")
    c3.metric("Calinski-Harabasz (higher is better)", f"{final['calinski_harabasz']:,.0f}")
    st.caption("K-Means++ with k = 4 and IQR clipping, fitted on the training split (Ethar Mohsen).")
    e09 = tabs["e09"]
    long = e09.melt(id_vars="model", value_vars=[c for c in ("silhouette", "davies_bouldin", "calinski_harabasz") if c in e09],
                    var_name="variable")
    st.plotly_chart(px.bar(long, x="model", y="value", facet_col="variable", color="model", title=
                           "E09: K-Means++ vs hierarchical linkages on the same 2,000 districts").update_yaxes(
        matches=None, showticklabels=True), width="stretch")
    st.dataframe(e09.round(3), hide_index=True, width="stretch")
    st.caption("Hierarchical clustering cannot assign new records, so only K-Means++ is used for prediction in the app.")


def _robustness_tab():
    """Bonus: final saved models evaluated on a perturbed test split (src/robustness_final.py, no retraining)."""
    df = result_file("robustness_final.csv")
    if df is None:
        st.warning("results/robustness_final.csv was not found. Run: python -m src.robustness_final")
        return
    st.markdown("The final models from `best.json` were trained on clean data and scored on a **perturbed test split** "
                "at three severity levels (0 = clean reference). Missing: share of values blanked in every numeric column. "
                "Noise: Gaussian noise as a share of each column's standard deviation. Extreme: severity/10 of the rows "
                "get `median_income` multiplied by 5.")
    names = {"missing": "Missing values", "noise": "Gaussian noise", "extreme": "Extreme values"}
    df = df.assign(Perturbation=df["perturbation"].map(names))
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.line(df, x="severity", y="reg_rmse", color="Perturbation", markers=True,
                            title="Regression: RMSE ($) vs severity", labels={"severity": "Severity", "reg_rmse": "RMSE ($)"}),
                    width="stretch")
    c2.plotly_chart(px.line(df, x="severity", y="clf_f1_macro", color="Perturbation", markers=True,
                            title="Classification: macro F1 vs severity", labels={"severity": "Severity", "clf_f1_macro": "F1 (macro)"}),
                    width="stretch")
    st.dataframe(df.drop(columns=["Perturbation"]), hide_index=True, width="stretch")
    st.caption("Limitation: perturbations are synthetic and applied to the test split only; the models were not retrained "
               "on perturbed data.")


def render():
    st.title("⚖️ Model Comparison")
    tabs = st.tabs(["Regression", "Classification", "Clustering", "Explainability (SHAP)", "Robustness"])
    with tabs[0]:
        _regression_extras()
        _task_tab("reg")
    with tabs[1]:
        _task_tab("clf")
    with tabs[2]:
        _clustering_tab()
    with tabs[3]:
        _shap_tab()
    with tabs[4]:
        _robustness_tab()
