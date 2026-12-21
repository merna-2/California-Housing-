"""Builds report/report.pdf from the real result files of this repository.

Run from the repository root:   python report/build_report.py
Needs: reportlab (pip install reportlab), pandas.

Before the final build:
  1. Check TEAM below (names, sections, student IDs).
  2. Put application screenshots in report/screenshots/ using the file names listed in SHOTS
     (a grey placeholder box is printed for every missing file).
"""
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, PageBreak, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)
from PIL import Image as PILImage

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, SHOTDIR = ROOT / "results", ROOT / "results" / "figures", ROOT / "report" / "screenshots"
REPO = "https://github.com/merna-2/California-Housing-"

# ---------------------------------------------------------------- EDIT THESE -------------------------
TITLE = "California Housing: An End-to-End Machine Learning System"
SUBTITLE = "House value prediction, price-band classification and district segmentation"
TEAM = [  # (name, section, student ID)
    ("Merna Karam Abdallah", "Sec 3", "23030199"),
    ("Nayera Maged Ibrahim", "Sec 3", "23030208"),
    ("Aya Hassan Mahmoud", "Sec 3", "23030041"),
    ("Ethar Mohsen Abdelazim", "Sec 4", "23030039"),
    ("Amina Mohamed Abdelhamid Elasar", "Sec 3", "23030034"),
    ("Nada Mohamed Abdelwanis Beheiry", "Sec 3", "23030204"),
    ("Eiad Wasim Ali", "Sec 3", "23030038"),
]
SHOTS = [("01_overview.png", "Overview page"), ("02_exploration.png", "Data exploration page"),
         ("03_predict.png", "Manual entry: regression value, class label and probabilities"),
         ("04_batch.png", "Batch CSV upload, validation messages and exported results"),
         ("05_error.png", "Understandable error message for an invalid CSV"),
         ("06_clusters.png", "Clustering view with cluster profiles"),
         ("07_comparison.png", "Model comparison page"),
         ("08_shap.png", "Explainability (SHAP) tab"), ("09_robustness.png", "Robustness tab")]
OPTIONAL_SHOTS = {"09_robustness.png"}   # skipped silently when the file does not exist
# ---------------------------------------------------------------------------------------------------

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["Normal"], fontName="Helvetica", fontSize=9.6, leading=13.2, spaceAfter=5)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8.2, leading=10.5, textColor=colors.HexColor("#444444"))
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=15, spaceBefore=10,
                    spaceAfter=7, textColor=colors.HexColor("#1F3A5F"))
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.2, spaceBefore=8,
                    spaceAfter=4, textColor=colors.HexColor("#1F3A5F"))
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.2, leading=10.2, spaceAfter=0)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)
CENTER = ParagraphStyle("center", parent=BODY, alignment=TA_CENTER)
NAVY = colors.HexColor("#1F3A5F")


def P(t, s=BODY):
    return Paragraph(t, s)


def table(rows, widths=None, header=True, zebra=True):
    data = [[Paragraph(str(c), CELLB if (header and i == 0) else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C2CC")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    if zebra:
        st += [("BACKGROUND", (0, i), (-1, i), colors.HexColor("#F2F5F8")) for i in range(2, len(rows), 2)]
    t.setStyle(TableStyle(st))
    return t


def fig(path, caption, width=15.5 * cm):
    path = Path(path)
    if not path.exists():
        return P(f"[missing figure: {path.name}]", SMALL)
    w, h = PILImage.open(path).size
    img = Image(str(path), width=width, height=width * h / w)
    return KeepTogether([img, P(caption, SMALL), Spacer(1, 4)])


def fig_pair(a, b, ca, cb):
    cells = []
    for p, c in ((a, ca), (b, cb)):
        w, h = PILImage.open(p).size
        cells.append([Image(str(p), width=8.0 * cm, height=8.0 * cm * h / w), P(c, SMALL)])
    t = Table([[cells[0], cells[1]]], colWidths=[8.4 * cm, 8.4 * cm])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def shot(fname, caption):
    path = SHOTDIR / fname
    if path.exists():
        return fig(path, caption, 15 * cm)
    box = Table([[P(f"<b>Insert screenshot:</b> {caption}<br/>(save it as report/screenshots/{fname})", CENTER)]],
                colWidths=[15 * cm], rowHeights=[3.2 * cm])
    box.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#999999")),
                             ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EEEEEE")),
                             ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    return KeepTogether([box, Spacer(1, 6)])


def f(x, d=0):
    return f"{x:,.{d}f}"


# ----------------------------------------------------------------------------- data
pre = pd.read_csv(RES / "preprocessing.csv")
clf = pd.read_csv(RES / "classification.csv")
adv = pd.read_csv(RES / "advanced.csv")
reg = pd.read_csv(RES / "regression_results.csv")
clu = pd.read_csv(RES / "clustering.csv")
prof = pd.read_csv(RES / "cluster_profiles.csv")
rob = pd.read_csv(RES / "robustness_final.csv")
shap = pd.read_csv(RES / "shap_importance.csv")
feat = pd.read_csv(RES / "features.csv")
train, test = pd.read_csv(ROOT / "data" / "train.csv"), pd.read_csv(ROOT / "data" / "test.csv")


def pre_val(exp, method, col="Mean_RMSE"):
    d = pre[(pre.Experiment == exp) & (pre.Method == method)] if method else pre[(pre.Experiment == exp) & pre.Method.isna()]
    return float(d[col].iloc[0])


def clf_test(model, setting_prefix):
    d = clf[(clf.model == model) & (clf.experiment == "E06") & (clf.split == "test") & clf.setting.str.startswith(setting_prefix)]
    m = d.set_index("metric")["value"]
    return m["accuracy"], m["f1_macro"], m["roc_auc_ovr"], float(d.train_time.iloc[0])


def adv_test(task, model, metric):
    d = adv[(adv.task == task) & (adv.model == model) & (adv.split == "test") & (adv.metric == metric)]
    return float(d.value.iloc[0])


def adv_cv(task, model, setting, metric):
    d = adv[(adv.task == task) & (adv.model == model) & (adv.experiment == "E06") & (adv.split == "cv")
            & (adv.setting == setting) & (adv.metric == metric)]
    return float(d.value.iloc[0])


story = []

# ----------------------------------------------------------------------------- cover
story += [Spacer(1, 1.2 * cm), P("<b>Benha National University</b>", ParagraphStyle("u", parent=CENTER, fontSize=20, leading=24)),
          P("Faculty of Computer Science | El Obour Campus", ParagraphStyle("fa", parent=CENTER, fontSize=12.5)),
          Spacer(1, 0.6 * cm), P("Course: <b>Advanced Machine Learning</b>", ParagraphStyle("co", parent=CENTER, fontSize=12.5)),
          P("Group Project: Technical Report", ParagraphStyle("gp", parent=CENTER, fontSize=11)), Spacer(1, 2.0 * cm),
          P(f"<b>{TITLE}</b>", ParagraphStyle("t", parent=CENTER, fontSize=22, leading=27, textColor=NAVY)),
          Spacer(1, 0.3 * cm), P(SUBTITLE, ParagraphStyle("st", parent=CENTER, fontSize=12.5, textColor=colors.HexColor("#444444"))),
          Spacer(1, 1.6 * cm)]
story.append(table([["Student name", "Section", "Student ID"]] + [[a, b or "........", c or "........"] for a, b, c in TEAM],
                   widths=[7.5 * cm, 3.5 * cm, 4.5 * cm]))
story += [Spacer(1, 1.2 * cm), P(f"Source code: {REPO}", CENTER), PageBreak()]

# ----------------------------------------------------------------------------- 1 problem and data
n_missing = int(pre_val("E02_Outlier_Descriptive", None, "Missing_Values"))
story += [P("1. Problem definition and data", H1),
          P("<b>Problem.</b> Local authorities, property analysts and first-time buyers need a quick, consistent estimate of what "
            "homes in a California district are worth and how districts differ. We built one system that, from nine district-level "
            "inputs, (a) <b>predicts the median house value</b> in USD (regression), (b) <b>assigns a price band</b> low, medium or high "
            "with class probabilities (classification) and (c) <b>groups districts into segments</b> with readable profiles (clustering). "
            "A Streamlit application lets a non-programmer use all three with manual entry or CSV upload."),
          P("<b>Intended users and value.</b> Analysts screening many districts at once (batch CSV), planners comparing neighbourhood types "
            "(clusters) and non-technical users who want a transparent estimate with an explanation of what drives it (SHAP)."),
          P("<b>Dataset.</b> California Housing (1990 US census, block-group level; Pace and Barry, 1997; distributed through scikit-learn "
            f"and Kaggle as <i>housing.csv</i>). It has {len(train) + len(test):,} rows and 10 columns before cleaning: eight numeric variables, one "
            "categorical variable (<i>ocean_proximity</i>) and the target <i>median_house_value</i>. The data is public; no confidential data was used."),
          table([["Column", "Meaning"],
                 ["longitude, latitude", "Location of the district"], ["housing_median_age", "Median age of houses (years, capped at 52)"],
                 ["total_rooms, total_bedrooms", "Room and bedroom counts in the district (bedrooms has missing values)"],
                 ["population, households", "People and households in the district"],
                 ["median_income", "Median income in tens of thousands of USD per year"],
                 ["ocean_proximity", "<1H OCEAN, INLAND, NEAR OCEAN, NEAR BAY, ISLAND"],
                 ["median_house_value", "Target of the regression task (USD, capped at 500,001)"],
                 ["price_class", "Target of the classification task, derived from the value (below)"]], widths=[5 * cm, 11.5 * cm]),
          Spacer(1, 6),
          P("<b>Targets and prediction time.</b> Prediction is made when only the nine raw inputs are known. Regression predicts "
            "<i>median_house_value</i>. Classification predicts <i>price_class</i>: 0 = low (up to $141,600), 1 = medium (up to $230,000), "
            "2 = high; the cut points are the training-set terciles. Clustering excludes both targets and uses only input features, and the "
            "number of clusters was not tied to the number of price classes. The value and the class are never used as inputs, which prevents target leakage."),
          P(f"<b>Split.</b> One fixed, seeded split (seed 42): {len(train):,} training rows and {len(test):,} test rows. The test set is used only for final "
            "reporting; models are selected with five-fold cross-validation on the training data."),
          P("<b>Limitations of the data.</b> The data is from 1990, so values are not today's prices. House values are capped at $500,001 "
            "(4.8% of districts) and house age at 52 years, so the models cannot learn above the caps. ISLAND has only two districts. "
            "Rows are districts, not individual houses, so predictions describe a typical home in a district.")]

# ----------------------------------------------------------------------------- 2 preprocessing
story += [P("2. Data preprocessing", H1),
          P(f"<b>Audit.</b> No duplicate rows were found and all value ranges are plausible. The only missing values are {n_missing} entries in "
            "<i>total_bedrooms</i> (0.96%). Three columns are top-coded (house value at 500,001, house age at 52 and income at 15). The count columns have "
            "about 6% outliers by the IQR rule, but they are real districts, so we clipped instead of deleting rows: the dataset size stays 20,640."),
          P("<b>Pipeline.</b> One scikit-learn Pipeline with a ColumnTransformer: numeric columns are imputed with the median and scaled; "
            "<i>ocean_proximity</i> is imputed with the most frequent value and one-hot encoded with <i>handle_unknown=ignore</i>, so unseen categories "
            "never crash the application. All transformations are fitted on the training data only (inside each cross-validation fold) and are saved inside "
            "the model files, so the application applies exactly the same steps at inference."),
          P("<b>Engineered features.</b> rooms_per_household, bedrooms_per_room and population_per_household. They describe how people live "
            "rather than how big a district is, and each correlates with the price more strongly than the raw count it comes from "
            "(for example 0.08 to 0.33). Further candidates (distance to the five largest cities and log counts) were tested in experiment E04.")]

e01 = [["E01 Missing values (Ridge, 5-fold CV)", "Mean RMSE ($)", "Std"]]
for m in ["KNN Imputation", "Mean Imputation", "Median Imputation"]:
    e01.append([m, f(pre_val("E01_Missing_Values_CV5", m)), f(pre_val("E01_Missing_Values_CV5", m, "Std_RMSE"))])
e02 = [["E02 Outliers (Ridge, 5-fold CV)", "Mean RMSE ($)", "Values changed"],
       ["Keep all values (no treatment)", f(pre_val("E02_Outlier_CV5", None)), "0"],
       ["IQR clipping", f(pre_val("E02_Outlier_CV5", "IQR")), f(pre_val("E02_Outlier_Descriptive", "IQR", "Values_Clipped"))],
       ["Z-score clipping", f(pre_val("E02_Outlier_CV5", "Z-score")), f(pre_val("E02_Outlier_Descriptive", "Z-score", "Values_Clipped"))]]
e03 = [["E03 Scaling (Ridge, 5-fold CV)", "Mean RMSE ($)", "Std"],
       ["No scaling", f(pre_val("E03_Scaling_CV5", None)), f(pre_val("E03_Scaling_CV5", None, "Std_RMSE"))],
       ["Standardization", f(pre_val("E03_Scaling_CV5", "StandardScaler")), f(pre_val("E03_Scaling_CV5", "StandardScaler", "Std_RMSE"))],
       ["Min-max scaling", f(pre_val("E03_Scaling_CV5", "MinMaxScaler")), f(pre_val("E03_Scaling_CV5", "MinMaxScaler", "Std_RMSE"))]]
W3 = [8 * cm, 4 * cm, 4 * cm]
story += [table(e01, W3), Spacer(1, 6), table(e02, W3), Spacer(1, 6), table(e03, W3), Spacer(1, 6),
          P("<b>Reading the results.</b> KNN imputation is slightly better than mean or median, but the difference (about $190) is far below the fold "
            "standard deviation (about $1,900), so we kept the simpler median imputation. Clipping outliers helps (Z-score clipping lowers RMSE by about $2,000 versus no "
            "treatment); IQR clipping gives almost the same gain and is the choice used by the clustering work. Standardization and no scaling are equal for a "
            "regularized linear model, min-max is slightly worse; tree models do not need scaling, so scaling is applied only to the linear models and to clustering.")]
story.append(fig_pair(FIG / "eda" / "pre_hist.png", FIG / "eda" / "pre_box.png",
                      "Distributions before and after preprocessing.", "Outliers before and after clipping."))

# ----------------------------------------------------------------------------- 3 EDA
INS = {"q1_value_hist": ("Q1. How are house values distributed?", "Right-skewed, median $179,500; 4.8% of districts sit at the $500,001 cap."),
       "q2_income_scatter": ("Q2. Does income drive house value?", "Yes: it is the strongest single driver (r = 0.69); about +$41.7k value per +$10k income."),
       "q3_ocean_box": ("Q3. Does being close to the ocean raise value?", "Inland districts cost about half as much (median $109k versus $215k-$233k)."),
       "q4_ocean_pie": ("Q4. What is the mix of ocean proximity?", "<1H OCEAN is 44% and INLAND 32%; ISLAND is 0.01%, which is why unknown categories are ignored."),
       "q5_location_bubble": ("Q5. Where are the expensive districts?", "On the coast around the Bay Area and Los Angeles-San Diego; 86% of the 500 most expensive are within 50 km of a big city."),
       "q6_age_line": ("Q6. Do older neighbourhoods cost more?", "Little (r = 0.11); the jump at 52 years is a cap that groups old city centres."),
       "q7_class_area": ("Q7. How does the price-class mix change with income?", "Below $20k income 78% of districts are low; above $60k 93% are high; middle incomes are mixed."),
       "q8_correlation_bar": ("Q8. Which features move with house value?", "After income, the engineered ratios (|r| 0.26-0.33); raw counts such as population are almost unrelated."),
       "q9_quality_bar": ("Q9. What are the data-quality problems?", "0.96% missing bedrooms, three top-coded columns, about 6% outliers in count columns."),
       "q10_ratio_vs_raw": ("Q10. Are ratios better than raw counts?", "Every ratio beats the count it is built from (0.20 to 0.26, 0.08 to 0.33, 0.00 to 0.26).")}
story += [PageBreak(), P("3. Exploratory data analysis", H1),
          P("We answered ten analytical questions; every plot answers one of them. The eight required plot types are used: histogram (Q1), scatter (Q2), "
            "box (Q3), pie (Q4), bubble (Q5), line (Q6), area (Q7) and bar (Q8, Q9). All figures have titles, labelled axes and units; the application shows "
            "interactive Plotly versions of them.")]
story.append(table([["Question", "Finding"]] + [[v[0], v[1]] for v in INS.values()], widths=[6.3 * cm, 10.2 * cm]))
story.append(Spacer(1, 8))
story.append(P("<b>Actionable insights.</b> (1) Income is the main lever for value, so income must be a required input. (2) Location acts non-linearly "
               "(coast, big cities), so latitude, longitude and city distances are valuable features. (3) Ratios are better inputs than counts. "
               "(4) The value cap means the model should not be trusted for the very top end. (5) Outliers are real districts, so we clip rather than delete."))
keys = list(INS)
for i in range(0, 8, 2):
    story.append(fig_pair(FIG / "eda" / f"{keys[i]}.png", FIG / "eda" / f"{keys[i + 1]}.png", INS[keys[i]][0], INS[keys[i + 1]][0]))
story.append(fig(FIG / "eda" / "correlation_heatmap.png", "Correlation heatmap. The four count columns are near-duplicates (0.81-0.97); latitude and longitude are strongly related (-0.88).", 11 * cm))

# ----------------------------------------------------------------------------- 4 models
story += [PageBreak(), P("4. Machine learning models and results", H1),
          P("All supervised models use the same training and test split and the same five-fold cross-validation folds. Tuning uses GridSearchCV or "
            "RandomizedSearchCV on the training data; the test set is touched once for the final numbers. Model choice was made on cross-validation, never on the test set."),
          P("4.1 Regression", H2)]
rows = [["Model", "MAE ($)", "RMSE ($)", "R<super>2</super>", "Train time (s)", "Size (MB)"]]
names = {"linear_regression": "Linear Regression", "decision_tree": "Decision Tree (default)", "decision_tree_tuned": "Decision Tree (tuned)",
         "adaboost": "AdaBoost (default)", "adaboost_tuned": "AdaBoost (tuned)"}
for _, r in reg.iterrows():
    rows.append([names[r.model_name], f(r.MAE), f(r.RMSE), f"{r.R2:.3f}", f(r.training_time, 1), f"{r.model_size_mb:.3f}"])
for m, nm in (("rf", "Random Forest (tuned, advanced)"), ("xgboost", "XGBoost (tuned, advanced)")):
    d = adv[(adv.task == "reg") & (adv.model == m) & (adv.split == "test")]
    rows.append([nm, f(adv_test("reg", m, "mae")), f(adv_test("reg", m, "rmse")), f"{adv_test('reg', m, 'r2'):.3f}",
                 f(float(d.train_time.iloc[0]), 1), f(float(d.size_kb.iloc[0]) / 1024, 3)])
story += [table(rows, [5.4 * cm, 2.2 * cm, 2.2 * cm, 1.6 * cm, 2.6 * cm, 2.2 * cm]), P("Test-set results.", SMALL),
          P("Linear Regression minimizes the sum of squared residuals; its residuals show the relationship is not linear (location and the value cap). "
            "A tuned decision tree improves on the default one by limiting depth and pruning (RMSE from 70,665 to 56,923). AdaBoost with default settings is worse "
            "than a single tree, but tuned (depth-11 base trees, 99 estimators, learning rate 0.62) it reaches RMSE 48,778. The advanced ensembles, Random Forest and XGBoost, are the best "
            "(XGBoost RMSE 41,629, R<super>2</super> 0.867) and XGBoost is also much smaller and faster than Random Forest.")]
story.append(fig_pair(FIG / "regression" / "actual_vs_predicted.png", FIG / "regression" / "residual_plots.png",
                      "Predicted versus actual values.", "Residual analysis."))
story.append(fig_pair(FIG / "regression" / "decision_tree.png", FIG / "regression" / "adaboost_param_effects.png",
                      "Representative decision tree.", "AdaBoost: effect of estimators and learning rate."))

story.append(P("4.2 Classification", H2))
rows = [["Model", "Accuracy", "F1 (macro)", "ROC-AUC (OvR)", "Train time (s)"]]
for nm, mdl, pref in (("Logistic Regression (default)", "LogisticRegression", "default"), ("Logistic Regression (tuned)", "LogisticRegression", "tuned"),
                      ("Decision Tree (default)", "DecisionTree", "default"), ("Decision Tree (tuned)", "DecisionTree", "tuned"),
                      ("AdaBoost (default)", "AdaBoost", "default"), ("AdaBoost (tuned)", "AdaBoost", "tuned")):
    a, f1, au, tt = clf_test(mdl, pref)
    rows.append([nm, f"{a:.3f}", f"{f1:.3f}", f"{au:.3f}", f(tt, 1)])
for m, nm in (("rf", "Random Forest (tuned, advanced)"), ("xgboost", "XGBoost (tuned, advanced)")):
    d = adv[(adv.task == "clf") & (adv.model == m) & (adv.split == "test")]
    rows.append([nm, f"{adv_test('clf', m, 'accuracy'):.3f}", f"{adv_test('clf', m, 'f1_macro'):.3f}",
                 f"{adv_test('clf', m, 'roc_auc_ovr'):.3f}", f(float(d.train_time.iloc[0]), 1)])
story += [table(rows, [6.3 * cm, 2.4 * cm, 2.6 * cm, 3 * cm, 2.4 * cm]),
          P("Test-set results; metrics are macro-averaged over the three classes (one-vs-rest for ROC-AUC). Specificity, precision, recall and confusion matrices "
            "are in <i>results/classification.csv</i> and the classification notebook.", SMALL),
          P("Logistic Regression gives class probabilities and a baseline of F1 0.731 (tuning its C value changes nothing). Tuning the tree (depth 14, cost-complexity pruning) "
            "and AdaBoost (depth-4 trees, 71 estimators, learning rate 0.63) lifts F1 to 0.773 and 0.780. Random Forest and XGBoost reach F1 0.842 and are the best classifiers.")]

story.append(P("4.3 Clustering", H2))
fin = clu[clu.experiment == "final"].set_index("metric")["value"]
story += [P("Clustering uses the input features only (no price, no class) with the shared preprocessing pipeline (IQR clipping, scaling, one-hot encoding), fitted on the training data. K-Means++ was run for k = 2 to 10. "
            "The elbow is at k = 4 (the inertia drop from k = 3 to 4 is about 15,600, from 4 to 5 about 7,300) and Davies-Bouldin is best at k = 4. Silhouette is highest at k = 2 "
            "but all silhouettes are low (about 0.2), which means the groups overlap; we chose k = 4 because it gives balanced, interpretable segments and is not forced to equal the three price classes. "
            f"Final K-Means++ (k = 4): silhouette {fin['silhouette']:.3f}, Davies-Bouldin {fin['davies_bouldin']:.3f}, Calinski-Harabasz {fin['calinski_harabasz']:,.0f}.")]
rows = [["Cluster", "Districts", "Median income", "House value ($)", "Latitude", "Profile"]]
for _, r in prof.iterrows():
    rows.append([int(r.cluster), f(r.rows), f"{r.median_income:.2f}", f(r.house_value), f"{r.latitude:.1f}", r["name"]])
story += [table(rows, [1.4 * cm, 1.9 * cm, 2.2 * cm, 2.5 * cm, 1.7 * cm, 6.8 * cm]),
          P("Cluster profiles (medians). House value is shown only for interpretation; it was not a clustering input.", SMALL),
          fig(RES / "cluster_map.png", "Clusters on the map (longitude and latitude).", 11 * cm)]

# ----------------------------------------------------------------------------- 5 experiments
story += [PageBreak(), P("5. Experimental analysis", H1),
          P("Each experiment changes one factor with the same splits and folds. Numbers are cross-validation (CV) results on the training data unless stated.")]
lin = feat[(feat.model == "LinearRegression") & (feat.split == "cv5_train") & (feat.metric == "rmse")]
e04_orig = lin[lin.setting.str.startswith("original")].value.iloc[0]
e04_all = lin[lin.setting == "+3 ratios + city distances + log counts"].value.iloc[0]
pc = clu[clu.experiment == "E05_pca"]
pr = lambda s, m: float(pc[(pc.model == "linear_regression") & (pc.setting.str.startswith(s))].query("metric == @m").value.iloc[0])
e08 = clu[clu.experiment == "E08_init"]
it = e08.query("metric == 'n_iter'").groupby("model").value.agg(["mean", "std"])
inr = e08.query("metric == 'inertia'").groupby("model").value.mean()
e09 = clu[clu.experiment == "E09_same_sample"].pivot_table(index="model", columns="metric", values="value")
rows = [["Exp.", "Comparison", "Result"],
        ["E01", "Missing values: KNN, mean, median imputation", "RMSE 68,690 / 68,873 / 68,881; differences are below fold noise, median kept"],
        ["E02", "Outliers: none vs IQR vs Z-score", "RMSE 68,881 / 67,307 / 66,855; clipping helps, rows are never deleted"],
        ["E03", "Scaling: none vs standard vs min-max", "RMSE 68,881 / 68,881 / 69,008; scaling only for linear models and clustering"],
        ["E04", "Features: original vs engineered/selected (Linear Regression)", f"CV RMSE {f(e04_orig)} to {f(e04_all)} with ratios, city distances and log counts; test RMSE 67,347 to 62,130 (Decision Tree 59,045 to 55,195)"],
        ["E05", "PCA vs no PCA", f"Linear Regression RMSE {f(pr('pca=None', 'rmse'))} (none), {f(pr('pca=0.99', 'rmse'))} (99%), {f(pr('pca=0.95', 'rmse'))} (95%), {f(pr('pca=0.9', 'rmse'))} (90%): PCA hurts regression; Logistic accuracy 0.737 to 0.729 (99%) and 0.657 (90%); K-Means silhouette 0.200 to 0.217 (90%, 6 components) with ARI 0.988 to the original clusters"],
        ["E06", "Default vs tuned hyper-parameters", f"Tuning helps the tree and boosting models (Logistic Regression is unchanged): e.g. XGBoost CV RMSE {f(adv_cv('reg', 'xgboost', 'default', 'rmse'))} to {f(adv_cv('reg', 'xgboost', 'tuned', 'rmse'))}; classification tree F1 0.738 to 0.773, AdaBoost 0.711 to 0.780"],
        ["E07", "Single decision tree vs AdaBoost", "Classification F1 0.773 vs 0.780; regression RMSE 56,923 vs 48,778 (tuned). Default AdaBoost is worse than a tree, tuned it wins"],
        ["E08", "K-Means random vs K-Means++ (10 seeds each)", f"Same final inertia (about {inr.iloc[0]:,.0f}) and silhouette 0.200; iterations to converge {it.loc['kmeans_k-means++', 'mean']:.1f} (+/- {it.loc['kmeans_k-means++', 'std']:.1f}) for K-Means++ vs {it.loc['kmeans_random', 'mean']:.1f} (+/- {it.loc['kmeans_random', 'std']:.1f}) for random: K-Means++ is more stable (smaller spread, 41 vs 60 worst case) but the final quality is equal on this well-behaved data"],
        ["E09", "K-Means++ vs hierarchical (same 2,000 districts)", f"Silhouette K-Means++ {e09.loc['kmeans++', 'silhouette']:.3f}; Ward 0.154, average 0.203, complete 0.098. Agreement with K-Means (ARI): Ward {e09.loc['hierarchical_ward', 'ari_vs_kmeans']:.2f}, complete {e09.loc['hierarchical_complete', 'ari_vs_kmeans']:.2f}, average {e09.loc['hierarchical_average', 'ari_vs_kmeans']:.2f}. Ward gives balanced clusters; average has a higher silhouette only because it made tiny clusters"]]
story += [table(rows, [1.2 * cm, 4.6 * cm, 10.7 * cm]), Spacer(1, 6),
          P("<b>Evaluation protocol.</b> Regression metrics: MAE, MSE, RMSE and R<super>2</super>. Classification: accuracy, precision, recall, F1, specificity and ROC-AUC, "
            "macro-averaged. Clustering: silhouette, Davies-Bouldin and Calinski-Harabasz. Training time, inference time and model size are recorded in the result files. "
            "The random seed is 42 everywhere and library versions are fixed in <i>requirements.txt</i> and <i>models/model_info.json</i>."),
          P("<b>Advanced extension (mandatory).</b> We added Random Forest (bagging of decorrelated trees, averaging reduces variance) and XGBoost (gradient boosting: each tree "
            "fits the residual errors of the previous ones, with regularization). They were compared fairly with the studied models on the same splits and folds, both default and tuned. "
            "They are the best models in both supervised tasks; the cost is more training time and, for Random Forest, a model of about 21 MB for regression.")]

# ----------------------------------------------------------------------------- 6 application
story += [PageBreak(), P("6. Application", H1),
          P("The application is built with Streamlit (<i>streamlit run app/app.py</i>). Workflow: new data, input validation, saved preprocessing pipeline, trained model, "
            "prediction or analysis, user-facing results. Models are loaded from <i>models/</i> and never retrained at start-up."),
          table([["Page", "What it does"],
                 ["Overview", "Project summary and the models found in models/"],
                 ["Data Exploration", "Dataset statistics and the interactive EDA figures"],
                 ["Predict", "Manual entry of one district; regression value, class label with probabilities, cluster; the user picks the model for each task"],
                 ["Batch CSV", "Upload a CSV, see validation messages, get predictions and download the results"],
                 ["Clusters", "Cluster profiles, map and clustering metrics; new records get a cluster through Predict and Batch CSV (K-Means)"],
                 ["Model Comparison", "Regression, classification, clustering tables and charts, SHAP and robustness tabs"]], widths=[3.6 * cm, 12.9 * cm]),
          Spacer(1, 6),
          P("<b>Validation and error handling.</b> Columns can be in any order and extra columns are dropped. Missing required columns (latitude, longitude, median_income, households, "
            "population), non-numeric values and negative values produce clear error messages and stop the prediction. Empty optional values are filled with the training median, "
            "unknown <i>ocean_proximity</i> values are accepted with a warning, and values outside the usual range trigger a warning. Seven ready-made test files are in "
            "<i>tests/samples/</i>: valid, missing values, unknown category, extreme values, reordered columns, invalid input and missing required column.")]
for fn, cap in SHOTS:
    if fn in OPTIONAL_SHOTS and not (SHOTDIR / fn).exists():
        continue
    story.append(shot(fn, cap))

# ----------------------------------------------------------------------------- 7 bonus
bx = shap[(shap.task == "reg") & (shap.model == "xgboost") & (shap.view == "all")].sort_values("mean_abs_shap", ascending=False).head(5)
bc = shap[(shap.task == "clf") & (shap.model == "rf") & (shap.view == "high")].sort_values("mean_abs_shap", ascending=False).head(5)
story += [PageBreak(), P("7. Bonus challenges (three completed)", H1), P("7.1 Explainable AI (SHAP)", H2),
          P("<b>Purpose.</b> Explain individual predictions and global feature effects of the best models. <b>Implementation.</b> <i>src/make_shap.py</i> computes SHAP values from the saved "
            "pipelines (TreeExplainer on a random test sample: 300 districts for XGBoost, 150 for Random Forest) and saves beeswarm, bar and waterfall plots in <i>results/shap/</i>; "
            "they are shown in the application. <b>Evaluation.</b> For the regression model the most influential inputs are "
            + ", ".join(f"{r.feature} ({r.mean_abs_shap:,.0f} USD)" for r in bx.itertuples()) + ". For the 'high' price class in the Random Forest they are "
            + ", ".join(f"{r.feature} ({r.mean_abs_shap:.3f})" for r in bc.itertuples()) +
            ". This agrees with the EDA: income and location dominate. <b>Limitation.</b> SHAP describes what the model uses, not causes in the housing market, and was computed on samples."),
          fig_pair(FIG.parent / "shap" / "reg_xgboost_beeswarm_all.png", FIG.parent / "shap" / "clf_rf_waterfall_example.png",
                   "Global effects (XGBoost, regression).", "One explained prediction (Random Forest)."),
          P("7.2 Automatic model selection", H2),
          P("<b>Purpose.</b> Choose the deployed model by a defined rule instead of by hand. <b>Implementation.</b> <i>src/select_best.py</i> reads every result file in the team format, keeps only tuned "
            "models scored by cross-validation (experiment E06), and selects the lowest CV RMSE for regression and the highest CV macro-F1 for classification, among models that were actually saved. "
            "The test split is never used. The result is written to <i>models/best.json</i> and read by the application: XGBoost for regression (CV RMSE 43,741) and Random Forest "
            "for classification (CV F1 0.837). <b>Limitation.</b> Selection covers the saved models only and does not trade accuracy against speed or size."),
          P("7.3 Robustness testing", H2),
          P("<b>Purpose.</b> Check how the final models behave when inputs are degraded. <b>Implementation.</b> <i>src/robustness_final.py</i> loads the models from <i>best.json</i> (trained on clean data) "
            "and scores the test split after controlled perturbation at three severity levels: missing values (share of each numeric column blanked), Gaussian noise (share of the column "
            "standard deviation) and extreme values (income multiplied by 5 in severity/10 of the rows). Severity 0 is the clean reference. An earlier Ridge-baseline study is in "
            "<i>notebooks/07_robustness.ipynb</i>.")]
rows = [["Perturbation", "Severity", "RMSE ($)", "Change", "F1 (macro)", "Change"]]
nm = {"missing": "Missing values", "noise": "Gaussian noise", "extreme": "Extreme values"}
for r in rob.itertuples():
    rows.append([nm[r.perturbation], f"{r.severity:.0%}" if r.severity else "clean", f(r.reg_rmse), f"{r.reg_rmse_change_pct:+.1f}%",
                 f"{r.clf_f1_macro:.3f}", f"{r.clf_f1_macro_change_pct:+.1f}%"])
story += [table(rows, [3.6 * cm, 2.2 * cm, 2.8 * cm, 2.4 * cm, 2.8 * cm, 2.4 * cm]), Spacer(1, 4),
          P("<b>Findings.</b> The tree-based models tolerate extreme values well (F1 falls by about 1% at the highest level) but are sensitive to noise on every feature "
            "(F1 -29% and RMSE +142% at 30%) and to many missing values (RMSE +88% at 30%). This is why the application requires five key inputs (the team observed errors rising sharply when households or population were missing) and warns "
            "about out-of-range values. <b>Limitation.</b> The perturbations are synthetic, applied to the test split only, and the models were not retrained on perturbed data.")]

# ----------------------------------------------------------------------------- 8 limitations and code
story += [P("8. Limitations and future work", H1),
          P("The data is from 1990 and at district level; values and age are capped; ISLAND is almost empty. Tuned boosting models are accurate but less transparent than linear models. "
            "Hierarchical clustering cannot assign new records, so only K-Means++ serves new data. Silhouette scores for the clusters are low (about 0.2), so clusters describe tendencies, not sharp groups. "
            "Future work: newer data, a threshold slider for the classifier, automated retraining and drift monitoring."),
          P("9. Source code and reproduction", H1),
          P(f"Repository: {REPO}. Structure: <i>data/</i>, <i>notebooks/</i> (01-07), <i>src/</i>, <i>models/</i>, <i>results/</i>, <i>app/</i>, <i>tests/samples/</i>, <i>report/</i>. "
            "Install with <i>pip install -r requirements.txt</i> (scikit-learn 1.6.1 is required for the saved models), launch with <i>streamlit run app/app.py</i>, "
            "and reproduce the scripts with <i>python -m src.select_best</i>, <i>python -m src.make_shap</i> and <i>python -m src.robustness_final</i>. "
            "A demonstration video of the full workflow is in demo/demo_video.mp4.")]


def footer(c, d):
    c.saveState()
    c.setFont("Helvetica", 8)
    c.setFillColor(colors.HexColor("#666666"))
    c.drawString(2 * cm, 1.1 * cm, "Benha National University | Advanced Machine Learning | " + TITLE)
    c.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {d.page}")
    c.restoreState()


doc = BaseDocTemplate(str(ROOT / "report" / "report.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                      topMargin=1.8 * cm, bottomMargin=1.8 * cm, title=TITLE, author="Project team")
frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f")
doc.addPageTemplates([PageTemplate(id="p", frames=[frame], onPage=footer)])
doc.build(story)
print("Wrote report/report.pdf")
