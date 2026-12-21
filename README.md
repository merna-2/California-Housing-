# California Housing: Advanced Machine Learning Project

End-to-end ML system on the California Housing dataset (20,640 districts, 10 columns):
**regression** (median house value in USD), **classification** (price band: low / medium / high) and
**clustering** (district segments), with a Streamlit application for non-programmers.
Benha National University, Faculty of Computer Science, Advanced Machine Learning.

## Repository structure
```
data/         housing.csv (raw), train.csv, test.csv (fixed split, seed 42)
notebooks/    01 preprocessing, 02 EDA, 03 regression, 04 classification, 05 clustering,
              06 advanced models (classification + regression), 07 robustness
src/          preprocessing.py, serving.py (validation + prediction), select_best.py,
              make_shap.py, robustness_final.py, features_e04.py, eda/
models/       saved full pipelines (reg_*, clf_*, cluster_kmeans) + best.json + model_info.json
results/      experiment tables (preprocessing, regression, classification, clustering,
              advanced, robustness_final), figures and SHAP outputs
app/          Streamlit application (app.py, app_core/, views/)
tests/samples sample CSV inputs for live testing + unit test
report/       technical report (PDF)
```

`notebooks/California_Housing_Full_Project.ipynb` is the whole project in one notebook (Parts 1 to 9: preprocessing, EDA, regression, classification, clustering and PCA, advanced models, robustness, app check). The numbered notebooks 01 to 07 are the same work as separate files.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
`scikit-learn` must be **1.6.1**; the saved models cannot be loaded with other versions.

## Dataset
California Housing (1990 census, `housing.csv`, 20,640 rows). It is included in `data/`.
Targets: `median_house_value` (regression) and `price_class` (0 low, up to $141,600; 1 medium, up to $230,000; 2 high).
Raw input columns: `longitude, latitude, housing_median_age, total_rooms, total_bedrooms, population, households,
median_income, ocean_proximity`.

## Launch the application
Run from the repository root:
```bash
streamlit run app/app.py
```
Pages: Overview, Data Exploration, Predict (manual entry), Batch CSV (upload, validation, export),
Clusters, Model Comparison (regression, classification, clustering, SHAP, robustness).
Models are loaded from `models/` and never retrained when the app starts.
Try the files in `tests/samples/` in the Batch CSV page (valid, missing values, unknown category,
extreme values, reordered columns, invalid input, missing required column).

## Reproduce the results
The notebooks in `notebooks/` run in order and write to `results/` and `models/`. Scripts (from the repository root):
```bash
python -m src.select_best          # picks the best model per task from CV results -> models/best.json
python -m src.make_shap            # SHAP plots from the saved models -> results/shap/
python -m src.robustness_final     # robustness of the final models -> results/robustness_final.csv
pytest tests/samples               # unit test
```
Random seed: 42 everywhere.

## Bonus challenges (three completed)
1. **Explainable AI (SHAP):** `src/make_shap.py`, `results/shap/`, `results/shap_importance.csv`; shown in the app (Model Comparison, SHAP tab).
2. **Automatic model selection:** `src/select_best.py` selects the best tuned model per task by cross-validation (RMSE for regression, macro F1 for classification); the test split is never used. Output: `models/best.json`, read by the app.
3. **Robustness testing:** `src/robustness_final.py` perturbs the test split (missing values, Gaussian noise, extreme values at 10%, 20%, 30% severity) and scores the final models; output `results/robustness_final.csv`, shown in the app (Robustness tab). The earlier Ridge baseline study is in `notebooks/07_robustness.ipynb`.

## Limitations
- 1990 census data at block-group level: not a model of today's housing market.
- `median_house_value` is capped at $500,001, so very expensive districts are under-represented.
- Hierarchical clustering cannot assign new records; only K-Means++ is used for new data.
- Robustness perturbations are synthetic and applied to the test split only.

## Demo video
File: [`demo/demo_video.mp4`](demo/demo_video.mp4) (screen recording of the full workflow, about 1.5 minutes).
Suggested recording script: `report/DEMO_SCRIPT.md`.

## Technical report
`report/report.pdf` (rebuild with `python report/build_report.py` after filling the team table and adding screenshots to `report/screenshots/`).
