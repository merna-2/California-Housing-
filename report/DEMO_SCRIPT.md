# Demo video: script (5 to 7 minutes)

Record the screen with a voice-over (Windows: Xbox Game Bar `Win+G`, OBS Studio, or Zoom "record"; Mac: QuickTime).
Keep the file under 100 MB (1080p or 720p, MP4). Before recording: `pip install -r requirements.txt`, then `streamlit run app/app.py`.

| Time | Screen | Say / do |
|---|---|---|
| 0:00 | Overview page | Project name, problem (value, price band, district segments), dataset (20,640 districts), team |
| 0:30 | Data Exploration | Two or three EDA findings (income drives value, coast vs inland, value cap) |
| 1:15 | Predict | Enter a district, show regression value, class with probabilities, cluster. Switch the model for each task |
| 2:15 | Batch CSV | Upload `tests/samples/sample_valid.csv`, show predictions, download the CSV |
| 3:00 | Batch CSV, live tests | Upload in turn: `sample_missing_values.csv`, `sample_unknown_category.csv`, `sample_extreme_values.csv` (warnings), `sample_reordered_columns.csv` (works), `sample_invalid_input.csv` and `sample_missing_required_column.csv` (clear error messages) |
| 4:15 | Clusters | Cluster profiles and map |
| 4:45 | Model Comparison | Regression and classification tables, tuned vs default, Decision Tree vs AdaBoost, advanced models |
| 5:30 | SHAP tab | Which inputs drive the price |
| 6:00 | Robustness tab | Effect of missing values, noise and extreme values; mention automatic selection (`models/best.json`) |
| 6:40 | Close | Three bonus challenges: SHAP, automatic model selection, robustness. Limitations (1990 data, value cap) |
