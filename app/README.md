# Application

```bash
streamlit run app/app.py     # from the repository root
```
- `app.py`: page navigation. `views/`: one file per page. `app_core/`: model registry, validation, inference, data and result loading.
- Saved models are discovered automatically in `models/` (`<task>_<name>.joblib`, task = reg | clf | cluster).
- Input flow: new data -> validation (`src/serving.py`) -> saved pipeline -> prediction -> results and CSV export.
