# California Housing — Preprocessing deliverables

## Files included
- `notebooks/01_data_preprocessing.ipynb`
- `notebooks/07_robustness.ipynb`
- `results/preprocessing.csv`
- `src/preprocessing.py`: shared `load_data()` and `build_preprocessor()` interface
- `src/make_split.py`: creates fixed train/test split from the raw dataset
- `requirements.txt`: pinned versions from the environment used to assemble this bundle

## Data still required
The uploaded `Preprocessing.zip` did not include the original `housing.csv`. For that reason, `data/housing.csv`, `data/train.csv`, and `data/test.csv` are not fabricated or bundled.
Download the exact Kaggle California Housing Prices dataset used by the project and put its `housing.csv` at `data/housing.csv`.

Then run from the repository root:
```bash
pip install -r requirements.txt
python -m src.preprocessing
```
This creates a 80/20 split with `random_state=42`. Share the generated train.csv/test.csv with all team members and do not create separate splits.

## Interface
```python
from src.preprocessing import load_data, build_preprocessor, CV_REG, CV_CLF
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge

X_train, X_test, y_train, y_test = load_data("reg")
model = Pipeline([("prep", build_preprocessor()), ("model", Ridge())])
```
For classification, `load_data("clf")` maps the regression target into three roughly balanced classes based on tertiles of the training target, using the same cut points for test. Confirm this rule with the classification owner before treating it as the team's final class definition.

## Preprocessing behavior
- Numeric missing values: median imputation
- Categorical missing values: most-frequent imputation
- Categorical encoding: OneHotEncoder with `handle_unknown="ignore"`
- Numeric scaling: StandardScaler
- Fitting: fit inside CV training folds / fitted full Pipeline only; no preprocessing fit on test alone.
- Deployable estimator should be saved as one fitted Pipeline with preprocessing and model together to prevent duplicate transformations.

Note: This interface provides a practical shared scaffold; confirm preprocessing decisions with the final modeling/application owners before claiming it exactly matches a deployed model.
