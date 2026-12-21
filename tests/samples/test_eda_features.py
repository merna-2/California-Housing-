"""Checks for Nayera's part: EDA figures, E04 features and the results file format.

Run from the repo root:   python -m pytest tests/test_eda_features.py -q
"""
import numpy as np
import pandas as pd
import pytest

from src import eda_plots as E
from src.features_e04 import GEO, SETTINGS, add_geo, build_extended
from src.preprocessing import ROOT, load_data

TEAM_COLUMNS = ["task", "model", "experiment", "setting", "split", "metric", "value",
                "train_time", "infer_time", "size_kb"]


@pytest.fixture(scope="module")
def train():
    return E.load_train()


def test_distance_la_to_sf_is_about_560_km():
    row = pd.DataFrame({"latitude": [34.05], "longitude": [-118.24]})
    assert add_geo(row)["dist_sf_km"].iloc[0] == pytest.approx(559, abs=5)
    assert add_geo(row)["dist_la_km"].iloc[0] == pytest.approx(0, abs=0.01)


def test_extended_preprocessor_has_no_gaps_and_handles_new_category():
    X, X_test, _, _ = load_data("reg")
    prep = build_extended(geo=True, log=True).fit(X)
    odd = X_test.head(5).copy()
    odd.loc[odd.index[0], "ocean_proximity"] = "MOON"          # unseen category
    odd.loc[odd.index[1], "total_bedrooms"] = np.nan             # missing value
    Z = prep.transform(odd)
    assert not np.isnan(Z).any()
    assert Z.shape[1] == len(prep.named_steps["columns"].get_feature_names_out())


def test_every_setting_builds():
    X = load_data("reg")[0].head(300)
    for make in SETTINGS.values():
        assert make().fit_transform(X).shape[0] == 300


@pytest.mark.parametrize("name", list(E.FIGURES))
def test_figures_have_title_and_axis_labels(train, name):
    fig = E.FIGURES[name](train)
    assert fig.layout.title.text
    if name != "q4_ocean_pie":                                   # a pie has no axes
        assert fig.layout.xaxis.title.text and fig.layout.yaxis.title.text


def test_results_file_uses_team_format():
    path = ROOT / "results" / "features.csv"
    if not path.exists():
        pytest.skip("run python -m src.features_e04 first")
    res = pd.read_csv(path)
    assert list(res.columns) == TEAM_COLUMNS
    assert set(res["split"]) == {"cv5_train", "test"}
    assert res["value"].notna().all()
