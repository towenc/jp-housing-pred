import mlflow
import pyarrow as pa
import pytest

from jp_housing_pred.models import LGBM, GlobalMean, GroupMean, RidgeRegressor
from jp_housing_pred.train import build_model, train


# ------------ build_model() ------------
def test_build_model_with_params():
    # Arrange
    entry = {"name": "group_mean", "group": "pref"}

    # Act
    model = build_model(entry)

    # Assert
    assert isinstance(model, GroupMean)
    assert model.group == "pref"

def test_build_model_without_params():
    # Arrange
    entry = {"name": "global_mean"}

    # Act
    model = build_model(entry)

    # Assert
    assert isinstance(model, GlobalMean)

def test_build_model_invalid_name():
    # Arrange
    entry = {"name": "invalid_model"}

    # Act & Assert
    with pytest.raises(KeyError):
        build_model(entry)

# ------------ train() ------------
def test_train_logs_runs_to_mlflow(tmp_path, monkeypatch):
    # Arrange
    def fake_load_split(folder, split):
        if split == "train":
            return pa.table({
                "log_price": [10.0, 12.0],
                "pref": ["13", "27"],
                "year": [2025, 2025],
                "quarter": [3, 4],
            })
        return pa.table({
            "log_price": [11.0, 13.0],
            "pref": ["13", "27"],
            "year": [2026, 2026],
            "quarter": [1, 2],
        })
    
    monkeypatch.setattr("jp_housing_pred.train.load_split", fake_load_split)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")

    cfg = {
        "experiment": "test_experiment",
        "data": {"folder": "unused", "train_split": "train", "eval_split": "validation"},
        "models": [
            {"name": "global_mean"},
            {"name": "group_mean", "run_name": "group_mean_pref", "group": "pref"},
        ],
    }

    # Act
    train(cfg)

    # Assert
    runs = mlflow.search_runs(experiment_names=["test_experiment"])
    assert len(runs) == 2
    assert set(runs["params.name"]) == {"global_mean", "group_mean"}
    assert (runs["params.train_period"] == "2025Q3 - 2025Q4").all()
    assert (runs["params.validation_period"] == "2026Q1 - 2026Q2").all()

    global_run = runs[runs["params.name"] == "global_mean"].iloc[0]
    assert global_run["tags.mlflow.runName"] == "global_mean"
    assert global_run["metrics.train_rmse"] == pytest.approx(1.0)
    assert global_run["metrics.val_rmse"] == pytest.approx(2 ** 0.5)
    assert global_run["metrics.fit_seconds"] >= 0
    assert global_run["metrics.predict_seconds"] >= 0

    group_run = runs[runs["params.name"] == "group_mean"].iloc[0]
    assert group_run["tags.mlflow.runName"] == "group_mean_pref"
    assert group_run["metrics.train_rmse"] == pytest.approx(0.0)
    assert group_run["metrics.val_rmse"] == pytest.approx(1.0)

def test_build_model_ridge():
    # Arrange
    entry = {"name": "ridge", "alpha": 2.0, "numeric": ["area"], "categorical": ["pref"]}

    # Act
    model = build_model(entry)

    # Assert
    assert isinstance(model, RidgeRegressor)
    assert model.pipe.named_steps["ridge"].alpha == 2.0

    cols = {name: c for name, _, c in model.pipe.named_steps["pre"].transformers}
    assert cols == {"num": ["area"], "cat": ["pref"]}

def test_build_model_lgbm():
    # Arrange
    entry = {
        "name": "lgbm",
        "numeric": ["floor_area", "age"],
        "categorical": ["pref", "MunicipalityCode"],
        "n_estimators": 50,
        "learning_rate": 0.1,
    }

    # Act
    model = build_model(entry)

    # Assert
    assert isinstance(model, LGBM)

    params = model.pipe.named_steps["lgbm"].get_params()
    assert params["n_estimators"] == 50
    assert params["learning_rate"] == 0.1

    cols = {name: c for name, _, c in model.pipe.named_steps["pre"].transformers}
    assert cols == {"num": ["floor_area", "age"], "cat": ["pref", "MunicipalityCode"]}