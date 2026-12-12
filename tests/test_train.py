import mlflow
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from jp_housing_pred.models import (
    LGBM,
    MLP,
    CatBoost,
    DecisionTree,
    GlobalMean,
    GroupMean,
    RandomForest,
    RidgeRegressor,
)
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

def test_build_model_decision_tree():
    # Arrange
    entry = {
        "name": "decision_tree",
        "numeric": ["floor_area", "age"],
        "categorical": ["pref"],
        "max_depth": 10,
        "random_state": 42,
    }

    # Act
    model = build_model(entry)

    # Assert
    assert isinstance(model, DecisionTree)
    params = model.pipe.named_steps["dt"].get_params()
    assert params["max_depth"] == 10
    assert params["random_state"] == 42

    cols = {name: c for name, _, c in model.pipe.named_steps["pre"].transformers}
    assert cols == {"num": ["floor_area", "age"], "cat": ["pref"]}

def test_build_model_random_forest():
    # Arrange
    entry = {
        "name": "random_forest",
        "numeric": ["floor_area", "age"],
        "categorical": ["pref"],
        "n_estimators": 20,
        "max_depth": 15,
    }

    # Act
    model = build_model(entry)

    # Assert
    assert isinstance(model, RandomForest)
    params = model.pipe.named_steps["rf"].get_params()
    assert params["n_estimators"] == 20
    assert params["max_depth"] == 15

    cols = {name: c for name, _, c in model.pipe.named_steps["pre"].transformers}
    assert cols == {"num": ["floor_area", "age"], "cat": ["pref"]}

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

def test_build_model_catboost():
    # Arrange
    entry = {
        "name": "catboost",
        "numeric": ["floor_area", "age"],
        "categorical": ["pref", "MunicipalityCode"],
        "iterations": 50,
        "depth": 6,
    }

    # Act
    model = build_model(entry)

    # Assert
    assert isinstance(model, CatBoost)
    assert model.cols == ["floor_area", "age", "pref", "MunicipalityCode"]
    assert model.categorical == ["pref", "MunicipalityCode"]

    params = model.model.get_params()
    assert params["iterations"] == 50
    assert params["depth"] == 6

def test_build_model_mlp():
    # Arrange
    entry = {
        "name": "mlp",
        "numeric": ["floor_area", "age"],
        "categorical": ["pref", "MunicipalityCode"],
        "hidden_dims": [64, 32],
        "lr": 0.001,
        "epochs": 5,
    }

    # Act
    model = build_model(entry)

    # Assert
    assert isinstance(model, MLP)
    assert model.numeric == ["floor_area", "age"]
    assert model.categorical == ["pref", "MunicipalityCode"]
    assert model.hidden_dims == (64, 32)
    assert model.lr == 0.001
    assert model.epochs == 5

# ------------ train() ------------
@pytest.fixture
def train_env(tmp_path, monkeypatch):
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

def test_train_logs_val_preds_to_mlflow(train_env):
    # Arrange
    cfg = {
        "experiment": "test_preds",
        "data": {"folder": "unused", "train_split": "train", "eval_split": "validation"},
        "models": [{"name": "global_mean"}],
    }

    # Act
    train(cfg)

    # Assert
    runs = mlflow.search_runs(experiment_names=["test_preds"])
    run_id = runs.iloc[0]["run_id"]
    preds_path = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="val_preds.parquet"
    )
    preds_table = pq.read_table(preds_path)

    assert set(preds_table.column_names) == {
        "log_price", "pref", "year", "quarter", "pred_log_price",
    }
    assert len(preds_table) == 2
    assert preds_table["pred_log_price"].to_pylist() == pytest.approx([11.0, 11.0])
    assert preds_table["log_price"].to_pylist() == pytest.approx([11.0, 13.0])

def test_train_skips_preds_when_log_preds_false(train_env):
    # Arrange
    cfg = {
        "experiment": "test_no_preds",
        "log_preds": False,
        "data": {"folder": "unused", "train_split": "train", "eval_split": "validation"},
        "models": [{"name": "global_mean"}],
    }

    # Act
    train(cfg)

    # Assert
    runs = mlflow.search_runs(experiment_names=["test_no_preds"])
    run_id = runs.iloc[0]["run_id"]
    artifact_paths = [a.path for a in mlflow.artifacts.list_artifacts(run_id=run_id)]
    assert "config.yaml" in artifact_paths
    assert "val_preds.parquet" not in artifact_paths

def test_train_logs_params_metrics_to_mlflow(train_env):
    # Arrange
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

def test_train_logs_model_when_log_model_true(train_env):
    # Arrange
    cfg = {
        "experiment": "test_log_model",
        "log_model": True,
        "data": {"folder": "unused", "train_split": "train", "eval_split": "validation"},
        "models": [{"name": "global_mean"}]
    }

    # Act
    train(cfg)

    # Assert
    runs = mlflow.search_runs(experiment_names=["test_log_model"])
    run_id = runs.iloc[0]["run_id"]
    loaded = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
    preds = loaded.predict(pd.DataFrame({"pref": ["13", "27"]}))
    assert preds == pytest.approx([11.0, 11.0])

def test_train_skips_model_by_default(train_env):
    # Arrange
    cfg = {
        "experiment": "test_no_log_model",
        "data": {"folder": "unused", "train_split": "train", "eval_split": "validation"},
        "models": [{"name": "global_mean"}]
    }

    # Act
    train(cfg)

    # Assert
    runs = mlflow.search_runs(experiment_names=["test_no_log_model"])
    run_id = runs.iloc[0]["run_id"]
    logged_models = mlflow.search_logged_models(filter_string=f"source_run_id = '{run_id}'")
    assert len(logged_models) == 0

