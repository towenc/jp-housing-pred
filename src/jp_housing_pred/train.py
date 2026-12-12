import sys
import tempfile
from pathlib import Path

import mlflow
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from jp_housing_pred.evaluate import evaluate
from jp_housing_pred.features import PROJECT_ROOT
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
from jp_housing_pred.split import load_split, period_range

# YAML config model name -> model class
# Add new models here as needed
MODELS = {
    "global_mean": GlobalMean,
    "group_mean": GroupMean,
    "ridge": RidgeRegressor,
    "decision_tree": DecisionTree,
    "random_forest": RandomForest,
    "lgbm": LGBM,
    "catboost": CatBoost,
    "mlp": MLP,
}

def build_model(entry):
    """Builds a model instance from a configuration entry

    Args:
        entry (dict): Configuration entry containing the model name and parameters

    Returns:
        An instance of the specified model class with relevant parameters from config file
    """
    cls = MODELS[entry["name"]]
    params = {k: v for k, v in entry.items() if k not in ("name", "run_name")}
    return cls(**params)

def log_predictions(table, preds, filename="val_preds.parquet"):
    """Append predictions to a table and log as MLflow parquet artifact
    """
    preds_table = table.append_column("pred_log_price", pa.array(preds))

    # creates a temp. directory to save the parquet in for logging
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / filename
        pq.write_table(preds_table, path)
        mlflow.log_artifact(str(path))

class HousingModelWrapper(mlflow.pyfunc.PythonModel):
    """MLflow pyfunc adapter wrapping PyArrow-based models for logging/serving."""
    def __init__(self, model):
        self.model = model

    def predict(self, context, model_input):
        return self.model.predict(pa.Table.from_pandas(model_input))

def train(cfg):
    data_cfg = cfg["data"]
    data_folder = PROJECT_ROOT / data_cfg["folder"]  
    train_data = load_split(data_folder, data_cfg["train_split"])
    validation_data = load_split(data_folder, data_cfg["eval_split"])

    periods = {
        "train_period": period_range(train_data),
        "validation_period": period_range(validation_data)
    }

    print(f"Train split: {len(train_data)} samples ({periods['train_period']})")
    print(f"Validation split: {len(validation_data)} samples ({periods['validation_period']})")

    mlflow.set_experiment(cfg["experiment"])

    for entry in cfg["models"]:
        # run_name falls back to "name" if it isnt written in the yaml
        run_name = entry.get("run_name", entry["name"])
        with mlflow.start_run(run_name=run_name):

            # log parameters for current run before training
            mlflow.log_params(entry)
            mlflow.log_params(data_cfg)
            mlflow.log_params(periods)
            mlflow.log_dict(cfg, "config.yaml")

            # build and evaluate the model
            model = build_model(entry)
            metrics, preds_val = evaluate(model, train_data, validation_data) 

            # log predictions, default is True
            if cfg.get("log_preds", True):
                log_predictions(validation_data, preds_val)

            # log model, default is False
            if cfg.get("log_model", False):
                mlflow.pyfunc.log_model(
                    name="model",
                    python_model=HousingModelWrapper(model),
                )
            
            metrics_str = ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            print(f"{run_name}: {metrics_str}")

            # log metrics for the current run
            mlflow.log_metrics(metrics)

            # log learning curve for deep learning models
            for step, epoch_metrics in enumerate(getattr(model, "history_", []), start=1):
                mlflow.log_metrics(epoch_metrics, step=step)

def main():
    config_path = sys.argv[1]
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    train(cfg)

if __name__ == "__main__":
    main()
