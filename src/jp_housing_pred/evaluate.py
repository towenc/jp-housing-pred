import inspect
import time

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def mdape(y_true, y_pred):
    """Median absolute percentage error, in yen scale"""
    true = np.exp(y_true)
    pred = np.exp(y_pred)

    return float(np.median(np.abs(true - pred) / true))

def ppe(y_true, y_pred, p = 0.1):
    """Percentage of Predictions within Error
    Share of predictions within the specified error margins
    """
    true = np.exp(y_true)
    pred = np.exp(y_pred)

    return float(np.mean(np.abs(true - pred) / true <= p))

TARGET = "log_price"

METRICS = {
    "rmse": root_mean_squared_error,
    "mae": mean_absolute_error,
    "r2": r2_score,
    "mdape": mdape,
    "ppe": ppe
}

def evaluate(model, train, val):
    """Fit on train, predict on train & val, and return (metrics, preds_val)."""
    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET]
    X_val = val.drop(columns=[TARGET])
    y_val = val[TARGET]

    # start counting time for model training
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    if "eval_set" in inspect.signature(model.fit).parameters:
        model.fit(X_train, y_train, eval_set=(X_val, y_val))
    else:
        model.fit(X_train, y_train)
    # stop counting time for model training
    fit_seconds = time.perf_counter() - t0

    # start counting time for inference
    t0 = time.perf_counter()
    preds_val = model.predict(X_val)
    # stop counting time for inference
    predict_seconds = time.perf_counter() - t0
    preds_train = model.predict(X_train)

    train_metrics = {f"train_{name}": fn(y_train, preds_train) for name, fn in METRICS.items()}
    val_metrics = {f"val_{name}": fn(y_val, preds_val) for name, fn in METRICS.items()}

    metrics = train_metrics | val_metrics | {"fit_seconds": fit_seconds, "predict_seconds": predict_seconds}
    return metrics, preds_val