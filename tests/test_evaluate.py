import numpy as np
import pyarrow as pa
import pytest

from jp_housing_pred.evaluate import evaluate, mdape, ppe


# ------------ MdAPE ------------
def test_mdape():
    # Arrange
    y_true = np.log([60000000, 50000000, 25000000])
    y_pred = np.log([65000000, 40000000, 26000000])

    # Act
    result = mdape(y_true, y_pred)

    # Assert
    assert result == pytest.approx(1/12)

def test_mdape_perfect():
    # Arrange
    y_true = np.log([60000000, 50000000, 25000000])
    y_pred = y_true

    # Act
    result = mdape(y_true, y_pred)

    # Assert
    assert result == pytest.approx(0)

# ------------ PPE ------------
def test_ppe():
    # Arrange
    y_true = np.log([60000000, 50000000, 25000000])
    y_pred = np.log([65000000, 40000000, 26000000])

    # Act
    result = ppe(y_true, y_pred)

    # Assert
    assert result == pytest.approx(2/3)

def test_ppe_perfect():
    # Arrange
    y_true = np.log([60000000, 50000000, 25000000])
    y_pred = y_true

    # Act
    result = ppe(y_true, y_pred)

    # Assert
    assert result == pytest.approx(1)

# ------------ evaluate ------------
class StubModel:
    def __init__(self):
        self.predict_rows = []

    def fit(self, X, y):
        self.train_rows = len(X)  # store number of rows for training
        self.fit_columns = X.column_names  # store columns of input

        return self

    def predict(self, X):
        self.predict_rows.append(len(X))  # store number of rows for each prediction call
        return np.zeros(len(X))  # always returns 0

def test_evaluate():
    # Arrange
    train = pa.table({
        "area": [50, 70, 90],
        "log_price": [np.log(60000000), np.log(50000000), np.log(25000000)]
    })

    val = pa.table({
        "area": [80, 100],
        "log_price": [np.log(60000000), np.log(30000000)]
    })
    model = StubModel()

    # Act
    result, preds_val = evaluate(model, train, val)

    # Assert
    # check all metrics are present
    assert set(result.keys()) == {
        "train_rmse", "train_mae", "train_r2", "train_mdape", "train_ppe",
        "val_rmse", "val_mae", "val_r2", "val_mdape", "val_ppe",
        "fit_seconds", "predict_seconds",
    }
    assert result["fit_seconds"] >= 0
    assert result["predict_seconds"] >= 0
    # check that the model did not use the target column during fitting
    assert "log_price" not in model.fit_columns, "evaluate should not pass the target column to the model"
    # check that the model predicted on both train and val
    assert set(model.predict_rows) == {len(train), len(val)}
    # check that the model saw the correct number of training rows
    assert model.train_rows == len(train)
    # check that model scored on both y_train and y_val
    assert result["train_mae"] == pytest.approx(np.mean(train["log_price"].to_numpy())), "evaluate does not score on y_train"
    assert result["val_mae"] == pytest.approx(np.mean(val["log_price"].to_numpy())), "evaluate does not score on y_val"
    # check that preds_val is outputted
    assert np.array_equal(preds_val, np.zeros(len(val)))

class EvalSetStubModel(StubModel):
    def fit(self, X, y, eval_set=None):
        self.eval_set = eval_set
        return super().fit(X, y)

def test_evaluate_passes_eval_set():
    # Arrange
    train = pa.table({"area": [50, 70, 90], "log_price": [17.0, 17.5, 16.5]})
    val = pa.table({"area": [80, 100], "log_price": [17.2, 16.8]})
    model = EvalSetStubModel()

    # Act
    evaluate(model, train, val)

    # Assert
    assert model.eval_set is not None
    X_val, y_val = model.eval_set
    assert len(X_val) == len(val)
    assert "log_price" not in X_val.column_names
    assert y_val.to_pylist() == pytest.approx([17.2, 16.8])