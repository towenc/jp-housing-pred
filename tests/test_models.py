import numpy as np
import pyarrow as pa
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


@pytest.fixture
def train_data():
    X = pa.table({
        "pref": ["13", "13", "27"],
    })
    y = pa.array([10.0, 12.0, 14.0])
    return X, y

# ------------ GlobalMean ------------
def test_global_mean(train_data):
    # Arrange
    X, y = train_data

    # Act
    model = GlobalMean().fit(X, y)
    preds = model.predict(X)

    # Assert
    assert np.all(preds == np.array([12.0, 12.0, 12.0]))

# ------------ GroupMean ------------
def test_group_mean(train_data):
    # Arrange
    X, y = train_data

    # Act 
    model = GroupMean("pref").fit(X, y)
    preds = model.predict(X)

    # Assert
    assert np.all(preds == np.array([11.0, 11.0, 14.0]))

def test_group_mean_unseen_val(train_data):
    # Arrange
    X, y = train_data
    X_unseen = pa.table({
        "pref": ["99"]
    })

    # Act
    model = GroupMean("pref").fit(X, y)
    preds = model.predict(X_unseen)

    # Assert
    assert np.all(preds == np.array([12.0]))

def test_group_mean_missing_col(train_data):
    # Arrange
    X, y = train_data
    model = GroupMean("random_col")

    # Act / Assert
    with pytest.raises(KeyError):
        model.fit(X, y)

# ------------ RidgeRegressor ------------
@pytest.fixture
def small_data():
    X = pa.table({
        "area": [65.0, 80.0, None, 120.0, 45.0],
        "pref": ["13", "13", "27", "27", "15"]
    })
    y = pa.array([10.0, 12.0, 14.0, 16.0, 8.0])
    return X, y

def test_ridge_shape(small_data):
    # Arrange
    X, y = small_data

    # Act
    model = RidgeRegressor(numeric=("area",), categorical=("pref",)).fit(X, y)
    preds = model.predict(X)

    # Assert
    assert preds.shape == (X.num_rows,)

def test_ridge_unseen_cat(small_data):
    # Arrange
    X, y = small_data
    X_unseen = pa.table({
        "area": [70.0],
        "pref": ["99"]
    })

    # Act
    model = RidgeRegressor(numeric=("area",), categorical=("pref",)).fit(X, y)
    preds = model.predict(X_unseen)

    # Assert
    assert np.all(np.isfinite(preds))

def test_ridge_nulls(small_data):
    # Arrange
    X, y = small_data
    X_null = pa.table({
        "area": [70, None],
        "pref": ["13", "13"]
    })

    # Act
    model = RidgeRegressor(numeric=("area",), categorical=("pref",)).fit(X, y)
    preds = model.predict(X_null)

    # Assert
    assert np.all(np.isfinite(preds))

def test_ridge_numeric_inputs(small_data):
    # Arrange
    X, y = small_data
    X_test = pa.table({
        "area": [50.0, 110.0],
        "pref": ["13", "13"]
    })

    # Act
    model = RidgeRegressor(numeric=("area",), categorical=("pref",)).fit(X,y)
    preds = model.predict(X_test)

    # Assert
    assert preds[1] > preds[0]

def test_ridge_categorical_inputs(small_data):
    # Arrange
    X, y = small_data
    X_test = pa.table({
        "area": [70.0, 70.0],
        "pref": ["27", "13"]
    })

    # Act
    model = RidgeRegressor(numeric=("area",), categorical=("pref",)).fit(X, y)
    preds = model.predict(X_test)

    # Assert
    assert preds[0] > preds[1]

# ------------ DecisionTree ------------
def test_dt_shape(small_data):
    # Arrage
    X, y = small_data

    # Act
    model = DecisionTree(numeric=("area",), categorical=("pref",)).fit(X, y)
    preds = model.predict(X)

    #Assert
    assert preds.shape == (X .num_rows,)

def test_dt_unseen_cat(small_data):
    # Arrange
    X, y = small_data
    X_unseen = pa.table({
        "area": [70.0],
        "pref": ["99"]
    })

    # Act
    model = DecisionTree(numeric=("area",), categorical=("pref",)).fit(X, y)
    preds = model.predict(X_unseen)

    # Assert
    assert np.all(np.isfinite(preds))

def test_dt_nulls(small_data):
    # Arrange
    X, y = small_data
    X_null = pa.table({
        "area": [70, None, 60, None],
        "pref": ["13", "13", None, None]
    })

    # Act
    model = DecisionTree(numeric=("area",), categorical=("pref",)).fit(X, y)
    preds = model.predict(X_null)

    # Assert
    assert np.all(np.isfinite(preds))

# ------------ RandomForest ------------
def test_rf_shape(small_data):
    # Arrage
    X, y = small_data

    # Act
    model = RandomForest(numeric=("area",), categorical=("pref",)).fit(X, y)
    preds = model.predict(X)

    #Assert
    assert preds.shape == (X .num_rows,)

def test_rf_unseen_cat(small_data):
    # Arrange
    X, y = small_data
    X_unseen = pa.table({
        "area": [70.0],
        "pref": ["99"]
    })

    # Act
    model = RandomForest(numeric=("area",), categorical=("pref",)).fit(X, y)
    preds = model.predict(X_unseen)

    # Assert
    assert np.all(np.isfinite(preds))

def test_rf_nulls(small_data):
    # Arrange
    X, y = small_data
    X_null = pa.table({
        "area": [70, None, 60, None],
        "pref": ["13", "13", None, None]
    })

    # Act
    model = RandomForest(numeric=("area",), categorical=("pref",)).fit(X, y)
    preds = model.predict(X_null)

    # Assert
    assert np.all(np.isfinite(preds))

# ------------ LGBM ------------
def test_lgbm_shape(small_data):
    # Arrage
    X, y = small_data

    # Act
    model = LGBM(numeric=("area",), categorical=("pref",), verbose=-1).fit(X, y)
    preds = model.predict(X)

    #Assert
    assert preds.shape == (X .num_rows,)

def test_lgbm_unseen_cat(small_data):
    # Arrange
    X, y = small_data
    X_unseen = pa.table({
        "area": [70.0],
        "pref": ["99"]
    })

    # Act
    model = LGBM(numeric=("area",), categorical=("pref",), verbose=-1, min_child_samples=1, min_data_in_bin=1).fit(X, y)
    preds = model.predict(X_unseen)

    # Assert
    assert np.all(np.isfinite(preds))

def test_lgbm_nulls(small_data):
    # Arrange
    X, y = small_data
    X_null = pa.table({
        "area": [70, None, 60, None],
        "pref": ["13", "13", None, None]
    })
    # Act
    model = LGBM(numeric=("area",), categorical=("pref",), verbose=-1, min_child_samples=1, min_data_in_bin=1).fit(X, y)
    preds = model.predict(X_null)

    # Assert
    assert np.all(np.isfinite(preds))

def test_lgbm_cat_idx():
    # Arrange / Act
    model = LGBM(numeric=("a", "b", "c",), categorical=("d", "e",), verbose=-1)
    # Assert
    assert model.cat_idx == [3, 4]

def test_lgbm_eval_set_logs_history(small_data):
    # Arrange
    X, y = small_data

    # Act
    model = LGBM(
        numeric=("area",), categorical=("pref",), n_estimators=5, min_child_samples=1, min_data_in_bin=1).fit(X, y, eval_set=(X, y)
    )

    # Assert
    assert len(model.history_) == 5
    for row in model.history_:
        assert set(row.keys()) == {"iter_train_rmse", "iter_val_rmse"}
    assert model.best_iteration_ == 5

def test_lgbm_early_stopping(small_data):
    # Arrange
    X, y = small_data
    y_val = pa.array([-10.0, -12.0, -14.0, -16.0, -8.0])

    # Act
    model = LGBM(
        numeric=("area",), categorical=("pref",), n_estimators=50,
        early_stopping_rounds=3, learning_rate=0.5,
        min_child_samples=1, min_data_in_bin=1, verbose=-1,
    ).fit(X, y, eval_set=(X, y_val))
    preds = model.predict(X)

    # Assert
    assert len(model.history_) < 50
    assert len(model.history_) == model.best_iteration_ + 3
    rmse = float(np.sqrt(np.mean((preds - np.asarray(y_val)) ** 2)))
    assert rmse == pytest.approx(model.history_[model.best_iteration_ - 1]["iter_val_rmse"])

# ------------ CatBoost ------------
def test_cat_shape(small_data):
    # Arrage
    X, y = small_data

    # Act
    model = CatBoost(numeric=("area",), categorical=("pref",), verbose=0).fit(X, y)
    preds = model.predict(X)

    #Assert
    assert preds.shape == (X .num_rows,)

def test_cat_unseen_cat(small_data):
    # Arrange
    X, y = small_data
    X_unseen = pa.table({
        "area": [70.0],
        "pref": ["99"]
    })

    # Act
    model = CatBoost(numeric=("area",), categorical=("pref",), verbose=0).fit(X, y)
    preds = model.predict(X_unseen)

    # Assert
    assert np.all(np.isfinite(preds))

def test_cat_nulls(small_data):
    # Arrange
    X, y = small_data
    X_null = pa.table({
        "area": [70, None, 60, None],
        "pref": ["13", "13", None, None]
    })

    # Act
    model = CatBoost(numeric=("area",), categorical=("pref",), verbose=0).fit(X, y)
    preds = model.predict(X_null)

    # Assert
    assert np.all(np.isfinite(preds))

def test_cat_process_fills_nulls():
    # Arrange
    X = pa.table({
        "area": [70.0, None],
        "pref": ["13", None],
        "has_L": [True, None],
    })
    model = CatBoost(numeric=("area",), categorical=("pref", "has_L"))

    # Act
    df = model.cat_process(X)

    # Assert
    assert df["pref"].tolist() == ["13", "missing"]
    assert df["has_L"].tolist() == ["True", "missing"]

def test_cat_eval_set_logs_history(small_data):
    # Arrange
    X, y = small_data

    # Act
    model = CatBoost(
        numeric=("area",), categorical=("pref",), iterations=5, verbose=0,
    ).fit(X, y, eval_set=(X, y))

    # Assert
    assert len(model.history_) == 5
    for row in model.history_:
        assert set(row.keys()) == {"iter_train_rmse", "iter_val_rmse"}
    assert 1 <= model.best_iteration_ <= 5


def test_cat_early_stopping(small_data):
    # Arrange
    X, y = small_data
    y_val = pa.array([-10.0, -12.0, -14.0, -16.0, -8.0])

    # Act
    model = CatBoost(
        numeric=("area",), categorical=("pref",), iterations=50,
        early_stopping_rounds=3, learning_rate=0.5, verbose=0,
    ).fit(X, y, eval_set=(X, y_val))
    preds = model.predict(X)

    # Assert
    assert len(model.history_) < 50
    assert len(model.history_) == model.best_iteration_ + 3
    rmse = float(np.sqrt(np.mean((preds - np.asarray(y_val)) ** 2)))
    assert rmse == pytest.approx(model.history_[model.best_iteration_ - 1]["iter_val_rmse"])

# ------------ MLP ------------
def test_mlp_shape(small_data):
    # Arrange
    X, y = small_data

    # Act
    model = MLP(
        numeric=("area",),
        categorical=("pref",),
        epochs=2,
        batch_size=2,
        device="cpu",
    ).fit(X,y)
    preds = model.predict(X)

    # Assert
    assert preds.shape == (X.num_rows,)
    assert np.all(np.isfinite(preds))

def test_mlp_unseen_cat(small_data):
    # Arrange
    X, y = small_data
    X_unseen = pa.table({
        "area": [70.0],
        "pref": ["99"]
    })

    # Act
    model = MLP(
        numeric=("area",),
        categorical=("pref",),
        epochs=2,
        batch_size=2,
        device="cpu",
    ).fit(X,y)
    preds = model.predict(X_unseen)

    # Assert
    assert np.all(np.isfinite(preds))

def test_mlp_nulls(small_data):
    # Arrange
    X, y = small_data
    X_null = pa.table({
        "area": [70, None, 60, None],
        "pref": ["13", "13", None, None]
    })

    # Act
    model = MLP(
        numeric=("area",),
        categorical=("pref",),
        epochs=2,
        batch_size=2,
        device="cpu",
    ).fit(X,y)
    preds = model.predict(X_null)

    # Assert
    assert np.all(np.isfinite(preds))

def test_mlp_eval_set_logs_val_history(small_data):
    # Arrange
    X, y = small_data

    # Act
    model = MLP(
        numeric=("area",),
        categorical=("pref",),
        epochs=3,
        batch_size=2,
        device="cpu",
    ).fit(X, y, eval_set=(X, y))
    preds = model.predict(X)

    # Assert
    assert len(model.history_) == 3
    for row in model.history_:
        assert set(row.keys()) == {
            "epoch_train_loss", "epoch_train_rmse", "epoch_val_loss", "epoch_val_rmse"
        }
    assert 1 <= model.best_epoch_ <= 3

    # Verify that best-epoch weights are restored
    rmse = float(np.sqrt(np.mean((preds - np.asarray(y)) ** 2)))
    assert rmse == pytest.approx(model.history_[model.best_epoch_ - 1]["epoch_val_rmse"], rel=1e-4)

def test_mlp_early_stopping(small_data):
    # Arrange
    X, y = small_data

    # Act (lr=0.0 means val loss never improves after epoch 1 -> stops after patience=2)
    model = MLP(
        numeric=("area",),
        categorical=("pref",),
        epochs=20,
        patience=2,
        lr=0.0,
        batch_size=2,
        device="cpu",
    ).fit(X, y, eval_set=(X, y))

    # Assert
    assert len(model.history_) == 3
    assert model.best_epoch_ == 1   

