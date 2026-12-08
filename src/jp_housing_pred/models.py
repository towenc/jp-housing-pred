
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


# Baselines
class GlobalMean:
    """Simply predicts the global mean of the target variable"""
    def __init__(self):
        self.mean_ = None
    def fit(self, X, y):
        self.mean_ = pc.mean(y).as_py()
        return self
    def predict(self, X):
        return np.full(len(X), self.mean_)

class GroupMean:
    """Predicts the mean of the target variable for each group, falling back to the global mean if the group is unseen."""
    def __init__(self, group):
        self.group = group
        self.group_mean_ = None
        self.global_mean_ = None
    def fit(self, X, y):
        t = pa.table({self.group: X[self.group], "y": y})
        self.group_mean_ = t.group_by(self.group).aggregate([("y", "mean")])
        self.global_mean_ = pc.mean(y).as_py()
        return self
    def predict(self, X):
        keys = self.group_mean_[self.group].to_pylist()
        means = self.group_mean_["y_mean"].to_pylist()
        group_means = dict(zip(keys, means))

        groups = X[self.group].to_pylist()
        preds = [group_means.get(g, self.global_mean_) for g in groups]
        return np.array(preds)
    
class RidgeRegressor:
    """"Ridge regression with preprocessing
    For numerical columns, median imputation is done for missing valuues.
    Standard scaling is applied to numerical columns after imputation.

    For categorical columns, one-hot encoding is applied after handling unknown categories.
    """
    def __init__(self, numeric=(), categorical=(), alpha=1.0):
        numeric_steps = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
        )
        categorical_steps = OneHotEncoder(handle_unknown='ignore')

        pre = ColumnTransformer([
            ("num", numeric_steps, list(numeric)),
            ("cat", categorical_steps, list(categorical)),
        ])
        self.pipe = Pipeline([
            ("pre", pre),
            ("ridge", Ridge(alpha=alpha))
        ])

    def fit(self, X, y):
        self.pipe.fit(X,y)
        return self

    def predict(self, X):
        return self.pipe.predict(X)

class DecisionTree:
    """Decision tree with preprocessing
    
    For numerical columns, no preprocessing (passthrough)
    For categorical columns, ordinal encoding done to prevent sparse rows from OneHotEncoding
    """
    def __init__(self, numeric=(), categorical=(), **params):
        self.cols = [*numeric, *categorical]
        pre = ColumnTransformer([
            ("num", "passthrough", list(numeric)),
            ("cat", OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=np.nan), list(categorical))
        ])
        self.pipe = Pipeline([
            ("pre", pre),
            ("dt", DecisionTreeRegressor(**params)),
        ])
    def fit(self, X, y):
        self.pipe.fit(X.select(self.cols).to_pandas(), y)
        return self
    def predict(self, X):
        return self.pipe.predict(X.select(self.cols).to_pandas())

class RandomForest:
    """Random forest with preprocessing
    
    For numerical columns, no preprocessing (passthrough)
    For categorical columns, ordinal encoding done to prevent sparse rows from OneHotEncoding
    """
    def __init__(self, numeric=(), categorical=(), **params):
        self.cols = [*numeric, *categorical]
        pre = ColumnTransformer([
            ("num", "passthrough", list(numeric)),
            ("cat", OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=np.nan), list(categorical))
        ])
        self.pipe = Pipeline([
            ("pre", pre),
            ("rf", RandomForestRegressor(**params)),
        ])

    def fit(self, X, y):
        self.pipe.fit(X.select(self.cols).to_pandas(), y)
        return self
    
    def predict(self, X):
        return self.pipe.predict(X.select(self.cols).to_pandas())
        
class LGBM:
    """LightGBM with preprocessing
    
    For numerical columns, no preprocessing (passthrough)
    For categorical columns, ordinal encoding done to prevent sparse rows from OneHotEncoding
    """
    def __init__(self, numeric=(), categorical=(), **params):
        self.cols = [*numeric, *categorical]
        pre = ColumnTransformer([
            ("num", "passthrough", list(numeric)),
            ("cat", OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=np.nan), list(categorical))
        ])
        self.pipe = Pipeline([
            ("pre", pre),
            ("lgbm", LGBMRegressor(**params)),
        ])
        self.cat_idx = list(range(len(numeric), len(numeric) + len(categorical)))

    def fit(self, X, y):
        self.pipe.fit(X.select(self.cols).to_pandas(), y, lgbm__categorical_feature=self.cat_idx)
        return self

    def predict(self, X):
        return self.pipe.predict(X.select(self.cols).to_pandas())

class CatBoost:
    def __init__(self, numeric=(), categorical=(), **params):
        self.cols = [*numeric, *categorical]
        self.categorical = list(categorical)
        self.model = CatBoostRegressor(
            cat_features=self.categorical,
            allow_writing_files=False,
            **params,
        )

    def cat_process(self, X):
        """CatBoost needs categorical columns as text or whole numbers and no None.
        """
        df = X.select(self.cols).to_pandas()
        df[self.categorical] = df[self.categorical].fillna("missing")
        df[self.categorical] = df[self.categorical].astype(str)
        return df

    def fit(self, X, y):
        self.model.fit(self.cat_process(X), np.asarray(y))
        return self

    def predict(self, X):
        return self.model.predict(self.cat_process(X))