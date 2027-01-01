import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from torch import nn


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
    
# Trend Models
class LinearTimeTrend:
    """Fits an OLS linear time trend
    y = slope * t + intercept
    Fits per group, falling back to the global trend for unseen groups.
    """
    def __init__(self, group_cols=("Type",), min_year=None):
        self.group_cols = (group_cols,) if isinstance(group_cols, str) else tuple(group_cols)
        self.min_year = min_year
        self.global_params_ = None
        self.group_params_ = {}

    def _time(self, X):
        year = np.asarray(X["year"], dtype=float)
        quarter = np.asarray(X["quarter"], dtype=float)
        return year + (quarter - 1.0) / 4.0

    def _fit_line(self, t, y):
        t_mean = float(np.mean(t))
        y_mean = float(np.mean(y))
        dt = t - t_mean
        denominator = float(np.dot(dt, dt))

        if denominator == 0.0:
            return 0.0, y_mean

        slope = float(np.dot(dt, y - y_mean) / denominator)
        intercept = y_mean - slope * t_mean

        return slope, intercept

    def fit(self, X, y):
        years = np.asarray(X["year"], dtype=float)
        t = self._time(X)
        y_arr = np.asarray(y, dtype=float)

        mask = None
        if self.min_year is not None:
            mask = years >= self.min_year
            if not np.any(mask):
                raise ValueError(f"No rows with year >= {self.min_year}")
            t = t[mask]
            y_arr = y_arr[mask]

        self.global_params_ = self._fit_line(t, y_arr)
        self.group_params_ = {}

        if self.group_cols:
            groups_df = X.select(list(self.group_cols)).to_pandas()
            if mask is not None:
                groups_df = groups_df.loc[mask]

            for key, idx in groups_df.groupby(list(self.group_cols), dropna=False).indices.items():
                key = key if isinstance(key, tuple) else (key,)
                if np.ptp(t[idx]) > 0:
                    self.group_params_[key] = self._fit_line(t[idx], y_arr[idx])

        return self

    def predict(self, X):
        t = self._time(X)
        global_slope, global_intercept = self.global_params_

        if not self.group_cols:
            return global_slope * t + global_intercept

        groups_df = X.select(list(self.group_cols)).to_pandas()
        preds = np.empty(len(t), dtype=float)
        for key, idx in groups_df.groupby(list(self.group_cols), dropna=False).indices.items():
            key = key if isinstance(key, tuple) else (key,)
            slope, intercept = self.group_params_.get(key, self.global_params_)
            preds[idx] = slope * t[idx] + intercept

        return preds



# Models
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
    def __init__(self, numeric=(), categorical=(), early_stopping_rounds=None, **params):
        self.cols = [*numeric, *categorical]
        self.early_stopping_rounds = early_stopping_rounds
        pre = ColumnTransformer([
            ("num", "passthrough", list(numeric)),
            ("cat", OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=np.nan), list(categorical))
        ])
        self.pipe = Pipeline([
            ("pre", pre),
            ("lgbm", LGBMRegressor(**params)),
        ])
        self.cat_idx = list(range(len(numeric), len(numeric) + len(categorical)))

    def fit(self, X, y, eval_set=None):
        pre = self.pipe.named_steps["pre"]
        est = self.pipe.named_steps["lgbm"]

        X_tr = pre.fit_transform(X.select(self.cols).to_pandas())
        y_tr = np.asarray(y)

        if eval_set is not None:
            X_val, y_val = eval_set
            X_va = pre.transform(X_val.select(self.cols).to_pandas())
            y_va = np.asarray(y_val)

            callbacks = (
                [early_stopping(self.early_stopping_rounds, verbose=False)]
                if self.early_stopping_rounds is not None
                else None
            )
            est.fit(
                X_tr,
                y_tr,
                eval_set=[(X_tr, y_tr), (X_va, y_va)],
                eval_names=["train", "val"],
                eval_metric="rmse",
                categorical_feature=self.cat_idx,
                callbacks=callbacks,
            )
            train_curve = est.evals_result_["train"]["rmse"]
            val_curve = est.evals_result_["val"]["rmse"]
            self.history_ = [
                {"iter_train_rmse": float(tr), "iter_val_rmse": float(va)}
                for tr, va in zip(train_curve, val_curve)
            ]
            self.best_iteration_ = est.best_iteration_ or len(val_curve)
        else:
            est.fit(X_tr, y_tr, categorical_feature=self.cat_idx)
            self.history_ = []
            self.best_iteration_ = None

        return self

    def predict(self, X):
        return self.pipe.predict(X.select(self.cols).to_pandas())

class CatBoost:
    def __init__(self, numeric=(), categorical=(), early_stopping_rounds=None, **params):
        self.cols = [*numeric, *categorical]
        self.categorical = list(categorical)
        self.early_stopping_rounds = early_stopping_rounds
        self.model = CatBoostRegressor(
            cat_features=self.categorical,
            allow_writing_files=False,
            **params,
        )

    def cat_process(self, X):
        """CatBoost needs categorical columns as text or whole numbers and no None."""
        df = X.select(self.cols).to_pandas()
        df[self.categorical] = df[self.categorical].fillna("missing")
        df[self.categorical] = df[self.categorical].astype(str)
        return df

    def fit(self, X, y, eval_set=None):
        X_tr = self.cat_process(X)
        y_tr = np.asarray(y)

        if eval_set is not None:
            X_val, y_val = eval_set
            self.model.fit(
                X_tr,
                y_tr,
                eval_set=(self.cat_process(X_val), np.asarray(y_val)),
                early_stopping_rounds=self.early_stopping_rounds,
                use_best_model=True,  # restores best iteration automatically
            )
            res = self.model.get_evals_result()
            self.history_ = [
                {"iter_train_rmse": float(tr), "iter_val_rmse": float(va)}

                for tr, va in zip(res["learn"]["RMSE"], res["validation"]["RMSE"])
            ]
            self.best_iteration_ = self.model.get_best_iteration() + 1  # CatBoost is 0-indexed
        else:
            self.model.fit(X_tr, y_tr)
            res = self.model.get_evals_result()
            self.history_ = [{"iter_train_rmse": float(tr)} for tr in res["learn"]["RMSE"]]
            self.best_iteration_ = None

        return self

    def predict(self, X):
        return self.model.predict(self.cat_process(X))

class TabularMLP(nn.Module):
    """Multilayer Perceptron with entity embeddings for categoricals"""
    def __init__(self, n_numeric, emb_dims, hidden_dims=(128, 64), dropout=0.1):
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(n_cat, dim) for n_cat, dim in emb_dims]
        )

        # the first embedding is for unknowns. If this is a vector of random numbers we feed the NN noise
        # this embedding is zerod.
        with torch.no_grad():
            for emb in self.embeddings:
                emb.weight[0].zero_()

        in_dim = n_numeric + sum(dim for _, dim in emb_dims)
        layers = []
        for h in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h),
                nn.LayerNorm(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x_num, x_cat):
        # convert categorical variables to embeddings
        embs = []
        for i, emb in enumerate(self.embeddings):
            ids = x_cat[:, i]
            vecs = emb(ids)
            embs.append(vecs)

        # concat numeric columns with embedding columns 
        x = torch.cat([x_num, *embs], dim=1)
        return self.net(x).squeeze(-1)

class MLP:
    def __init__(
            self,
            numeric=(),
            categorical=(),
            hidden_dims=(128,64),
            dropout=0.1,
            lr=1e-3,
            weight_decay=1e-4,
            batch_size=2048,
            epochs=10,
            patience=5,
            max_emb_dim=50,
            random_state=42,
            device=None
    ):
        self.numeric = list(numeric)
        self.categorical = list(categorical)
        self.hidden_dims = tuple(hidden_dims)
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.max_emb_dim = max_emb_dim
        self.random_state = random_state
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.num_pipe = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
        )

        # maps each categorical column's unique values to integer IDs
        # Unseen categories in validation will be -1
        # Missing values also -1
        self.cat_enc = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-1
        )

        self.net_ = None

    def _transform(self, X, fit=False):
        """Convert PyArrow table X into (x_num, x_cat) PyTorch tensors"""
        if self.numeric:
            num_df = X.select(self.numeric).to_pandas()

            if fit:
                # Learns stats from X_train and applies them to X_train
                num_arr = self.num_pipe.fit_transform(num_df)
            else:
                # Scales X_val using stats from X_train
                num_arr = self.num_pipe.transform(num_df)
            x_num = torch.tensor(num_arr, dtype=torch.float32)
        else:
            x_num = torch.empty((len(X), 0), dtype=torch.float32)

        if self.categorical:
            cat_df = X.select(self.categorical).to_pandas().astype(object)

            if fit:
                # Learns encodings from X_train and applies them to X_train
                cat_arr = self.cat_enc.fit_transform(cat_df)
            else:
                # Reuse encodings from X_train on X_val
                cat_arr = self.cat_enc.transform(cat_df)

            # shifts -1 -> 0 for unknown/missing and 0...K-1 for known categories
            x_cat = torch.tensor(cat_arr + 1, dtype=torch.long)
        else:
            x_cat = torch.empty(len(X), 0, dtype=torch.long)

        return x_num, x_cat

    def _eval_loss(self, x_num, x_cat, y_t, loss_fn):
        """Compute average MSE loss on (x_num, x_cat, y_t) in eval mode"""

        self.net_.eval()
        total_sq_error = torch.zeros((), device=self.device)
        with torch.no_grad():
            for i in range(0, len(x_num), self.batch_size):
                bx_num = x_num[i : i + self.batch_size]
                bx_cat = x_cat[i : i + self.batch_size]
                by = y_t[i: i + self.batch_size]
                loss = loss_fn(self.net_(bx_num, bx_cat), by)
                total_sq_error += loss * len(by)
            return total_sq_error.item() / len(x_num)

    def fit(self, X, y, eval_set=None):
        torch.manual_seed(self.random_state)

        x_num, x_cat = self._transform(X, fit=True)
        y_t = torch.tensor(np.asarray(y, dtype=np.float32))

        # builds embedding dimensions for each categorical variable
        # embedding dimension is (num of cats + 1, min(max emb dim, num of cats + 1 // 2))
        emb_dims = []
        if self.categorical:
            for cats in self.cat_enc.categories_:
                n_cat = len(cats) + 1 # +1 for slot 0 (unknown/missing)
                dim = min(self.max_emb_dim, (n_cat + 1) // 2)
                emb_dims.append((n_cat, dim))

        self.net_ = TabularMLP(
            n_numeric=x_num.shape[1],
            emb_dims=emb_dims,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device)

        optimizer = torch.optim.AdamW(
            self.net_.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
            fused=str(self.device).startswith("cuda"),  # merges all operations across all tensors in 1 CUDA kernel per batch (less overhead)
        )
        loss_fn = nn.MSELoss()

        # send entire dataset to GPU instead of doing DataLoader
        x_num = x_num.to(self.device)
        x_cat = x_cat.to(self.device)
        y_t = y_t.to(self.device)
        n = len(x_num)

        if eval_set is not None:
            X_val, y_val = eval_set
            xv_num, xv_cat = self._transform(X_val, fit=False)
            xv_num = xv_num.to(self.device)
            xv_cat = xv_cat.to(self.device)
            yv_t = torch.tensor(np.asarray(y_val, dtype=np.float32), device=self.device)

        best_val_loss = float("inf")
        best_state = None
        epochs_no_improve = 0
        self.best_epoch_ = None
        self.history_ = []

        for epoch in range(self.epochs):
            self.net_.train()   # reset train mode after each epoch after _eval_loss()
            total_sq_error = torch.zeros((), device=self.device)    # keeps sum on GPU to avoid per-batch CPU sync
            perm = torch.randperm(n, device=self.device)   # shuffles indexes so batches are shuffled
            for i in range(0, n, self.batch_size):

                # slicing into batches is done directly on GPU
                idx = perm[i : i + self.batch_size]
                bx_num = x_num[idx]
                bx_cat = x_cat[idx]
                by = y_t[idx]

                optimizer.zero_grad(set_to_none=True)
                preds = self.net_(bx_num, bx_cat)   # forward pass
                loss = loss_fn(preds, by)
                loss.backward()
                optimizer.step()

                total_sq_error += loss.detach() * len(by)   # detach() drops autograd graph so VRAM isnt held
            epoch_loss = total_sq_error.item() / n          # done outside for loop so GPU and CPU sync only once per epoch
            epoch_rmse = float(np.sqrt(epoch_loss))
            record = {"epoch_train_loss": epoch_loss, "epoch_train_rmse": epoch_rmse}

            if eval_set is not None:
                val_loss = self._eval_loss(xv_num, xv_cat, yv_t, loss_fn)
                val_rmse = float(np.sqrt(val_loss))
                record["epoch_val_loss"] = val_loss
                record["epoch_val_rmse"] = val_rmse

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    # save weights, bias and embeddings
                    best_state = {k: v.detach().cpu().clone() for k, v in self.net_.state_dict().items()}
                    self.best_epoch_ = epoch + 1
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

                print(f"Epoch {epoch + 1}/{self.epochs} - train_rmse={epoch_rmse:.4f}, val_rmse={val_rmse:.4f}")
            else:
                print(f"Epoch {epoch + 1}/{self.epochs} - train_rmse={epoch_rmse:.4f}")

            self.history_.append(record)

            if eval_set is not None and self.patience is not None and epochs_no_improve >= self.patience:
                print(f"Early stopping at epoch {epoch + 1} (best epoch: {self.best_epoch_})")
                break

        if best_state is not None:
            self.net_.load_state_dict(best_state)

        return self

    def predict(self, X):
        # applies train's saved scaler and category IDs to X
        x_num, x_cat = self._transform(X, fit=False)

        self.net_.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(x_num), self.batch_size):
                bx_num = x_num[i : i + self.batch_size].to(self.device)
                bx_cat = x_cat[i : i + self.batch_size].to(self.device)
                preds.append(self.net_(bx_num, bx_cat).cpu().numpy())

        return np.concatenate(preds)