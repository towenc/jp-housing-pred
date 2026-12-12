import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def title(mo):
    mo.md("""
    # 04 Error Analysis

    Diagnostic notebook inspecting validation errors from any MLflow run with logged
    `val_preds.parquet` (no refitting required).
    """)


@app.cell
def imports():
    import altair as alt
    import marimo as mo
    import mlflow
    import numpy as np
    import pandas as pd

    from jp_housing_pred.features import PROJECT_ROOT
    from jp_housing_pred.split import load_split, period_range

    return (
        PROJECT_ROOT,
        alt,
        load_split,
        mlflow,
        mo,
        np,
        pd,
        period_range,
    )


@app.cell
def select_run(PROJECT_ROOT, mlflow, mo):
    mlflow.set_tracking_uri(f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")

    _exps = {e.experiment_id: e.name for e in mlflow.search_experiments()}
    _all_runs = mlflow.search_runs(
        experiment_ids=list(_exps.keys()),
        order_by=["start_time DESC"],
    )

    _options = {}
    runs_by_id = {}
    if not _all_runs.empty:
        for _, _row in _all_runs.iterrows():
            _rid = _row["run_id"]
            _artifacts = [a.path for a in mlflow.artifacts.list_artifacts(run_id=_rid)]
            if "val_preds.parquet" not in _artifacts:
                continue
            _exp_name = _exps.get(_row["experiment_id"], _row["experiment_id"])
            _run_name = _row.get("tags.mlflow.runName") or _row.get("params.name") or _rid[:8]
            _val_rmse = _row.get("metrics.val_rmse")
            _rmse_str = f"val_rmse={_val_rmse:.4f}" if _val_rmse == _val_rmse and _val_rmse is not None else "val_rmse=n/a"
            _label = f"{_exp_name} / {_run_name} ({_rmse_str}, {_rid[:8]})"
            _options[_label] = _rid
            runs_by_id[_rid] = _row

    if not _options:
        run_selector = None
        _view = mo.callout(
            mo.md(
                "No MLflow runs with `val_preds.parquet` found yet. "
                "Run a training config first, e.g.:\n\n"
                "```bash\nuv run python -m jp_housing_pred.train configs/lgbm_test.yaml\n```"
            ),
            kind="warn",
        )
    else:
        _first_label = next(iter(_options))
        run_selector = mo.ui.dropdown(
            options=_options,
            value=_first_label,
            label="MLflow run",
            full_width=True,
        )
        _view = run_selector
    _view
    return run_selector, runs_by_id


@app.cell
def load_run_artifacts(
    PROJECT_ROOT,
    load_split,
    mlflow,
    mo,
    pd,
    period_range,
    run_selector,
    runs_by_id,
):
    mo.stop(run_selector is None)

    _run_id = run_selector.value
    _row = runs_by_id[_run_id]

    _preds_path = mlflow.artifacts.download_artifacts(
        run_id=_run_id,
        artifact_path="val_preds.parquet",
    )
    val_preds_df = pd.read_parquet(_preds_path)

    _data_folder = PROJECT_ROOT / _row["params.folder"]
    train_table = load_split(_data_folder, _row["params.train_split"])

    _logged_models = mlflow.search_logged_models(filter_string=f"source_run_id = '{_run_id}'")
    if len(_logged_models) > 0:
        model = mlflow.pyfunc.load_model(f"runs:/{_run_id}/model").unwrap_python_model().model
    else:
        model = None

    def _fmt(key, spec):
        v = _row.get(f"metrics.{key}")
        return format(v, spec) if v is not None and v == v else "—"

    _run_name = _row.get("tags.mlflow.runName") or _row.get("params.name") or _run_id[:8]
    _model_status = f"loaded (`{type(model).__name__}`)" if model is not None else "not logged (`log_model: false`)"
    _val_period = _row.get("params.validation_period") or "n/a"

    mo.md(
        f"""
        **Run:** `{_run_name}` (`{_run_id[:8]}`) | **Model artifact:** {_model_status}

        **Splits:** train `{len(train_table):,}` ({period_range(train_table)}) |
        validation `{len(val_preds_df):,}` ({_val_period})

        | Metric | Train | Validation |
        |---|---:|---:|
        | RMSE (log) | {_fmt('train_rmse', '.4f')} | {_fmt('val_rmse', '.4f')} |
        | MAE (log) | {_fmt('train_mae', '.4f')} | {_fmt('val_mae', '.4f')} |
        | R² | {_fmt('train_r2', '.4f')} | {_fmt('val_r2', '.4f')} |
        | MdAPE (yen) | {_fmt('train_mdape', '.1%')} | {_fmt('val_mdape', '.1%')} |
        | PPE ±10% | {_fmt('train_ppe', '.1%')} | {_fmt('val_ppe', '.1%')} |
        """
    )
    return model, train_table, val_preds_df


@app.cell
def build_eval_df(np, pd, train_table, val_preds_df):
    val_df = val_preds_df.copy()
    val_df["actual_yen"] = np.exp(val_df["log_price"])
    val_df["pred_yen"] = np.exp(val_df["pred_log_price"])

    # Positive residual => over-prediction; negative => under-prediction
    val_df["residual"] = val_df["pred_log_price"] - val_df["log_price"]
    val_df["abs_err"] = np.abs(val_df["residual"])
    val_df["signed_pct_err"] = (val_df["pred_yen"] - val_df["actual_yen"]) / val_df["actual_yen"]
    val_df["abs_pct_err"] = np.abs(val_df["signed_pct_err"])

    # Track unseen high-cardinality categories relative to train
    _train_districts = set(train_table["DistrictCode"].to_pylist())
    _train_munis = set(train_table["MunicipalityCode"].to_pylist())
    val_df["unseen_district"] = ~val_df["DistrictCode"].isin(_train_districts)
    val_df["unseen_muni"] = ~val_df["MunicipalityCode"].isin(_train_munis)

    # Useful analysis buckets
    val_df["price_decile"] = pd.qcut(val_df["actual_yen"], q=10, duplicates="drop").astype(str)
    val_df["age_bucket"] = pd.cut(
        val_df["age"],
        bins=[-1, 0, 5, 10, 20, 30, 40, 50, 200],
        labels=["0 (new)", "1-5", "6-10", "11-20", "21-30", "31-40", "41-50", "50+"],
    ).astype(str)
    val_df["floor_area_bucket"] = pd.cut(
        val_df["floor_area"],
        bins=[0, 30, 50, 70, 100, 150, 250, 10000],
        labels=["<=30", "30-50", "50-70", "70-100", "100-150", "150-250", "250+"],
    ).astype(str)

    val_df[["Type", "pref", "actual_yen", "pred_yen", "residual", "abs_pct_err"]].head(5)
    return (val_df,)


@app.cell(hide_code=True)
def sec1_header(mo):
    mo.md("""
    ## 1. Global Residual Distribution & Calibration

    `residual = pred_log_price - log_price` — negative means **under-prediction** (model too low),
    positive means **over-prediction** (model too high).
    """)


@app.cell
def global_diagnostics(alt, mo, np, pd, val_df):
    _res = val_df["residual"]
    _abs = val_df["abs_err"]
    _ape = val_df["abs_pct_err"]

    global_summary = pd.DataFrame(
        [
            {"Diagnostic": "Mean residual (bias, log)", "Value": f"{_res.mean():+.4f} ({np.expm1(_res.mean()):+.1%})"},
            {"Diagnostic": "Median residual (log)", "Value": f"{_res.median():+.4f} ({np.expm1(_res.median()):+.1%})"},
            {"Diagnostic": "Std of residual", "Value": f"{_res.std():.4f}"},
            {"Diagnostic": "Under-predicted share (pred < actual)", "Value": f"{(_res < 0).mean():.1%}"},
            {"Diagnostic": "Within ±10% (PPE 10)", "Value": f"{(_ape <= 0.10).mean():.1%}"},
            {"Diagnostic": "Within ±20% (PPE 20)", "Value": f"{(_ape <= 0.20).mean():.1%}"},
            {"Diagnostic": "Within ±50%", "Value": f"{(_ape <= 0.50).mean():.1%}"},
            {"Diagnostic": "Off by > 2x (|residual| > ln 2)", "Value": f"{(_abs > np.log(2)).mean():.2%} ({int((_abs > np.log(2)).sum()):,} rows)"},
            {"Diagnostic": "95th / 99th pct |residual|", "Value": f"{_abs.quantile(0.95):.3f} / {_abs.quantile(0.99):.3f}"},
        ]
    )

    # Pre-bin residuals in Python so Altair renders fast on 266k rows
    _bins = np.linspace(-2.0, 2.0, 81)
    _hist_rows = []
    for _t, _g in val_df.groupby("Type"):
        _counts, _edges = np.histogram(_g["residual"].clip(-2.0, 2.0), bins=_bins)
        for _c, _l, _r in zip(_counts, _edges[:-1], _edges[1:]):
            _hist_rows.append({"Type": _t, "bin_start": _l, "bin_end": _r, "count": int(_c)})
    _hist_df = pd.DataFrame(_hist_rows)

    _hist_chart = (
        alt.Chart(_hist_df)
        .mark_bar(opacity=0.6)
        .encode(
            x=alt.X("bin_start:Q", title="Residual (pred - actual, log scale, clipped ±2)"),
            x2="bin_end:Q",
            y=alt.Y("count:Q", stack=None, title="Rows"),
            color=alt.Color("Type:N"),
            tooltip=["Type", "bin_start", "bin_end", "count"],
        )
        .properties(width=420, height=280, title="Residual Distribution by Type")
    )
    _zero_rule = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color="black", strokeDash=[4, 4]).encode(x="x:Q")

    # Calibration curve: 20 equal-frequency bins of predicted log_price
    _cal = (
        val_df.assign(_bin=pd.qcut(val_df["pred_log_price"], q=20, duplicates="drop"))
        .groupby("_bin", observed=True)
        .agg(
            mean_pred=("pred_log_price", "mean"),
            mean_actual=("log_price", "mean"),
            rmse=("residual", lambda s: float(np.sqrt(np.mean(s**2)))),
            n=("log_price", "size"),
        )
        .reset_index(drop=True)
    )
    _min_v = float(min(_cal["mean_pred"].min(), _cal["mean_actual"].min()))
    _max_v = float(max(_cal["mean_pred"].max(), _cal["mean_actual"].max()))
    _diag = pd.DataFrame({"x": [_min_v, _max_v], "y": [_min_v, _max_v]})

    _cal_chart = (
        alt.Chart(_cal)
        .mark_line(point=True)
        .encode(
            x=alt.X("mean_pred:Q", title="Mean Predicted log_price", scale=alt.Scale(zero=False)),
            y=alt.Y("mean_actual:Q", title="Mean Actual log_price", scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("mean_pred:Q", format=".3f"),
                alt.Tooltip("mean_actual:Q", format=".3f"),
                alt.Tooltip("rmse:Q", format=".3f"),
                "n:Q",
            ],
        )
        .properties(width=360, height=280, title="Calibration (20 Quantiles of Prediction)")
        + alt.Chart(_diag).mark_line(color="gray", strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
    )

    mo.vstack([
        mo.ui.table(global_summary, selection=None),
        (_hist_chart + _zero_rule) | _cal_chart,
    ])


@app.cell(hide_code=True)
def sec2_header(mo):
    mo.md("""
    ## 2. Error Breakdown by Segment

    Pick a dimension below to see which slices have the worst RMSE, strongest bias,
    and largest share of total squared error (`sq_err_share_%`).
    """)


@app.cell
def slice_controls(mo, np, pd):
    def compute_slice_metrics(df: pd.DataFrame, cols: str | list[str], min_count: int = 30) -> pd.DataFrame:
        group_cols = [cols] if isinstance(cols, str) else list(cols)
        total_sq_err = float(np.sum(df["residual"] ** 2))
        total_n = len(df)

        tmp = df[group_cols + ["residual", "abs_err", "abs_pct_err"]].copy()
        for c in group_cols:
            tmp[c] = tmp[c].astype(object).fillna("<NA>").astype(str)

        rows = []
        for key, g in tmp.groupby(group_cols, sort=False):
            n = len(g)
            if n < min_count:
                continue
            res = g["residual"].to_numpy()
            ape = g["abs_pct_err"].to_numpy()
            sq = float(np.sum(res ** 2))
            rec = dict(zip(group_cols, key if isinstance(key, tuple) else (key,)))
            rec.update(
                {
                    "n": n,
                    "share_%": round(100.0 * n / total_n, 2),
                    "sq_err_share_%": round(100.0 * sq / total_sq_err, 2),
                    "rmse": round(float(np.sqrt(sq / n)), 4),
                    "mae": round(float(np.mean(np.abs(res))), 4),
                    "mdape_%": round(100.0 * float(np.median(ape)), 2),
                    "ppe10_%": round(100.0 * float(np.mean(ape <= 0.10)), 2),
                    "bias": round(float(np.mean(res)), 4),
                    "median_bias": round(float(np.median(res)), 4),
                }
            )
            rows.append(rec)

        return pd.DataFrame(rows).sort_values("sq_err_share_%", ascending=False).reset_index(drop=True)


    slice_dim = mo.ui.dropdown(
        options=[
            "Type",
            "PriceCategory",
            "quarter",
            "price_decile",
            "age_bucket",
            "floor_area_bucket",
            "pref",
            "Structure",
            "Renovation",
            "Region",
            "CityPlanning",
            "unseen_district",
            "new_build",
            "prewar",
        ],
        value="Type",
        label="Slice dimension",
    )
    slice_sort = mo.ui.dropdown(
        options=["sq_err_share_%", "rmse", "bias", "n"],
        value="rmse",
        label="Sort chart by",
    )
    mo.hstack([slice_dim, slice_sort], justify="start", gap=2)
    return compute_slice_metrics, slice_dim, slice_sort


@app.cell
def slice_view(alt, compute_slice_metrics, mo, slice_dim, slice_sort, val_df):
    _col = slice_dim.value
    _sort = slice_sort.value
    slice_df = compute_slice_metrics(val_df, _col, min_count=20)
    _top = slice_df.sort_values(_sort, ascending=(_sort == "bias")).head(25)

    _rmse_bar = (
        alt.Chart(_top)
        .mark_bar()
        .encode(
            y=alt.Y(f"{_col}:N", sort="-x" if _sort != "bias" else None, title=_col),
            x=alt.X("rmse:Q", title="RMSE (log)"),
            color=alt.Color("sq_err_share_%:Q", scale=alt.Scale(scheme="orangered"), title="% of Total MSE"),
            tooltip=[_col, "n", "share_%", "sq_err_share_%", "rmse", "mdape_%", "bias"],
        )
        .properties(width=380, height=min(500, max(160, 22 * len(_top))), title=f"RMSE by {_col}")
    )

    _bias_bar = (
        alt.Chart(_top)
        .mark_bar()
        .encode(
            y=alt.Y(f"{_col}:N", sort=list(_top[_col]), title=None, axis=alt.Axis(labels=False)),
            x=alt.X("bias:Q", title="Mean Residual (pred - actual)"),
            color=alt.condition(alt.datum.bias > 0, alt.value("#e45756"), alt.value("#4c78a8")),
            tooltip=[_col, "n", "bias", "median_bias", "rmse"],
        )
        .properties(width=240, height=min(500, max(160, 22 * len(_top))), title="Bias (blue=under, red=over)")
    )

    mo.vstack([
        _rmse_bar | _bias_bar,
        mo.ui.table(slice_df, selection=None),
    ])


@app.cell
def type_x_pricecat_view(compute_slice_metrics, mo, val_df):
    type_x_pricecat = compute_slice_metrics(val_df, ["Type", "PriceCategory"], min_count=10)
    mo.vstack([
        mo.md("### Cross-check: `Type` × `PriceCategory` (note: `PriceCategory` is NOT a model feature)"),
        mo.ui.table(type_x_pricecat, selection=None),
    ])


@app.cell(hide_code=True)
def sec3_header(mo):
    mo.md("""
    ## 3. Worst Offenders Explorer

    Inspect individual validation rows with the largest prediction errors to spot
    data artifacts, outliers, or missing signals.
    """)


@app.cell
def worst_controls(mo, val_df):
    worst_dir = mo.ui.dropdown(
        options=["All (largest |residual|)", "Under-predicted (actual >> pred)", "Over-predicted (pred >> actual)"],
        value="All (largest |residual|)",
        label="Direction",
    )
    worst_type = mo.ui.dropdown(
        options=["All"] + sorted(val_df["Type"].dropna().unique().tolist()),
        value="All",
        label="Property Type",
    )
    worst_n = mo.ui.slider(10, 200, step=10, value=50, label="Top N rows")
    mo.hstack([worst_dir, worst_type, worst_n], justify="start", gap=2)
    return worst_dir, worst_n, worst_type


@app.cell
def worst_table(mo, val_df, worst_dir, worst_n, worst_type):
    _sub = val_df if worst_type.value == "All" else val_df[val_df["Type"] == worst_type.value]

    if worst_dir.value.startswith("Under"):
        _worst = _sub.nsmallest(worst_n.value, "residual")
    elif worst_dir.value.startswith("Over"):
        _worst = _sub.nlargest(worst_n.value, "residual")
    else:
        _worst = _sub.nlargest(worst_n.value, "abs_err")

    _display_cols = [
        "Type",
        "PriceCategory",
        "pref",
        "MunicipalityCode",
        "DistrictCode",
        "actual_yen",
        "pred_yen",
        "residual",
        "signed_pct_err",
        "floor_area",
        "land_area",
        "age",
        "n_rooms",
        "Structure",
        "CityPlanning",
        "quarter",
        "unseen_district",
    ]
    _out = _worst[_display_cols].copy()
    _out["actual_man"] = (_out.pop("actual_yen") / 1e4).round(0).astype(int)
    _out["pred_man"] = (_out.pop("pred_yen") / 1e4).round(0).astype(int)
    _out["residual"] = _out["residual"].round(3)
    _out["signed_pct_err"] = (_out["signed_pct_err"] * 100).round(1)
    _out = _out[
        [
            "actual_man",
            "pred_man",
            "residual",
            "signed_pct_err",
            "Type",
            "PriceCategory",
            "pref",
            "MunicipalityCode",
            "DistrictCode",
            "floor_area",
            "land_area",
            "age",
            "n_rooms",
            "Structure",
            "CityPlanning",
            "quarter",
            "unseen_district",
        ]
    ]
    mo.ui.table(_out.reset_index(drop=True), selection=None)


@app.cell(hide_code=True)
def sec4_header(mo):
    mo.md("""
    ## 4. Feature Importance, Temporal Drift & Categorical Support

    Check what the model relies on (when logged with `log_model: true`), whether 2024 price drift
    explains negative bias (trees cannot extrapolate `year` beyond 2023), and how error scales
    with `DistrictCode` training frequency.
    """)


@app.cell
def feature_importance(alt, mo, model, np, pd):
    if model is None:
        _fi_view = mo.callout(
            mo.md("No model artifact logged for this run. Re-run with `log_model: true` in your config to inspect feature importance."),
            kind="info",
        )
    elif hasattr(model, "pipe") and "lgbm" in model.pipe.named_steps:
        _booster = model.pipe.named_steps["lgbm"].booster_
        _cols = {name: c for name, _, c in model.pipe.named_steps["pre"].transformers}
        _feat_names = [*_cols["num"], *_cols["cat"]]
        _kind = ["numeric"] * len(_cols["num"]) + ["categorical"] * len(_cols["cat"])
        _gain = _booster.feature_importance(importance_type="gain")
        _split = _booster.feature_importance(importance_type="split")

        _fi_df = (
            pd.DataFrame(
                {
                    "feature": _feat_names,
                    "kind": _kind,
                    "gain": _gain,
                    "gain_share_%": 100.0 * _gain / np.sum(_gain),
                    "splits": _split,
                }
            )
            .sort_values("gain", ascending=False)
            .reset_index(drop=True)
        )

        _gain_chart = (
            alt.Chart(_fi_df.head(20))
            .mark_bar()
            .encode(
                y=alt.Y("feature:N", sort="-x", title="Feature"),
                x=alt.X("gain_share_%:Q", title="Gain share (%)"),
                color=alt.Color("kind:N"),
                tooltip=["feature", "kind", alt.Tooltip("gain_share_%:Q", format=".2f"), "splits"],
            )
            .properties(width=380, height=380, title="Top 20 Features by Gain Share")
        )

        _split_chart = (
            alt.Chart(_fi_df.sort_values("splits", ascending=False).head(20))
            .mark_bar()
            .encode(
                y=alt.Y("feature:N", sort="-x", title="Feature"),
                x=alt.X("splits:Q", title="Split count"),
                color=alt.Color("kind:N"),
                tooltip=["feature", "kind", "splits", alt.Tooltip("gain_share_%:Q", format=".2f")],
            )
            .properties(width=380, height=380, title="Top 20 Features by Split Count")
        )

        _fi_view = mo.vstack([
            _gain_chart | _split_chart,
            mo.ui.table(_fi_df.round({"gain": 1, "gain_share_%": 2}), selection=None),
        ])
    elif hasattr(model, "model") and hasattr(model.model, "get_feature_importance"):
        _imp = np.asarray(model.model.get_feature_importance(), dtype=float)
        _cat_set = set(model.categorical)
        _fi_df = (
            pd.DataFrame(
                {
                    "feature": model.cols,
                    "kind": ["categorical" if c in _cat_set else "numeric" for c in model.cols],
                    "importance_%": 100.0 * _imp / np.sum(_imp),
                }
            )
            .sort_values("importance_%", ascending=False)
            .reset_index(drop=True)
        )
        _imp_chart = (
            alt.Chart(_fi_df.head(20))
            .mark_bar()
            .encode(
                y=alt.Y("feature:N", sort="-x", title="Feature"),
                x=alt.X("importance_%:Q", title="Importance (%)"),
                color=alt.Color("kind:N"),
                tooltip=["feature", "kind", alt.Tooltip("importance_%:Q", format=".2f")],
            )
            .properties(width=420, height=380, title="Top 20 Features by Importance")
        )
        _fi_view = mo.vstack([_imp_chart, mo.ui.table(_fi_df.round({"importance_%": 2}), selection=None)])
    elif hasattr(model, "pipe") and any(k in model.pipe.named_steps for k in ("dt", "rf")):
        _step = "rf" if "rf" in model.pipe.named_steps else "dt"
        _imp = model.pipe.named_steps[_step].feature_importances_
        _cols = {name: c for name, _, c in model.pipe.named_steps["pre"].transformers}
        _feat_names = [*_cols["num"], *_cols["cat"]]
        _kind = ["numeric"] * len(_cols["num"]) + ["categorical"] * len(_cols["cat"])
        _fi_df = (
            pd.DataFrame(
                {
                    "feature": _feat_names,
                    "kind": _kind,
                    "importance_%": 100.0 * _imp / np.sum(_imp),
                }
            )
            .sort_values("importance_%", ascending=False)
            .reset_index(drop=True)
        )
        _imp_chart = (
            alt.Chart(_fi_df.head(20))
            .mark_bar()
            .encode(
                y=alt.Y("feature:N", sort="-x", title="Feature"),
                x=alt.X("importance_%:Q", title="Importance (%)"),
                color=alt.Color("kind:N"),
                tooltip=["feature", "kind", alt.Tooltip("importance_%:Q", format=".2f")],
            )
            .properties(width=420, height=380, title="Top 20 Features by Importance")
        )
        _fi_view = mo.vstack([_imp_chart, mo.ui.table(_fi_df.round({"importance_%": 2}), selection=None)])
    else:
        _fi_view = mo.callout(
            mo.md(f"Feature importance plot is not implemented for `{type(model).__name__}`."),
            kind="info",
        )
    _fi_view


@app.cell
def drift_and_cardinality(
    alt,
    compute_slice_metrics,
    mo,
    pd,
    train_table,
    val_df,
):
    # Year-by-year median log_price across train + validation, split by Type
    _train_yr = (
        train_table.select(["year", "Type", "log_price"])
        .to_pandas()
        .groupby(["year", "Type"], as_index=False)
        .agg(median_log_price=("log_price", "median"), n=("log_price", "size"))
        .assign(split="train")
    )
    _val_yr = (
        val_df.groupby(["year", "Type"], as_index=False)
        .agg(median_log_price=("log_price", "median"), n=("log_price", "size"))
        .assign(split="validation")
    )
    trend_df = pd.concat([_train_yr, _val_yr], ignore_index=True)

    _trend_chart = (
        alt.Chart(trend_df)
        .mark_line(point=True)
        .encode(
            x=alt.X("year:O", title="Year"),
            y=alt.Y("median_log_price:Q", title="Median log_price", scale=alt.Scale(zero=False)),
            color=alt.Color("Type:N"),
            tooltip=["year", "Type", "split", alt.Tooltip("median_log_price:Q", format=".3f"), "n"],
        )
        .properties(width=420, height=260, title="Median log_price Over Time (Train <=2023, Val 2024)")
    )

    # Error by DistrictCode training frequency
    _dist_counts = pd.Series(train_table["DistrictCode"].to_pylist()).value_counts()
    _val_dist_freq = val_df["DistrictCode"].map(_dist_counts).fillna(0)
    _freq_bucket = pd.cut(
        _val_dist_freq,
        bins=[-1, 0, 5, 20, 100, 500, 10_000_000],
        labels=["0 (unseen)", "1-5", "6-20", "21-100", "101-500", "500+"],
    )
    district_freq_df = compute_slice_metrics(
        val_df.assign(train_district_freq=_freq_bucket.astype(str)),
        "train_district_freq",
        min_count=1,
    )
    _order = ["0 (unseen)", "1-5", "6-20", "21-100", "101-500", "500+"]
    district_freq_df["train_district_freq"] = pd.Categorical(
        district_freq_df["train_district_freq"], categories=_order, ordered=True
    )
    district_freq_df = district_freq_df.sort_values("train_district_freq").reset_index(drop=True)

    _freq_chart = (
        alt.Chart(district_freq_df)
        .mark_bar()
        .encode(
            x=alt.X("train_district_freq:N", sort=_order, title="DistrictCode count in train"),
            y=alt.Y("rmse:Q", title="Validation RMSE (log)"),
            color=alt.Color("sq_err_share_%:Q", scale=alt.Scale(scheme="orangered"), title="% of MSE"),
            tooltip=["train_district_freq", "n", "share_%", "sq_err_share_%", "rmse", "mdape_%", "bias"],
        )
        .properties(width=340, height=260, title="RMSE by DistrictCode Train Frequency")
    )

    mo.vstack([
        _trend_chart | _freq_chart,
        mo.ui.table(district_freq_df, selection=None),
    ])


if __name__ == "__main__":
    app.run()
