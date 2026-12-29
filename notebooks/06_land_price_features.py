import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def title(mo):
    mo.md("""
    # 06 Official Land Price Features — MLIT `L01-26` (地価公示)

    Exploratory notebook walking through:
    1. Parsing **MLIT `L01-26` (地価公示)** — 25,565 nationwide standard land benchmark points with full annual history (`1983–2026`)
    2. Checking **use categories** (`000` residential vs `005` commercial) and active point coverage across years (`2001–2026`)
    3. Point-in-time `BallTree` (`k=3` IDW) matching from `district_geo.parquet` to `L01`
       *(Note: MLIT `L01` is surveyed Jan 1 and published late March, so `Q1` transactions use `year - 1` and `Q2–Q4` use `year` to stay leak-free)*
    4. Interactive prefecture map of official land prices & 2023→2024 YoY growth
    5. Signal check on 2024 validation transactions — especially **30+ yr old houses** and **residential vs commercial** land prices
    """)


@app.cell
def imports():
    import json
    import zipfile

    import altair as alt
    import marimo as mo
    import numpy as np
    import pandas as pd
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq
    from sklearn.neighbors import BallTree

    from jp_housing_pred.features import PROJECT_ROOT
    from jp_housing_pred.geo import DISTRICT_GEO_PATH, EARTH_RADIUS_KM, EXTERNAL_FOLDER
    from jp_housing_pred.split import load_split
    from jp_housing_pred.transform import PARTITIONING

    alt.data_transformers.disable_max_rows()
    L01_ZIP = EXTERNAL_FOLDER / "L01-26_GML.zip"
    L01_YEAR_OFFSET = 1921  # L01_062 = 1983, ..., L01_105 = 2026

    return (
        BallTree,
        DISTRICT_GEO_PATH,
        EARTH_RADIUS_KM,
        L01_YEAR_OFFSET,
        L01_ZIP,
        PARTITIONING,
        PROJECT_ROOT,
        alt,
        ds,
        json,
        load_split,
        mo,
        np,
        pd,
        pq,
        zipfile,
    )


@app.cell(hide_code=True)
def sec1_header(mo):
    mo.md("""
    ## 1. Inspecting MLIT `L01-26` Structure & Historical Coverage

    Each feature in `L01-26.geojson` is a `Point` with:
    - `L01_002`: use category (`000` = 住宅地 residential, `005` = 商業地 commercial, `009` = 工業地, `003` = 宅地見込地, `013` = 林地)
    - `L01_062` .. `L01_105`: annual official land prices (¥/m²) from `1983` through `2026` (`year = code_num + 1921`, `0` if not active that year)
    """)


@app.cell
def load_l01(L01_YEAR_OFFSET, L01_ZIP, alt, json, mo, np, pd, zipfile):
    _years = list(range(2001, 2027))
    _year_attrs = [(y, f"L01_{y - L01_YEAR_OFFSET:03d}") for y in _years]

    with zipfile.ZipFile(L01_ZIP) as _z:
        _gj_name = next(n for n in _z.namelist() if n.endswith(".geojson"))
        _gj = json.loads(_z.read(_gj_name))

    _rows = []
    for _feat in _gj["features"]:
        _props = _feat["properties"]
        _lon, _lat = _feat["geometry"]["coordinates"][:2]
        _row = {
            "lat": float(_lat),
            "lon": float(_lon),
            "use": _props.get("L01_002"),
            "muni5": _props.get("L01_001"),
            "address": _props.get("L01_025"),
        }
        for _y, _attr in _year_attrs:
            _v = _props.get(_attr)
            _row[f"p_{_y}"] = float(_v) if _v and float(_v) > 0 else np.nan
        _rows.append(_row)

    l01_df = pd.DataFrame(_rows)

    _use_labels = {
        "000": "000: 住宅地 (Residential)",
        "005": "005: 商業地 (Commercial)",
        "009": "009: 工業地 (Industrial)",
        "003": "003: 宅地見込地 (Prospective Res)",
        "013": "013: 現況林地 (Forest)",
    }
    _use_summary = (
        l01_df.assign(use_label=lambda d: d["use"].map(_use_labels).fillna(d["use"]))
        .groupby("use_label", as_index=False)
        .agg(
            n_points_2026=("p_2026", "count"),
            n_points_2024=("p_2024", "count"),
            median_2024_yen_m2=("p_2024", "median"),
            p90_2024_yen_m2=("p_2024", lambda s: s.quantile(0.90)),
        )
        .sort_values("n_points_2026", ascending=False)
        .assign(
            median_2024_yen_m2=lambda d: d["median_2024_yen_m2"].round(0),
            p90_2024_yen_m2=lambda d: d["p90_2024_yen_m2"].round(0),
        )
    )

    # Active point counts & median price over time (2001-2026) for 000 vs 005
    _hist_rows = []
    for _use_code, _label in [("000", "Residential (000)"), ("005", "Commercial (005)")]:
        _sub = l01_df[l01_df["use"] == _use_code]
        for _y in _years:
            _s = _sub[f"p_{_y}"].dropna()
            _hist_rows.append(
                {
                    "year": _y,
                    "use": _label,
                    "active_points": int(len(_s)),
                    "median_yen_m2": float(_s.median()),
                }
            )
    _hist_df = pd.DataFrame(_hist_rows)

    _cnt_chart = (
        alt.Chart(_hist_df)
        .mark_line(point=True)
        .encode(
            x=alt.X("year:O", title="Year"),
            y=alt.Y("active_points:Q", title="Active Benchmark Points"),
            color=alt.Color("use:N", title="Use Category"),
            tooltip=["year", "use", "active_points"],
        )
        .properties(width=380, height=240, title="Active L01 Points Over Time (2001–2026)")
    )

    _med_chart = (
        alt.Chart(_hist_df)
        .mark_line(point=True)
        .encode(
            x=alt.X("year:O", title="Year"),
            y=alt.Y("median_yen_m2:Q", title="Median Land Price (¥/m²)"),
            color=alt.Color("use:N", title="Use Category"),
            tooltip=["year", "use", alt.Tooltip("median_yen_m2:Q", format=",.0f")],
        )
        .properties(width=380, height=240, title="National Median L01 Land Price (¥/m²)")
    )

    mo.vstack([
        mo.md(f"Loaded **{len(l01_df):,}** total benchmark points from `{L01_ZIP.name}`."),
        mo.ui.table(_use_summary, selection=None),
        _cnt_chart | _med_chart,
    ])
    return (l01_df,)


@app.cell(hide_code=True)
def sec2_header(mo):
    mo.md("""
    ## 2. Matching Districts to `L01` via `BallTree` (`k=3` IDW)

    Using `district_geo.parquet` coordinates, we compute for each district (using 2024 as our
    validation year snapshot) the inverse-distance weighted average (`w = 1 / (dist_km + 0.1)`)
    of the `k=3` nearest **residential (`000`)** L01 points in **log space**:
    - `log_land_price_m2` & `dist_nearest_l01_km`
    - `land_price_yoy_pct` (2023→2024) & `land_price_3y_pct` (2021→2024)
    - `log_comm_land_price_m2` from nearest **commercial (`005`)** L01 points
    """)


@app.cell
def match_districts_2024(
    BallTree,
    DISTRICT_GEO_PATH,
    EARTH_RADIUS_KM,
    PARTITIONING,
    PROJECT_ROOT,
    alt,
    ds,
    l01_df,
    mo,
    np,
    pd,
    pq,
):
    def _idw_mean(values, weights):
        valid = np.isfinite(values)
        w = np.where(valid, weights, 0.0)
        w_sum = w.sum(axis=1)
        num = np.where(valid, values * w, 0.0).sum(axis=1)
        out = np.full(len(values), np.nan, dtype=np.float64)
        has_val = w_sum > 0
        out[has_val] = num[has_val] / w_sum[has_val]
        return out

    _geo = pq.read_table(
        DISTRICT_GEO_PATH,
        columns=["MunicipalityCode", "DistrictCode", "lat", "lon"],
    ).to_pandas()

    _d_silver = ds.dataset(PROJECT_ROOT / "data" / "silver", format="parquet", partitioning=PARTITIONING)
    _names = (
        _d_silver.to_table(columns=["pref", "MunicipalityCode", "DistrictCode", "Municipality", "DistrictName"])
        .to_pandas()
        .drop_duplicates(subset=["MunicipalityCode", "DistrictCode"])
    )

    _d_gold = ds.dataset(PROJECT_ROOT / "data" / "gold", format="parquet", partitioning=PARTITIONING)
    _gold_2024 = (
        _d_gold.to_table(
            columns=["MunicipalityCode", "DistrictCode", "log_price"],
            filter=ds.field("year") == 2024,
        )
        .to_pandas()
        .groupby(["MunicipalityCode", "DistrictCode"], as_index=False)
        .agg(n_rows_2024=("log_price", "size"), median_log_price_2024=("log_price", "median"))
    )

    dist_lp_df = (
        _geo.merge(_names, on=["MunicipalityCode", "DistrictCode"], how="left")
        .merge(_gold_2024, on=["MunicipalityCode", "DistrictCode"], how="left")
    )

    _valid = dist_lp_df["lat"].notna() & dist_lp_df["lon"].notna()
    _d_rad = np.radians(dist_lp_df.loc[_valid, ["lat", "lon"]].to_numpy())

    # Residential (000) active in 2024
    _res = l01_df[(l01_df["use"] == "000") & l01_df["p_2024"].notna()].reset_index(drop=True)
    _res_tree = BallTree(np.radians(_res[["lat", "lon"]].to_numpy()), metric="haversine")
    _dist_rad, _idx = _res_tree.query(_d_rad, k=3)
    _dist_km = _dist_rad * EARTH_RADIUS_KM
    _w = 1.0 / (_dist_km + 0.1)

    _p24 = _res["p_2024"].to_numpy()
    _p23 = _res["p_2023"].to_numpy()
    _p21 = _res["p_2021"].to_numpy()

    with np.errstate(divide="ignore", invalid="ignore"):
        _yoy = np.where(_p23 > 0, np.log(_p24 / _p23), np.nan)
        _chg3 = np.where(_p21 > 0, np.log(_p24 / _p21), np.nan)

    dist_lp_df["log_land_price_m2"] = np.nan
    dist_lp_df["dist_nearest_l01_km"] = np.nan
    dist_lp_df["land_price_yoy"] = np.nan
    dist_lp_df["land_price_3y_chg"] = np.nan
    dist_lp_df["log_comm_land_price_m2"] = np.nan

    dist_lp_df.loc[_valid, "log_land_price_m2"] = _idw_mean(np.log(_p24)[_idx], _w)
    dist_lp_df.loc[_valid, "dist_nearest_l01_km"] = _dist_km[:, 0]
    dist_lp_df.loc[_valid, "land_price_yoy"] = _idw_mean(_yoy[_idx], _w)
    dist_lp_df.loc[_valid, "land_price_3y_chg"] = _idw_mean(_chg3[_idx], _w)

    # Commercial (005) active in 2024
    _comm = l01_df[(l01_df["use"] == "005") & l01_df["p_2024"].notna()].reset_index(drop=True)
    _comm_tree = BallTree(np.radians(_comm[["lat", "lon"]].to_numpy()), metric="haversine")
    _c_dist_rad, _c_idx = _comm_tree.query(_d_rad, k=3)
    _c_w = 1.0 / (_c_dist_rad * EARTH_RADIUS_KM + 0.1)
    dist_lp_df.loc[_valid, "log_comm_land_price_m2"] = _idw_mean(np.log(_comm["p_2024"].to_numpy())[_c_idx], _c_w)

    dist_lp_df["land_price_man_m2"] = (np.exp(dist_lp_df["log_land_price_m2"]) / 1e4).round(2)
    dist_lp_df["land_price_yoy_pct"] = ((np.exp(dist_lp_df["land_price_yoy"]) - 1.0) * 100).round(2)
    dist_lp_df["land_price_3y_pct"] = ((np.exp(dist_lp_df["land_price_3y_chg"]) - 1.0) * 100).round(2)
    dist_lp_df["median_price_man_2024"] = (np.exp(dist_lp_df["median_log_price_2024"]) / 1e4).round(0)

    # Distance distribution for districts with 2024 gold transactions
    _active_2024 = dist_lp_df[dist_lp_df["n_rows_2024"].notna() & dist_lp_df["dist_nearest_l01_km"].notna()]
    _dist_stats = (
        _active_2024[["dist_nearest_l01_km", "land_price_man_m2", "land_price_yoy_pct", "land_price_3y_pct"]]
        .describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
        .round(2)
        .reset_index()
    )

    _hist_bins = pd.DataFrame({
        "dist_km_clipped": _active_2024["dist_nearest_l01_km"].clip(upper=5.0).round(2)
    })
    _dist_hist = (
        alt.Chart(_hist_bins)
        .mark_bar()
        .encode(
            x=alt.X("dist_km_clipped:Q", bin=alt.Bin(maxbins=40), title="Distance to Nearest Residential L01 Point (km, clipped at 5)"),
            y=alt.Y("count():Q", title="2024 Active Districts"),
        )
        .properties(width=460, height=220, title="Spatial Match Tightness Across 2024 Active Districts")
    )

    _top_growth = (
        _active_2024[_active_2024["n_rows_2024"] >= 10]
        .nlargest(12, "land_price_yoy_pct")[
            ["pref", "Municipality", "DistrictName", "n_rows_2024", "land_price_man_m2", "land_price_yoy_pct", "land_price_3y_pct"]
        ]
        .reset_index(drop=True)
    )

    mo.vstack([
        _dist_hist,
        mo.ui.table(_dist_stats, selection=None),
        mo.md("**Top 12 fastest-appreciating active districts in 2024 (≥10 sales, YoY %):**"),
        mo.ui.table(_top_growth, selection=None),
    ])
    return (dist_lp_df,)


@app.cell(hide_code=True)
def sec3_header(mo):
    mo.md("""
    ## 3. Interactive Prefecture Map: Land Price Level & YoY Growth

    Pick a prefecture and metric below to inspect spatial gradients in official land prices and appreciation.
    """)


@app.cell
def map_controls(mo):
    _pref_options = {
        "Tokyo (13)": "13",
        "Kanagawa (14)": "14",
        "Osaka (27)": "27",
        "Aichi (23)": "23",
        "Fukuoka (40)": "40",
        "Hokkaido (01)": "01",
        "Kyoto (26)": "26",
        "Hyogo (28)": "28",
        "Saitama (11)": "11",
        "Chiba (12)": "12",
    }
    pref_picker = mo.ui.dropdown(options=_pref_options, value="Tokyo (13)", label="Prefecture")
    metric_picker = mo.ui.dropdown(
        options=[
            "land_price_man_m2",
            "land_price_yoy_pct",
            "land_price_3y_pct",
            "dist_nearest_l01_km",
        ],
        value="land_price_man_m2",
        label="Color districts by",
    )
    mo.hstack([pref_picker, metric_picker], justify="start", gap=2)
    return metric_picker, pref_picker


@app.cell
def prefecture_map(alt, dist_lp_df, metric_picker, mo, pref_picker):
    _pref = pref_picker.value
    _col = metric_picker.value
    _sub = dist_lp_df[(dist_lp_df["pref"] == _pref) & dist_lp_df["lat"].notna() & dist_lp_df[_col].notna()].copy()

    # Trim extreme island outliers (e.g. Ogasawara)
    _lat_lo, _lat_hi = _sub["lat"].quantile([0.005, 0.995])
    _lon_lo, _lon_hi = _sub["lon"].quantile([0.005, 0.995])
    _pad_lat = max(0.02, (_lat_hi - _lat_lo) * 0.05)
    _pad_lon = max(0.02, (_lon_hi - _lon_lo) * 0.05)
    _sub = _sub[
        _sub["lat"].between(_lat_lo - _pad_lat, _lat_hi + _pad_lat)
        & _sub["lon"].between(_lon_lo - _pad_lon, _lon_hi + _pad_lon)
    ]

    _c_lo, _c_hi = _sub[_col].quantile([0.05, 0.95])
    _sub["_color_val"] = _sub[_col].clip(_c_lo, _c_hi)

    _plot_df = _sub[
        [
            "Municipality",
            "DistrictName",
            "lat",
            "lon",
            "_color_val",
            "land_price_man_m2",
            "land_price_yoy_pct",
            "land_price_3y_pct",
            "dist_nearest_l01_km",
            "median_price_man_2024",
        ]
    ].assign(
        lat=lambda d: d["lat"].round(4),
        lon=lambda d: d["lon"].round(4),
        _color_val=lambda d: d["_color_val"].round(3),
        dist_nearest_l01_km=lambda d: d["dist_nearest_l01_km"].round(2),
    )

    _scheme = "magma" if _col == "dist_nearest_l01_km" else "viridis"
    _reverse = _col == "dist_nearest_l01_km"

    _chart = (
        alt.Chart(_plot_df)
        .mark_circle(size=22, opacity=0.78)
        .encode(
            x=alt.X("lon:Q", title="Longitude", scale=alt.Scale(zero=False)),
            y=alt.Y("lat:Q", title="Latitude", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "_color_val:Q",
                scale=alt.Scale(scheme=_scheme, reverse=_reverse),
                title=f"{_col} (5–95% clipped)",
            ),
            tooltip=[
                "Municipality",
                "DistrictName",
                alt.Tooltip("land_price_man_m2:Q", format=",.1f", title="L01 Land (万/m²)"),
                alt.Tooltip("land_price_yoy_pct:Q", format="+.2f", title="YoY (%)"),
                alt.Tooltip("land_price_3y_pct:Q", format="+.2f", title="3y Chg (%)"),
                alt.Tooltip("dist_nearest_l01_km:Q", format=".2f", title="Nearest L01 (km)"),
                alt.Tooltip("median_price_man_2024:Q", format=",.0f", title="2024 Median Home (万)"),
            ],
        )
        .properties(
            width=680,
            height=480,
            title=f"Prefecture {_pref}: {len(_plot_df):,} Districts colored by {_col}",
        )
    )

    _chart
    return


@app.cell(hide_code=True)
def sec4_header(mo):
    mo.md("""
    ## 4. Signal Check on 2024 Validation Transactions

    Verify how strongly `L01` land prices separate actual 2024 sale prices—and specifically check
    `est_log_land_value = log(land_area) + log_land_price_m2` on **old houses (age ≥ 30)** where
    the existing model has its highest error (~0.53–0.61 RMSE).
    """)


@app.cell
def signal_check(PROJECT_ROOT, alt, dist_lp_df, load_split, mo, np, pd):
    _val = (
        load_split(PROJECT_ROOT / "data" / "gold", "validation")
        .select(["Type", "MunicipalityCode", "DistrictCode", "log_price", "floor_area", "land_area", "age"])
        .to_pandas()
    )
    _lp_cols = [
        "MunicipalityCode",
        "DistrictCode",
        "log_land_price_m2",
        "log_comm_land_price_m2",
        "land_price_man_m2",
        "land_price_yoy_pct",
        "land_price_3y_pct",
        "dist_nearest_l01_km",
    ]
    _joined = _val.merge(dist_lp_df[_lp_cols], on=["MunicipalityCode", "DistrictCode"], how="left")
    _joined["price_man"] = np.exp(_joined["log_price"]) / 1e4
    _joined["est_log_land_value"] = np.where(
        _joined["land_area"] > 0,
        np.log(_joined["land_area"]) + _joined["log_land_price_m2"],
        np.nan,
    )

    # Correlation table by property type & house age
    _corr_rows = []
    for _t, _g in _joined.groupby("Type"):
        _corr_rows.append({
            "segment": _t,
            "n": len(_g),
            "corr(log_land_price_m2)": round(_g["log_price"].corr(_g["log_land_price_m2"]), 4),
            "corr(log_comm_land_price_m2)": round(_g["log_price"].corr(_g["log_comm_land_price_m2"]), 4),
            "corr(est_log_land_value)": round(_g["log_price"].corr(_g["est_log_land_value"]), 4)
            if _g["est_log_land_value"].notna().any()
            else None,
            "corr(land_price_yoy_pct)": round(_g["log_price"].corr(_g["land_price_yoy_pct"]), 4),
        })
    _old_houses = _joined[(_joined["Type"] == "宅地(土地と建物)") & (_joined["age"] >= 30)]
    _corr_rows.append({
        "segment": "Houses (age >= 30)",
        "n": len(_old_houses),
        "corr(log_land_price_m2)": round(_old_houses["log_price"].corr(_old_houses["log_land_price_m2"]), 4),
        "corr(log_comm_land_price_m2)": round(_old_houses["log_price"].corr(_old_houses["log_comm_land_price_m2"]), 4),
        "corr(est_log_land_value)": round(_old_houses["log_price"].corr(_old_houses["est_log_land_value"]), 4),
        "corr(land_price_yoy_pct)": round(_old_houses["log_price"].corr(_old_houses["land_price_yoy_pct"]), 4),
    })
    _corr_df = pd.DataFrame(_corr_rows)

    # 1. Home price vs L01 land price per m² bucket
    _lp_bins = [0, 3, 6, 10, 15, 25, 40, 70, 120, 1e6]
    _lp_labels = ["<3万", "3-6万", "6-10万", "10-15万", "15-25万", "25-40万", "40-70万", "70-120万", "120万+"]
    _joined["lp_bucket"] = pd.cut(_joined["land_price_man_m2"], bins=_lp_bins, labels=_lp_labels)
    _by_lp = (
        _joined.groupby(["Type", "lp_bucket"], observed=True, as_index=False)
        .agg(median_price_man=("price_man", "median"), n=("price_man", "size"))
    )
    _lp_chart = (
        alt.Chart(_by_lp)
        .mark_line(point=True)
        .encode(
            x=alt.X("lp_bucket:N", sort=_lp_labels, title="Nearest L01 Residential Land Price (万/m²)"),
            y=alt.Y("median_price_man:Q", title="Median Home Price (万円)"),
            color=alt.Color("Type:N"),
            tooltip=["Type", "lp_bucket", alt.Tooltip("median_price_man:Q", format=",.0f"), "n"],
        )
        .properties(width=360, height=280, title="2024 Sale Price vs L01 Land Price/m²")
    )

    # 2. Home price vs L01 YoY growth bucket
    _yoy_bins = [-100, -1, 0, 1, 2, 4, 6, 10, 100]
    _yoy_labels = ["<-1%", "-1-0%", "0-1%", "1-2%", "2-4%", "4-6%", "6-10%", "10%+"]
    _joined["yoy_bucket"] = pd.cut(_joined["land_price_yoy_pct"], bins=_yoy_bins, labels=_yoy_labels)
    _by_yoy = (
        _joined.groupby(["Type", "yoy_bucket"], observed=True, as_index=False)
        .agg(median_price_man=("price_man", "median"), n=("price_man", "size"))
    )
    _yoy_chart = (
        alt.Chart(_by_yoy)
        .mark_line(point=True)
        .encode(
            x=alt.X("yoy_bucket:N", sort=_yoy_labels, title="L01 Land Price YoY Change (2023→2024)"),
            y=alt.Y("median_price_man:Q", title="Median Home Price (万円)"),
            color=alt.Color("Type:N"),
            tooltip=["Type", "yoy_bucket", alt.Tooltip("median_price_man:Q", format=",.0f"), "n"],
        )
        .properties(width=360, height=280, title="2024 Sale Price vs L01 YoY Appreciation")
    )

    # 3. Houses: actual log_price vs est_log_land_value by age group (binned median curve)
    _houses = _joined[(_joined["Type"] == "宅地(土地と建物)") & _joined["est_log_land_value"].notna()].copy()
    _houses["age_group"] = pd.cut(_houses["age"], bins=[-1, 10, 30, 200], labels=["0–10 yr", "11–30 yr", "30+ yr"])
    _houses["est_bin"] = _houses["est_log_land_value"].round(0)
    _by_est = (
        _houses[_houses["est_bin"].between(14, 19)]
        .groupby(["age_group", "est_bin"], observed=True, as_index=False)
        .agg(median_log_price=("log_price", "median"), n=("log_price", "size"))
    )
    _diag = pd.DataFrame({"x": [14, 19], "y": [14, 19]})
    _diag_line = alt.Chart(_diag).mark_line(strokeDash=[4, 4], color="gray").encode(x="x:Q", y="y:Q")
    _est_chart = (
        alt.Chart(_by_est)
        .mark_line(point=True)
        .encode(
            x=alt.X("est_bin:Q", title="Estimated log(land_area × L01_price_m2)", scale=alt.Scale(domain=[14, 19])),
            y=alt.Y("median_log_price:Q", title="Actual Median log(TradePrice)", scale=alt.Scale(domain=[14, 19.5])),
            color=alt.Color("age_group:N", title="House Age"),
            tooltip=["age_group", "est_bin", alt.Tooltip("median_log_price:Q", format=".2f"), "n"],
        )
        + _diag_line
    ).properties(width=460, height=290, title="Houses: Actual log(Price) vs Estimated log(Land Value) (dashed = 1:1)")

    mo.vstack([
        mo.ui.table(_corr_df, selection=None),
        _lp_chart | _yoy_chart,
        _est_chart,
    ])
    return


if __name__ == "__main__":
    app.run()
