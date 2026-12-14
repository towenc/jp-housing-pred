import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def title(mo):
    mo.md("""
    # 05 Geospatial & Train Station Features (`#41`)

    Exploratory notebook walking through:
    1. Geocoding MLIT `DistrictCode`s using **Geolonia `latest.csv`** (MLIT 位置参照情報)
    2. Parsing **MLIT `S12-24` (FY2023)** train stations & daily passenger counts
    3. Computing Haversine `BallTree` station features (`dist_nearest_station_km`, `nearest_station_passengers`, `dist_major_station_km`, `n_stations_2km`)
    4. Visualizing districts, stations, and how strongly these features correlate with housing prices
    """)


@app.cell
def imports():
    import json
    import re
    import unicodedata
    import zipfile

    import altair as alt
    import marimo as mo
    import numpy as np
    import pandas as pd
    import pyarrow.dataset as ds
    from sklearn.neighbors import BallTree

    from jp_housing_pred.features import PROJECT_ROOT
    from jp_housing_pred.split import load_split
    from jp_housing_pred.transform import PARTITIONING

    alt.data_transformers.disable_max_rows()
    EARTH_RADIUS_KM = 6371.0088
    EXTERNAL_DIR = PROJECT_ROOT / "data" / "external"
    return (
        BallTree,
        EARTH_RADIUS_KM,
        EXTERNAL_DIR,
        PARTITIONING,
        PROJECT_ROOT,
        alt,
        ds,
        json,
        load_split,
        mo,
        np,
        pd,
        re,
        unicodedata,
        zipfile,
    )


@app.cell(hide_code=True)
def sec1_header(mo):
    mo.md("""
    ## 1. District Geocoding & Match Coverage

    `silver` uses 4–5 digit `MunicipalityCode` (missing leading zero for prefs `01`–`09`) and
    Unicode NFD characters (e.g. `勝どき`), while Geolonia uses zero-padded 5-digit codes,
    Unicode NFC, and chome suffixes (`旭ケ丘一丁目`).

    We normalize names (`NFKC`, strip `大字`/`字`, unify `ヶ`/`ヵ`→`ケ`), then match in 3 tiers:
    **exact district** → **base district (stripped `◯丁目`)** → **municipality centroid fallback**.
    """)


@app.cell
def geocode_districts(
    EXTERNAL_DIR,
    PARTITIONING,
    PROJECT_ROOT,
    alt,
    ds,
    mo,
    pd,
    re,
    unicodedata,
):
    _chome_re = re.compile(r"[一二三四五六七八九十百〇0-9]+丁目$")

    def normalize_name(name: str) -> str:
        if not isinstance(name, str):
            return ""
        s = unicodedata.normalize("NFKC", name).strip()
        s = re.sub(r"^(大字|字)", "", s)
        s = s.replace("ヶ", "ケ").replace("ヵ", "ケ").replace("之", "ノ")
        return s

    # Load Geolonia address coordinates
    _geo = pd.read_csv(
        EXTERNAL_DIR / "geolonia_addresses.csv",
        usecols=["市区町村コード", "大字町丁目名", "緯度", "経度"],
        dtype={"市区町村コード": str, "大字町丁目名": str},
    )
    _geo["lat"] = pd.to_numeric(_geo["緯度"], errors="coerce")
    _geo["lon"] = pd.to_numeric(_geo["経度"], errors="coerce")
    _geo = _geo.dropna(subset=["lat", "lon"])
    _geo["norm_town"] = _geo["大字町丁目名"].map(normalize_name)
    _geo["base_town"] = _geo["norm_town"].str.replace(_chome_re, "", regex=True)

    _exact_map = _geo.groupby(["市区町村コード", "norm_town"])[["lat", "lon"]].mean()
    _base_map = _geo.groupby(["市区町村コード", "base_town"])[["lat", "lon"]].mean()
    _muni_map = _geo.groupby("市区町村コード")[["lat", "lon"]].mean()

    # Collect unique districts in residential gold + their names from silver
    _d_gold = ds.dataset(PROJECT_ROOT / "data" / "gold", format="parquet", partitioning=PARTITIONING)
    _d_silver = ds.dataset(PROJECT_ROOT / "data" / "silver", format="parquet", partitioning=PARTITIONING)

    _gold_agg = (
        _d_gold.to_table(columns=["pref", "MunicipalityCode", "DistrictCode", "log_price"])
        .to_pandas()
        .groupby(["pref", "MunicipalityCode", "DistrictCode"], as_index=False)
        .agg(n_rows=("log_price", "size"), median_log_price=("log_price", "median"))
    )
    _silver_names = (
        _d_silver.to_table(columns=["MunicipalityCode", "DistrictCode", "Municipality", "DistrictName"])
        .to_pandas()
        .drop_duplicates(subset=["MunicipalityCode", "DistrictCode"])
    )

    districts_df = _gold_agg.merge(_silver_names, on=["MunicipalityCode", "DistrictCode"], how="left")
    districts_df["muni5"] = districts_df["MunicipalityCode"].astype(str).str.zfill(5)
    districts_df["norm_name"] = districts_df["DistrictName"].map(normalize_name)

    # 3-tier lookup: exact -> base_town -> muni centroid
    _exact_lookup = _exact_map.to_dict("index")
    _base_lookup = _base_map.to_dict("index")
    _muni_lookup = _muni_map.to_dict("index")

    _lats, _lons, _tiers = [], [], []
    for _m5, _dn in zip(districts_df["muni5"], districts_df["norm_name"]):
        _hit = _exact_lookup.get((_m5, _dn))
        if _hit is not None:
            _lats.append(_hit["lat"])
            _lons.append(_hit["lon"])
            _tiers.append("1_exact")
            continue
        _hit = _base_lookup.get((_m5, _dn))
        if _hit is not None:
            _lats.append(_hit["lat"])
            _lons.append(_hit["lon"])
            _tiers.append("2_base_town")
            continue
        _hit = _muni_lookup.get(_m5)
        if _hit is not None:
            _lats.append(_hit["lat"])
            _lons.append(_hit["lon"])
            _tiers.append("3_muni_fallback")
            continue
        _lats.append(float("nan"))
        _lons.append(float("nan"))
        _tiers.append("4_unmatched")

    districts_df["lat"] = _lats
    districts_df["lon"] = _lons
    districts_df["match_tier"] = _tiers

    _tot_rows = districts_df["n_rows"].sum()
    _cov = (
        districts_df.groupby("match_tier", as_index=False)
        .agg(districts=("DistrictCode", "size"), rows=("n_rows", "sum"))
        .sort_values("match_tier")
    )
    _cov["row_share_%"] = (100.0 * _cov["rows"] / _tot_rows).round(2)

    _cov_chart = (
        alt.Chart(_cov)
        .mark_bar()
        .encode(
            y=alt.Y("match_tier:N", title="Match Tier"),
            x=alt.X("row_share_%:Q", title="Share of Gold Rows (%)"),
            color=alt.Color("match_tier:N", legend=None),
            tooltip=["match_tier", "districts", "rows", "row_share_%"],
        )
        .properties(width=460, height=160, title="Geocoding Coverage Across Residential Gold Rows")
    )

    _unmatched_sample = (
        districts_df[districts_df["match_tier"] == "4_unmatched"]
        .nlargest(10, "n_rows")[["pref", "muni5", "Municipality", "DistrictName", "n_rows"]]
        .reset_index(drop=True)
    )

    mo.vstack([
        _cov_chart,
        mo.ui.table(_cov, selection=None),
        mo.md("**Top 10 unmatched districts (mostly merged/renamed old municipalities):**"),
        mo.ui.table(_unmatched_sample, selection=None),
    ])
    return (districts_df,)


@app.cell(hide_code=True)
def sec2_header(mo):
    mo.md("""
    ## 2. MLIT `S12-24` Train Stations & Daily Ridership (FY2023)

    Each station in `S12-24_NumberOfPassengers.geojson` is a `LineString` platform segment.
    Multi-line hubs (like Shinjuku) share a single station group code (`S12_001g`), so we group
    by `S12_001g` — averaging `(lat, lon)` and summing FY2023 daily passengers (`S12_057`).
    """)


@app.cell
def load_stations(EXTERNAL_DIR, alt, json, mo, np, pd, zipfile):
    with zipfile.ZipFile(EXTERNAL_DIR / "S12-24_GML.zip") as _z:
        _gj = json.loads(_z.read("UTF-8/S12-24_NumberOfPassengers.geojson"))

    _rows = []
    for _feat in _gj["features"]:
        _props = _feat["properties"]
        _coords = _feat["geometry"]["coordinates"]
        _lon = float(np.mean([c[0] for c in _coords]))
        _lat = float(np.mean([c[1] for c in _coords]))
        _pax = _props.get("S12_057") or 0
        _rows.append(
            {
                "group_code": _props["S12_001g"],
                "station_name": _props["S12_001"],
                "lat": _lat,
                "lon": _lon,
                "passengers": float(_pax),
            }
        )

    stations_df = (
        pd.DataFrame(_rows)
        .groupby("group_code", as_index=False)
        .agg(
            station_name=("station_name", "first"),
            lat=("lat", "mean"),
            lon=("lon", "mean"),
            passengers=("passengers", "sum"),
        )
    )
    stations_df["log10_pax"] = np.log10(stations_df["passengers"] + 1.0)
    stations_df["is_major"] = stations_df["passengers"] >= 10_000

    # Plot stations with >= 500 pax/day on the nationwide overview to keep marimo output compact
    # (BallTree below still uses all 9,077 station groups)
    _jp_stations = (
        stations_df[
            stations_df["lat"].between(24.0, 46.0)
            & stations_df["lon"].between(122.0, 146.5)
            & (stations_df["passengers"] >= 500)
        ][["station_name", "lat", "lon", "passengers", "log10_pax"]]
        .assign(
            lat=lambda d: d["lat"].round(3),
            lon=lambda d: d["lon"].round(3),
            passengers=lambda d: d["passengers"].round(0).astype(int),
            log10_pax=lambda d: d["log10_pax"].round(2),
        )
    )

    _jp_map = (
        alt.Chart(_jp_stations)
        .mark_circle(opacity=0.65)
        .encode(
            x=alt.X("lon:Q", title="Longitude", scale=alt.Scale(domain=[127, 146])),
            y=alt.Y("lat:Q", title="Latitude", scale=alt.Scale(domain=[30, 46])),
            size=alt.Size("log10_pax:Q", scale=alt.Scale(range=[4, 90]), title="log10(pax+1)"),
            color=alt.Color("log10_pax:Q", scale=alt.Scale(scheme="inferno"), title="log10(pax+1)"),
            tooltip=[
                "station_name",
                alt.Tooltip("passengers:Q", format=",.0f", title="Daily Passengers"),
                alt.Tooltip("lat:Q", format=".3f"),
                alt.Tooltip("lon:Q", format=".3f"),
            ],
        )
        .properties(
            width=520,
            height=480,
            title=f"Japan Railway Network ({len(stations_df):,} Station Groups; {int(stations_df['is_major'].sum()):,} Major >=10k/day)",
        )
    )

    _top_stations = (
        stations_df.nlargest(15, "passengers")[["station_name", "passengers", "lat", "lon"]]
        .assign(passengers=lambda d: d["passengers"].round(0).astype(int))
        .reset_index(drop=True)
    )

    mo.hstack([_jp_map, mo.ui.table(_top_stations, selection=None)], align="start", gap=2)
    return (stations_df,)


@app.cell(hide_code=True)
def sec3_header(mo):
    mo.md("""
    ## 3. `BallTree` Station Features & Interactive Prefecture Map

    Using `sklearn.neighbors.BallTree(metric="haversine")` on the ~72k matched districts takes
    ~0.2s for all of Japan. Pick a prefecture below to inspect district prices and station access.
    """)


@app.cell
def compute_geo_features(BallTree, EARTH_RADIUS_KM, districts_df, np, stations_df):
    geo_df = districts_df.copy()
    _valid = geo_df["lat"].notna() & geo_df["lon"].notna()

    _d_rad = np.radians(geo_df.loc[_valid, ["lat", "lon"]].to_numpy())
    _s_rad = np.radians(stations_df[["lat", "lon"]].to_numpy())
    _s_pax = stations_df["passengers"].to_numpy()

    _tree = BallTree(_s_rad, metric="haversine")
    _dist_rad, _idx = _tree.query(_d_rad, k=1)

    geo_df["dist_nearest_station_km"] = np.nan
    geo_df["nearest_station_passengers"] = np.nan
    geo_df["dist_major_station_km"] = np.nan
    geo_df["n_stations_2km"] = np.nan

    geo_df.loc[_valid, "dist_nearest_station_km"] = _dist_rad[:, 0] * EARTH_RADIUS_KM
    geo_df.loc[_valid, "nearest_station_passengers"] = _s_pax[_idx[:, 0]]
    geo_df.loc[_valid, "n_stations_2km"] = _tree.query_radius(
        _d_rad, r=2.0 / EARTH_RADIUS_KM, count_only=True
    )

    # Major stations (>= 10,000 daily passengers)
    _major = stations_df[stations_df["passengers"] >= 10_000]
    _major_tree = BallTree(np.radians(_major[["lat", "lon"]].to_numpy()), metric="haversine")
    _m_dist_rad, _ = _major_tree.query(_d_rad, k=1)
    geo_df.loc[_valid, "dist_major_station_km"] = _m_dist_rad[:, 0] * EARTH_RADIUS_KM

    geo_df["median_price_man"] = (np.exp(geo_df["median_log_price"]) / 1e4).round(0)
    return (geo_df,)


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
    color_picker = mo.ui.dropdown(
        options=[
            "median_price_man",
            "dist_nearest_station_km",
            "dist_major_station_km",
            "n_stations_2km",
            "nearest_station_passengers",
        ],
        value="median_price_man",
        label="Color districts by",
    )
    mo.hstack([pref_picker, color_picker], justify="start", gap=2)
    return color_picker, pref_picker


@app.cell
def prefecture_map(alt, color_picker, geo_df, mo, np, pref_picker, stations_df):
    _pref = pref_picker.value
    _col = color_picker.value
    _sub = geo_df[(geo_df["pref"] == _pref) & geo_df["lat"].notna()].copy()

    # Trim extreme island outliers (e.g. Tokyo's Ogasawara islands) using 1st-99th pct bounds
    _lat_lo, _lat_hi = _sub["lat"].quantile([0.005, 0.995])
    _lon_lo, _lon_hi = _sub["lon"].quantile([0.005, 0.995])
    _pad_lat = max(0.02, (_lat_hi - _lat_lo) * 0.05)
    _pad_lon = max(0.02, (_lon_hi - _lon_lo) * 0.05)

    _sub = _sub[
        _sub["lat"].between(_lat_lo - _pad_lat, _lat_hi + _pad_lat)
        & _sub["lon"].between(_lon_lo - _pad_lon, _lon_hi + _pad_lon)
    ]

    # Clip color scale at 5th-95th pct so outliers don't wash out the map
    _c_lo, _c_hi = _sub[_col].quantile([0.05, 0.95])
    _sub["_color_val"] = _sub[_col].clip(_c_lo, _c_hi)

    _plot_sub = _sub[
        [
            "Municipality",
            "DistrictName",
            "n_rows",
            "lat",
            "lon",
            "_color_val",
            "median_price_man",
            "dist_nearest_station_km",
            "dist_major_station_km",
            "nearest_station_passengers",
            "n_stations_2km",
        ]
    ].assign(
        lat=lambda d: d["lat"].round(4),
        lon=lambda d: d["lon"].round(4),
        _color_val=lambda d: d["_color_val"].round(3),
        dist_nearest_station_km=lambda d: d["dist_nearest_station_km"].round(2),
        dist_major_station_km=lambda d: d["dist_major_station_km"].round(2),
    )

    _st_sub = stations_df[
        stations_df["lat"].between(_lat_lo - _pad_lat, _lat_hi + _pad_lat)
        & stations_df["lon"].between(_lon_lo - _pad_lon, _lon_hi + _pad_lon)
    ][["station_name", "lat", "lon", "passengers", "log10_pax", "is_major"]].assign(
        lat=lambda d: d["lat"].round(4),
        lon=lambda d: d["lon"].round(4),
        log10_pax=lambda d: d["log10_pax"].round(2),
    )

    _reverse = _col.startswith("dist_")
    _scheme = "viridis" if not _reverse else "magma"

    _dist_layer = (
        alt.Chart(_plot_sub)
        .mark_circle(size=24, opacity=0.75)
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
                "n_rows",
                alt.Tooltip("median_price_man:Q", format=",.0f", title="Median Price (万)"),
                alt.Tooltip("dist_nearest_station_km:Q", format=".2f", title="Nearest Stn (km)"),
                alt.Tooltip("dist_major_station_km:Q", format=".2f", title="Major Stn (km)"),
                alt.Tooltip("nearest_station_passengers:Q", format=",.0f", title="Stn Pax/day"),
                "n_stations_2km:Q",
            ],
        )
    )

    _major_st = _st_sub[_st_sub["is_major"]]
    _st_layer = (
        alt.Chart(_major_st)
        .mark_point(shape="triangle-up", filled=True, color="white", stroke="black", strokeWidth=0.7)
        .encode(
            x="lon:Q",
            y="lat:Q",
            size=alt.Size("log10_pax:Q", scale=alt.Scale(range=[30, 180]), legend=None),
            tooltip=[
                "station_name",
                alt.Tooltip("passengers:Q", format=",.0f", title="Daily Passengers"),
            ],
        )
    )

    _chart = (_dist_layer + _st_layer).properties(
        width=680,
        height=500,
        title=f"Prefecture {_pref}: {len(_sub):,} Districts colored by {_col} (triangles = major stations >=10k/day)",
    )

    _summary = _sub[
        [
            "dist_nearest_station_km",
            "dist_major_station_km",
            "nearest_station_passengers",
            "n_stations_2km",
        ]
    ].describe(percentiles=[0.25, 0.5, 0.75, 0.95]).round(2).reset_index()

    mo.vstack([_chart, mo.ui.table(_summary, selection=None)])


@app.cell(hide_code=True)
def sec4_header(mo):
    mo.md("""
    ## 4. Signal Check on 2024 Validation Data

    Before writing production code in `geo.py` & `features.py`, verify how strongly the new
    station features separate actual 2024 transaction prices for both condos and houses.
    """)


@app.cell
def signal_check(PROJECT_ROOT, alt, geo_df, load_split, mo, np, pd):
    _val = (
        load_split(PROJECT_ROOT / "data" / "gold", "validation")
        .select(["Type", "DistrictCode", "log_price"])
        .to_pandas()
    )
    _feat_cols = [
        "DistrictCode",
        "dist_nearest_station_km",
        "nearest_station_passengers",
        "dist_major_station_km",
        "n_stations_2km",
    ]
    _joined = _val.merge(geo_df[_feat_cols], on="DistrictCode", how="left")
    _joined["price_man"] = np.exp(_joined["log_price"]) / 1e4

    # 1. Price vs distance to nearest station
    _dist_bins = [0, 0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 500.0]
    _dist_labels = ["<0.3", "0.3-0.5", "0.5-1", "1-1.5", "1.5-2", "2-3", "3-5", "5-10", "10+"]
    _joined["dist_bucket"] = pd.cut(_joined["dist_nearest_station_km"], bins=_dist_bins, labels=_dist_labels)
    _by_dist = (
        _joined.groupby(["Type", "dist_bucket"], observed=True, as_index=False)
        .agg(median_price_man=("price_man", "median"), n=("price_man", "size"))
    )
    _dist_chart = (
        alt.Chart(_by_dist)
        .mark_line(point=True)
        .encode(
            x=alt.X("dist_bucket:N", sort=_dist_labels, title="Distance to Nearest Station (km)"),
            y=alt.Y("median_price_man:Q", title="Median Price (万円)"),
            color=alt.Color("Type:N"),
            tooltip=["Type", "dist_bucket", alt.Tooltip("median_price_man:Q", format=",.0f"), "n"],
        )
        .properties(width=360, height=280, title="Price vs Nearest Station Distance")
    )

    # 2. Price vs nearest station ridership
    _pax_bins = [-1, 0, 1_000, 5_000, 15_000, 50_000, 150_000, 1e9]
    _pax_labels = ["0/unlisted", "<1k", "1k-5k", "5k-15k", "15k-50k", "50k-150k", "150k+"]
    _joined["pax_bucket"] = pd.cut(_joined["nearest_station_passengers"], bins=_pax_bins, labels=_pax_labels)
    _by_pax = (
        _joined.groupby(["Type", "pax_bucket"], observed=True, as_index=False)
        .agg(median_price_man=("price_man", "median"), n=("price_man", "size"))
    )
    _pax_chart = (
        alt.Chart(_by_pax)
        .mark_line(point=True)
        .encode(
            x=alt.X("pax_bucket:N", sort=_pax_labels, title="Nearest Station Daily Passengers"),
            y=alt.Y("median_price_man:Q", title="Median Price (万円)"),
            color=alt.Color("Type:N"),
            tooltip=["Type", "pax_bucket", alt.Tooltip("median_price_man:Q", format=",.0f"), "n"],
        )
        .properties(width=360, height=280, title="Price vs Nearest Station Ridership")
    )

    # 3. Price vs stations within 2 km
    _dens_bins = [-1, 0, 1, 3, 6, 12, 25, 500]
    _dens_labels = ["0", "1", "2-3", "4-6", "7-12", "13-25", "25+"]
    _joined["dens_bucket"] = pd.cut(_joined["n_stations_2km"], bins=_dens_bins, labels=_dens_labels)
    _by_dens = (
        _joined.groupby(["Type", "dens_bucket"], observed=True, as_index=False)
        .agg(median_price_man=("price_man", "median"), n=("price_man", "size"))
    )
    _dens_chart = (
        alt.Chart(_by_dens)
        .mark_line(point=True)
        .encode(
            x=alt.X("dens_bucket:N", sort=_dens_labels, title="Stations within 2 km"),
            y=alt.Y("median_price_man:Q", title="Median Price (万円)"),
            color=alt.Color("Type:N"),
            tooltip=["Type", "dens_bucket", alt.Tooltip("median_price_man:Q", format=",.0f"), "n"],
        )
        .properties(width=360, height=280, title="Price vs Urban Transit Density (2 km)")
    )

    # 4. Price vs distance to major station (>=10k/day)
    _maj_bins = [0, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 500.0]
    _maj_labels = ["<0.5", "0.5-1", "1-2", "2-5", "5-10", "10-25", "25+"]
    _joined["maj_bucket"] = pd.cut(_joined["dist_major_station_km"], bins=_maj_bins, labels=_maj_labels)
    _by_maj = (
        _joined.groupby(["Type", "maj_bucket"], observed=True, as_index=False)
        .agg(median_price_man=("price_man", "median"), n=("price_man", "size"))
    )
    _maj_chart = (
        alt.Chart(_by_maj)
        .mark_line(point=True)
        .encode(
            x=alt.X("maj_bucket:N", sort=_maj_labels, title="Distance to Major Station >=10k/day (km)"),
            y=alt.Y("median_price_man:Q", title="Median Price (万円)"),
            color=alt.Color("Type:N"),
            tooltip=["Type", "maj_bucket", alt.Tooltip("median_price_man:Q", format=",.0f"), "n"],
        )
        .properties(width=360, height=280, title="Price vs Distance to Major Hub")
    )

    (_dist_chart | _pax_chart) & (_dens_chart | _maj_chart)


if __name__ == "__main__":
    app.run()
