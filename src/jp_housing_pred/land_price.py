"""Builds point-in-time district-level land price (MLIT L01) lookup features"""

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.neighbors import BallTree

from jp_housing_pred.geo import DISTRICT_GEO_PATH, EARTH_RADIUS_KM, EXTERNAL_FOLDER

L01_ZIP = EXTERNAL_FOLDER / "L01-26_GML.zip"
DISTRICT_LAND_PRICE_PATH = EXTERNAL_FOLDER / "district_land_price.parquet"

RESIDENTIAL_USE = "000"
COMMERCIAL_USE = "005"
IDW_K = 3
IDW_EPS_KM = 0.1        # prevents distance == 0
IDW_MAX_DIST_KM = 15    # distance weights are zero'd after this distance
L01_YEAR_OFFSET = 1921  # L01_062 = 1983, ..., L01_105 = 2026
MIN_LAND_PRICE_YEAR = 2004  # covers 2005 Q1 (year - 1)
MAX_LAND_PRICE_YEAR = 2026
MAX_LAG_YEARS = 5

LAND_PRICE_LOOKUP_COLUMNS = [
    "log_land_price_m2",
    "dist_nearest_land_price_km",
    "land_price_yoy",
    "land_price_5y_chg",
    "log_comm_land_price_m2",
]

LAND_PRICE_DERIVED_COLUMNS = [
    "est_log_land_value",
]

LAND_PRICE_COLUMNS = [*LAND_PRICE_LOOKUP_COLUMNS, *LAND_PRICE_DERIVED_COLUMNS]

LAND_PRICE_SCHEMA = pa.schema([
    ("MunicipalityCode", pa.string()),
    ("DistrictCode", pa.string()),
    ("land_price_year", pa.int16()),
    *[(col, pa.float64()) for col in LAND_PRICE_LOOKUP_COLUMNS],
])

def load_l01(
    l01_zip_path: Path = L01_ZIP,
    min_year: int = MIN_LAND_PRICE_YEAR,
    max_year: int = MAX_LAND_PRICE_YEAR,
) -> pd.DataFrame:
    """Parse MLIT L01 GeoJSON into wide df on residential/commericala land prices per year."""
    years = range(min_year - MAX_LAG_YEARS, max_year + 1)

    # decode L01 attributes and create year-attribute mapping
    # (1999, "L01_078"), (2000, "L01_079"), ..., (2026, "L01_105")
    years_attrs = []
    for y in years:
        attr = f"L01_{y - L01_YEAR_OFFSET:03d}"
        years_attrs.append((y, attr))
    
    keep_uses = {RESIDENTIAL_USE, COMMERCIAL_USE}

    with zipfile.ZipFile(l01_zip_path, "r") as z:
        gj_name = None
        # loops over all files in the zip
        for name in z.namelist():
            # finds files that end with .geojson
            if name.endswith(".geojson"):
                gj_name = name
                break
        if gj_name is None:
            raise FileNotFoundError(f"No .geojson file found in {l01_zip_path}")
        # load the geojson file
        gj = json.loads(z.read(gj_name))

    # parses geojson file for yearly land prices and coordinates
    rows = []
    for feat in gj["features"]:
        props = feat["properties"]
        use = props.get("L01_002")
        if use not in keep_uses:
            continue
            
        lon, lat = feat["geometry"]["coordinates"][:2]
        row = {
            "lat": float(lat),
            "lon": float(lon),
            "use": use,
        }
        for y, attr in years_attrs:
            val = props.get(attr)
            if val and float(val) > 0:
                row[f"price_{y}"] = float(val)
            else:
                row[f"price_{y}"] = np.nan
        rows.append(row)
    cols = ["lat", "lon", "use"]
    for y in years:
        cols.append(f"price_{y}")

    return pd.DataFrame(rows, columns=cols)

def _idw_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Inverse-distance weighted average across axis=1, ignoring NaNs
    """
    valid = np.isfinite(values)
    w = np.where(valid, weights, 0.0)
    w_sum = w.sum(axis=1)
    num = np.where(valid, values*w, 0.0).sum(axis=1)

    out = np.full(len(values), np.nan, dtype=np.float64)
    has_val = w_sum > 0
    out[has_val] = num[has_val] / w_sum[has_val]
    return out

def compute_land_price_features(
    districts_df: pd.DataFrame,
    l01_df: pd.DataFrame,
    years: list[int] | None = None,
    max_dist_km: float = IDW_MAX_DIST_KM,
) -> pd.DataFrame:
    if years is None:
        years = list(range(MIN_LAND_PRICE_YEAR, MAX_LAND_PRICE_YEAR + 1))
    
    valid = districts_df["lat"].notna() & districts_df["lon"].notna()
    d_rad = np.radians(districts_df.loc[valid, ["lat", "lon"]].to_numpy())

    yearly_frames = []
    for year in years:
        year_df = districts_df[["MunicipalityCode", "DistrictCode"]].copy()
        year_df["land_price_year"] = year
        for col in LAND_PRICE_LOOKUP_COLUMNS:
            year_df[col] = np.nan
        
        col_now = f"price_{year}"
        if not valid.any() or l01_df.empty or col_now not in l01_df.columns:
            yearly_frames.append(year_df)
            continue

        # --- Residental (000) ---
        res = l01_df[(l01_df["use"] == RESIDENTIAL_USE) & l01_df[col_now].notna()]

        if not res.empty:
            res_rad = np.radians(res[["lat", "lon"]].to_numpy())
            res_tree = BallTree(res_rad, metric="haversine")

            k = min(IDW_K, len(res))

            # for every district, find the top k closest residential land prices
            dist_rad, idx = res_tree.query(d_rad, k=k)
            dist_km = dist_rad * EARTH_RADIUS_KM
            w = np.where(dist_km <= max_dist_km, 1.0 / (dist_km + IDW_EPS_KM), 0)

            # 1D array of this years prices for all points
            p_now = res[col_now].to_numpy()
            # look up log-prices for each district's k nearest points, then IDW-average them
            year_df.loc[valid, "log_land_price_m2"] = _idw_mean(np.log(p_now)[idx], w)

            # distance in km to the nearest land price point
            year_df.loc[valid, "dist_nearest_land_price_km"] = dist_km[:, 0]

            # year-over-year changes 
            col_y1 = f"price_{year - 1}"
            if col_y1 in res.columns:
                p_y1 = res[col_y1].to_numpy()
                with np.errstate(divide="ignore", invalid="ignore"):
                    yoy = np.where(p_y1 > 0, np.log(p_now / p_y1), np.nan)
                year_df.loc[valid, "land_price_yoy"] = _idw_mean(yoy[idx], w)
            
            # 5 year changes
            col_y5 = f"price_{year - 5}"
            if col_y5 in res.columns:
                p_y5 = res[col_y5].to_numpy()
                with np.errstate(divide="ignore", invalid="ignore"):
                    chg5 = np.where(p_y5 > 0, np.log(p_now / p_y5), np.nan)
                year_df.loc[valid, "land_price_5y_chg"] = _idw_mean(chg5[idx], w)

        # --- Commercial (005) ---
        comm = l01_df[(l01_df["use"] == COMMERCIAL_USE) & l01_df[col_now].notna()]

        if not comm.empty:
            comm_rad = np.radians(comm[["lat", "lon"]].to_numpy())
            comm_tree = BallTree(comm_rad, metric="haversine")

            k = min(IDW_K, len(comm))
            c_dist_rad, c_idx = comm_tree.query(d_rad, k=k)
            c_dist_km = c_dist_rad * EARTH_RADIUS_KM
            c_w = np.where(c_dist_km <= max_dist_km, 1.0 / (c_dist_km + IDW_EPS_KM), 0)

            c_now = comm[col_now].to_numpy()
            year_df.loc[valid, "log_comm_land_price_m2"] = _idw_mean(np.log(c_now)[c_idx], c_w)

        yearly_frames.append(year_df)

    return pd.concat(yearly_frames, ignore_index=True)

def build_district_land_price(
    district_geo_path: Path = DISTRICT_GEO_PATH,
    l01_zip: Path = L01_ZIP,
    output_path: Path = DISTRICT_LAND_PRICE_PATH,
    min_year: int = MIN_LAND_PRICE_YEAR,
    max_year: int = MAX_LAND_PRICE_YEAR,
) -> pa.Table:
    """Build and save the (MunicipalityCode, DistrictCode, land_price_year) lookup table."""

    # Load unique districts and their coords from districts_geo.parquet
    districts = pq.read_table(
        district_geo_path,
        columns = ["MunicipalityCode", "DistrictCode", "lat", "lon"],
    ).to_pandas()

    # Parse MLIT L01 land prices
    l01_df = load_l01(l01_zip_path=l01_zip, min_year=min_year, max_year=max_year)

    # Compute k=3 IDW land price features for each district and year
    years = list(range(min_year, max_year + 1))
    features = compute_land_price_features(districts, l01_df, years=years)

    # Cast to fixed Arrow schema and save lookup taable to parquet
    cols = ["MunicipalityCode", "DistrictCode", "land_price_year", *LAND_PRICE_LOOKUP_COLUMNS]
    table = pa.Table.from_pandas(features[cols], schema=LAND_PRICE_SCHEMA, preserve_index=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output_path)

    return table

if __name__ == "__main__":
    print("Building district land price lookup table...")
    tbl = build_district_land_price()
    print(f"Saved {len(tbl):,} district-year rows to {DISTRICT_LAND_PRICE_PATH}")
    
