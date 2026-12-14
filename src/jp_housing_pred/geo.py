"""Builds district-level geospatial and train-station lookup features."""

import json
import re
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from sklearn.neighbors import BallTree

from jp_housing_pred.transform import PARTITIONING, PROJECT_ROOT, SILVER_FOLDER

EXTERNAL_FOLDER = PROJECT_ROOT / "data" / "external"
GEOLONIA_CSV = EXTERNAL_FOLDER / "geolonia_addresses.csv"
S12_ZIP = EXTERNAL_FOLDER / "S12-24_GML.zip"
DISTRICT_GEO_PATH = EXTERNAL_FOLDER / "district_geo.parquet"

EARTH_RADIUS_KM = 6371.0088
MAJOR_STATION_PAX = 10_000
STATION_RADIUS_KM = 2.0
CHOME_RE = re.compile(r"[一二三四五六七八九十百〇0-9]+丁目$")

GEO_COLUMNS = [
    "lat",
    "lon",
    "dist_nearest_station_km",
    "nearest_station_passengers",
    "dist_major_station_km",
    "n_stations_2km",
]

GEO_SCHEMA = pa.schema([
    ("MunicipalityCode", pa.string()),
    ("DistrictCode", pa.string()),
    *[(col, pa.float64()) for col in GEO_COLUMNS],
])

def normalize_name(name: str) -> str:
    """Normalize Japanese district names (NFKC, strip 大字/字, unify ヶ/ケ)."""
    if not isinstance(name, str):
        return ""
    s = unicodedata.normalize("NFKC", name).strip()
    s = re.sub(r"^(大字|字)", "", s)
    return s.replace("ヶ", "ケ").replace("ヵ", "ケ").replace("之", "ノ")

def load_geolonia_coords(csv_path: Path):
    """Build 3-tier coordinate lookup dicts from Geolonia addresses CSV."""
    geo = pd.read_csv(
        csv_path,
        usecols=["市区町村コード", "大字町丁目名", "緯度", "経度"],
        dtype={"市区町村コード": str, "大字町丁目名": str},
    )
    geo["lat"] = pd.to_numeric(geo["緯度"], errors="coerce")
    geo["lon"] = pd.to_numeric(geo["経度"], errors="coerce")
    geo = geo.dropna(subset=["lat", "lon"])

    geo["norm_town"] = geo["大字町丁目名"].map(normalize_name)
    geo["base_town"] = geo["norm_town"].str.replace(CHOME_RE, "", regex=True)

    # exact match
    exact_lookup = (
        geo[geo["norm_town"] != ""]
        .groupby(["市区町村コード", "norm_town"])[["lat", "lon"]]
        .mean()
        .to_dict("index")
    )
    # average across all chomes of a district (skip empty base_town from literal "六丁目"-style names)
    base_lookup = (
        geo[geo["base_town"] != ""]
        .groupby(["市区町村コード", "base_town"])[["lat", "lon"]]
        .mean()
        .to_dict("index")
    )
    # average across whole municipality (fallback)
    muni_lookup = geo.groupby("市区町村コード")[["lat", "lon"]].mean().to_dict("index")
    return exact_lookup, base_lookup, muni_lookup


def load_stations(s12_zip_path: Path) -> pd.DataFrame:
    """Parse MLIT S12 station GeoJSON, grouping multi-line hubs by S12_001g."""
    with zipfile.ZipFile(s12_zip_path) as z:
        gj_name = next(
            n for n in z.namelist() if n.endswith(".geojson") and "UTF-8" in n
        )
        gj = json.loads(z.read(gj_name))

    rows = []
    for feat in gj["features"]:
        props = feat["properties"]
        coords = feat["geometry"]["coordinates"]
        rows.append(
            {
                "group_code": props["S12_001g"],
                "lat": float(np.mean([c[1] for c in coords])),
                "lon": float(np.mean([c[0] for c in coords])),
                "passengers": float(props.get("S12_057") or 0),
            }
        )

    return (
        pd.DataFrame(rows)
        .groupby("group_code", as_index=False)
        .agg(lat=("lat", "mean"), lon=("lon", "mean"), passengers=("passengers", "sum"))
    )

def match_district_coords(districts_df: pd.DataFrame, exact_lookup: dict, base_lookup: dict, muni_lookup: dict) -> pd.DataFrame:
    """Attach (lat, lon) via 3-tier fallback: exact -> base_town -> municipality centroid."""
    out = districts_df.copy()
    # zero pads "MunicipalityCode" to match Geolonia's 5-digit
    muni5 = out["MunicipalityCode"].astype(str).str.zfill(5)
    norm_names = out["DistrictName"].map(normalize_name)

    lats, lons = [], []
    for m5, dn in zip(muni5, norm_names):
        hit = None
        if dn:
            hit = exact_lookup.get((m5, dn))
            if hit is None:
                bn = CHOME_RE.sub("", dn)
                if bn:
                    hit = base_lookup.get((m5, bn))
        if hit is None:
            hit = muni_lookup.get(m5)
        if hit is not None:
            lats.append(hit["lat"])
            lons.append(hit["lon"])
        else:
            lats.append(np.nan)
            lons.append(np.nan)

    out["lat"] = lats
    out["lon"] = lons
    return out

def compute_station_features(districts_df: pd.DataFrame, stations_df: pd.DataFrame) -> pd.DataFrame:
    """Add Haversine BallTree station distance and ridership features."""
    out = districts_df.copy()

    # prefill 4 station related features as nan
    for col in GEO_COLUMNS[2:]:
        out[col] = np.nan

    # mask for valid rows that have coords
    valid = out["lat"].notna() & out["lon"].notna()
    if not valid.any() or stations_df.empty:
        return out

    # convert lat/lon from degrees to radians
    d_rad = np.radians(out.loc[valid, ["lat", "lon"]].to_numpy())
    s_rad = np.radians(stations_df[["lat", "lon"]].to_numpy())
    s_pax = stations_df["passengers"].to_numpy()

    # Builds a BallTree so we can look up stations quickly.
    tree = BallTree(s_rad, metric="haversine")
    # Finds k=1 closest station for every valid district
    dist_rad, idx = tree.query(d_rad, k=1)      # returns great-circle dist and idx of station

    out.loc[valid, "dist_nearest_station_km"] = dist_rad[:, 0] * EARTH_RADIUS_KM    # converts to km
    out.loc[valid, "nearest_station_passengers"] = s_pax[idx[:, 0]]   

    # counts how many stations fall within 2.0km   
    out.loc[valid, "n_stations_2km"] = tree.query_radius(
        d_rad, r=STATION_RADIUS_KM / EARTH_RADIUS_KM, count_only=True
    ).astype(float)

    # finds distance to nearest major station (passengers > 10,000)
    major = stations_df[stations_df["passengers"] >= MAJOR_STATION_PAX]
    if not major.empty:
        major_tree = BallTree(np.radians(major[["lat", "lon"]].to_numpy()), metric="haversine")
        m_dist_rad, _ = major_tree.query(d_rad, k=1)
        out.loc[valid, "dist_major_station_km"] = m_dist_rad[:, 0] * EARTH_RADIUS_KM

    return out

def build_district_geo(
    silver_folder: Path = SILVER_FOLDER,
    geolonia_csv: Path = GEOLONIA_CSV,
    s12_zip: Path = S12_ZIP,
    output_path: Path = DISTRICT_GEO_PATH,
) -> pa.Table:
    """Build and save the unique (MunicipalityCode, DistrictCode) geo lookup table."""
    silver = ds.dataset(silver_folder, format="parquet", partitioning=PARTITIONING)
    districts = (
        silver.to_table(columns=["MunicipalityCode", "DistrictCode", "DistrictName"])
        .to_pandas()
        .drop_duplicates(subset=["MunicipalityCode", "DistrictCode"])
    )

    exact_lookup, base_lookup, muni_lookup = load_geolonia_coords(geolonia_csv)
    stations = load_stations(s12_zip)

    districts = match_district_coords(districts, exact_lookup, base_lookup, muni_lookup)
    districts = compute_station_features(districts, stations)

    cols = ["MunicipalityCode", "DistrictCode", *GEO_COLUMNS]
    table = pa.Table.from_pandas(districts[cols], schema=GEO_SCHEMA, preserve_index=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output_path)

    return table

if __name__ == "__main__":
    print("Building district geo lookup table...")
    tbl = build_district_geo()
    print(f"Saved {len(tbl):,} districts to {DISTRICT_GEO_PATH}")