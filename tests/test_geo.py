import json
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

from jp_housing_pred import geo, transform


# ------------ normalize_name() ------------
def test_normalize_name():
    # Arrange / Act / Assert
    assert geo.normalize_name("勝と\u3099き") == "勝どき"      # NFD dakuten -> NFC
    assert geo.normalize_name("旭ヶ丘１丁目") == "旭ケ丘1丁目"  # ヶ->ケ, full-width -> ASCII
    assert geo.normalize_name("旭ヵ丘") == "旭ケ丘"            # ヵ->ケ
    assert geo.normalize_name("虎之門") == "虎ノ門"            # 之->ノ
    assert geo.normalize_name("大字丸の内") == "丸の内"         # strips 大字 prefix
    assert geo.normalize_name("字本町") == "本町"              # strips 字 prefix
    assert geo.normalize_name(None) == ""

# ------------ load_geolonia_coords() & match_district_coords() ------------
def test_match_district_coords_tiers(tmp_path):
    # Arrange
    csv_path = tmp_path / "geolonia.csv"
    pd.DataFrame({
        "市区町村コード": ["01101", "01101", "01101", "01101"],
        "大字町丁目名": ["南8条西", "旭ケ丘一丁目", "旭ケ丘二丁目", "六丁目"],
        "緯度": [43.05, 43.04, 43.02, 43.09],
        "経度": [141.34, 141.32, 141.30, 141.40],
    }).to_csv(csv_path, index=False)

    districts = pd.DataFrame({
        "MunicipalityCode": ["1101", "1101", "1101", "1101", "1101", "1101", "99999"],
        "DistrictName": ["南8条西", "旭ヶ丘", "旭ヶ丘三丁目", "六丁目", None, "存在しない町", "どこか"],
    })

    # Act
    exact, base, muni = geo.load_geolonia_coords(csv_path)
    result = geo.match_district_coords(districts, exact, base, muni)

    # Assert
    muni_mean_lat = (43.05 + 43.04 + 43.02 + 43.09) / 4
    assert ("01101", "") not in base                              # literal "六丁目" must not pollute base_lookup
    assert result.loc[0, "lat"] == pytest.approx(43.05)          # 1. exact match
    assert result.loc[1, "lat"] == pytest.approx(43.03)          # 2a. base_town avg (no chome in query)
    assert result.loc[2, "lat"] == pytest.approx(43.03)          # 2b. base_town avg (unmatched chome in query)
    assert result.loc[3, "lat"] == pytest.approx(43.09)          # 1. literal chome town name exact match
    assert result.loc[4, "lat"] == pytest.approx(muni_mean_lat)  # 3. null DistrictName -> muni centroid (not "")
    assert result.loc[5, "lat"] == pytest.approx(muni_mean_lat)  # 3. unknown district -> muni centroid
    assert np.isnan(result.loc[6, "lat"])                        # 4. unknown muni -> NaN

# ------------ load_stations() ------------
def test_load_stations_groups_multilines(tmp_path):
    # Arrange
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": [[139.70, 35.69], [139.70, 35.69]]},
                "properties": {"S12_001g": "grp_shinjuku", "S12_057": 100000},
            },
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": [[139.72, 35.71], [139.72, 35.71]]},
                "properties": {"S12_001g": "grp_shinjuku", "S12_057": 50000},
            },
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": [[141.35, 43.06], [141.35, 43.06]]},
                "properties": {"S12_001g": "grp_rural", "S12_057": None},
            },
        ],
    }
    zip_path = tmp_path / "S12.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        z.writestr("UTF-8/S12-24_NumberOfPassengers.geojson", json.dumps(geojson))

    # Act
    stations = geo.load_stations(zip_path).set_index("group_code")

    # Assert
    assert len(stations) == 2
    assert stations.loc["grp_shinjuku", "lat"] == pytest.approx(35.70)
    assert stations.loc["grp_shinjuku", "lon"] == pytest.approx(139.71)
    assert stations.loc["grp_shinjuku", "passengers"] == pytest.approx(150000.0)
    assert stations.loc["grp_rural", "passengers"] == pytest.approx(0.0)

# ------------ compute_station_features() ------------
def test_compute_station_features():
    # Arrange
    districts = pd.DataFrame({
        "lat": [35.69, np.nan],
        "lon": [139.70, np.nan],
    })
    stations = pd.DataFrame({
        "lat": [35.69, 35.70, 36.00],              # 0 km, ~1.11 km, ~34 km from district 0
        "lon": [139.70, 139.70, 139.70],
        "passengers": [1000.0, 50000.0, 50000.0],  # only stations 1 & 2 are major (>= 10,000)
    })

    # Act
    result = geo.compute_station_features(districts, stations)

    # Assert
    assert result.loc[0, "dist_nearest_station_km"] == pytest.approx(0.0, abs=1e-6)
    assert result.loc[0, "nearest_station_passengers"] == pytest.approx(1000.0)
    assert result.loc[0, "dist_major_station_km"] == pytest.approx(1.112, abs=0.01)
    assert result.loc[0, "n_stations_2km"] == pytest.approx(2.0)
    for col in geo.GEO_COLUMNS[2:]:
        assert np.isnan(result.loc[1, col])

# ------------ build_district_geo() ------------
def test_build_district_geo_schema_and_dedup(tmp_path):
    # Arrange
    silver_dir = tmp_path / "silver"
    silver_tbl = pa.table({
        "MunicipalityCode": ["13101", "13101"],  # duplicate district across 2 transactions
        "DistrictCode": ["13101001", "13101001"],
        "DistrictName": ["丸の内", "丸の内"],
        "pref": pa.array(["13", "13"], type=pa.string()),
        "year": pa.array([2024, 2024], type=pa.int16()),
        "quarter": pa.array([1, 2], type=pa.int8()),
    })
    ds.write_dataset(silver_tbl, silver_dir, format="parquet",  partitioning=transform.PARTITIONING)

    csv_path = tmp_path / "geolonia.csv"
    pd.DataFrame({
        "市区町村コード": ["13101"],
        "大字町丁目名": ["丸の内一丁目"],
        "緯度": [35.6812],
        "経度": [139.7671],
    }).to_csv(csv_path, index=False)

    zip_path = tmp_path / "S12.zip"
    geojson = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [[139.7671, 35.6812], [139.7671, 35.6812]]},
            "properties": {"S12_001g": "tokyo", "S12_057": 800000},
        }],
    }
    with zipfile.ZipFile(zip_path, "w") as z:
        z.writestr("UTF-8/S12-24_NumberOfPassengers.geojson", json.dumps(geojson))

    out_path = tmp_path / "district_geo.parquet"

    # Act
    geo.build_district_geo(
        silver_folder=silver_dir,
        geolonia_csv=csv_path,
        s12_zip=zip_path,
        output_path=out_path,
    )
    saved = pq.read_table(out_path)

    # Assert
    assert saved.schema.equals(geo.GEO_SCHEMA, check_metadata=False)
    assert len(saved) == 1
    assert saved["dist_nearest_station_km"].to_pylist() == pytest.approx([0.0], abs=1e-6)