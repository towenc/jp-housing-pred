import json
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from jp_housing_pred import land_price


# ------------ load_l01() ------------
def test_load_l01(tmp_path):
    # Arrange
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [139.70, 35.69]},  # [lon, lat]
                "properties": {
                    "L01_002": "000",     # residential -> keep
                    "L01_098": 100000,    # 2019
                    "L01_102": 120000,    # 2023
                    "L01_103": 130000,    # 2024
                },
            },
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [139.76, 35.68]},
                "properties": {
                    "L01_002": "005",     # commercial -> keep
                    "L01_098": 0,         # inactive in 2019 -> NaN
                    "L01_103": 500000,    # 2024
                },
            },
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [139.80, 35.65]},
                "properties": {
                    "L01_002": "009",     # industrial -> should be dropped
                    "L01_103": 80000,
                },
            },
        ],
    }

    zip_path = tmp_path / "L01.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        z.writestr("L01.geojson", json.dumps(geojson))

    # Act
    df = land_price.load_l01(zip_path, min_year=2024, max_year=2024)

    # Assert
    assert len(df) == 2
    assert list(df["use"]) == ["000", "005"]
    assert "price_2019" in df.columns
    assert "price_2024" in df.columns
    assert df.loc[0, "lat"] == pytest.approx(35.69)
    assert df.loc[0, "lon"] == pytest.approx(139.70)
    assert df.loc[0, "price_2019"] == pytest.approx(100000.0)
    assert df.loc[0, "price_2024"] == pytest.approx(130000.0)
    assert np.isnan(df.loc[1, "price_2019"])
    assert df.loc[1, "price_2024"] == pytest.approx(500000.0)

# ------------ _idw_mean() ------------
def test_idw_mean():
    # Arrange
    values = np.array([
        [10.0,   20.0,   30.0],    # all valid
        [10.0,   np.nan, 20.0],    # 1 missing neighbor
        [np.nan, np.nan, np.nan],  # all missing
    ])
    weights = np.array([
        [3.0, 2.0, 1.0],
        [3.0, 2.0, 1.0],
        [3.0, 2.0, 1.0],
    ])

    # Act
    result = land_price._idw_mean(values, weights)

    # Assert
    assert result[0] == pytest.approx((10 * 3 + 20 * 2 + 30 * 1) / (3 + 2 + 1))
    assert result[1] == pytest.approx(12.5)
    assert np.isnan(result[2])

# ------------ compute_land_price_features() ------------
def test_compute_land_price_features():
    # Arrange
    districts = pd.DataFrame({
        "MunicipalityCode": ["13101", "13102"],
        "DistrictCode": ["13101001", "13102001"],
        "lat": [35.69, np.nan],
        "lon": [139.70, np.nan],
    })
    l01_df = pd.DataFrame({
        "lat": [35.69, 35.70, 35.69],          # 0 km, ~1.11 km, 0 km from District 0
        "lon": [139.70, 139.70, 139.70],
        "use": ["000", "000", "005"],          # only 2 res points -> also tests k < IDW_K
        "price_2019": [100_000.0, np.nan, np.nan],  # point 1 inactive 5 yrs ago
        "price_2023": [120_000.0, 200_000.0, 450_000.0],
        "price_2024": [150_000.0, 240_000.0, 500_000.0],
    })

    # Act
    result = land_price.compute_land_price_features(districts, l01_df, years=[2024])

    # Assert
    d1_km = np.radians(0.01) * land_price.EARTH_RADIUS_KM
    w0 = 1.0 / (0.0 + land_price.IDW_EPS_KM)
    w1 = 1.0 / (d1_km + land_price.IDW_EPS_KM)

    expected_log_lp = (w0 * np.log(150_000.0) + w1 * np.log(240_000.0)) / (w0 + w1)
    expected_yoy = (
        w0 * np.log(150_000.0 / 120_000.0) + w1 * np.log(240_000.0 / 200_000.0)
    ) / (w0 + w1)

    assert len(result) == 2
    assert result.loc[0, "land_price_year"] == 2024
    assert result.loc[0, "dist_nearest_land_price_km"] == pytest.approx(0.0, abs=1e-6)
    assert result.loc[0, "log_land_price_m2"] == pytest.approx(expected_log_lp)
    assert result.loc[0, "land_price_yoy"] == pytest.approx(expected_yoy)
    assert result.loc[0, "land_price_5y_chg"] == pytest.approx(np.log(150_000.0 / 100_000.0))
    assert result.loc[0, "log_comm_land_price_m2"] == pytest.approx(np.log(500_000.0))

    for col in land_price.LAND_PRICE_LOOKUP_COLUMNS:
        assert np.isnan(result.loc[1, col])


def test_compute_land_price_features_distance_cap():
    # Arrange
    districts = pd.DataFrame({
        "MunicipalityCode": ["13101", "13102"],
        "DistrictCode": ["13101001", "13102001"],
        "lat": [35.69, 36.00],  # district 1 is >23 km from all points
        "lon": [139.70, 139.70],
    })
    l01_df = pd.DataFrame({
        "lat": [35.69, 35.79, 35.79],  # 0 km, ~11.1 km, ~11.1 km from district 0
        "lon": [139.70, 139.70, 139.70],
        "use": ["000", "000", "005"],
        "price_2019": [100_000.0, 700_000.0, np.nan],
        "price_2023": [120_000.0, 800_000.0, 450_000.0],
        "price_2024": [150_000.0, 900_000.0, 500_000.0],
    })

    # Act
    result = land_price.compute_land_price_features(
        districts, l01_df, years=[2024], max_dist_km=5.0
    )

    # Assert
    # District 0: far residential point (~11.1 km) excluded; commercial point (>5 km) -> NaN
    assert result.loc[0, "log_land_price_m2"] == pytest.approx(np.log(150_000.0))
    assert result.loc[0, "land_price_yoy"] == pytest.approx(np.log(150_000.0 / 120_000.0))
    assert result.loc[0, "land_price_5y_chg"] == pytest.approx(np.log(150_000.0 / 100_000.0))
    assert np.isnan(result.loc[0, "log_comm_land_price_m2"])

    # District 1: all neighbors >5 km -> price/change features NaN, raw distance kept
    for col in ["log_land_price_m2", "land_price_yoy", "land_price_5y_chg", "log_comm_land_price_m2"]:
        assert np.isnan(result.loc[1, col])
    assert result.loc[1, "dist_nearest_land_price_km"] > 20.0

# ------------ build_district_land_price() ------------
def test_build_district_land_price(tmp_path):
    # Arrange
    geo_path = tmp_path / "district_geo.parquet"
    geo_tbl = pa.table({
        "MunicipalityCode": ["13101"],
        "DistrictCode": ["13101001"],
        "lat": [35.6812],
        "lon": [139.7671],
    })
    pq.write_table(geo_tbl, geo_path)

    zip_path = tmp_path / "L01.zip"
    geojson = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [139.7671, 35.6812]},
            "properties": {
                "L01_002": "000",
                "L01_102": 100000,  # 2023
                "L01_103": 120000,  # 2024
            },
        }],
    }
    with zipfile.ZipFile(zip_path, "w") as z:
        z.writestr("L01.geojson", json.dumps(geojson))

    out_path = tmp_path / "out" / "district_land_price.parquet"

    # Act
    land_price.build_district_land_price(
        district_geo_path=geo_path,
        l01_zip=zip_path,
        output_path=out_path,
        min_year=2023,
        max_year=2024,
    ) 
    saved = pq.read_table(out_path)

    # Assert
    assert saved.schema.equals(land_price.LAND_PRICE_SCHEMA, check_metadata=False)
    assert len(saved) == 2
    assert saved["land_price_year"].to_pylist() == [2023, 2024]
    assert saved["dist_nearest_land_price_km"].to_pylist() == pytest.approx([0.0, 0.0], abs=1e-6)
    assert saved["log_land_price_m2"].to_pylist() == pytest.approx(
        [np.log(100_000.0), np.log(120_000.0)]
    )
    assert saved["land_price_yoy"].to_pylist()[0] is None
    assert saved["land_price_yoy"].to_pylist()[1] == pytest.approx(np.log(120_000.0 / 100_000.0))