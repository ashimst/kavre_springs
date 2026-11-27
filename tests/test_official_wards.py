"""Tests for the HRRP / HDX 31-district ward boundary shapefile and exported Kavre wards."""
import json
from pathlib import Path

import geopandas as gpd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SHP = ROOT / "ward_boundary_31_districts" / "Ward_Boundary_31_Districts.shp"
OFFICIAL_GJ = ROOT / "data" / "processed" / "boundaries" / "kavre_wards_official.geojson"
FRONTEND_JSON = ROOT / "frontend" / "src" / "data.json"


@pytest.mark.skipif(not SHP.exists(), reason="31-district shapefile not present")
def test_shapefile_has_31_districts_and_135_kavre_wards():
    gdf = gpd.read_file(SHP)
    assert gdf["DISTRICT"].nunique() >= 31
    kavre = gdf[gdf["DISTRICT"] == "KABHREPALANCHOK"]
    assert len(kavre) == 135
    assert kavre["GaPa_NaPa"].nunique() == 13


def test_official_geojson_has_135_wards_and_high_source_coverage():
    assert OFFICIAL_GJ.exists(), f"Missing {OFFICIAL_GJ}"
    wards = gpd.read_file(OFFICIAL_GJ)
    assert len(wards) == 135
    assert wards["palika_official"].nunique() == 13

    from src.dataset import load_master
    df = load_master()
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(df.longitude, df.latitude), crs=4326)
    j = gpd.sjoin(pts, wards[["palika_official", "ward", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated()].reindex(pts.index)
    inside_frac = j["palika_official"].notna().mean()
    assert inside_frac > 0.99, f"Expected >99% coverage, got {inside_frac:.3f}"


def test_frontend_data_json_contains_135_wards():
    assert FRONTEND_JSON.exists()
    data = json.loads(FRONTEND_JSON.read_text(encoding="utf-8"))
    assert "wards" in data
    features = data["wards"]["features"]
    assert len(features) == 135
    surveyed = [f for f in features if f["properties"]["n_recorded"] > 0]
    unsurveyed = [f for f in features if f["properties"]["n_recorded"] == 0]
    assert len(surveyed) == 75
    assert len(unsurveyed) == 60
