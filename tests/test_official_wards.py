"""Tests for the HRRP / HDX 31-district ward boundary shapefile and exported Kavre wards."""
import json
from pathlib import Path

import geopandas as gpd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SHP = ROOT / "data" / "external" / "hrrp_wards" / "Ward_Boundary_31_Districts.shp"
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


def test_frontend_data_credits_and_location_match_official_audit():
    import pandas as pd

    assert FRONTEND_JSON.exists()
    data = json.loads(FRONTEND_JSON.read_text(encoding="utf-8"))
    assert data["credits"]["authors"] == ["Ashim Shrestha", "Kushal Kunwar", "Manoj Shakya"]
    off_csv = ROOT / "results" / "metrics" / "ward_boundary_agreement_official.csv"
    assert off_csv.exists()
    off = pd.read_csv(off_csv).set_index("palika").loc["all"]
    loc = data["findings"]["location"]
    assert loc["wardSource"] == "HRRP official"
    assert loc["insideWard"] == round(100 * float(off["inside_recorded_ward"]), 1)
    assert loc["wardsUnderHalf"] == int(off["wards_under_50pct_inside"])


def test_x30_one_allocation_rule_for_all_designs():
    import pandas as pd

    from src.dataset import load_master
    from src.revision_experiments import MIXED_DESIGN, mixed_split, ward_visits

    df = load_master()
    ward_sizes = (df.municipality.astype(str) + "-" + df.ward.astype(int).astype(str)).value_counts()
    for budget in (0.05, 0.10, 0.20):
        for n_w in ward_sizes:
            m = ward_visits(n_w, budget)
            m_top, m_rand = mixed_split(m)
            assert m >= 2 and m_rand >= 2 and m_top + m_rand == m
            assert m_rand / (n_w - m_top) > 0          # every unprioritised source can be drawn

    scan = pd.read_csv(ROOT / "results" / "metrics" / "x30_verification_design_scan.csv")
    within = scan[scan["design"] != "district-wide top scores"]
    assert (within["wards_with_no_selection"] == 0).all()
    for _, grp in scan.groupby("budget"):
        assert grp["n_selected"].nunique() == 1          # all designs compared at equal cost
        rates = grp.set_index("design")["share_recorded_dried"]
        assert rates["top scores within each ward"] > rates[MIXED_DESIGN] > rates["random within each ward"]


def test_x31_schur_irls_matches_newton_cholesky():
    import numpy as np
    import pandas as pd
    from scipy.sparse import csr_matrix
    from sklearn.preprocessing import StandardScaler

    from src.dataset import load_master
    from src.features import full_rank_columns
    from src.revision_experiments import _x31_fit_base, _x31_irls_adj_r2, _x31_nc_adj_r2
    from src.spatial_analysis import coords_to_metric, mem_eigenvectors

    df = load_master()
    coords = coords_to_metric(df.latitude.to_numpy(), df.longitude.to_numpy())
    _, S = mem_eigenvectors(coords)
    E = StandardScaler().fit_transform(df[full_rank_columns(df)].fillna(df[full_rank_columns(df)].median()).to_numpy(float))
    y = df.target_dried.to_numpy().astype(float)
    n = len(y)
    B = np.column_stack([np.ones(n), E, S])
    pb = float(y.mean())
    ll0 = n * (pb * np.log(pb) + (1.0 - pb) * np.log(1.0 - pb))
    ward = (df.municipality.astype(str) + "_" + df.ward.astype(str)).to_numpy()
    codes = pd.factorize(ward)[0]
    W_sp = csr_matrix((np.ones(n), (np.arange(n), codes)), shape=(n, int(codes.max()) + 1))[:, 1:]
    b0, r0, eta0, w0, B_w0, HBB0 = _x31_fit_base(B, y)
    ours = _x31_irls_adj_r2(B, y, W_sp, b0, eta0, w0, B_w0, HBB0, ll0) - r0
    W_dense = pd.get_dummies(pd.Series(ward).astype(str), drop_first=True, dtype=float).to_numpy()
    ref = _x31_nc_adj_r2(np.hstack([E, S, W_dense]), y) - _x31_nc_adj_r2(np.hstack([E, S]), y)
    assert abs(ours - ref) < 3e-4


def test_x24_and_x31_to_x33_outputs_complete():
    import pandas as pd

    x24 = pd.read_csv(ROOT / "results" / "metrics" / "x24_within_ward_auc_block_bootstrap.csv")
    assert set(x24["model"]) == {"CatBoost", "Logistic Regression", "Random Forest", "kNN label interpolation"}

    x31 = pd.read_csv(ROOT / "results" / "metrics" / "x31_calibration_extensions.csv")
    adj_h0 = x31[(x31["statistic"] == "ward beyond space + 62 covariates") & (x31["ward_effect_sd_logit"] == 0)]
    assert len(adj_h0) == 6
    assert (adj_h0["rejection_rate"] <= 0.10).all()

    x32 = pd.read_csv(ROOT / "results" / "metrics" / "x32_official_ward_polygon_icc.csv")
    assert "official polygon ward (HRRP)" in set(x32["unit"])

    x33 = pd.read_csv(ROOT / "results" / "metrics" / "x33_verification_estimator_eval.csv")
    from src.revision_experiments import MIXED_DESIGN
    mix2_10 = x33[(x33["budget"] == 0.10) & (x33["design"] == MIXED_DESIGN)]
    assert len(mix2_10) == 3
    assert (mix2_10["ht_bias"].abs() < 0.005).all()
    assert (mix2_10["ht_ci95_coverage"] >= 0.90).all()
