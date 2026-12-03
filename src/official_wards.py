"""
Convert the HDX / HRRP 31-district ward boundary shapefile's Kavrepalanchok wards
to WGS84 GeoJSON, matching the naming convention used in the frontend.

Source: data/external/hrrp_wards/Ward_Boundary_31_Districts.shp (download from the HDX page below; not versioned)
  - Housing Recovery and Reconstruction Platform (HRRP) - Nepal, via HDX
  - https://data.humdata.org/dataset/administrative-boundaries-of-nepal/resource/79a65725-33d7-4021-9c44-dca73dd60fd7
  - CRS: Nepal MUTM Central 84 (Everest 1830 Definition)
  - 135 wards in KABHREPALANCHOK district, 13 palikas, all wards

Usage (from the repository root): python -m src.official_wards
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import geopandas as gpd
import numpy as np
from shapely.geometry import mapping

SHP_FILE = PROJECT_ROOT / "data" / "external" / "hrrp_wards" / "Ward_Boundary_31_Districts.shp"
OUT_FILE = PROJECT_ROOT / "data" / "processed" / "boundaries" / "kavre_wards_official.geojson"
SIMPLIFY = 0.0003  # degrees, ~30m at this latitude

# Map shapefile palika names to canonical names used in the ICIMOD inventory & frontend
SHP_TO_CANONICAL = {
    "Bethanchowk": "Bethanchownk",
    "Mandandeupur": "Mandandeupur",
    "Temal": "Temal",
    "Roshi": "Roshi RM",
    "Banepa": "Banepa",
    "Panauti": "Panauti",
    "Panchkhal": "Panchkhal",
    "Dhulikhel": "Dhulikhel",
    "Namobuddha": "Namobuudha",
    "Bhumlu": "Bhumlu",
    "Chaurideurali": "Chaurideurali",
    "Khanikhola": "Khanikhola",
    "Mahabharat": "Mahabharat",
}

def convert():
    gdf = gpd.read_file(SHP_FILE)
    kavre = gdf[gdf["DISTRICT"] == "KABHREPALANCHOK"].copy()
    print(f"Kavrepalanchok wards in shapefile: {len(kavre)}")

    # Reproject to WGS84
    kavre = kavre.to_crs(epsg=4326)

    # Build GeoJSON features
    features = []
    for _, row in kavre.iterrows():
        palika_shp = row["GaPa_NaPa"]
        palika = SHP_TO_CANONICAL.get(palika_shp, palika_shp)
        ward = int(row["NEW_WARD_N"])
        geom = row.geometry.simplify(SIMPLIFY, preserve_topology=True)
        pop = row.get("TOT_POP1")

        feat = {
            "type": "Feature",
            "geometry": mapping(geom),
            "properties": {
                "palika": palika,
                "ward": ward,
                "palika_official": palika_shp,
                "type": row.get("Type_GN", ""),
                "population": int(pop) if pop and not np.isnan(float(pop)) else None,
                "source": "HRRP Nepal via HDX (31 earthquake-affected districts ward boundaries)"
            }
        }
        features.append(feat)

    geojson = {"type": "FeatureCollection", "features": features}

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(geojson, f, separators=(",", ":"))

    print(f"Wrote {OUT_FILE} ({OUT_FILE.stat().st_size / 1024:.0f} KB)")
    print(f"  {len(features)} ward polygons across {len(set(f['properties']['palika'] for f in features))} palikas")
    return geojson

if __name__ == "__main__":
    convert()
