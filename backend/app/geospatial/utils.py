from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import Point, mapping

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle Haversine distance in kilometers between two WGS84 coordinates."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return EARTH_RADIUS_KM * c


def to_wkt_point(lat: float, lon: float) -> str:
    return f"POINT({lon:.6f} {lat:.6f})"


def uncertainty_circle_geojson(
    lat: float,
    lon: float,
    radius_km: float,
    num_points: int = 64,
) -> Dict[str, Any]:
    """Generate a GeoJSON polygon approximating a geodesic circle of radius_km around (lat, lon)."""
    coords: List[List[float]] = []
    lat_rad = math.radians(lat)
    lon_rad = math.radians(lon)
    ang_dist = max(1.0, radius_km) / EARTH_RADIUS_KM

    for i in range(num_points + 1):
        bearing = 2.0 * math.pi * (i % num_points) / num_points
        dest_lat = math.asin(
            math.sin(lat_rad) * math.cos(ang_dist)
            + math.cos(lat_rad) * math.sin(ang_dist) * math.cos(bearing)
        )
        dest_lon = lon_rad + math.atan2(
            math.sin(bearing) * math.sin(ang_dist) * math.cos(lat_rad),
            math.cos(ang_dist) - math.sin(lat_rad) * math.sin(dest_lat),
        )
        lon_deg = (math.degrees(dest_lon) + 540.0) % 360.0 - 180.0
        lat_deg = math.degrees(dest_lat)
        coords.append([round(lon_deg, 6), round(lat_deg, 6)])

    return {
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [coords],
        },
        "properties": {
            "center_lat": lat,
            "center_lon": lon,
            "radius_km": radius_km,
        },
    }


def spatial_grid_cluster_id(lat: float, lon: float, grid_deg: float = 0.5) -> str:
    """Assign a spatial grid cell ID (~55km at equator for 0.5 deg) to prevent spatial leakage."""
    lat_bin = math.floor(lat / grid_deg)
    lon_bin = math.floor(lon / grid_deg)
    return f"{lat_bin}:{lon_bin}"


def geographical_train_test_split(
    records: Sequence[Dict[str, Any]],
    test_size: float = 0.2,
    min_separation_km: float = 25.0,
    random_state: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Split geospatial records into train and test sets without spatial or near-duplicate leakage.

    - Deduplicates by perceptual hash prefix / SHA256.
    - Groups records by spatial grid cell (sized to >= min_separation_km) and assigns entire
      spatial clusters to either train or test so nearby/sequence images never straddle the split.
    """
    rng = np.random.default_rng(random_state)

    seen_hashes = set()
    deduped: List[Dict[str, Any]] = []
    for rec in records:
        key = rec.get("sha256_hash") or rec.get("phash") or rec.get("external_id") or id(rec)
        if key in seen_hashes:
            continue
        seen_hashes.add(key)
        deduped.append(rec)

    if len(deduped) < 2:
        return list(deduped), []

    grid_deg = max(0.1, min_separation_km / 111.0)
    clusters: Dict[str, List[Dict[str, Any]]] = {}
    for rec in deduped:
        cid = spatial_grid_cluster_id(float(rec["latitude"]), float(rec["longitude"]), grid_deg=grid_deg)
        clusters.setdefault(cid, []).append(rec)

    cluster_ids = list(clusters.keys())
    rng.shuffle(cluster_ids)

    target_test_count = max(1, int(round(len(deduped) * test_size)))
    test_records: List[Dict[str, Any]] = []
    train_records: List[Dict[str, Any]] = []

    for cid in cluster_ids:
        group = clusters[cid]
        if len(test_records) < target_test_count and len(train_records) + (len(deduped) - len(test_records) - len(group)) >= 1:
            test_records.extend(group)
        else:
            train_records.extend(group)

    if not train_records and len(test_records) > 1:
        train_records.append(test_records.pop())

    return train_records, test_records


def compute_geospatial_metrics(
    y_true_coords: Sequence[Tuple[float, float]],
    y_pred_coords: Sequence[Tuple[float, float]],
    y_true_countries: Sequence[str],
    y_pred_countries: Sequence[str],
    y_true_regions: Sequence[str],
    y_pred_regions: Sequence[str],
    top5_countries: Optional[Sequence[Sequence[str]]] = None,
) -> Dict[str, Any]:
    """Compute classification accuracy and Haversine geodesic distance error metrics."""
    n = len(y_true_coords)
    if n == 0:
        return {
            "eval_dataset_size": 0,
            "country_accuracy": 0.0,
            "region_accuracy": 0.0,
            "top1_accuracy": 0.0,
            "top5_accuracy": 0.0,
            "mean_distance_error_km": 0.0,
            "median_distance_error_km": 0.0,
            "within_10km_pct": 0.0,
            "within_50km_pct": 0.0,
            "within_100km_pct": 0.0,
        }

    distances = [
        haversine_km(t_lat, t_lon, p_lat, p_lon)
        for (t_lat, t_lon), (p_lat, p_lon) in zip(y_true_coords, y_pred_coords)
    ]
    dist_arr = np.array(distances, dtype=np.float64)

    country_hits = sum(1 for t, p in zip(y_true_countries, y_pred_countries) if t == p)
    region_hits = sum(1 for t, p in zip(y_true_regions, y_pred_regions) if t == p)

    if top5_countries is not None:
        top5_hits = sum(1 for t, cands in zip(y_true_countries, top5_countries) if t in cands[:5])
    else:
        top5_hits = country_hits

    return {
        "eval_dataset_size": n,
        "country_accuracy": round(country_hits / n, 4),
        "region_accuracy": round(region_hits / n, 4),
        "top1_accuracy": round(country_hits / n, 4),
        "top5_accuracy": round(top5_hits / n, 4),
        "mean_distance_error_km": round(float(np.mean(dist_arr)), 2),
        "median_distance_error_km": round(float(np.median(dist_arr)), 2),
        "within_10km_pct": round(float(np.mean(dist_arr <= 10.0) * 100.0), 2),
        "within_50km_pct": round(float(np.mean(dist_arr <= 50.0) * 100.0), 2),
        "within_100km_pct": round(float(np.mean(dist_arr <= 100.0) * 100.0), 2),
    }
