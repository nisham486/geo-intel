from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.geospatial.utils import (
    compute_geospatial_metrics,
    geographical_train_test_split,
    haversine_km,
    uncertainty_circle_geojson,
)


def test_haversine_paris_to_london():
    # Paris (48.8566, 2.3522) -> London (51.5074, -0.1278) is ~343.5 km
    dist = haversine_km(48.8566, 2.3522, 51.5074, -0.1278)
    assert 340.0 < dist < 348.0


def test_haversine_zero_distance():
    assert haversine_km(35.6762, 139.6503, 35.6762, 139.6503) == 0.0


def test_uncertainty_circle_geojson_structure():
    feature = uncertainty_circle_geojson(48.8584, 2.2945, radius_km=50.0, num_points=32)
    assert feature["type"] == "Feature"
    assert feature["geometry"]["type"] == "Polygon"
    ring = feature["geometry"]["coordinates"][0]
    assert len(ring) == 33
    assert ring[0] == ring[-1]


def test_geographical_train_test_split_prevents_spatial_and_hash_leakage():
    records = [
        # Cluster A (Paris) - 2 distinct + 1 duplicate hash
        {"external_id": "p1", "sha256_hash": "h1", "latitude": 48.858, "longitude": 2.294},
        {"external_id": "p2", "sha256_hash": "h2", "latitude": 48.860, "longitude": 2.296},
        {"external_id": "p_dup", "sha256_hash": "h1", "latitude": 48.858, "longitude": 2.294},
        # Cluster B (Tokyo)
        {"external_id": "t1", "sha256_hash": "h3", "latitude": 35.658, "longitude": 139.745},
        {"external_id": "t2", "sha256_hash": "h4", "latitude": 35.660, "longitude": 139.747},
        # Cluster C (New York)
        {"external_id": "n1", "sha256_hash": "h5", "latitude": 40.689, "longitude": -74.044},
        # Cluster D (Sydney)
        {"external_id": "s1", "sha256_hash": "h6", "latitude": -33.856, "longitude": 151.215},
    ]

    train, test = geographical_train_test_split(records, test_size=0.3, min_separation_km=25.0, random_state=42)
    # Duplicate hash h1 must only appear once total
    all_hashes = [r["sha256_hash"] for r in train + test]
    assert len(all_hashes) == len(set(all_hashes)) == 6

    # Ensure no two records across train & test are within 25 km
    for tr in train:
        for te in test:
            assert haversine_km(tr["latitude"], tr["longitude"], te["latitude"], te["longitude"]) >= 25.0


def test_compute_geospatial_metrics():
    metrics = compute_geospatial_metrics(
        y_true_coords=[(48.8566, 2.3522), (35.6762, 139.6503)],
        y_pred_coords=[(48.8600, 2.3500), (35.7000, 139.7000)],
        y_true_countries=["France", "Japan"],
        y_pred_countries=["France", "Japan"],
        y_true_regions=["Île-de-France", "Kanto"],
        y_pred_regions=["Île-de-France", "Kanto"],
    )
    assert metrics["country_accuracy"] == 1.0
    assert metrics["within_10km_pct"] == 100.0
    assert metrics["mean_distance_error_km"] < 10.0
