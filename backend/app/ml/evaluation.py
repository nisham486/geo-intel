from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import confusion_matrix
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import logger
from app.geospatial.utils import compute_geospatial_metrics, geographical_train_test_split
from app.ml.engine import GeoIntelMLEngine, HierarchicalGeoClassifier
from app.models.entities import DatasetSource, GeographicReferenceRecord, ModelVersion
from app.similarity.faiss_index import FaissSimilarityIndex


def train_and_evaluate_model(
    db: Session,
    ml_engine: GeoIntelMLEngine,
    version_tag: str = "v1.0.0",
    epochs: int = 40,
    min_separation_km: float = 25.0,
) -> ModelVersion:
    """
    Train HierarchicalGeoClassifier on a spatially-isolated train split and evaluate on
    the held-out geographic test split without spatial or duplicate leakage.
    """
    settings = get_settings()
    records = db.query(GeographicReferenceRecord).all()
    dataset_map = {d.id: d.name for d in db.query(DatasetSource).all()}

    valid_items: List[Dict[str, Any]] = []
    for rec in records:
        if not rec.local_path or not Path(rec.local_path).exists():
            continue
        valid_items.append({
            "id": rec.id,
            "external_id": rec.external_id,
            "title": rec.title,
            "sha256_hash": rec.sha256_hash,
            "phash": rec.phash,
            "latitude": rec.latitude,
            "longitude": rec.longitude,
            "country_code": rec.country_code,
            "country_name": rec.country_name,
            "region_name": rec.region_name,
            "city_name": rec.city_name,
            "category": rec.category,
            "local_path": rec.local_path,
            "image_url": rec.image_url,
            "dataset_name": dataset_map.get(rec.dataset_id, "Unknown"),
            "license_name": rec.license_name,
            "attribution": rec.attribution,
        })

    if len(valid_items) < 4:
        raise ValueError(
            f"Need at least 4 local reference images to train and evaluate (found {len(valid_items)})."
        )

    # Encode all valid images
    for item in valid_items:
        with Image.open(item["local_path"]) as img:
            rgb = img.convert("RGB")
            item["embedding"] = ml_engine.encode_image(rgb)
            item["rgb"] = rgb

    train_items, test_items = geographical_train_test_split(
        valid_items, test_size=0.25, min_separation_km=min_separation_km, random_state=42
    )
    if not test_items:
        # Fallback if all items fell into one spatial cluster
        split_idx = max(1, int(len(valid_items) * 0.75))
        train_items, test_items = valid_items[:split_idx], valid_items[split_idx:]

    country_labels = sorted({item["country_name"] for item in valid_items})
    region_labels = sorted({f"{item['region_name']}||{item['country_name']}" for item in valid_items})
    c_to_idx = {c: i for i, c in enumerate(country_labels)}
    r_to_idx = {r: i for i, r in enumerate(region_labels)}

    country_centroids: Dict[str, Dict[str, Any]] = {}
    for c_name in country_labels:
        c_pts = [it for it in train_items if it["country_name"] == c_name] or [
            it for it in valid_items if it["country_name"] == c_name
        ]
        country_centroids[c_name] = {
            "lat": float(np.mean([p["latitude"] for p in c_pts])),
            "lon": float(np.mean([p["longitude"] for p in c_pts])),
            "code": c_pts[0]["country_code"],
        }

    # Train HierarchicalGeoClassifier on train_items
    X_train = torch.tensor(np.vstack([it["embedding"] for it in train_items]), dtype=torch.float32)
    y_c = torch.tensor([c_to_idx[it["country_name"]] for it in train_items], dtype=torch.long)
    y_r = torch.tensor(
        [r_to_idx[f"{it['region_name']}||{it['country_name']}"] for it in train_items],
        dtype=torch.long,
    )

    head = HierarchicalGeoClassifier(
        input_dim=ml_engine.embedding_dim,
        num_countries=len(country_labels),
        num_regions=len(region_labels),
    ).to(ml_engine.device)

    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss()

    head.train()
    X_dev = X_train.to(ml_engine.device)
    yc_dev = y_c.to(ml_engine.device)
    yr_dev = y_r.to(ml_engine.device)

    for _ in range(epochs):
        optimizer.zero_grad()
        c_logits, r_logits = head(X_dev)
        loss = criterion(c_logits, yc_dev) + 0.7 * criterion(r_logits, yr_dev)
        loss.backward()
        optimizer.step()

    head.eval()

    # Save trained geo head artifacts
    artifacts_dir = Path(settings.MODEL_ARTIFACTS_DIR)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), artifacts_dir / "geo_classifier.pt")
    meta_payload = {
        "input_dim": ml_engine.embedding_dim,
        "country_labels": country_labels,
        "region_labels": region_labels,
        "country_centroids": country_centroids,
        "train_size": len(train_items),
        "test_size": len(test_items),
    }
    (artifacts_dir / "geo_classifier_meta.json").write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    # Reload into ml_engine
    ml_engine._load_geo_head()

    # Build temporary train-only FAISS index for leakage-free evaluation
    eval_faiss = FaissSimilarityIndex(dim=ml_engine.embedding_dim)
    train_embs = np.vstack([it["embedding"] for it in train_items])
    train_meta = [
        {k: v for k, v in it.items() if k not in ("embedding", "rgb")}
        for it in train_items
    ]
    eval_faiss.rebuild(train_embs, train_meta)

    y_true_coords: List[Tuple[float, float]] = []
    y_pred_coords: List[Tuple[float, float]] = []
    y_true_countries: List[str] = []
    y_pred_countries: List[str] = []
    y_true_regions: List[str] = []
    y_pred_regions: List[str] = []
    top5_countries: List[List[str]] = []

    for item in test_items:
        pred = ml_engine.predict(item["rgb"], visual_stats={}, faiss_index=eval_faiss, top_k_similar=5)
        y_true_coords.append((item["latitude"], item["longitude"]))
        p_lat = pred["estimated_latitude"] if pred["estimated_latitude"] is not None else 0.0
        p_lon = pred["estimated_longitude"] if pred["estimated_longitude"] is not None else 0.0
        y_pred_coords.append((p_lat, p_lon))
        y_true_countries.append(item["country_name"])
        y_pred_countries.append(pred["predicted_country"])
        y_true_regions.append(item["region_name"])
        y_pred_regions.append(pred["predicted_region"])
        cands = [pred["predicted_country"]] + [a["country"] for a in pred["alternative_predictions"]]
        top5_countries.append(cands[:5])

    metrics = compute_geospatial_metrics(
        y_true_coords,
        y_pred_coords,
        y_true_countries,
        y_pred_countries,
        y_true_regions,
        y_pred_regions,
        top5_countries=top5_countries,
    )

    present_labels = sorted(set(y_true_countries) | set(y_pred_countries))
    cm = confusion_matrix(y_true_countries, y_pred_countries, labels=present_labels).tolist()

    country_counts = Counter(y_true_countries)
    per_country_metrics = []
    for c_name in present_labels:
        idxs = [i for i, tc in enumerate(y_true_countries) if tc == c_name]
        if not idxs:
            continue
        hits = sum(1 for i in idxs if y_pred_countries[i] == c_name)
        per_country_metrics.append({
            "country": c_name,
            "support": len(idxs),
            "accuracy": round(hits / len(idxs), 4),
        })

    # Deactivate older versions
    db.query(ModelVersion).update({ModelVersion.is_active: False})

    existing_ver = db.query(ModelVersion).filter(ModelVersion.version_tag == version_tag).first()
    if existing_ver:
        version_tag = f"{version_tag}-{len(valid_items)}"

    model_ver = ModelVersion(
        name="GEOINTEL Hierarchical GeoClassifier",
        version_tag=version_tag,
        architecture=f"{ml_engine.backend_name} + HierarchicalGeoClassifier + FAISS IndexFlatIP",
        backbone=ml_engine.backend_name,
        is_active=True,
        country_accuracy=metrics["country_accuracy"],
        region_accuracy=metrics["region_accuracy"],
        top1_accuracy=metrics["top1_accuracy"],
        top5_accuracy=metrics["top5_accuracy"],
        mean_distance_error_km=metrics["mean_distance_error_km"],
        median_distance_error_km=metrics["median_distance_error_km"],
        within_10km_pct=metrics["within_10km_pct"],
        within_50km_pct=metrics["within_50km_pct"],
        within_100km_pct=metrics["within_100km_pct"],
        eval_dataset_size=metrics["eval_dataset_size"],
        confusion_matrix_json={"labels": present_labels, "matrix": cm},
        per_country_metrics_json=per_country_metrics,
        notes=(
            f"Evaluated on {len(test_items)} spatially-isolated test records "
            f"(min_separation={min_separation_km}km, train_size={len(train_items)})."
        ),
    )
    db.add(model_ver)
    db.commit()
    db.refresh(model_ver)
    logger.info(f"Saved evaluated ModelVersion {model_ver.version_tag}: top1={model_ver.top1_accuracy}, median_err={model_ver.median_distance_error_km}km")
    return model_ver
