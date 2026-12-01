from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import logger
from app.geospatial.utils import to_wkt_point
from app.ml.engine import GeoIntelMLEngine
from app.ml.preprocessing import ImageValidationError, save_sanitized_image, validate_and_preprocess_image
from app.models.entities import DatasetSource, GeographicReferenceRecord
from app.similarity.faiss_index import FaissSimilarityIndex

# Curated seed geographic anchor coordinates across diverse continents/biomes
# used to query genuine geotagged public photographs from Wikimedia Commons API.
DEFAULT_WIKIMEDIA_ANCHORS: List[Dict[str, Any]] = [
    {"lat": 48.8584, "lon": 2.2945, "country_code": "FR", "country_name": "France", "region_name": "Île-de-France", "city_name": "Paris", "category": "landmark"},
    {"lat": 41.8902, "lon": 12.4922, "country_code": "IT", "country_name": "Italy", "region_name": "Lazio", "city_name": "Rome", "category": "landmark"},
    {"lat": 51.5007, "lon": -0.1246, "country_code": "GB", "country_name": "United Kingdom", "region_name": "Greater London", "city_name": "London", "category": "landmark"},
    {"lat": 40.6892, "lon": -74.0445, "country_code": "US", "country_name": "United States", "region_name": "New York", "city_name": "New York City", "category": "landmark"},
    {"lat": 35.6586, "lon": 139.7454, "country_code": "JP", "country_name": "Japan", "region_name": "Kanto", "city_name": "Tokyo", "category": "landmark"},
    {"lat": -33.8568, "lon": 151.2153, "country_code": "AU", "country_name": "Australia", "region_name": "New South Wales", "city_name": "Sydney", "category": "landmark"},
    {"lat": 27.1751, "lon": 78.0421, "country_code": "IN", "country_name": "India", "region_name": "Uttar Pradesh", "city_name": "Agra", "category": "landmark"},
    {"lat": -22.9519, "lon": -43.2105, "country_code": "BR", "country_name": "Brazil", "region_name": "Rio de Janeiro", "city_name": "Rio de Janeiro", "category": "landmark"},
    {"lat": 29.9792, "lon": 31.1342, "country_code": "EG", "country_name": "Egypt", "region_name": "Giza", "city_name": "Giza", "category": "landmark"},
    {"lat": 41.0086, "lon": 28.9802, "country_code": "TR", "country_name": "Turkey", "region_name": "Marmara", "city_name": "Istanbul", "category": "landmark"},
    {"lat": 37.9715, "lon": 23.7257, "country_code": "GR", "country_name": "Greece", "region_name": "Attica", "city_name": "Athens", "category": "landmark"},
    {"lat": 52.5163, "lon": 13.3777, "country_code": "DE", "country_name": "Germany", "region_name": "Berlin", "city_name": "Berlin", "category": "landmark"},
]


def ensure_default_dataset_sources(db: Session) -> List[DatasetSource]:
    """Ensure standard documented dataset sources exist in the database."""
    defaults = [
        {
            "name": "Wikimedia Commons Geotagged Landmarks",
            "slug": "wikimedia-commons",
            "source_type": "wikimedia_commons",
            "base_url": "https://commons.wikimedia.org/w/api.php",
            "license_name": "CC BY-SA 4.0 / Public Domain",
            "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
            "attribution_text": "Wikimedia Commons contributors (individual file licenses recorded per record).",
            "status": "active",
        },
        {
            "name": "Mapillary Street-Level Imagery",
            "slug": "mapillary",
            "source_type": "mapillary",
            "base_url": "https://graph.mapillary.com",
            "license_name": "CC BY-SA 4.0",
            "license_url": "https://www.mapillary.com/terms",
            "attribution_text": "Mapillary contributors via Mapillary API v4 (requires authorized access token).",
            "status": "configured" if get_settings().MAPILLARY_ACCESS_TOKEN else "requires_token",
        },
        {
            "name": "OpenStreetMap & GeoNames Gazetteer",
            "slug": "osm-geonames",
            "source_type": "openstreetmap",
            "base_url": "https://nominatim.openstreetmap.org",
            "license_name": "ODbL 1.0 / CC BY 4.0",
            "license_url": "https://www.openstreetmap.org/copyright",
            "attribution_text": "© OpenStreetMap contributors; GeoNames geographical database.",
            "status": "active",
        },
    ]

    sources: List[DatasetSource] = []
    for item in defaults:
        existing = db.query(DatasetSource).filter(DatasetSource.slug == item["slug"]).first()
        if not existing:
            existing = DatasetSource(**item)
            db.add(existing)
            db.flush()
        sources.append(existing)
    db.commit()
    return sources


def fetch_wikimedia_geosearch(
    lat: float,
    lon: float,
    radius_m: int = 2500,
    limit: int = 5,
    user_agent: str = "GEOINTEL-Research/1.0",
) -> List[Dict[str, Any]]:
    """Query Wikimedia Commons API for genuine geotagged images near (lat, lon)."""
    url = "https://commons.wikimedia.org/w/api.php"
    params = {
        "action": "query",
        "generator": "geosearch",
        "ggsprimary": "all",
        "ggsnamespace": 6,  # File namespace
        "ggscoord": f"{lat}|{lon}",
        "ggsradius": radius_m,
        "ggslimit": limit,
        "prop": "imageinfo|coordinates",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": 640,
        "format": "json",
    }
    headers = {"User-Agent": user_agent}
    with httpx.Client(timeout=20.0, headers=headers) as client:
        resp = client.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()

    pages = data.get("query", {}).get("pages", {})
    results: List[Dict[str, Any]] = []
    for page_id, page in pages.items():
        iinfo = (page.get("imageinfo") or [{}])[0]
        coords = (page.get("coordinates") or [{}])[0]
        mime = iinfo.get("mime", "")
        if mime not in ("image/jpeg", "image/png", "image/webp"):
            continue
        thumb_url = iinfo.get("thumburl") or iinfo.get("url")
        if not thumb_url or "lat" not in coords or "lon" not in coords:
            continue

        extmeta = iinfo.get("extmetadata", {})
        license_short = (extmeta.get("LicenseShortName") or {}).get("value", "CC BY-SA")
        artist = (extmeta.get("Artist") or {}).get("value", "Wikimedia Commons contributor")
        # Strip simple HTML tags from artist attribution
        artist_clean = " ".join(artist.replace("<", " <").split())[:200]

        results.append({
            "external_id": f"commons_{page_id}",
            "title": page.get("title", f"File:{page_id}").replace("File:", ""),
            "image_url": thumb_url,
            "latitude": float(coords["lat"]),
            "longitude": float(coords["lon"]),
            "license_name": str(license_short)[:140],
            "attribution": f"Wikimedia Commons — {artist_clean}",
            "mime": mime,
        })
    return results


def fetch_mapillary_images(
    bbox: Tuple[float, float, float, float],
    access_token: str,
    limit: int = 10,
) -> List[Dict[str, Any]]:
    """Query Mapillary API v4 for authorized street-level imagery inside bbox (min_lon, min_lat, max_lon, max_lat)."""
    if not access_token:
        raise ValueError("MAPILLARY_ACCESS_TOKEN is not configured.")

    min_lon, min_lat, max_lon, max_lat = bbox
    url = "https://graph.mapillary.com/images"
    params = {
        "access_token": access_token,
        "fields": "id,thumb_1024_url,computed_geometry,compass_angle,captured_at",
        "bbox": f"{min_lon},{min_lat},{max_lon},{max_lat}",
        "limit": limit,
    }
    with httpx.Client(timeout=20.0) as client:
        resp = client.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()

    results: List[Dict[str, Any]] = []
    for item in data.get("data", []):
        geom = item.get("computed_geometry", {})
        coords = geom.get("coordinates") or []
        thumb = item.get("thumb_1024_url")
        if len(coords) != 2 or not thumb:
            continue
        results.append({
            "external_id": f"mapillary_{item['id']}",
            "title": f"Mapillary Street Image {item['id']}",
            "image_url": thumb,
            "longitude": float(coords[0]),
            "latitude": float(coords[1]),
            "license_name": "CC BY-SA 4.0",
            "attribution": "Mapillary Street-Level Imagery (CC BY-SA 4.0)",
            "captured_at": item.get("captured_at"),
            "compass_angle": item.get("compass_angle"),
        })
    return results


def ingest_wikimedia_anchors(
    db: Session,
    ml_engine: GeoIntelMLEngine,
    faiss_index: FaissSimilarityIndex,
    anchors: Optional[List[Dict[str, Any]]] = None,
    per_anchor_limit: int = 3,
) -> Dict[str, Any]:
    """
    Ingest genuine geotagged landmark images from Wikimedia Commons, validate quality,
    deduplicate by SHA-256 and perceptual hash, compute ML embeddings, and update FAISS.
    """
    settings = get_settings()
    ensure_default_dataset_sources(db)
    source = db.query(DatasetSource).filter(DatasetSource.slug == "wikimedia-commons").first()
    if not source:
        raise RuntimeError("Wikimedia Commons dataset source not found.")

    anchors = anchors or DEFAULT_WIKIMEDIA_ANCHORS
    img_dir = Path(settings.DATASETS_DIR) / "processed" / "images" / "wikimedia-commons"
    img_dir.mkdir(parents=True, exist_ok=True)

    ingested = 0
    skipped_duplicates = 0
    failed = 0
    new_embeddings: List[np.ndarray] = []
    new_meta: List[Dict[str, Any]] = []

    headers = {"User-Agent": settings.USER_AGENT}
    with httpx.Client(timeout=25.0, headers=headers, follow_redirects=True) as client:
        for anchor in anchors:
            try:
                candidates = fetch_wikimedia_geosearch(
                    lat=anchor["lat"],
                    lon=anchor["lon"],
                    limit=per_anchor_limit,
                    user_agent=settings.USER_AGENT,
                )
            except Exception as exc:
                logger.warning(f"Wikimedia geosearch failed for {anchor['city_name']}: {exc}")
                failed += 1
                continue

            for cand in candidates:
                existing = (
                    db.query(GeographicReferenceRecord)
                    .filter(
                        GeographicReferenceRecord.dataset_id == source.id,
                        GeographicReferenceRecord.external_id == cand["external_id"],
                    )
                    .first()
                )
                if existing:
                    skipped_duplicates += 1
                    continue

                try:
                    img_resp = client.get(cand["image_url"])
                    img_resp.raise_for_status()
                    processed = validate_and_preprocess_image(
                        img_resp.content,
                        max_size_bytes=settings.max_upload_bytes,
                        strip_exif=True,
                    )
                except (httpx.HTTPError, ImageValidationError) as exc:
                    logger.debug(f"Skipping invalid Wikimedia image {cand['external_id']}: {exc}")
                    failed += 1
                    continue

                # Duplicate check by SHA-256 or pHash
                dup_hash = (
                    db.query(GeographicReferenceRecord)
                    .filter(
                        (GeographicReferenceRecord.sha256_hash == processed.sha256_hash)
                        | (GeographicReferenceRecord.phash == processed.phash)
                    )
                    .first()
                )
                if dup_hash:
                    skipped_duplicates += 1
                    continue

                ext = "jpg" if processed.format_name == "JPEG" else processed.format_name.lower()
                dest = img_dir / f"{cand['external_id']}.{ext}"
                save_sanitized_image(processed.sanitized_bytes, dest)

                emb = ml_engine.encode_image(processed.rgb_image)
                geom_val = to_wkt_point(cand["latitude"], cand["longitude"])

                rec = GeographicReferenceRecord(
                    dataset_id=source.id,
                    external_id=cand["external_id"],
                    title=cand["title"][:490],
                    image_url=cand["image_url"],
                    local_path=str(dest),
                    sha256_hash=processed.sha256_hash,
                    phash=processed.phash,
                    latitude=cand["latitude"],
                    longitude=cand["longitude"],
                    geom=geom_val,
                    country_code=anchor["country_code"],
                    country_name=anchor["country_name"],
                    region_name=anchor["region_name"],
                    city_name=anchor.get("city_name"),
                    category=anchor.get("category", "landmark"),
                    width=processed.width,
                    height=processed.height,
                    quality_score=processed.quality_score,
                    license_name=cand["license_name"],
                    attribution=cand["attribution"],
                    metadata_json={
                        "visual_stats": processed.visual_stats,
                        "source": "wikimedia_commons_geosearch",
                    },
                )
                db.add(rec)
                db.flush()

                new_embeddings.append(emb)
                new_meta.append({
                    "id": rec.id,
                    "title": rec.title,
                    "country_code": rec.country_code,
                    "country_name": rec.country_name,
                    "region_name": rec.region_name,
                    "city_name": rec.city_name,
                    "category": rec.category,
                    "latitude": rec.latitude,
                    "longitude": rec.longitude,
                    "image_url": rec.image_url,
                    "local_path": rec.local_path,
                    "dataset_name": source.name,
                    "license_name": rec.license_name,
                    "attribution": rec.attribution,
                })
                ingested += 1

    if new_embeddings:
        assigned_ids = faiss_index.add_items(np.vstack(new_embeddings), new_meta)
        for meta, idx_id in zip(new_meta, assigned_ids):
            rec_obj = db.query(GeographicReferenceRecord).filter(GeographicReferenceRecord.id == meta["id"]).first()
            if rec_obj:
                rec_obj.embedding_index_id = idx_id

    _refresh_dataset_stats(db, source)
    db.commit()

    return {
        "dataset": source.slug,
        "ingested": ingested,
        "skipped_duplicates": skipped_duplicates,
        "failed": failed,
        "total_records": source.record_count,
    }


def _refresh_dataset_stats(db: Session, source: DatasetSource) -> None:
    records = db.query(GeographicReferenceRecord).filter(GeographicReferenceRecord.dataset_id == source.id).all()
    source.record_count = len(records)
    source.countries_count = len({r.country_code for r in records})
    source.quality_avg = round(sum(r.quality_score for r in records) / len(records), 4) if records else 0.0
    source.last_synced_at = datetime.now(timezone.utc)
