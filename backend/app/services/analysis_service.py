from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import logger
from app.geospatial.utils import uncertainty_circle_geojson
from app.ml.engine import GeoIntelMLEngine
from app.ml.preprocessing import save_sanitized_image, validate_and_preprocess_image
from app.models.entities import (
    AnalysisHistory,
    DatasetSource,
    GeographicReferenceRecord,
    ModelVersion,
    PredictionResult,
    ProcessingJob,
    SimilarityMatch,
    UploadedImage,
)
from app.schemas.api import (
    AlternativePrediction,
    AnalysisResultResponse,
    SimilarityMatchOut,
)
from app.similarity.faiss_index import FaissSimilarityIndex

_ml_engine: Optional[GeoIntelMLEngine] = None
_faiss_index: Optional[FaissSimilarityIndex] = None


def get_ml_runtime() -> Tuple[GeoIntelMLEngine, FaissSimilarityIndex]:
    """Return singleton ML engine and FAISS similarity index."""
    global _ml_engine, _faiss_index
    settings = get_settings()
    if _ml_engine is None:
        _ml_engine = GeoIntelMLEngine()
    if _faiss_index is None:
        _faiss_index = FaissSimilarityIndex(
            dim=_ml_engine.embedding_dim,
            index_path=settings.FAISS_INDEX_PATH,
            meta_path=settings.FAISS_META_PATH,
        )
        _faiss_index.load()
    return _ml_engine, _faiss_index


def rebuild_faiss_from_db(db: Session, ml_engine: GeoIntelMLEngine, faiss_index: FaissSimilarityIndex) -> int:
    """Rebuild FAISS index from all locally stored GeographicReferenceRecord images."""
    records = db.query(GeographicReferenceRecord).all()
    dataset_map = {d.id: d.name for d in db.query(DatasetSource).all()}
    embeddings: List[np.ndarray] = []
    metas: List[Dict[str, Any]] = []

    for rec in records:
        if not rec.local_path or not Path(rec.local_path).exists():
            continue
        try:
            with Image.open(rec.local_path) as img:
                emb = ml_engine.encode_image(img.convert("RGB"))
            embeddings.append(emb)
            metas.append({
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
                "dataset_name": dataset_map.get(rec.dataset_id, "Unknown"),
                "license_name": rec.license_name,
                "attribution": rec.attribution,
            })
        except Exception as exc:
            logger.warning(f"Skipping corrupted reference image {rec.local_path}: {exc}")

    if not embeddings:
        return 0
    count = faiss_index.rebuild(np.vstack(embeddings), metas)
    for idx_id, meta in enumerate(metas):
        rec_obj = db.query(GeographicReferenceRecord).filter(GeographicReferenceRecord.id == meta["id"]).first()
        if rec_obj:
            rec_obj.embedding_index_id = idx_id
    db.commit()
    return count


def handle_image_upload(
    db: Session,
    filename: str,
    content_type: str,
    raw_bytes: bytes,
) -> UploadedImage:
    settings = get_settings()
    processed = validate_and_preprocess_image(
        raw_bytes=raw_bytes,
        max_size_bytes=settings.max_upload_bytes,
        strip_exif=settings.STRIP_SENSITIVE_EXIF,
    )

    image_id = str(uuid.uuid4())
    ext = "jpg" if processed.format_name == "JPEG" else processed.format_name.lower()
    dest_path = Path(settings.UPLOAD_DIR) / f"{image_id}.{ext}"
    save_sanitized_image(processed.sanitized_bytes, dest_path)

    expires_at = datetime.now(timezone.utc) + timedelta(hours=settings.RETENTION_HOURS)
    safe_meta = {
        "format": processed.format_name,
        "aspect_ratio": round(processed.width / max(1, processed.height), 3),
        "visual_stats": processed.visual_stats,
        "privacy_note": "All EXIF/GPS/device tags stripped prior to storage.",
    }

    uploaded = UploadedImage(
        id=image_id,
        original_filename=Path(filename or "upload.jpg").name[:250],
        stored_path=str(dest_path),
        content_type=content_type or f"image/{ext}",
        file_size_bytes=len(processed.sanitized_bytes),
        sha256_hash=processed.sha256_hash,
        phash=processed.phash,
        width=processed.width,
        height=processed.height,
        quality_score=processed.quality_score,
        exif_stripped=settings.STRIP_SENSITIVE_EXIF,
        safe_metadata_json=safe_meta,
        expires_at=expires_at,
    )
    db.add(uploaded)
    db.commit()
    db.refresh(uploaded)
    return uploaded


def execute_prediction_pipeline(
    db: Session,
    image_id: str,
    job_id: str,
    ml_engine: GeoIntelMLEngine,
    faiss_index: FaissSimilarityIndex,
    top_k_similar: int = 6,
) -> AnalysisHistory:
    job = db.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
    uploaded = db.query(UploadedImage).filter(UploadedImage.id == image_id, UploadedImage.deleted_at.is_(None)).first()
    if not uploaded:
        if job:
            job.status = "failed"
            job.error_message = "Uploaded image not found or deleted."
            db.commit()
        raise ValueError("Uploaded image not found or has been deleted.")

    try:
        if job:
            job.status = "inferring"
            job.progress_pct = 35
            job.started_at = datetime.now(timezone.utc)
            db.commit()

        with Image.open(uploaded.stored_path) as img:
            rgb_img = img.convert("RGB")

        visual_stats = (uploaded.safe_metadata_json or {}).get("visual_stats", {})
        pred_out = ml_engine.predict(
            rgb_image=rgb_img,
            visual_stats=visual_stats,
            faiss_index=faiss_index,
            top_k_similar=top_k_similar,
        )

        if job:
            job.status = "saving"
            job.progress_pct = 85
            db.commit()

        active_model = db.query(ModelVersion).filter(ModelVersion.is_active.is_(True)).first()
        model_tag = active_model.version_tag if active_model else "v1.0.0-zero-shot"

        prediction = PredictionResult(
            image_id=uploaded.id,
            model_version_id=active_model.id if active_model else None,
            predicted_country=pred_out["predicted_country"],
            predicted_country_code=pred_out["predicted_country_code"],
            predicted_region=pred_out["predicted_region"],
            estimated_latitude=pred_out["estimated_latitude"],
            estimated_longitude=pred_out["estimated_longitude"],
            uncertainty_radius_km=pred_out["uncertainty_radius_km"],
            confidence_score=pred_out["confidence_score"],
            prediction_granularity=pred_out["prediction_granularity"],
            alternative_predictions_json=pred_out["alternative_predictions"],
            visual_features_json=pred_out["visual_features"],
            reasoning_json=pred_out["reasoning"],
            limitations_json=pred_out["limitations"],
            inference_duration_ms=pred_out["inference_duration_ms"],
        )
        db.add(prediction)
        db.flush()

        for match in pred_out["similarity_matches"]:
            sm = SimilarityMatch(
                prediction_id=prediction.id,
                reference_record_id=match["reference_record_id"],
                rank=match["rank"],
                similarity_score=match["similarity_score"],
                distance_to_prediction_km=match.get("distance_to_prediction_km"),
            )
            db.add(sm)

        history = AnalysisHistory(
            image_id=uploaded.id,
            prediction_id=prediction.id,
            job_id=job.id if job else None,
            status="completed",
            summary_label=f"{prediction.predicted_region}, {prediction.predicted_country}",
            model_version_tag=model_tag,
        )
        db.add(history)

        if job:
            job.status = "completed"
            job.progress_pct = 100
            job.completed_at = datetime.now(timezone.utc)

        db.commit()
        db.refresh(history)
        return history
    except Exception as exc:
        logger.exception(f"Prediction pipeline failed for image {image_id}: {exc}")
        if job:
            job.status = "failed"
            job.error_message = str(exc)
            job.completed_at = datetime.now(timezone.utc)
            db.commit()
        raise


def build_analysis_response(db: Session, analysis_id: str) -> Optional[AnalysisResultResponse]:
    history = (
        db.query(AnalysisHistory)
        .filter(AnalysisHistory.id == analysis_id, AnalysisHistory.is_deleted.is_(False))
        .first()
    )
    if not history or not history.prediction_id:
        return None

    prediction = db.query(PredictionResult).filter(PredictionResult.id == history.prediction_id).first()
    uploaded = db.query(UploadedImage).filter(UploadedImage.id == history.image_id).first()
    if not prediction or not uploaded:
        return None

    matches_rows = (
        db.query(SimilarityMatch, GeographicReferenceRecord, DatasetSource)
        .join(GeographicReferenceRecord, SimilarityMatch.reference_record_id == GeographicReferenceRecord.id)
        .join(DatasetSource, GeographicReferenceRecord.dataset_id == DatasetSource.id)
        .filter(SimilarityMatch.prediction_id == prediction.id)
        .order_by(SimilarityMatch.rank.asc())
        .all()
    )

    sim_matches: List[SimilarityMatchOut] = []
    for sm, rec, ds in matches_rows:
        img_url = f"/api/assets/reference/{rec.id}" if rec.local_path else rec.image_url
        sim_matches.append(
            SimilarityMatchOut(
                reference_record_id=rec.id,
                rank=sm.rank,
                similarity_score=sm.similarity_score,
                distance_to_prediction_km=sm.distance_to_prediction_km,
                title=rec.title,
                country_name=rec.country_name,
                country_code=rec.country_code,
                region_name=rec.region_name,
                latitude=rec.latitude,
                longitude=rec.longitude,
                image_url=img_url,
                local_path=rec.local_path,
                dataset_name=ds.name,
                license_name=rec.license_name,
                attribution=rec.attribution,
            )
        )

    uncertainty_geojson = None
    if prediction.estimated_latitude is not None and prediction.estimated_longitude is not None:
        uncertainty_geojson = uncertainty_circle_geojson(
            prediction.estimated_latitude,
            prediction.estimated_longitude,
            prediction.uncertainty_radius_km,
        )

    return AnalysisResultResponse(
        analysis_id=history.id,
        image_id=uploaded.id,
        job_id=history.job_id,
        status=history.status,
        image_url=f"/api/assets/upload/{uploaded.id}",
        predicted_country=prediction.predicted_country,
        predicted_country_code=prediction.predicted_country_code,
        predicted_region=prediction.predicted_region,
        estimated_latitude=prediction.estimated_latitude,
        estimated_longitude=prediction.estimated_longitude,
        uncertainty_radius_km=prediction.uncertainty_radius_km,
        confidence_score=prediction.confidence_score,
        prediction_granularity=prediction.prediction_granularity,
        alternative_predictions=[
            AlternativePrediction(**a) for a in (prediction.alternative_predictions_json or [])
        ],
        visual_features=prediction.visual_features_json or {},
        reasoning=prediction.reasoning_json or [],
        limitations=prediction.limitations_json or [],
        similarity_matches=sim_matches,
        uncertainty_geojson=uncertainty_geojson,
        inference_duration_ms=prediction.inference_duration_ms,
        model_version_tag=history.model_version_tag,
        created_at=history.created_at,
    )


def delete_analysis(db: Session, analysis_id: str) -> bool:
    history = (
        db.query(AnalysisHistory)
        .filter(AnalysisHistory.id == analysis_id, AnalysisHistory.is_deleted.is_(False))
        .first()
    )
    if not history:
        return False

    history.is_deleted = True
    uploaded = db.query(UploadedImage).filter(UploadedImage.id == history.image_id).first()
    if uploaded:
        uploaded.deleted_at = datetime.now(timezone.utc)
        p = Path(uploaded.stored_path)
        if p.exists():
            try:
                p.unlink()
            except OSError as exc:
                logger.warning(f"Failed to delete image file {p}: {exc}")

    db.commit()
    return True
