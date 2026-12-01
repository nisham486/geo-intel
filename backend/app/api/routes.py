from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from sqlalchemy import func, text
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.session import get_db
from app.geospatial.utils import uncertainty_circle_geojson
from app.ml.evaluation import train_and_evaluate_model
from app.ml.preprocessing import ImageValidationError
from app.models.entities import (
    AnalysisHistory,
    DatasetSource,
    GeographicReferenceRecord,
    ModelVersion,
    PredictionResult,
    ProcessingJob,
    UploadedImage,
)
from app.schemas.api import (
    AnalysisResultResponse,
    DatasetIngestRequest,
    DatasetSourceOut,
    HealthResponse,
    HistoryItemOut,
    ModelVersionOut,
    MonitoringMetricsOut,
    PredictRequest,
    SimilarityMatchOut,
    SimilaritySearchRequest,
    UploadResponse,
)
from app.services.analysis_service import (
    build_analysis_response,
    delete_analysis,
    execute_prediction_pipeline,
    get_ml_runtime,
    handle_image_upload,
)
from app.services.dataset_ingestion import ensure_default_dataset_sources, ingest_wikimedia_anchors

router = APIRouter(prefix="/api")


@router.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check(db: Session = Depends(get_db)):
    settings = get_settings()
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    ml_engine, faiss_index = get_ml_runtime()
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        app_name=settings.APP_NAME,
        database_connected=db_ok,
        database_dialect="postgresql+postgis" if settings.is_postgres else "sqlite",
        ml_backbone=ml_engine.backend_name,
        faiss_indexed_vectors=faiss_index.index.ntotal,
        timestamp=datetime.now(timezone.utc),
    )


@router.post("/analysis/upload", response_model=UploadResponse, tags=["Image Analysis"])
async def upload_image(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    raw_bytes = await file.read()
    try:
        uploaded = handle_image_upload(
            db=db,
            filename=file.filename or "upload.jpg",
            content_type=file.content_type or "image/jpeg",
            raw_bytes=raw_bytes,
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return UploadResponse(
        image_id=uploaded.id,
        filename=uploaded.original_filename,
        width=uploaded.width,
        height=uploaded.height,
        file_size_bytes=uploaded.file_size_bytes,
        quality_score=uploaded.quality_score,
        exif_stripped=uploaded.exif_stripped,
        sha256_hash=uploaded.sha256_hash,
        phash=uploaded.phash,
        safe_metadata=uploaded.safe_metadata_json or {},
        created_at=uploaded.created_at,
    )


@router.post("/analysis/predict", response_model=AnalysisResultResponse, tags=["Image Analysis"])
def predict_image(payload: PredictRequest, db: Session = Depends(get_db)):
    settings = get_settings()
    uploaded = (
        db.query(UploadedImage)
        .filter(UploadedImage.id == payload.image_id, UploadedImage.deleted_at.is_(None))
        .first()
    )
    if not uploaded:
        raise HTTPException(status_code=404, detail="Uploaded image not found.")

    job = ProcessingJob(image_id=uploaded.id, status="queued", progress_pct=10)
    db.add(job)
    db.commit()
    db.refresh(job)

    if settings.USE_CELERY:
        from app.workers.tasks import run_analysis_job_task

        task = run_analysis_job_task.delay(uploaded.id, job.id, payload.top_k_similar)
        job.celery_task_id = task.id
        db.commit()
        # Wait briefly or return queued; for immediate UX in web app we run synchronously unless async requested
        res = task.get(timeout=60)
        analysis_id = res["analysis_id"]
    else:
        ml_engine, faiss_index = get_ml_runtime()
        history = execute_prediction_pipeline(
            db=db,
            image_id=uploaded.id,
            job_id=job.id,
            ml_engine=ml_engine,
            faiss_index=faiss_index,
            top_k_similar=payload.top_k_similar,
        )
        analysis_id = history.id

    result = build_analysis_response(db, analysis_id)
    if not result:
        raise HTTPException(status_code=500, detail="Failed to build analysis result.")
    return result


@router.get("/analysis/{analysis_id}", response_model=AnalysisResultResponse, tags=["Image Analysis"])
def get_analysis(analysis_id: str, db: Session = Depends(get_db)):
    result = build_analysis_response(db, analysis_id)
    if not result:
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    return result


@router.delete("/analysis/{analysis_id}", tags=["Image Analysis"])
def remove_analysis(analysis_id: str, db: Session = Depends(get_db)):
    deleted = delete_analysis(db, analysis_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    return {"deleted": True, "analysis_id": analysis_id}


@router.get("/geolocation/alternatives", tags=["Geolocation"])
def get_geolocation_alternatives(
    analysis_id: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    if analysis_id:
        res = build_analysis_response(db, analysis_id)
        if not res:
            raise HTTPException(status_code=404, detail="Analysis record not found.")
        return {
            "analysis_id": analysis_id,
            "primary": {
                "country": res.predicted_country,
                "country_code": res.predicted_country_code,
                "region": res.predicted_region,
                "latitude": res.estimated_latitude,
                "longitude": res.estimated_longitude,
                "confidence": res.confidence_score,
            },
            "alternatives": [a.model_dump() for a in res.alternative_predictions],
        }

    # Otherwise return country-level reference distribution from dataset
    rows = (
        db.query(
            GeographicReferenceRecord.country_name,
            GeographicReferenceRecord.country_code,
            func.count(GeographicReferenceRecord.id).label("count"),
            func.avg(GeographicReferenceRecord.latitude).label("lat"),
            func.avg(GeographicReferenceRecord.longitude).label("lon"),
        )
        .group_by(GeographicReferenceRecord.country_name, GeographicReferenceRecord.country_code)
        .all()
    )
    return {
        "regions": [
            {
                "country": r.country_name,
                "country_code": r.country_code,
                "record_count": r.count,
                "latitude": round(float(r.lat), 4),
                "longitude": round(float(r.lon), 4),
            }
            for r in rows
        ]
    }


@router.get("/geolocation/{analysis_id}", tags=["Geolocation"])
def get_geolocation_for_analysis(analysis_id: str, db: Session = Depends(get_db)):
    res = build_analysis_response(db, analysis_id)
    if not res:
        raise HTTPException(status_code=404, detail="Analysis record not found.")

    geojson = None
    if res.estimated_latitude is not None and res.estimated_longitude is not None:
        geojson = uncertainty_circle_geojson(
            res.estimated_latitude,
            res.estimated_longitude,
            res.uncertainty_radius_km,
        )

    return {
        "analysis_id": res.analysis_id,
        "predicted_country": res.predicted_country,
        "predicted_country_code": res.predicted_country_code,
        "predicted_region": res.predicted_region,
        "estimated_latitude": res.estimated_latitude,
        "estimated_longitude": res.estimated_longitude,
        "uncertainty_radius_km": res.uncertainty_radius_km,
        "prediction_granularity": res.prediction_granularity,
        "confidence_score": res.confidence_score,
        "uncertainty_geojson": geojson,
        "alternatives": [a.model_dump() for a in res.alternative_predictions],
    }


@router.post("/similarity/search", response_model=List[SimilarityMatchOut], tags=["Similarity"])
def similarity_search(payload: SimilaritySearchRequest, db: Session = Depends(get_db)):
    uploaded = (
        db.query(UploadedImage)
        .filter(UploadedImage.id == payload.image_id, UploadedImage.deleted_at.is_(None))
        .first()
    )
    if not uploaded:
        raise HTTPException(status_code=404, detail="Uploaded image not found.")

    ml_engine, faiss_index = get_ml_runtime()
    with Image.open(uploaded.stored_path) as img:
        emb = ml_engine.encode_image(img.convert("RGB"))

    matches = faiss_index.search(
        emb,
        top_k=payload.top_k,
        country_code=payload.country_code,
        category=payload.category,
    )
    out: List[SimilarityMatchOut] = []
    for idx, (meta, score) in enumerate(matches, start=1):
        img_url = f"/api/assets/reference/{meta['id']}" if meta.get("local_path") else meta.get("image_url")
        out.append(
            SimilarityMatchOut(
                reference_record_id=meta["id"],
                rank=idx,
                similarity_score=round(float(score), 4),
                distance_to_prediction_km=None,
                title=meta.get("title"),
                country_name=meta.get("country_name"),
                country_code=meta.get("country_code"),
                region_name=meta.get("region_name"),
                latitude=meta.get("latitude"),
                longitude=meta.get("longitude"),
                image_url=img_url,
                local_path=meta.get("local_path"),
                dataset_name=meta.get("dataset_name"),
                license_name=meta.get("license_name"),
                attribution=meta.get("attribution"),
            )
        )
    return out


@router.get("/similarity/{analysis_id}", response_model=List[SimilarityMatchOut], tags=["Similarity"])
def get_similarity_for_analysis(analysis_id: str, db: Session = Depends(get_db)):
    res = build_analysis_response(db, analysis_id)
    if not res:
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    return res.similarity_matches


@router.get("/datasets", response_model=List[DatasetSourceOut], tags=["Datasets"])
def list_datasets(db: Session = Depends(get_db)):
    sources = ensure_default_dataset_sources(db)
    return [
        DatasetSourceOut(
            id=s.id,
            name=s.name,
            slug=s.slug,
            source_type=s.source_type,
            base_url=s.base_url,
            license_name=s.license_name,
            license_url=s.license_url,
            attribution_text=s.attribution_text,
            status=s.status,
            record_count=s.record_count,
            countries_count=s.countries_count,
            quality_avg=s.quality_avg,
            last_synced_at=s.last_synced_at,
        )
        for s in sources
    ]


@router.get("/datasets/{dataset_id}", tags=["Datasets"])
def get_dataset_detail(dataset_id: str, limit: int = Query(default=30, ge=1, le=200), db: Session = Depends(get_db)):
    ds = (
        db.query(DatasetSource)
        .filter((DatasetSource.id == dataset_id) | (DatasetSource.slug == dataset_id))
        .first()
    )
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset source not found.")
    records = (
        db.query(GeographicReferenceRecord)
        .filter(GeographicReferenceRecord.dataset_id == ds.id)
        .order_by(GeographicReferenceRecord.created_at.desc())
        .limit(limit)
        .all()
    )
    return {
        "dataset": DatasetSourceOut(
            id=ds.id,
            name=ds.name,
            slug=ds.slug,
            source_type=ds.source_type,
            base_url=ds.base_url,
            license_name=ds.license_name,
            license_url=ds.license_url,
            attribution_text=ds.attribution_text,
            status=ds.status,
            record_count=ds.record_count,
            countries_count=ds.countries_count,
            quality_avg=ds.quality_avg,
            last_synced_at=ds.last_synced_at,
        ),
        "records": [
            {
                "id": r.id,
                "title": r.title,
                "country_code": r.country_code,
                "country_name": r.country_name,
                "region_name": r.region_name,
                "city_name": r.city_name,
                "latitude": r.latitude,
                "longitude": r.longitude,
                "quality_score": r.quality_score,
                "license_name": r.license_name,
                "attribution": r.attribution,
                "image_url": f"/api/assets/reference/{r.id}" if r.local_path else r.image_url,
            }
            for r in records
        ],
    }


@router.post("/datasets/ingest", tags=["Datasets"])
def ingest_dataset(payload: DatasetIngestRequest, db: Session = Depends(get_db)):
    ml_engine, faiss_index = get_ml_runtime()
    if payload.source_slug != "wikimedia-commons":
        raise HTTPException(
            status_code=400,
            detail=f"Source '{payload.source_slug}' requires external token or is read-only metadata. Use 'wikimedia-commons' for live open-licensed ingestion.",
        )

    anchors = None
    if payload.custom_lat is not None and payload.custom_lon is not None:
        anchors = [{
            "lat": payload.custom_lat,
            "lon": payload.custom_lon,
            "country_code": payload.custom_country_code or "UN",
            "country_name": payload.custom_country_name or "Custom Region",
            "region_name": payload.custom_region_name or "Custom Area",
            "city_name": payload.custom_city_name or "Custom Point",
            "category": "landmark",
        }]

    summary = ingest_wikimedia_anchors(
        db=db,
        ml_engine=ml_engine,
        faiss_index=faiss_index,
        anchors=anchors,
        per_anchor_limit=payload.per_anchor_limit,
    )
    return summary


@router.get("/models", response_model=List[ModelVersionOut], tags=["Models"])
def list_models(db: Session = Depends(get_db)):
    models = db.query(ModelVersion).order_by(ModelVersion.created_at.desc()).all()
    return [
        ModelVersionOut(
            id=m.id,
            name=m.name,
            version_tag=m.version_tag,
            architecture=m.architecture,
            backbone=m.backbone,
            is_active=m.is_active,
            country_accuracy=m.country_accuracy,
            region_accuracy=m.region_accuracy,
            top1_accuracy=m.top1_accuracy,
            top5_accuracy=m.top5_accuracy,
            mean_distance_error_km=m.mean_distance_error_km,
            median_distance_error_km=m.median_distance_error_km,
            within_10km_pct=m.within_10km_pct,
            within_50km_pct=m.within_50km_pct,
            within_100km_pct=m.within_100km_pct,
            eval_dataset_size=m.eval_dataset_size,
            confusion_matrix_json=m.confusion_matrix_json or {},
            per_country_metrics_json=m.per_country_metrics_json or [],
            notes=m.notes,
            created_at=m.created_at,
        )
        for m in models
    ]


@router.get("/models/metrics", tags=["Models"])
def get_model_metrics(db: Session = Depends(get_db)):
    active = db.query(ModelVersion).filter(ModelVersion.is_active.is_(True)).first()
    if not active:
        active = db.query(ModelVersion).order_by(ModelVersion.created_at.desc()).first()
    if not active:
        return {"active_model": None, "message": "No evaluated model version recorded yet."}
    return {
        "active_model": ModelVersionOut(
            id=active.id,
            name=active.name,
            version_tag=active.version_tag,
            architecture=active.architecture,
            backbone=active.backbone,
            is_active=active.is_active,
            country_accuracy=active.country_accuracy,
            region_accuracy=active.region_accuracy,
            top1_accuracy=active.top1_accuracy,
            top5_accuracy=active.top5_accuracy,
            mean_distance_error_km=active.mean_distance_error_km,
            median_distance_error_km=active.median_distance_error_km,
            within_10km_pct=active.within_10km_pct,
            within_50km_pct=active.within_50km_pct,
            within_100km_pct=active.within_100km_pct,
            eval_dataset_size=active.eval_dataset_size,
            confusion_matrix_json=active.confusion_matrix_json or {},
            per_country_metrics_json=active.per_country_metrics_json or [],
            notes=active.notes,
            created_at=active.created_at,
        )
    }


@router.post("/models/evaluate", response_model=ModelVersionOut, tags=["Models"])
def run_model_evaluation(db: Session = Depends(get_db)):
    ml_engine, _ = get_ml_runtime()
    try:
        mv = train_and_evaluate_model(db=db, ml_engine=ml_engine)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return ModelVersionOut(
        id=mv.id,
        name=mv.name,
        version_tag=mv.version_tag,
        architecture=mv.architecture,
        backbone=mv.backbone,
        is_active=mv.is_active,
        country_accuracy=mv.country_accuracy,
        region_accuracy=mv.region_accuracy,
        top1_accuracy=mv.top1_accuracy,
        top5_accuracy=mv.top5_accuracy,
        mean_distance_error_km=mv.mean_distance_error_km,
        median_distance_error_km=mv.median_distance_error_km,
        within_10km_pct=mv.within_10km_pct,
        within_50km_pct=mv.within_50km_pct,
        within_100km_pct=mv.within_100km_pct,
        eval_dataset_size=mv.eval_dataset_size,
        confusion_matrix_json=mv.confusion_matrix_json or {},
        per_country_metrics_json=mv.per_country_metrics_json or [],
        notes=mv.notes,
        created_at=mv.created_at,
    )


@router.get("/history", response_model=List[HistoryItemOut], tags=["History"])
def list_history(
    search: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    query = (
        db.query(AnalysisHistory, UploadedImage, PredictionResult)
        .join(UploadedImage, AnalysisHistory.image_id == UploadedImage.id)
        .outerjoin(PredictionResult, AnalysisHistory.prediction_id == PredictionResult.id)
        .filter(AnalysisHistory.is_deleted.is_(False))
    )
    if status:
        query = query.filter(AnalysisHistory.status == status)
    if search:
        like_term = f"%{search}%"
        query = query.filter(
            (AnalysisHistory.summary_label.ilike(like_term))
            | (UploadedImage.original_filename.ilike(like_term))
        )

    rows = query.order_by(AnalysisHistory.created_at.desc()).limit(limit).all()
    return [
        HistoryItemOut(
            analysis_id=h.id,
            image_id=img.id,
            filename=img.original_filename,
            status=h.status,
            summary_label=h.summary_label,
            predicted_country=pred.predicted_country if pred else None,
            predicted_region=pred.predicted_region if pred else None,
            confidence_score=pred.confidence_score if pred else None,
            uncertainty_radius_km=pred.uncertainty_radius_km if pred else None,
            model_version_tag=h.model_version_tag,
            inference_duration_ms=pred.inference_duration_ms if pred else None,
            created_at=h.created_at,
        )
        for h, img, pred in rows
    ]


@router.get("/monitoring/metrics", response_model=MonitoringMetricsOut, tags=["Monitoring"])
def get_monitoring_metrics(db: Session = Depends(get_db)):
    total_analyses = db.query(func.count(AnalysisHistory.id)).filter(AnalysisHistory.is_deleted.is_(False)).scalar() or 0
    successful = (
        db.query(func.count(AnalysisHistory.id))
        .filter(AnalysisHistory.is_deleted.is_(False), AnalysisHistory.status == "completed")
        .scalar()
        or 0
    )
    failed = (
        db.query(func.count(ProcessingJob.id))
        .filter(ProcessingJob.status == "failed")
        .scalar()
        or 0
    )
    total_refs = db.query(func.count(GeographicReferenceRecord.id)).scalar() or 0
    countries_represented = (
        db.query(func.count(func.distinct(GeographicReferenceRecord.country_code))).scalar() or 0
    )
    avg_dur = db.query(func.avg(PredictionResult.inference_duration_ms)).scalar() or 0.0

    active_mv = db.query(ModelVersion).filter(ModelVersion.is_active.is_(True)).first()
    active_tag = active_mv.version_tag if active_mv else "v1.0.0-zero-shot"

    dist_rows = (
        db.query(
            GeographicReferenceRecord.country_name,
            GeographicReferenceRecord.country_code,
            func.count(GeographicReferenceRecord.id).label("count"),
        )
        .group_by(GeographicReferenceRecord.country_name, GeographicReferenceRecord.country_code)
        .order_by(func.count(GeographicReferenceRecord.id).desc())
        .limit(15)
        .all()
    )

    recent_rows = (
        db.query(AnalysisHistory, UploadedImage, PredictionResult)
        .join(UploadedImage, AnalysisHistory.image_id == UploadedImage.id)
        .outerjoin(PredictionResult, AnalysisHistory.prediction_id == PredictionResult.id)
        .filter(AnalysisHistory.is_deleted.is_(False))
        .order_by(AnalysisHistory.created_at.desc())
        .limit(6)
        .all()
    )

    return MonitoringMetricsOut(
        total_analyses=total_analyses,
        successful_analyses=successful,
        failed_analyses=failed,
        countries_represented=countries_represented,
        total_reference_records=total_refs,
        avg_inference_duration_ms=round(float(avg_dur), 2),
        active_model_version=active_tag,
        country_distribution=[
            {"country": r.country_name, "country_code": r.country_code, "count": r.count}
            for r in dist_rows
        ],
        recent_analyses=[
            HistoryItemOut(
                analysis_id=h.id,
                image_id=img.id,
                filename=img.original_filename,
                status=h.status,
                summary_label=h.summary_label,
                predicted_country=pred.predicted_country if pred else None,
                predicted_region=pred.predicted_region if pred else None,
                confidence_score=pred.confidence_score if pred else None,
                uncertainty_radius_km=pred.uncertainty_radius_km if pred else None,
                model_version_tag=h.model_version_tag,
                inference_duration_ms=pred.inference_duration_ms if pred else None,
                created_at=h.created_at,
            )
            for h, img, pred in recent_rows
        ],
    )


@router.get("/assets/upload/{image_id}", tags=["Assets"])
def serve_uploaded_image(image_id: str, db: Session = Depends(get_db)):
    img = (
        db.query(UploadedImage)
        .filter(UploadedImage.id == image_id, UploadedImage.deleted_at.is_(None))
        .first()
    )
    if not img or not Path(img.stored_path).exists():
        raise HTTPException(status_code=404, detail="Image asset not found.")
    return FileResponse(img.stored_path, media_type=img.content_type)


@router.get("/assets/reference/{record_id}", tags=["Assets"])
def serve_reference_image(record_id: str, db: Session = Depends(get_db)):
    rec = db.query(GeographicReferenceRecord).filter(GeographicReferenceRecord.id == record_id).first()
    if not rec or not rec.local_path or not Path(rec.local_path).exists():
        raise HTTPException(status_code=404, detail="Reference image asset not found.")
    return FileResponse(rec.local_path)
