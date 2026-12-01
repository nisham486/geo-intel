from __future__ import annotations

from app.workers.celery_app import celery_app


@celery_app.task(name="geointel.run_analysis_job", bind=True)
def run_analysis_job_task(self, image_id: str, job_id: str, top_k_similar: int = 6) -> dict:
    """Celery background task to run ML geolocation inference & similarity search."""
    from app.database.session import SessionLocal
    from app.services.analysis_service import execute_prediction_pipeline, get_ml_runtime

    db = SessionLocal()
    try:
        ml_engine, faiss_index = get_ml_runtime()
        result = execute_prediction_pipeline(
            db=db,
            image_id=image_id,
            job_id=job_id,
            ml_engine=ml_engine,
            faiss_index=faiss_index,
            top_k_similar=top_k_similar,
        )
        return {"analysis_id": result.id, "status": "completed"}
    finally:
        db.close()
