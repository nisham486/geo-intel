"""
GEOINTEL Bootstrap Script:
1. Initializes SQLite/PostGIS database.
2. Ingests genuine geotagged public landmark imagery from Wikimedia Commons API.
3. Trains HierarchicalGeoClassifier on a spatially-isolated train split.
4. Evaluates on the held-out geographic test split and records real metrics.
5. Rebuilds the production FAISS similarity index.
"""
from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.database.session import SessionLocal, init_db
from app.ml.evaluation import train_and_evaluate_model
from app.services.analysis_service import get_ml_runtime, rebuild_faiss_from_db
from app.services.dataset_ingestion import ingest_wikimedia_anchors


def main() -> None:
    init_db()
    db = SessionLocal()
    try:
        ml_engine, faiss_index = get_ml_runtime()
        print(f"ML Engine initialized: {ml_engine.backend_name}")

        print("Ingesting real geotagged photographs from Wikimedia Commons...")
        ingest_summary = ingest_wikimedia_anchors(
            db=db,
            ml_engine=ml_engine,
            faiss_index=faiss_index,
            per_anchor_limit=3,
        )
        print("Ingestion summary:", ingest_summary)

        print("Training & evaluating HierarchicalGeoClassifier with spatial split...")
        mv = train_and_evaluate_model(db=db, ml_engine=ml_engine, version_tag="v1.0.0", epochs=45)
        print(
            f"Evaluation complete ({mv.version_tag}): "
            f"country_acc={mv.country_accuracy:.2%}, "
            f"top5_acc={mv.top5_accuracy:.2%}, "
            f"median_err={mv.median_distance_error_km}km, "
            f"eval_size={mv.eval_dataset_size}"
        )

        total_indexed = rebuild_faiss_from_db(db, ml_engine, faiss_index)
        print(f"Production FAISS index rebuilt with {total_indexed} vectors.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
