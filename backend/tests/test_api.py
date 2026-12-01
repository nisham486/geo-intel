from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.main import app


def _make_jpeg_bytes() -> bytes:
    arr = np.random.randint(40, 220, (224, 224, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_api_health_and_datasets():
    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["database_connected"] is True

        ds_resp = client.get("/api/datasets")
        assert ds_resp.status_code == 200
        datasets = ds_resp.json()
        assert len(datasets) >= 3


def test_api_upload_predict_history_and_delete():
    with TestClient(app) as client:
        # Reject invalid upload
        bad = client.post(
            "/api/analysis/upload",
            files={"file": ("bad.jpg", b"corrupt-bytes", "image/jpeg")},
        )
        assert bad.status_code == 400

        # Valid upload
        up = client.post(
            "/api/analysis/upload",
            files={"file": ("test_scene.jpg", _make_jpeg_bytes(), "image/jpeg")},
        )
        assert up.status_code == 200
        up_data = up.json()
        assert up_data["exif_stripped"] is True
        image_id = up_data["image_id"]

        # Run ML prediction
        pred = client.post("/api/analysis/predict", json={"image_id": image_id, "top_k_similar": 4})
        assert pred.status_code == 200
        pred_data = pred.json()
        analysis_id = pred_data["analysis_id"]
        assert "predicted_country" in pred_data
        assert "uncertainty_radius_km" in pred_data

        # Fetch analysis by ID
        get_res = client.get(f"/api/analysis/{analysis_id}")
        assert get_res.status_code == 200

        # Check history & monitoring
        hist = client.get("/api/history")
        assert hist.status_code == 200
        assert any(item["analysis_id"] == analysis_id for item in hist.json())

        mon = client.get("/api/monitoring/metrics")
        assert mon.status_code == 200
        assert mon.json()["total_analyses"] >= 1

        # Delete analysis (privacy cleanup)
        dele = client.delete(f"/api/analysis/{analysis_id}")
        assert dele.status_code == 200
        assert dele.json()["deleted"] is True

        # Confirm deleted
        after = client.get(f"/api/analysis/{analysis_id}")
        assert after.status_code == 404
