from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ml.preprocessing import ImageValidationError, validate_and_preprocess_image
from app.similarity.faiss_index import FaissSimilarityIndex


def _make_test_image_bytes(width: int = 256, height: int = 256, fmt: str = "JPEG") -> bytes:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[: height // 2, :, 2] = 200  # blue sky-like top half
    arr[height // 2 :, :, 1] = 160  # green ground-like bottom half
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_validate_and_preprocess_valid_image():
    raw = _make_test_image_bytes(320, 240, "JPEG")
    processed = validate_and_preprocess_image(raw, max_size_bytes=5 * 1024 * 1024, strip_exif=True)
    assert processed.width == 320
    assert processed.height == 240
    assert processed.format_name == "JPEG"
    assert len(processed.sha256_hash) == 64
    assert processed.visual_stats["sky_water_ratio"] > 0.2
    assert processed.visual_stats["vegetation_ratio"] > 0.2


def test_validate_rejects_corrupted_bytes():
    with pytest.raises(ImageValidationError):
        validate_and_preprocess_image(b"not-an-image-at-all")


def test_validate_rejects_oversized_file():
    raw = _make_test_image_bytes(256, 256, "PNG")
    with pytest.raises(ImageValidationError, match="exceeds limit"):
        validate_and_preprocess_image(raw, max_size_bytes=100)


def test_validate_rejects_too_small_image():
    raw = _make_test_image_bytes(32, 32, "PNG")
    with pytest.raises(ImageValidationError, match="too small"):
        validate_and_preprocess_image(raw)


def test_faiss_similarity_search_and_filtering(tmp_path: Path):
    idx_path = str(tmp_path / "test.index")
    meta_path = str(tmp_path / "test_meta.json")
    index = FaissSimilarityIndex(dim=4, index_path=idx_path, meta_path=meta_path)

    embs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.8, 0.6, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    metas = [
        {"id": "1", "country_code": "FR", "category": "landmark", "title": "Paris"},
        {"id": "2", "country_code": "IT", "category": "landmark", "title": "Rome"},
        {"id": "3", "country_code": "JP", "category": "street", "title": "Tokyo"},
    ]
    total = index.rebuild(embs, metas)
    assert total == 3

    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    hits = index.search(query, top_k=2)
    assert hits[0][0]["id"] == "1"
    assert hits[0][1] > 0.99

    filtered = index.search(query, top_k=2, country_code="IT")
    assert len(filtered) == 1
    assert filtered[0][0]["id"] == "2"

    reloaded = FaissSimilarityIndex(dim=4, index_path=idx_path, meta_path=meta_path)
    assert reloaded.load() is True
    assert reloaded.index.ntotal == 3
