from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app_name: str
    database_connected: bool
    database_dialect: str
    ml_backbone: str
    faiss_indexed_vectors: int
    timestamp: datetime


class UploadResponse(BaseModel):
    image_id: str
    filename: str
    width: int
    height: int
    file_size_bytes: int
    quality_score: float
    exif_stripped: bool
    sha256_hash: str
    phash: Optional[str] = None
    safe_metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class PredictRequest(BaseModel):
    image_id: str
    top_k_similar: int = Field(default=6, ge=1, le=20)
    country_filter: Optional[str] = None


class AlternativePrediction(BaseModel):
    country: str
    country_code: str
    region: str
    confidence: float
    latitude: Optional[float] = None
    longitude: Optional[float] = None


class SimilarityMatchOut(BaseModel):
    reference_record_id: str
    rank: int
    similarity_score: float
    distance_to_prediction_km: Optional[float] = None
    title: Optional[str] = None
    country_name: Optional[str] = None
    country_code: Optional[str] = None
    region_name: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    image_url: Optional[str] = None
    local_path: Optional[str] = None
    dataset_name: Optional[str] = None
    license_name: Optional[str] = None
    attribution: Optional[str] = None


class AnalysisResultResponse(BaseModel):
    analysis_id: str
    image_id: str
    job_id: Optional[str] = None
    status: str
    image_url: str
    predicted_country: str
    predicted_country_code: str
    predicted_region: str
    estimated_latitude: Optional[float] = None
    estimated_longitude: Optional[float] = None
    uncertainty_radius_km: float
    confidence_score: float
    prediction_granularity: str
    alternative_predictions: List[AlternativePrediction] = Field(default_factory=list)
    visual_features: Dict[str, Any] = Field(default_factory=dict)
    reasoning: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    similarity_matches: List[SimilarityMatchOut] = Field(default_factory=list)
    uncertainty_geojson: Optional[Dict[str, Any]] = None
    inference_duration_ms: float
    model_version_tag: str
    created_at: datetime


class SimilaritySearchRequest(BaseModel):
    image_id: str
    top_k: int = Field(default=8, ge=1, le=25)
    country_code: Optional[str] = None
    category: Optional[str] = None


class DatasetSourceOut(BaseModel):
    id: str
    name: str
    slug: str
    source_type: str
    base_url: str
    license_name: str
    license_url: Optional[str] = None
    attribution_text: str
    status: str
    record_count: int
    countries_count: int
    quality_avg: float
    last_synced_at: Optional[datetime] = None


class DatasetIngestRequest(BaseModel):
    source_slug: str = "wikimedia-commons"
    per_anchor_limit: int = Field(default=3, ge=1, le=10)
    custom_lat: Optional[float] = None
    custom_lon: Optional[float] = None
    custom_country_code: Optional[str] = None
    custom_country_name: Optional[str] = None
    custom_region_name: Optional[str] = None
    custom_city_name: Optional[str] = None


class ModelVersionOut(BaseModel):
    id: str
    name: str
    version_tag: str
    architecture: str
    backbone: str
    is_active: bool
    country_accuracy: float
    region_accuracy: float
    top1_accuracy: float
    top5_accuracy: float
    mean_distance_error_km: float
    median_distance_error_km: float
    within_10km_pct: float
    within_50km_pct: float
    within_100km_pct: float
    eval_dataset_size: int
    confusion_matrix_json: Dict[str, Any] = Field(default_factory=dict)
    per_country_metrics_json: List[Dict[str, Any]] = Field(default_factory=list)
    notes: Optional[str] = None
    created_at: datetime


class HistoryItemOut(BaseModel):
    analysis_id: str
    image_id: str
    filename: str
    status: str
    summary_label: str
    predicted_country: Optional[str] = None
    predicted_region: Optional[str] = None
    confidence_score: Optional[float] = None
    uncertainty_radius_km: Optional[float] = None
    model_version_tag: str
    inference_duration_ms: Optional[float] = None
    created_at: datetime


class MonitoringMetricsOut(BaseModel):
    total_analyses: int
    successful_analyses: int
    failed_analyses: int
    countries_represented: int
    total_reference_records: int
    avg_inference_duration_ms: float
    active_model_version: str
    country_distribution: List[Dict[str, Any]]
    recent_analyses: List[HistoryItemOut]
