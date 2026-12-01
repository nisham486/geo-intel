from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from app.core.config import get_settings
from app.database.session import Base

settings = get_settings()

if settings.is_postgres:
    from geoalchemy2 import Geometry

    def point_column():
        return Column(Geometry("POINT", srid=4326), nullable=True)
else:
    def point_column():
        return Column(String(128), nullable=True)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_uuid() -> str:
    return str(uuid.uuid4())


class User(Base):
    __tablename__ = "users"

    id = Column(String(36), primary_key=True, default=new_uuid)
    username = Column(String(100), unique=True, nullable=False, index=True)
    email = Column(String(255), unique=True, nullable=True)
    role = Column(String(32), default="researcher", nullable=False)
    api_key_hash = Column(String(128), nullable=True)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    uploaded_images = relationship("UploadedImage", back_populates="user")
    history_records = relationship("AnalysisHistory", back_populates="user")


class DatasetSource(Base):
    __tablename__ = "dataset_sources"

    id = Column(String(36), primary_key=True, default=new_uuid)
    name = Column(String(150), unique=True, nullable=False)
    slug = Column(String(100), unique=True, nullable=False, index=True)
    source_type = Column(String(64), nullable=False)  # wikimedia_commons, mapillary, geonames, openstreetmap
    base_url = Column(String(500), nullable=False)
    license_name = Column(String(150), nullable=False)
    license_url = Column(String(500), nullable=True)
    attribution_text = Column(Text, nullable=False)
    status = Column(String(32), default="active", nullable=False)
    record_count = Column(Integer, default=0, nullable=False)
    countries_count = Column(Integer, default=0, nullable=False)
    quality_avg = Column(Float, default=0.0, nullable=False)
    last_synced_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    records = relationship("GeographicReferenceRecord", back_populates="dataset", cascade="all, delete-orphan")


class GeographicReferenceRecord(Base):
    __tablename__ = "geographic_reference_records"

    id = Column(String(36), primary_key=True, default=new_uuid)
    dataset_id = Column(String(36), ForeignKey("dataset_sources.id", ondelete="CASCADE"), nullable=False, index=True)
    external_id = Column(String(255), nullable=False)
    title = Column(String(500), nullable=False)
    image_url = Column(String(1000), nullable=True)
    local_path = Column(String(1000), nullable=True)
    sha256_hash = Column(String(64), nullable=True, index=True)
    phash = Column(String(64), nullable=True, index=True)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    geom = point_column()
    country_code = Column(String(8), nullable=False, index=True)
    country_name = Column(String(120), nullable=False, index=True)
    region_name = Column(String(150), nullable=False, index=True)
    city_name = Column(String(150), nullable=True)
    category = Column(String(64), default="landmark", nullable=False)
    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)
    quality_score = Column(Float, default=0.0, nullable=False)
    license_name = Column(String(150), nullable=False)
    attribution = Column(Text, nullable=False)
    metadata_json = Column(JSON, default=dict, nullable=False)
    embedding_index_id = Column(Integer, nullable=True, index=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    dataset = relationship("DatasetSource", back_populates="records")
    similarity_matches = relationship("SimilarityMatch", back_populates="reference_record")

    __table_args__ = (
        Index("ix_ref_lat_lon", "latitude", "longitude"),
        Index("ix_ref_dataset_external", "dataset_id", "external_id", unique=True),
    )


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id = Column(String(36), primary_key=True, default=new_uuid)
    name = Column(String(150), nullable=False)
    version_tag = Column(String(64), unique=True, nullable=False, index=True)
    architecture = Column(String(200), nullable=False)
    backbone = Column(String(100), nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    country_accuracy = Column(Float, default=0.0, nullable=False)
    region_accuracy = Column(Float, default=0.0, nullable=False)
    top1_accuracy = Column(Float, default=0.0, nullable=False)
    top5_accuracy = Column(Float, default=0.0, nullable=False)
    mean_distance_error_km = Column(Float, default=0.0, nullable=False)
    median_distance_error_km = Column(Float, default=0.0, nullable=False)
    within_10km_pct = Column(Float, default=0.0, nullable=False)
    within_50km_pct = Column(Float, default=0.0, nullable=False)
    within_100km_pct = Column(Float, default=0.0, nullable=False)
    eval_dataset_size = Column(Integer, default=0, nullable=False)
    confusion_matrix_json = Column(JSON, default=dict, nullable=False)
    per_country_metrics_json = Column(JSON, default=list, nullable=False)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    predictions = relationship("PredictionResult", back_populates="model_version")


class UploadedImage(Base):
    __tablename__ = "uploaded_images"

    id = Column(String(36), primary_key=True, default=new_uuid)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    original_filename = Column(String(255), nullable=False)
    stored_path = Column(String(1000), nullable=False)
    content_type = Column(String(100), nullable=False)
    file_size_bytes = Column(Integer, nullable=False)
    sha256_hash = Column(String(64), nullable=False, index=True)
    phash = Column(String(64), nullable=True)
    width = Column(Integer, nullable=False)
    height = Column(Integer, nullable=False)
    quality_score = Column(Float, nullable=False)
    exif_stripped = Column(Boolean, default=True, nullable=False)
    safe_metadata_json = Column(JSON, default=dict, nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=True)
    deleted_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    user = relationship("User", back_populates="uploaded_images")
    processing_jobs = relationship("ProcessingJob", back_populates="image", cascade="all, delete-orphan")
    predictions = relationship("PredictionResult", back_populates="image", cascade="all, delete-orphan")


class ProcessingJob(Base):
    __tablename__ = "processing_jobs"

    id = Column(String(36), primary_key=True, default=new_uuid)
    image_id = Column(String(36), ForeignKey("uploaded_images.id", ondelete="CASCADE"), nullable=False, index=True)
    celery_task_id = Column(String(128), nullable=True)
    status = Column(String(32), default="queued", nullable=False, index=True)
    progress_pct = Column(Integer, default=0, nullable=False)
    error_message = Column(Text, nullable=True)
    started_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    image = relationship("UploadedImage", back_populates="processing_jobs")


class PredictionResult(Base):
    __tablename__ = "prediction_results"

    id = Column(String(36), primary_key=True, default=new_uuid)
    image_id = Column(String(36), ForeignKey("uploaded_images.id", ondelete="CASCADE"), nullable=False, index=True)
    model_version_id = Column(String(36), ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True)
    predicted_country = Column(String(120), nullable=False)
    predicted_country_code = Column(String(8), nullable=False)
    predicted_region = Column(String(150), nullable=False)
    estimated_latitude = Column(Float, nullable=True)
    estimated_longitude = Column(Float, nullable=True)
    uncertainty_radius_km = Column(Float, nullable=False)
    confidence_score = Column(Float, nullable=False)
    prediction_granularity = Column(String(32), default="region", nullable=False)  # country, region, local_estimate
    alternative_predictions_json = Column(JSON, default=list, nullable=False)
    visual_features_json = Column(JSON, default=dict, nullable=False)
    reasoning_json = Column(JSON, default=list, nullable=False)
    limitations_json = Column(JSON, default=list, nullable=False)
    inference_duration_ms = Column(Float, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    image = relationship("UploadedImage", back_populates="predictions")
    model_version = relationship("ModelVersion", back_populates="predictions")
    similarity_matches = relationship("SimilarityMatch", back_populates="prediction", cascade="all, delete-orphan")


class SimilarityMatch(Base):
    __tablename__ = "similarity_matches"

    id = Column(String(36), primary_key=True, default=new_uuid)
    prediction_id = Column(String(36), ForeignKey("prediction_results.id", ondelete="CASCADE"), nullable=False, index=True)
    reference_record_id = Column(String(36), ForeignKey("geographic_reference_records.id", ondelete="CASCADE"), nullable=False, index=True)
    rank = Column(Integer, nullable=False)
    similarity_score = Column(Float, nullable=False)
    distance_to_prediction_km = Column(Float, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    prediction = relationship("PredictionResult", back_populates="similarity_matches")
    reference_record = relationship("GeographicReferenceRecord", back_populates="similarity_matches")


class AnalysisHistory(Base):
    __tablename__ = "analysis_history"

    id = Column(String(36), primary_key=True, default=new_uuid)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    image_id = Column(String(36), ForeignKey("uploaded_images.id", ondelete="CASCADE"), nullable=False, index=True)
    prediction_id = Column(String(36), ForeignKey("prediction_results.id", ondelete="SET NULL"), nullable=True)
    job_id = Column(String(36), ForeignKey("processing_jobs.id", ondelete="SET NULL"), nullable=True)
    status = Column(String(32), default="completed", nullable=False, index=True)
    summary_label = Column(String(255), nullable=False)
    model_version_tag = Column(String(64), nullable=False)
    is_deleted = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)

    user = relationship("User", back_populates="history_records")
