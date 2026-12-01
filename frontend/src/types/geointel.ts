export type NavModule =
  | "overview"
  | "analysis"
  | "map"
  | "similarity"
  | "intelligence"
  | "history"
  | "datasets"
  | "performance"
  | "settings";

export interface HealthResponse {
  status: string;
  app_name: string;
  database_connected: boolean;
  database_dialect: string;
  ml_backbone: string;
  faiss_indexed_vectors: number;
  timestamp: string;
}

export interface UploadResponse {
  image_id: string;
  filename: string;
  width: number;
  height: number;
  file_size_bytes: number;
  quality_score: number;
  exif_stripped: boolean;
  sha256_hash: string;
  phash?: string | null;
  safe_metadata: Record<string, unknown>;
  created_at: string;
}

export interface AlternativePrediction {
  country: string;
  country_code: string;
  region: string;
  confidence: number;
  latitude?: number | null;
  longitude?: number | null;
}

export interface SimilarityMatch {
  reference_record_id: string;
  rank: number;
  similarity_score: number;
  distance_to_prediction_km?: number | null;
  title?: string | null;
  country_name?: string | null;
  country_code?: string | null;
  region_name?: string | null;
  latitude?: number | null;
  longitude?: number | null;
  image_url?: string | null;
  local_path?: string | null;
  dataset_name?: string | null;
  license_name?: string | null;
  attribution?: string | null;
}

export interface SemanticClue {
  clue_key: string;
  description: string;
  cosine_similarity: number;
  relative_weight: number;
  source: string;
}

export interface VisualFeatures {
  sharpness_laplacian?: number;
  brightness?: number;
  contrast?: number;
  quality_score?: number;
  edge_density?: number;
  vegetation_ratio?: number;
  sky_water_ratio?: number;
  warm_arid_ratio?: number;
  neutral_built_ratio?: number;
  dominant_colors?: string[];
  semantic_clues?: SemanticClue[];
  backbone?: string;
}

export interface AnalysisResult {
  analysis_id: string;
  image_id: string;
  job_id?: string | null;
  status: string;
  image_url: string;
  predicted_country: string;
  predicted_country_code: string;
  predicted_region: string;
  estimated_latitude?: number | null;
  estimated_longitude?: number | null;
  uncertainty_radius_km: number;
  confidence_score: number;
  prediction_granularity: "country" | "region" | "local_estimate" | string;
  alternative_predictions: AlternativePrediction[];
  visual_features: VisualFeatures;
  reasoning: string[];
  limitations: string[];
  similarity_matches: SimilarityMatch[];
  uncertainty_geojson?: GeoJSON.Feature | null;
  inference_duration_ms: number;
  model_version_tag: string;
  created_at: string;
}

export interface HistoryItem {
  analysis_id: string;
  image_id: string;
  filename: string;
  status: string;
  summary_label: string;
  predicted_country?: string | null;
  predicted_region?: string | null;
  confidence_score?: number | null;
  uncertainty_radius_km?: number | null;
  model_version_tag: string;
  inference_duration_ms?: number | null;
  created_at: string;
}

export interface MonitoringMetrics {
  total_analyses: number;
  successful_analyses: number;
  failed_analyses: number;
  countries_represented: number;
  total_reference_records: number;
  avg_inference_duration_ms: number;
  active_model_version: string;
  country_distribution: Array<{ country: string; country_code: string; count: number }>;
  recent_analyses: HistoryItem[];
}

export interface DatasetSource {
  id: string;
  name: string;
  slug: string;
  source_type: string;
  base_url: string;
  license_name: string;
  license_url?: string | null;
  attribution_text: string;
  status: string;
  record_count: number;
  countries_count: number;
  quality_avg: number;
  last_synced_at?: string | null;
}

export interface DatasetRecord {
  id: string;
  title: string;
  country_code: string;
  country_name: string;
  region_name: string;
  city_name?: string | null;
  latitude: number;
  longitude: number;
  quality_score: number;
  license_name: string;
  attribution: string;
  image_url?: string | null;
}

export interface ModelVersion {
  id: string;
  name: string;
  version_tag: string;
  architecture: string;
  backbone: string;
  is_active: boolean;
  country_accuracy: number;
  region_accuracy: number;
  top1_accuracy: number;
  top5_accuracy: number;
  mean_distance_error_km: number;
  median_distance_error_km: number;
  within_10km_pct: number;
  within_50km_pct: number;
  within_100km_pct: number;
  eval_dataset_size: number;
  confusion_matrix_json: { labels?: string[]; matrix?: number[][] };
  per_country_metrics_json: Array<{ country: string; support: number; accuracy: number }>;
  notes?: string | null;
  created_at: string;
}
