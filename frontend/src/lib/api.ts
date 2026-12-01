import type {
  AnalysisResult,
  DatasetRecord,
  DatasetSource,
  HealthResponse,
  HistoryItem,
  ModelVersion,
  MonitoringMetrics,
  SimilarityMatch,
  UploadResponse,
} from "@/types/geointel";

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "";

export function assetUrl(path?: string | null): string {
  if (!path) return "";
  if (path.startsWith("http://") || path.startsWith("https://")) return path;
  return `${API_BASE_URL}${path}`;
}

async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`${API_BASE_URL}${url}`, init);
  if (!resp.ok) {
    let detail = `Request failed (${resp.status})`;
    try {
      const err = await resp.json();
      if (err?.detail) detail = err.detail;
    } catch {
      // ignore json parse error
    }
    throw new Error(detail);
  }
  return resp.json() as Promise<T>;
}

export const api = {
  health: () => apiFetch<HealthResponse>("/api/health"),
  monitoring: () => apiFetch<MonitoringMetrics>("/api/monitoring/metrics"),
  uploadImage: async (file: File): Promise<UploadResponse> => {
    const formData = new FormData();
    formData.append("file", file);
    return apiFetch<UploadResponse>("/api/analysis/upload", {
      method: "POST",
      body: formData,
    });
  },
  predictImage: (imageId: string, topKSimilar = 6) =>
    apiFetch<AnalysisResult>("/api/analysis/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_id: imageId, top_k_similar: topKSimilar }),
    }),
  getAnalysis: (analysisId: string) =>
    apiFetch<AnalysisResult>(`/api/analysis/${analysisId}`),
  deleteAnalysis: (analysisId: string) =>
    apiFetch<{ deleted: boolean; analysis_id: string }>(`/api/analysis/${analysisId}`, {
      method: "DELETE",
    }),
  searchSimilarity: (imageId: string, topK = 8, countryCode?: string) =>
    apiFetch<SimilarityMatch[]>("/api/similarity/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image_id: imageId,
        top_k: topK,
        country_code: countryCode || null,
      }),
    }),
  listHistory: (search = "", status = "") => {
    const params = new URLSearchParams();
    if (search) params.set("search", search);
    if (status) params.set("status", status);
    const qs = params.toString();
    return apiFetch<HistoryItem[]>(`/api/history${qs ? `?${qs}` : ""}`);
  },
  listDatasets: () => apiFetch<DatasetSource[]>("/api/datasets"),
  getDatasetDetail: (slugOrId: string) =>
    apiFetch<{ dataset: DatasetSource; records: DatasetRecord[] }>(`/api/datasets/${slugOrId}`),
  ingestDataset: (payload: {
    source_slug: string;
    per_anchor_limit: number;
    custom_lat?: number;
    custom_lon?: number;
    custom_country_code?: string;
    custom_country_name?: string;
    custom_region_name?: string;
    custom_city_name?: string;
  }) =>
    apiFetch<{ dataset: string; ingested: number; skipped_duplicates: number; failed: number; total_records: number }>(
      "/api/datasets/ingest",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }
    ),
  listModels: () => apiFetch<ModelVersion[]>("/api/models"),
  getModelMetrics: () => apiFetch<{ active_model: ModelVersion | null }>("/api/models/metrics"),
  evaluateModel: () =>
    apiFetch<ModelVersion>("/api/models/evaluate", {
      method: "POST",
    }),
  getGeolocationRegions: () =>
    apiFetch<{ regions: Array<{ country: string; country_code: string; record_count: number; latitude: number; longitude: number }> }>(
      "/api/geolocation/alternatives"
    ),
};
