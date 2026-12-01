import React, { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Database, DownloadCloud, ExternalLink, Loader2 } from "lucide-react";
import { Badge, GlassCard, Skeleton } from "@/components/ui/Primitives";
import { api, assetUrl } from "@/lib/api";

export function DatasetCenterPage() {
  const queryClient = useQueryClient();
  const [selectedSlug, setSelectedSlug] = useState("wikimedia-commons");
  const [perAnchor, setPerAnchor] = useState(2);
  const [ingestMsg, setIngestMsg] = useState<string | null>(null);

  const { data: datasets, isLoading } = useQuery({
    queryKey: ["datasets"],
    queryFn: api.listDatasets,
  });

  const { data: detail } = useQuery({
    queryKey: ["datasetDetail", selectedSlug],
    queryFn: () => api.getDatasetDetail(selectedSlug),
  });

  const ingestMutation = useMutation({
    mutationFn: () =>
      api.ingestDataset({
        source_slug: "wikimedia-commons",
        per_anchor_limit: perAnchor,
      }),
    onSuccess: (res) => {
      setIngestMsg(
        `Synced ${res.ingested} new geotagged images (${res.skipped_duplicates} duplicates skipped, ${res.total_records} total).`
      );
      queryClient.invalidateQueries({ queryKey: ["datasets"] });
      queryClient.invalidateQueries({ queryKey: ["datasetDetail"] });
      queryClient.invalidateQueries({ queryKey: ["monitoring"] });
      queryClient.invalidateQueries({ queryKey: ["health"] });
    },
    onError: (err: Error) => {
      setIngestMsg(`Ingestion error: ${err.message}`);
    },
  });

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <Badge variant="emerald">
            <Database className="w-3 h-3" />
            Module 07 • Dataset Center
          </Badge>
          <h1 className="mt-2 text-2xl font-display font-bold text-slate-50">
            Authorized Geospatial Datasets
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Manage open-licensed visual geolocation corpora with full attribution, quality scoring, and deduplication.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <select
            value={perAnchor}
            onChange={(e) => setPerAnchor(Number(e.target.value))}
            aria-label="Images per anchor"
            className="px-3 py-2 rounded-xl bg-slate-900 border border-slate-700 text-xs text-slate-200"
          >
            <option value={1}>1 img / anchor</option>
            <option value={2}>2 imgs / anchor</option>
            <option value={3}>3 imgs / anchor</option>
          </select>
          <button
            onClick={() => ingestMutation.mutate()}
            disabled={ingestMutation.isPending}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-gradient-to-r from-cyan-500 to-violet-600 text-white text-xs font-medium disabled:opacity-50"
          >
            {ingestMutation.isPending ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <DownloadCloud className="w-4 h-4" />
            )}
            Ingest Wikimedia Commons
          </button>
        </div>
      </div>

      {ingestMsg && (
        <div className="p-3.5 rounded-xl bg-cyan-500/10 border border-cyan-500/30 text-cyan-200 text-xs">
          {ingestMsg}
        </div>
      )}

      {isLoading ? (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {[...Array(3)].map((_, i) => (
            <Skeleton key={i} className="h-44" />
          ))}
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {datasets?.map((ds) => (
            <button
              key={ds.id}
              onClick={() => setSelectedSlug(ds.slug)}
              className={`text-left glass-card rounded-2xl p-5 space-y-3 ${
                selectedSlug === ds.slug ? "ring-2 ring-cyan-400" : ""
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <Badge variant={ds.status === "active" ? "emerald" : "amber"}>
                  {ds.status}
                </Badge>
                <span className="text-[11px] font-mono text-slate-400">
                  {ds.source_type}
                </span>
              </div>
              <div>
                <h2 className="text-base font-display font-semibold text-slate-100">
                  {ds.name}
                </h2>
                <p className="text-xs text-slate-400 mt-1 line-clamp-2">
                  {ds.attribution_text}
                </p>
              </div>
              <div className="grid grid-cols-3 gap-2 pt-2 border-t border-slate-800 text-xs">
                <div>
                  <p className="text-slate-500">Records</p>
                  <p className="font-mono font-semibold text-slate-200">{ds.record_count}</p>
                </div>
                <div>
                  <p className="text-slate-500">Countries</p>
                  <p className="font-mono font-semibold text-slate-200">{ds.countries_count}</p>
                </div>
                <div>
                  <p className="text-slate-500">Quality</p>
                  <p className="font-mono font-semibold text-cyan-300">
                    {(ds.quality_avg * 100).toFixed(0)}%
                  </p>
                </div>
              </div>
              <p className="text-[11px] text-slate-500 flex items-center gap-1">
                License: {ds.license_name}
                <ExternalLink className="w-3 h-3" />
              </p>
            </button>
          ))}
        </div>
      )}

      {detail && (
        <GlassCard className="space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-display font-semibold text-slate-100">
              Indexed Records — {detail.dataset.name}
            </h2>
            <span className="text-xs text-slate-400">
              Showing {detail.records.length} records
            </span>
          </div>
          {detail.records.length === 0 ? (
            <p className="text-xs text-slate-400 py-6 text-center">
              No records ingested for this connector yet.
            </p>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              {detail.records.map((rec) => (
                <div
                  key={rec.id}
                  className="rounded-xl overflow-hidden bg-slate-900/70 border border-slate-800"
                >
                  {rec.image_url && (
                    <img
                      src={assetUrl(rec.image_url)}
                      alt={rec.title}
                      className="w-full h-32 object-cover"
                    />
                  )}
                  <div className="p-3 space-y-1">
                    <p className="text-xs font-semibold text-slate-200 truncate">
                      {rec.title}
                    </p>
                    <p className="text-[11px] text-slate-400">
                      {rec.city_name ? `${rec.city_name}, ` : ""}
                      {rec.country_name}
                    </p>
                    <p className="text-[10px] font-mono text-slate-500">
                      {rec.latitude.toFixed(3)}°, {rec.longitude.toFixed(3)}° • {rec.license_name}
                    </p>
                  </div>
                </div>
              ))}
            </div>
          )}
        </GlassCard>
      )}
    </div>
  );
}
