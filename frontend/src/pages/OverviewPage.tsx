import React from "react";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  CheckCircle2,
  Clock,
  Globe2,
  ScanSearch,
  Sparkles,
} from "lucide-react";
import {
  Bar,
  BarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { GeoMap } from "@/components/GeoMap";
import { Badge, GlassCard, Skeleton, StatCard } from "@/components/ui/Primitives";
import { api } from "@/lib/api";
import type { NavModule } from "@/types/geointel";

export function OverviewPage({
  onNavigate,
  onSelectAnalysis,
}: {
  onNavigate: (m: NavModule) => void;
  onSelectAnalysis: (analysisId: string) => void;
}) {
  const { data: metrics, isLoading } = useQuery({
    queryKey: ["monitoring"],
    queryFn: api.monitoring,
  });
  const { data: modelData } = useQuery({
    queryKey: ["modelMetrics"],
    queryFn: api.getModelMetrics,
  });
  const { data: geoRegions } = useQuery({
    queryKey: ["geoRegions"],
    queryFn: api.getGeolocationRegions,
  });

  const activeModel = modelData?.active_model;

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <Badge variant="cyan">
            <Sparkles className="w-3 h-3" />
            AI Visual Geolocation Command
          </Badge>
          <h1 className="mt-2 text-2xl md:text-3xl font-display font-bold tracking-tight text-slate-50">
            Geospatial Intelligence Overview
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Real-time telemetry from PyTorch visual inference, FAISS similarity search, and authorized geospatial datasets.
          </p>
        </div>
        <button
          onClick={() => onNavigate("analysis")}
          className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-violet-600 hover:from-cyan-400 hover:to-violet-500 text-white font-medium text-sm shadow-lg shadow-cyan-500/20 transition-all"
        >
          <ScanSearch className="w-4 h-4" />
          New Image Analysis
        </button>
      </div>

      {isLoading ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
          {[...Array(4)].map((_, i) => (
            <Skeleton key={i} className="h-28" />
          ))}
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
          <StatCard
            label="Images Analyzed"
            value={metrics?.total_analyses ?? 0}
            subtext={`${metrics?.successful_analyses ?? 0} successful • ${metrics?.failed_analyses ?? 0} failed`}
            icon={<ScanSearch className="w-5 h-5" />}
            accent="cyan"
          />
          <StatCard
            label="Countries Represented"
            value={metrics?.countries_represented ?? 0}
            subtext={`${metrics?.total_reference_records ?? 0} indexed reference images`}
            icon={<Globe2 className="w-5 h-5" />}
            accent="emerald"
          />
          <StatCard
            label="Avg Inference Latency"
            value={`${metrics?.avg_inference_duration_ms ?? 0} ms`}
            subtext="End-to-end embedding + FAISS search"
            icon={<Clock className="w-5 h-5" />}
            accent="purple"
          />
          <StatCard
            label="Active Model"
            value={metrics?.active_model_version ?? "v1.0.0"}
            subtext={
              activeModel
                ? `Top-1: ${(activeModel.top1_accuracy * 100).toFixed(1)}% • Median Err: ${activeModel.median_distance_error_km} km`
                : "Run evaluation in Model Performance"
            }
            icon={<CheckCircle2 className="w-5 h-5" />}
            accent="amber"
          />
        </div>
      )}

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <GlassCard className="xl:col-span-2 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-base font-display font-semibold text-slate-100">
                Global Reference Dataset Coverage
              </h2>
              <p className="text-xs text-slate-400">
                Authorized geotagged landmarks & street-level records indexed in FAISS
              </p>
            </div>
            <button
              onClick={() => onNavigate("map")}
              className="text-xs font-medium text-cyan-400 hover:text-cyan-300"
            >
              Open Full Map →
            </button>
          </div>
          <GeoMap
            regionPoints={geoRegions?.regions ?? []}
            heightClass="h-[340px]"
          />
        </GlassCard>

        <GlassCard className="space-y-4">
          <h2 className="text-base font-display font-semibold text-slate-100">
            Geographic Distribution
          </h2>
          <p className="text-xs text-slate-400">
            Reference images per country in active index
          </p>
          <div className="h-[300px] w-full">
            {metrics?.country_distribution?.length ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={metrics.country_distribution}
                  layout="vertical"
                  margin={{ top: 4, right: 16, left: 10, bottom: 4 }}
                >
                  <XAxis type="number" stroke="#64748b" fontSize={11} />
                  <YAxis
                    type="category"
                    dataKey="country"
                    stroke="#94a3b8"
                    fontSize={11}
                    width={95}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0f172a",
                      borderColor: "#1e293b",
                      borderRadius: "0.75rem",
                      fontSize: "12px",
                    }}
                  />
                  <Bar dataKey="count" fill="#06b6d4" radius={[0, 6, 6, 0]} />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-500">
                No dataset records ingested yet.
              </div>
            )}
          </div>
        </GlassCard>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <GlassCard className="space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-display font-semibold text-slate-100 flex items-center gap-2">
              <Activity className="w-4 h-4 text-cyan-400" />
              Recent Analysis Activity
            </h2>
            <button
              onClick={() => onNavigate("history")}
              className="text-xs font-medium text-cyan-400 hover:text-cyan-300"
            >
              View All →
            </button>
          </div>
          {metrics?.recent_analyses?.length ? (
            <div className="divide-y divide-slate-800/70">
              {metrics.recent_analyses.map((item) => (
                <button
                  key={item.analysis_id}
                  onClick={() => {
                    onSelectAnalysis(item.analysis_id);
                    onNavigate("analysis");
                  }}
                  className="w-full py-3 flex items-center justify-between text-left hover:bg-slate-800/30 px-2 rounded-lg transition-colors"
                >
                  <div>
                    <p className="text-sm font-medium text-slate-200">
                      {item.summary_label}
                    </p>
                    <p className="text-xs text-slate-400 font-mono">
                      {item.filename} • {item.model_version_tag}
                    </p>
                  </div>
                  <div className="text-right">
                    <Badge variant="cyan">
                      {((item.confidence_score ?? 0) * 100).toFixed(1)}%
                    </Badge>
                    <p className="text-[11px] text-slate-500 mt-1">
                      ±{item.uncertainty_radius_km ?? "?"} km
                    </p>
                  </div>
                </button>
              ))}
            </div>
          ) : (
            <p className="text-sm text-slate-400 py-6 text-center">
              No analyses recorded yet. Upload a photograph in Image Analysis to begin.
            </p>
          )}
        </GlassCard>

        <GlassCard className="space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-display font-semibold text-slate-100">
              Model Evaluation Summary
            </h2>
            <button
              onClick={() => onNavigate("performance")}
              className="text-xs font-medium text-violet-400 hover:text-violet-300"
            >
              Detailed Metrics →
            </button>
          </div>
          {activeModel ? (
            <div className="grid grid-cols-2 gap-3">
              <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800">
                <p className="text-xs text-slate-400">Country Accuracy</p>
                <p className="text-xl font-display font-bold text-cyan-300 mt-1">
                  {(activeModel.country_accuracy * 100).toFixed(1)}%
                </p>
              </div>
              <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800">
                <p className="text-xs text-slate-400">Top-5 Accuracy</p>
                <p className="text-xl font-display font-bold text-violet-300 mt-1">
                  {(activeModel.top5_accuracy * 100).toFixed(1)}%
                </p>
              </div>
              <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800">
                <p className="text-xs text-slate-400">Median Distance Error</p>
                <p className="text-xl font-display font-bold text-emerald-300 mt-1">
                  {activeModel.median_distance_error_km} km
                </p>
              </div>
              <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800">
                <p className="text-xs text-slate-400">Within 50 km</p>
                <p className="text-xl font-display font-bold text-amber-300 mt-1">
                  {activeModel.within_50km_pct}%
                </p>
              </div>
              <p className="col-span-2 text-xs text-slate-400 mt-1">
                {activeModel.notes}
              </p>
            </div>
          ) : (
            <p className="text-sm text-slate-400 py-6 text-center">
              No model evaluation recorded yet. Visit Model Performance to run a spatial evaluation.
            </p>
          )}
        </GlassCard>
      </div>
    </div>
  );
}
