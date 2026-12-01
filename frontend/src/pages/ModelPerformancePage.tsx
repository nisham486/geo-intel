import React, { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { BarChart3, Loader2, Play } from "lucide-react";
import {
  Bar,
  BarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Badge, GlassCard, Skeleton } from "@/components/ui/Primitives";
import { api } from "@/lib/api";

export function ModelPerformancePage() {
  const queryClient = useQueryClient();
  const [evalError, setEvalError] = useState<string | null>(null);

  const { data: models, isLoading } = useQuery({
    queryKey: ["models"],
    queryFn: api.listModels,
  });

  const evalMutation = useMutation({
    mutationFn: api.evaluateModel,
    onSuccess: () => {
      setEvalError(null);
      queryClient.invalidateQueries({ queryKey: ["models"] });
      queryClient.invalidateQueries({ queryKey: ["modelMetrics"] });
      queryClient.invalidateQueries({ queryKey: ["monitoring"] });
    },
    onError: (err: Error) => {
      setEvalError(err.message);
    },
  });

  const active = models?.find((m) => m.is_active) ?? models?.[0];
  const cmLabels = active?.confusion_matrix_json?.labels ?? [];
  const cmMatrix = active?.confusion_matrix_json?.matrix ?? [];

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <Badge variant="purple">
            <BarChart3 className="w-3 h-3" />
            Module 08 • Model Performance Center
          </Badge>
          <h1 className="mt-2 text-2xl font-display font-bold text-slate-50">
            Measured Geolocation Evaluation Metrics
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Evaluated on spatially-isolated train/test splits (≥25 km separation, deduplicated by SHA-256 &amp; perceptual hash).
          </p>
        </div>

        <button
          onClick={() => evalMutation.mutate()}
          disabled={evalMutation.isPending}
          className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-gradient-to-r from-violet-600 to-cyan-500 text-white text-xs font-medium disabled:opacity-50"
        >
          {evalMutation.isPending ? (
            <Loader2 className="w-4 h-4 animate-spin" />
          ) : (
            <Play className="w-4 h-4" />
          )}
          Run Spatial Train &amp; Evaluate
        </button>
      </div>

      {evalError && (
        <div className="p-3.5 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs">
          {evalError}
        </div>
      )}

      {isLoading ? (
        <Skeleton className="h-64" />
      ) : !active ? (
        <GlassCard className="text-center py-10">
          <p className="text-sm text-slate-400">
            No model evaluation has been recorded yet. Click <strong>Run Spatial Train &amp; Evaluate</strong> above.
          </p>
        </GlassCard>
      ) : (
        <>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <GlassCard>
              <p className="text-xs text-slate-400">Country Top-1 Accuracy</p>
              <p className="text-2xl font-display font-bold text-cyan-300 mt-1">
                {(active.country_accuracy * 100).toFixed(1)}%
              </p>
            </GlassCard>
            <GlassCard>
              <p className="text-xs text-slate-400">Top-5 Accuracy</p>
              <p className="text-2xl font-display font-bold text-violet-300 mt-1">
                {(active.top5_accuracy * 100).toFixed(1)}%
              </p>
            </GlassCard>
            <GlassCard>
              <p className="text-xs text-slate-400">Median Haversine Error</p>
              <p className="text-2xl font-display font-bold text-emerald-300 mt-1">
                {active.median_distance_error_km} km
              </p>
            </GlassCard>
            <GlassCard>
              <p className="text-xs text-slate-400">Mean Haversine Error</p>
              <p className="text-2xl font-display font-bold text-amber-300 mt-1">
                {active.mean_distance_error_km} km
              </p>
            </GlassCard>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <GlassCard className="space-y-4">
              <h2 className="text-base font-display font-semibold text-slate-100">
                Distance Threshold Accuracy
              </h2>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={[
                      { threshold: "≤ 10 km", pct: active.within_10km_pct },
                      { threshold: "≤ 50 km", pct: active.within_50km_pct },
                      { threshold: "≤ 100 km", pct: active.within_100km_pct },
                    ]}
                  >
                    <XAxis dataKey="threshold" stroke="#94a3b8" fontSize={12} />
                    <YAxis stroke="#64748b" fontSize={11} domain={[0, 100]} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0f172a",
                        borderColor: "#1e293b",
                        borderRadius: "0.75rem",
                      }}
                    />
                    <Bar dataKey="pct" fill="#8b5cf6" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <p className="text-xs text-slate-400">{active.notes}</p>
            </GlassCard>

            <GlassCard className="space-y-4">
              <h2 className="text-base font-display font-semibold text-slate-100">
                Confusion Matrix (Held-Out Spatial Test Split)
              </h2>
              {cmLabels.length > 0 ? (
                <div className="overflow-x-auto">
                  <table className="text-[11px] font-mono border-collapse w-full">
                    <thead>
                      <tr>
                        <th className="p-1.5 text-left text-slate-500">True \ Pred</th>
                        {cmLabels.map((lbl) => (
                          <th key={lbl} className="p-1.5 text-center text-slate-300">
                            {lbl.slice(0, 6)}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {cmMatrix.map((row, rIdx) => (
                        <tr key={cmLabels[rIdx]}>
                          <td className="p-1.5 text-slate-300 font-medium">
                            {cmLabels[rIdx]}
                          </td>
                          {row.map((val, cIdx) => (
                            <td
                              key={cIdx}
                              className={`p-1.5 text-center rounded ${
                                rIdx === cIdx && val > 0
                                  ? "bg-cyan-500/25 text-cyan-200 font-bold"
                                  : val > 0
                                  ? "bg-rose-500/20 text-rose-200"
                                  : "text-slate-600"
                              }`}
                            >
                              {val}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p className="text-xs text-slate-400">No confusion matrix data.</p>
              )}
            </GlassCard>
          </div>
        </>
      )}
    </div>
  );
}
