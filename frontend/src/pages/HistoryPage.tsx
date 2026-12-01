import React, { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Eye, History, Search, Trash2 } from "lucide-react";
import { Badge, GlassCard, Skeleton } from "@/components/ui/Primitives";
import { api } from "@/lib/api";

export function HistoryPage({
  onOpenAnalysis,
}: {
  onOpenAnalysis: (analysisId: string) => void;
}) {
  const queryClient = useQueryClient();
  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState("");

  const { data: items, isLoading } = useQuery({
    queryKey: ["history", search, statusFilter],
    queryFn: () => api.listHistory(search, statusFilter),
  });

  const deleteMutation = useMutation({
    mutationFn: (id: string) => api.deleteAnalysis(id),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["history"] });
      queryClient.invalidateQueries({ queryKey: ["monitoring"] });
    },
  });

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <Badge variant="cyan">
            <History className="w-3 h-3" />
            Module 06 • Analysis History
          </Badge>
          <h1 className="mt-2 text-2xl font-display font-bold text-slate-50">
            Analysis Audit &amp; Retention Log
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Search, inspect, or permanently delete uploaded analysis records and associated files.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search region or filename..."
              className="pl-8 pr-3 py-2 rounded-xl bg-slate-900 border border-slate-700 text-xs text-slate-100 placeholder-slate-500 w-56"
            />
          </div>
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            aria-label="Filter by status"
            className="px-3 py-2 rounded-xl bg-slate-900 border border-slate-700 text-xs text-slate-200"
          >
            <option value="">All Statuses</option>
            <option value="completed">Completed</option>
            <option value="failed">Failed</option>
          </select>
        </div>
      </div>

      <GlassCard>
        {isLoading ? (
          <div className="space-y-3">
            {[...Array(4)].map((_, i) => (
              <Skeleton key={i} className="h-14" />
            ))}
          </div>
        ) : !items?.length ? (
          <p className="text-sm text-slate-400 text-center py-10">
            No matching analysis records found.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400 uppercase tracking-wider">
                  <th className="py-3 px-3">Location Estimate</th>
                  <th className="py-3 px-3">Filename</th>
                  <th className="py-3 px-3">Confidence</th>
                  <th className="py-3 px-3">Model</th>
                  <th className="py-3 px-3">Status</th>
                  <th className="py-3 px-3">Timestamp</th>
                  <th className="py-3 px-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {items.map((item) => (
                  <tr key={item.analysis_id} className="hover:bg-slate-800/30">
                    <td className="py-3 px-3 font-medium text-slate-100">
                      {item.summary_label}
                    </td>
                    <td className="py-3 px-3 font-mono text-slate-400">
                      {item.filename}
                    </td>
                    <td className="py-3 px-3 font-mono text-cyan-300">
                      {item.confidence_score != null
                        ? `${(item.confidence_score * 100).toFixed(1)}%`
                        : "—"}
                    </td>
                    <td className="py-3 px-3 font-mono text-slate-400">
                      {item.model_version_tag}
                    </td>
                    <td className="py-3 px-3">
                      <Badge variant={item.status === "completed" ? "emerald" : "rose"}>
                        {item.status}
                      </Badge>
                    </td>
                    <td className="py-3 px-3 text-slate-400">
                      {new Date(item.created_at).toLocaleString()}
                    </td>
                    <td className="py-3 px-3 text-right">
                      <div className="inline-flex items-center gap-2">
                        <button
                          onClick={() => onOpenAnalysis(item.analysis_id)}
                          className="p-1.5 rounded-lg bg-slate-800 hover:bg-cyan-500/20 text-cyan-300"
                          title="Inspect analysis"
                        >
                          <Eye className="w-3.5 h-3.5" />
                        </button>
                        <button
                          onClick={() => deleteMutation.mutate(item.analysis_id)}
                          disabled={deleteMutation.isPending}
                          className="p-1.5 rounded-lg bg-slate-800 hover:bg-rose-500/20 text-rose-400"
                          title="Delete analysis &amp; image"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </GlassCard>
    </div>
  );
}
