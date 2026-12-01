import React, { useState } from "react";
import { AlertCircle, Images, MapPin, ScanSearch } from "lucide-react";
import { Badge, EmptyState, GlassCard } from "@/components/ui/Primitives";
import { api, assetUrl } from "@/lib/api";
import type { AnalysisResult, NavModule, SimilarityMatch } from "@/types/geointel";

export function SimilarityExplorerPage({
  currentAnalysis,
  onNavigate,
}: {
  currentAnalysis: AnalysisResult | null;
  onNavigate: (m: NavModule) => void;
}) {
  const [countryFilter, setCountryFilter] = useState("");
  const [filteredMatches, setFilteredMatches] = useState<SimilarityMatch[] | null>(null);
  const [selectedMatch, setSelectedMatch] = useState<SimilarityMatch | null>(null);
  const [loading, setLoading] = useState(false);

  if (!currentAnalysis) {
    return (
      <EmptyState
        icon={<Images className="w-7 h-7" />}
        title="No Active Image for Similarity Comparison"
        description="Analyze an image in the Image Analysis Lab first to explore visually similar reference photographs from FAISS."
        action={
          <button
            onClick={() => onNavigate("analysis")}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-violet-600 text-white text-sm font-medium"
          >
            <ScanSearch className="w-4 h-4" />
            Go to Image Analysis
          </button>
        }
      />
    );
  }

  const matches = filteredMatches ?? currentAnalysis.similarity_matches;
  const activeComparison = selectedMatch ?? matches[0] ?? null;

  const handleFilter = async (code: string) => {
    setCountryFilter(code);
    setLoading(true);
    try {
      const res = await api.searchSimilarity(
        currentAnalysis.image_id,
        8,
        code.trim() || undefined
      );
      setFilteredMatches(res);
      setSelectedMatch(res[0] ?? null);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <Badge variant="cyan">
            <Images className="w-3 h-3" />
            Module 04 • Visual Similarity Explorer
          </Badge>
          <h1 className="mt-2 text-2xl font-display font-bold text-slate-50">
            FAISS Visual Retrieval &amp; Side-by-Side Comparison
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Cosine similarity over L2-normalized embeddings. Similarity reflects visual appearance, not proof of identical capture location.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <input
            type="text"
            value={countryFilter}
            onChange={(e) => setCountryFilter(e.target.value.toUpperCase())}
            placeholder="Filter Country Code (e.g. FR)"
            maxLength={4}
            className="px-3 py-2 rounded-xl bg-slate-900 border border-slate-700 text-xs text-slate-100 placeholder-slate-500 w-48"
          />
          <button
            onClick={() => handleFilter(countryFilter)}
            disabled={loading}
            className="px-3.5 py-2 rounded-xl bg-cyan-500/20 hover:bg-cyan-500/30 text-cyan-300 border border-cyan-500/30 text-xs font-medium"
          >
            {loading ? "Searching..." : "Filter"}
          </button>
          {filteredMatches && (
            <button
              onClick={() => {
                setCountryFilter("");
                setFilteredMatches(null);
              }}
              className="px-3 py-2 rounded-xl bg-slate-800 text-slate-300 text-xs"
            >
              Reset
            </button>
          )}
        </div>
      </div>

      {/* Side-by-Side Comparison */}
      {activeComparison && (
        <GlassCard className="space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-display font-semibold text-slate-100">
              Side-by-Side Comparison (Rank #{activeComparison.rank})
            </h2>
            <Badge variant="emerald">
              Cosine Similarity: {(activeComparison.similarity_score * 100).toFixed(1)}%
            </Badge>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="space-y-2">
              <p className="text-xs font-mono uppercase text-cyan-400">Uploaded Query Image</p>
              <img
                src={assetUrl(currentAnalysis.image_url)}
                alt="Query"
                className="w-full h-64 object-cover rounded-xl border border-slate-800"
              />
              <p className="text-xs text-slate-400">
                Predicted: {currentAnalysis.predicted_region}, {currentAnalysis.predicted_country}
              </p>
            </div>
            <div className="space-y-2">
              <p className="text-xs font-mono uppercase text-violet-400">
                Reference Match — {activeComparison.dataset_name}
              </p>
              {activeComparison.image_url && (
                <img
                  src={assetUrl(activeComparison.image_url)}
                  alt={activeComparison.title || "Reference"}
                  className="w-full h-64 object-cover rounded-xl border border-slate-800"
                />
              )}
              <div className="text-xs text-slate-300 space-y-0.5">
                <p className="font-semibold">{activeComparison.title}</p>
                <p className="text-slate-400">
                  {activeComparison.region_name}, {activeComparison.country_name} ({activeComparison.latitude?.toFixed(4)}°, {activeComparison.longitude?.toFixed(4)}°)
                </p>
                <p className="text-[11px] text-slate-500">
                  License: {activeComparison.license_name} • {activeComparison.attribution}
                </p>
              </div>
            </div>
          </div>
          <div className="p-3 rounded-xl bg-amber-500/10 border border-amber-500/20 text-amber-200 text-xs flex items-center gap-2">
            <AlertCircle className="w-4 h-4 shrink-0" />
            Image similarity is not proof that two photographs were taken at the same place. Use regional context and uncertainty bounds.
          </div>
        </GlassCard>
      )}

      {/* Ranked Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
        {matches.map((m) => (
          <button
            key={m.reference_record_id}
            onClick={() => setSelectedMatch(m)}
            className={`text-left rounded-2xl overflow-hidden glass-card transition-all ${
              activeComparison?.reference_record_id === m.reference_record_id
                ? "ring-2 ring-cyan-400"
                : ""
            }`}
          >
            {m.image_url && (
              <img
                src={assetUrl(m.image_url)}
                alt={m.title || "Reference"}
                className="w-full h-40 object-cover"
              />
            )}
            <div className="p-4 space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-mono text-cyan-400">Rank #{m.rank}</span>
                <Badge variant="purple">{(m.similarity_score * 100).toFixed(1)}%</Badge>
              </div>
              <p className="text-sm font-semibold text-slate-100 truncate">{m.title}</p>
              <p className="text-xs text-slate-400 flex items-center gap-1">
                <MapPin className="w-3 h-3 text-slate-500" />
                {m.region_name}, {m.country_name}
              </p>
              <p className="text-[11px] text-slate-500 truncate">
                {m.dataset_name} • {m.license_name}
              </p>
            </div>
          </button>
        ))}
      </div>
    </div>
  );
}
