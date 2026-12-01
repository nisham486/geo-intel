import React from "react";
import { useQuery } from "@tanstack/react-query";
import { Globe2, MapPin, ScanSearch } from "lucide-react";
import { GeoMap } from "@/components/GeoMap";
import { Badge, GlassCard } from "@/components/ui/Primitives";
import { api } from "@/lib/api";
import type { AnalysisResult, NavModule } from "@/types/geointel";

export function GeolocationMapPage({
  currentAnalysis,
  onNavigate,
}: {
  currentAnalysis: AnalysisResult | null;
  onNavigate: (m: NavModule) => void;
}) {
  const { data: geoRegions } = useQuery({
    queryKey: ["geoRegions"],
    queryFn: api.getGeolocationRegions,
  });

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <Badge variant="cyan">
            <Globe2 className="w-3 h-3" />
            Module 03 • Geolocation Map
          </Badge>
          <h1 className="mt-2 text-2xl font-display font-bold text-slate-50">
            Interactive Spatial Intelligence Map
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Visualizes estimated region centroids, geodesic uncertainty areas, alternative hypotheses, and dataset coverage.
          </p>
        </div>
        {!currentAnalysis && (
          <button
            onClick={() => onNavigate("analysis")}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-300 border border-cyan-500/30 text-sm font-medium"
          >
            <ScanSearch className="w-4 h-4" />
            Analyze an Image
          </button>
        )}
      </div>

      <GlassCard className="space-y-4">
        <GeoMap
          centerLat={currentAnalysis?.estimated_latitude}
          centerLon={currentAnalysis?.estimated_longitude}
          uncertaintyGeojson={currentAnalysis?.uncertainty_geojson}
          uncertaintyRadiusKm={currentAnalysis?.uncertainty_radius_km}
          granularity={currentAnalysis?.prediction_granularity}
          primaryLabel={
            currentAnalysis
              ? `${currentAnalysis.predicted_region}, ${currentAnalysis.predicted_country}`
              : undefined
          }
          alternatives={currentAnalysis?.alternative_predictions ?? []}
          regionPoints={geoRegions?.regions ?? []}
          heightClass="h-[540px]"
        />

        <div className="flex flex-wrap items-center gap-6 text-xs text-slate-300 pt-1">
          <span className="flex items-center gap-2">
            <span className="w-3 h-3 rounded-full bg-cyan-400 border border-white" />
            Local Estimate Pin
          </span>
          <span className="flex items-center gap-2">
            <span className="w-3 h-3 rounded-full bg-violet-500 border border-violet-200" />
            Regional Estimate &amp; Uncertainty Area
          </span>
          <span className="flex items-center gap-2">
            <span className="w-3 h-3 rounded-full bg-amber-400 border border-white" />
            Alternative Region Candidates
          </span>
          <span className="flex items-center gap-2">
            <span className="w-3 h-3 rounded-full bg-emerald-400 border border-slate-900" />
            Indexed Dataset Regions
          </span>
        </div>
      </GlassCard>

      {currentAnalysis && (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <GlassCard>
            <p className="text-xs text-slate-400">Primary Region</p>
            <p className="text-lg font-display font-bold text-slate-50 mt-1 flex items-center gap-2">
              <MapPin className="w-4 h-4 text-cyan-400" />
              {currentAnalysis.predicted_region}, {currentAnalysis.predicted_country}
            </p>
          </GlassCard>
          <GlassCard>
            <p className="text-xs text-slate-400">Estimated Coordinates</p>
            <p className="text-lg font-mono font-semibold text-cyan-300 mt-1">
              {currentAnalysis.estimated_latitude != null
                ? `${currentAnalysis.estimated_latitude.toFixed(4)}°, ${currentAnalysis.estimated_longitude?.toFixed(4)}°`
                : "Regional only"}
            </p>
          </GlassCard>
          <GlassCard>
            <p className="text-xs text-slate-400">Uncertainty Radius</p>
            <p className="text-lg font-mono font-semibold text-violet-300 mt-1">
              ±{currentAnalysis.uncertainty_radius_km} km ({currentAnalysis.prediction_granularity})
            </p>
          </GlassCard>
        </div>
      )}
    </div>
  );
}
