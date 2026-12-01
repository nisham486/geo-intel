import React from "react";
import { AlertTriangle, Brain, CheckCircle2, Eye, ScanSearch } from "lucide-react";
import { Badge, EmptyState, GlassCard } from "@/components/ui/Primitives";
import type { AnalysisResult, NavModule } from "@/types/geointel";

export function PredictionIntelligencePage({
  currentAnalysis,
  onNavigate,
}: {
  currentAnalysis: AnalysisResult | null;
  onNavigate: (m: NavModule) => void;
}) {
  if (!currentAnalysis) {
    return (
      <EmptyState
        icon={<Brain className="w-7 h-7" />}
        title="No Prediction Intelligence Available"
        description="Run an image analysis first to inspect extracted OpenCV visual features, CLIP semantic cues, and evidence-based geographic reasoning."
        action={
          <button
            onClick={() => onNavigate("analysis")}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-violet-600 text-white text-sm font-medium"
          >
            <ScanSearch className="w-4 h-4" />
            Analyze Image
          </button>
        }
      />
    );
  }

  const vf = currentAnalysis.visual_features;
  const clues = vf.semantic_clues ?? [];

  const cvMetrics = [
    { label: "Sharpness (Laplacian)", value: vf.sharpness_laplacian ?? "—" },
    { label: "Quality Score", value: vf.quality_score != null ? `${(vf.quality_score * 100).toFixed(0)}%` : "—" },
    { label: "Edge Density", value: vf.edge_density != null ? `${(vf.edge_density * 100).toFixed(1)}%` : "—" },
    { label: "Vegetation Ratio", value: vf.vegetation_ratio != null ? `${(vf.vegetation_ratio * 100).toFixed(1)}%` : "—" },
    { label: "Sky / Water Ratio", value: vf.sky_water_ratio != null ? `${(vf.sky_water_ratio * 100).toFixed(1)}%` : "—" },
    { label: "Warm / Arid Ratio", value: vf.warm_arid_ratio != null ? `${(vf.warm_arid_ratio * 100).toFixed(1)}%` : "—" },
  ];

  return (
    <div className="space-y-6">
      <div>
        <Badge variant="purple">
          <Brain className="w-3 h-3" />
          Module 05 • Prediction Intelligence
        </Badge>
        <h1 className="mt-2 text-2xl font-display font-bold text-slate-50">
          Model Explainability &amp; Evidence Breakdown
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          Every explanation below is derived directly from computed PyTorch/CLIP embeddings, OpenCV statistics, and FAISS retrieval outputs.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <GlassCard className="space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-display font-semibold text-slate-100 flex items-center gap-2">
              <Eye className="w-4 h-4 text-cyan-400" />
              Extracted Visual-Semantic Clues
            </h2>
            <span className="text-xs font-mono text-slate-400">{vf.backbone}</span>
          </div>
          <div className="space-y-3">
            {clues.map((c) => (
              <div key={c.clue_key} className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-slate-200 font-medium">{c.description}</span>
                  <span className="font-mono text-cyan-300">
                    sim {c.cosine_similarity.toFixed(3)}
                  </span>
                </div>
                <div className="h-2 rounded-full bg-slate-800 overflow-hidden">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-cyan-500 to-violet-500"
                    style={{ width: `${Math.min(100, Math.max(8, c.relative_weight * 100))}%` }}
                  />
                </div>
              </div>
            ))}
          </div>

          {vf.dominant_colors && vf.dominant_colors.length > 0 && (
            <div className="pt-2 border-t border-slate-800/70">
              <p className="text-xs text-slate-400 mb-2">Dominant Color Palette (K-Means)</p>
              <div className="flex items-center gap-3">
                {vf.dominant_colors.map((hex) => (
                  <div key={hex} className="flex items-center gap-2 px-2.5 py-1 rounded-lg bg-slate-900 border border-slate-800">
                    <span className="w-4 h-4 rounded-full border border-white/20" style={{ backgroundColor: hex }} />
                    <span className="text-xs font-mono text-slate-300">{hex}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </GlassCard>

        <GlassCard className="space-y-4">
          <h2 className="text-base font-display font-semibold text-slate-100">
            Objective Computer Vision Metrics
          </h2>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
            {cvMetrics.map((m) => (
              <div key={m.label} className="p-3 rounded-xl bg-slate-900/70 border border-slate-800">
                <p className="text-[11px] text-slate-400">{m.label}</p>
                <p className="text-base font-mono font-semibold text-slate-100 mt-1">{m.value}</p>
              </div>
            ))}
          </div>

          <div className="pt-2 space-y-2">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-cyan-300">
              Geographic Prediction Reasoning
            </h3>
            <ul className="space-y-1.5 text-xs text-slate-300">
              {currentAnalysis.reasoning.map((r, i) => (
                <li key={i} className="flex items-start gap-2">
                  <CheckCircle2 className="w-3.5 h-3.5 text-cyan-400 shrink-0 mt-0.5" />
                  <span>{r}</span>
                </li>
              ))}
            </ul>
          </div>
        </GlassCard>
      </div>

      <GlassCard className="space-y-3 border-amber-500/20">
        <h2 className="text-base font-display font-semibold text-amber-200 flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 text-amber-400" />
          Prediction Limitations &amp; Uncertainty Disclosure
        </h2>
        <ul className="space-y-1.5 text-xs text-slate-300">
          {currentAnalysis.limitations.map((lim, i) => (
            <li key={i}>• {lim}</li>
          ))}
        </ul>
      </GlassCard>
    </div>
  );
}
