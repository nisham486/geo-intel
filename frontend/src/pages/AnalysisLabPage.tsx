import React, { useCallback, useRef, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  CheckCircle2,
  Compass,
  ImagePlus,
  Loader2,
  ShieldCheck,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import { GeoMap } from "@/components/GeoMap";
import { Badge, GlassCard } from "@/components/ui/Primitives";
import { api, assetUrl } from "@/lib/api";
import type { AnalysisResult, NavModule, UploadResponse } from "@/types/geointel";

export function AnalysisLabPage({
  currentAnalysis,
  onAnalysisComplete,
  onNavigate,
}: {
  currentAnalysis: AnalysisResult | null;
  onAnalysisComplete: (res: AnalysisResult) => void;
  onNavigate: (m: NavModule) => void;
}) {
  const queryClient = useQueryClient();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [uploadedInfo, setUploadedInfo] = useState<UploadResponse | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [progressStage, setProgressStage] = useState<string | null>(null);

  const handleFileSelect = useCallback((file: File | undefined) => {
    if (!file) return;
    setErrorMsg(null);
    const allowed = ["image/jpeg", "image/png", "image/webp"];
    if (!allowed.includes(file.type)) {
      setErrorMsg("Unsupported format. Please upload a JPEG, PNG, or WEBP image.");
      return;
    }
    if (file.size > 15 * 1024 * 1024) {
      setErrorMsg("File exceeds 15 MB maximum upload size.");
      return;
    }
    setSelectedFile(file);
    setUploadedInfo(null);
    setPreviewUrl(URL.createObjectURL(file));
  }, []);

  const analyzeMutation = useMutation({
    mutationFn: async (file: File) => {
      setProgressStage("Validating image & stripping sensitive EXIF metadata...");
      const uploaded = await api.uploadImage(file);
      setUploadedInfo(uploaded);
      setProgressStage("Running PyTorch visual embedding & FAISS similarity search...");
      const result = await api.predictImage(uploaded.image_id, 6);
      setProgressStage(null);
      return result;
    },
    onSuccess: (res) => {
      onAnalysisComplete(res);
      queryClient.invalidateQueries({ queryKey: ["monitoring"] });
      queryClient.invalidateQueries({ queryKey: ["history"] });
    },
    onError: (err: Error) => {
      setProgressStage(null);
      setErrorMsg(err.message || "Analysis failed.");
    },
  });

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragActive(false);
    handleFileSelect(e.dataTransfer.files?.[0]);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <Badge variant="purple">
            <Sparkles className="w-3 h-3" />
            Module 02 • Image Analysis Lab
          </Badge>
          <h1 className="mt-2 text-2xl font-display font-bold text-slate-50">
            Visual Geolocation Inference
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Upload a landscape, street, or landmark photograph. EXIF/GPS tags are stripped automatically for privacy.
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs text-emerald-300 bg-emerald-500/10 border border-emerald-500/20 px-3 py-2 rounded-xl">
          <ShieldCheck className="w-4 h-4 shrink-0" />
          Privacy-first: EXIF stripped &amp; faces/individuals never identified
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        {/* Upload & Preview Column */}
        <GlassCard className="xl:col-span-5 space-y-5">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={onDrop}
            onClick={() => fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") fileInputRef.current?.click();
            }}
            aria-label="Upload photograph dropzone"
            className={`relative cursor-pointer rounded-2xl border-2 border-dashed p-6 text-center transition-all ${
              dragActive
                ? "border-cyan-400 bg-cyan-500/10"
                : "border-slate-700/80 hover:border-cyan-500/60 bg-slate-900/50"
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              className="hidden"
              onChange={(e) => handleFileSelect(e.target.files?.[0])}
            />
            {previewUrl ? (
              <div className="space-y-3">
                <img
                  src={previewUrl}
                  alt="Selected preview"
                  className="max-h-64 mx-auto rounded-xl object-contain border border-slate-800"
                />
                <p className="text-xs font-mono text-slate-300">
                  {selectedFile?.name} ({((selectedFile?.size ?? 0) / 1024).toFixed(1)} KB)
                </p>
              </div>
            ) : (
              <div className="py-8 flex flex-col items-center">
                <div className="p-3.5 rounded-2xl bg-cyan-500/10 border border-cyan-500/20 text-cyan-400 mb-3">
                  <UploadCloud className="w-7 h-7" />
                </div>
                <p className="text-sm font-medium text-slate-200">
                  Drag &amp; drop a photograph here, or click to browse
                </p>
                <p className="mt-1.5 text-xs text-slate-400">
                  Supported: JPEG, PNG, WEBP • Max 15 MB • Min 64×64 px
                </p>
              </div>
            )}
          </div>

          {errorMsg && (
            <div className="p-3.5 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{errorMsg}</span>
            </div>
          )}

          {progressStage && (
            <div className="p-3.5 rounded-xl bg-cyan-500/10 border border-cyan-500/30 text-cyan-200 text-xs flex items-center gap-2.5">
              <Loader2 className="w-4 h-4 animate-spin shrink-0" />
              <span>{progressStage}</span>
            </div>
          )}

          {uploadedInfo && (
            <div className="grid grid-cols-3 gap-2 text-center p-3 rounded-xl bg-slate-900/70 border border-slate-800 text-xs">
              <div>
                <p className="text-slate-500">Resolution</p>
                <p className="font-mono text-slate-200 mt-0.5">
                  {uploadedInfo.width}×{uploadedInfo.height}
                </p>
              </div>
              <div>
                <p className="text-slate-500">Quality Score</p>
                <p className="font-mono text-emerald-300 mt-0.5">
                  {(uploadedInfo.quality_score * 100).toFixed(0)}%
                </p>
              </div>
              <div>
                <p className="text-slate-500">EXIF Stripped</p>
                <p className="font-mono text-cyan-300 mt-0.5">
                  {uploadedInfo.exif_stripped ? "YES" : "NO"}
                </p>
              </div>
            </div>
          )}

          <div className="flex gap-3">
            <button
              disabled={!selectedFile || analyzeMutation.isPending}
              onClick={() => selectedFile && analyzeMutation.mutate(selectedFile)}
              className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-3 rounded-xl bg-gradient-to-r from-cyan-500 to-violet-600 hover:from-cyan-400 hover:to-violet-500 disabled:opacity-40 disabled:cursor-not-allowed text-white font-medium text-sm shadow-lg shadow-cyan-500/20 transition-all"
            >
              {analyzeMutation.isPending ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Analyzing...
                </>
              ) : (
                <>
                  <Compass className="w-4 h-4" />
                  Analyze Image
                </>
              )}
            </button>
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="px-4 py-3 rounded-xl bg-slate-800/80 hover:bg-slate-700/80 text-slate-200 text-sm font-medium border border-slate-700"
            >
              <ImagePlus className="w-4 h-4" />
            </button>
          </div>
        </GlassCard>

        {/* Prediction Results Column */}
        <GlassCard className="xl:col-span-7 space-y-5">
          {!currentAnalysis ? (
            <div className="h-full min-h-[380px] flex flex-col items-center justify-center text-center px-6">
              <Compass className="w-10 h-10 text-slate-600 mb-3" />
              <h3 className="text-base font-display font-semibold text-slate-200">
                Awaiting Image Analysis
              </h3>
              <p className="mt-1.5 text-sm text-slate-400 max-w-md">
                Upload a photograph and click <strong>Analyze Image</strong> to run PyTorch feature extraction, hierarchical region prediction, and FAISS similarity search.
              </p>
            </div>
          ) : (
            <div className="space-y-5">
              <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-800/80 pb-4">
                <div>
                  <div className="flex items-center gap-2">
                    <Badge
                      variant={
                        currentAnalysis.prediction_granularity === "local_estimate"
                          ? "cyan"
                          : "purple"
                      }
                    >
                      Granularity: {currentAnalysis.prediction_granularity}
                    </Badge>
                    <Badge variant="emerald">
                      Confidence: {(currentAnalysis.confidence_score * 100).toFixed(1)}%
                    </Badge>
                  </div>
                  <h2 className="mt-2 text-2xl font-display font-bold text-slate-50">
                    {currentAnalysis.predicted_region}, {currentAnalysis.predicted_country}
                  </h2>
                  <p className="text-xs font-mono text-slate-400 mt-1">
                    {currentAnalysis.estimated_latitude != null &&
                    currentAnalysis.estimated_longitude != null
                      ? `Estimated Center: ${currentAnalysis.estimated_latitude.toFixed(4)}°, ${currentAnalysis.estimated_longitude.toFixed(4)}° • Uncertainty: ±${currentAnalysis.uncertainty_radius_km} km`
                      : `Uncertainty: ±${currentAnalysis.uncertainty_radius_km} km (Regional estimate only)`}
                  </p>
                </div>
                <div className="text-right text-xs font-mono text-slate-400">
                  <p>{currentAnalysis.inference_duration_ms} ms</p>
                  <p>{currentAnalysis.model_version_tag}</p>
                </div>
              </div>

              <GeoMap
                centerLat={currentAnalysis.estimated_latitude}
                centerLon={currentAnalysis.estimated_longitude}
                uncertaintyGeojson={currentAnalysis.uncertainty_geojson}
                uncertaintyRadiusKm={currentAnalysis.uncertainty_radius_km}
                granularity={currentAnalysis.prediction_granularity}
                primaryLabel={`${currentAnalysis.predicted_region}, ${currentAnalysis.predicted_country}`}
                alternatives={currentAnalysis.alternative_predictions}
                heightClass="h-[260px]"
              />

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800 space-y-2">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-cyan-300">
                    Evidence &amp; Reasoning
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

                <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800 space-y-2">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-violet-300">
                    Alternative Regions
                  </h3>
                  <div className="space-y-2">
                    {currentAnalysis.alternative_predictions.map((alt, idx) => (
                      <div
                        key={idx}
                        className="flex items-center justify-between text-xs"
                      >
                        <span className="text-slate-300">
                          {alt.region}, {alt.country}
                        </span>
                        <span className="font-mono text-slate-400">
                          {(alt.confidence * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap gap-3 pt-1">
                <button
                  onClick={() => onNavigate("similarity")}
                  className="px-3.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-medium text-cyan-300 border border-slate-700"
                >
                  Inspect {currentAnalysis.similarity_matches.length} Similar References →
                </button>
                <button
                  onClick={() => onNavigate("intelligence")}
                  className="px-3.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-medium text-violet-300 border border-slate-700"
                >
                  Open Prediction Intelligence →
                </button>
              </div>
            </div>
          )}
        </GlassCard>
      </div>

      {/* Similar Reference Matches Strip */}
      {currentAnalysis && currentAnalysis.similarity_matches.length > 0 && (
        <GlassCard className="space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-base font-display font-semibold text-slate-100">
                Top Visually Similar Reference Images
              </h3>
              <p className="text-xs text-slate-400">
                Note: Visual similarity indicates shared architectural/environmental features, not proof of identical capture coordinates.
              </p>
            </div>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {currentAnalysis.similarity_matches.slice(0, 3).map((m) => (
              <div
                key={m.reference_record_id}
                className="rounded-xl overflow-hidden bg-slate-900/70 border border-slate-800"
              >
                {m.image_url && (
                  <img
                    src={assetUrl(m.image_url)}
                    alt={m.title || "Reference"}
                    className="w-full h-36 object-cover"
                  />
                )}
                <div className="p-3 space-y-1">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-200 truncate">
                      #{m.rank} {m.title}
                    </span>
                    <Badge variant="cyan">
                      {(m.similarity_score * 100).toFixed(1)}%
                    </Badge>
                  </div>
                  <p className="text-xs text-slate-400">
                    {m.region_name}, {m.country_name}
                  </p>
                  <p className="text-[11px] text-slate-500 truncate">
                    {m.dataset_name} • {m.license_name}
                  </p>
                </div>
              </div>
            ))}
          </div>
        </GlassCard>
      )}
    </div>
  );
}
