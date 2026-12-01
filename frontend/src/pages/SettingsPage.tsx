import React from "react";
import { useQuery } from "@tanstack/react-query";
import { Lock, Server, Settings, ShieldCheck } from "lucide-react";
import { Badge, GlassCard } from "@/components/ui/Primitives";
import { api, API_BASE_URL } from "@/lib/api";

export function SettingsPage() {
  const { data: health } = useQuery({
    queryKey: ["health"],
    queryFn: api.health,
  });

  return (
    <div className="space-y-6">
      <div>
        <Badge variant="neutral">
          <Settings className="w-3 h-3" />
          Module 09 • Settings &amp; Privacy Governance
        </Badge>
        <h1 className="mt-2 text-2xl font-display font-bold text-slate-50">
          Platform Configuration &amp; Privacy Controls
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          Inspect active ML runtime, database dialect, EXIF sanitization policy, and API documentation.
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <GlassCard className="space-y-4">
          <h2 className="text-base font-display font-semibold text-slate-100 flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-emerald-400" />
            Privacy &amp; Ethical AI Safeguards
          </h2>
          <ul className="space-y-2.5 text-xs text-slate-300">
            <li className="flex items-center justify-between p-2.5 rounded-xl bg-slate-900/70 border border-slate-800">
              <span>Automatic EXIF / GPS Tag Stripping</span>
              <Badge variant="emerald">Enabled</Badge>
            </li>
            <li className="flex items-center justify-between p-2.5 rounded-xl bg-slate-900/70 border border-slate-800">
              <span>Facial Recognition / Person Tracking</span>
              <Badge variant="rose">Strictly Disabled</Badge>
            </li>
            <li className="flex items-center justify-between p-2.5 rounded-xl bg-slate-900/70 border border-slate-800">
              <span>Private Residence Inference</span>
              <Badge variant="rose">Prohibited</Badge>
            </li>
            <li className="flex items-center justify-between p-2.5 rounded-xl bg-slate-900/70 border border-slate-800">
              <span>Upload Retention Window</span>
              <span className="font-mono text-cyan-300">72 Hours + Manual Delete</span>
            </li>
          </ul>
        </GlassCard>

        <GlassCard className="space-y-4">
          <h2 className="text-base font-display font-semibold text-slate-100 flex items-center gap-2">
            <Server className="w-4 h-4 text-cyan-400" />
            Runtime Diagnostics
          </h2>
          <div className="space-y-2.5 text-xs">
            <div className="flex items-center justify-between p-2.5 rounded-xl bg-slate-900/70 border border-slate-800">
              <span className="text-slate-400">API Status</span>
              <Badge variant={health?.status === "ok" ? "emerald" : "amber"}>
                {health?.status ?? "checking"}
              </Badge>
            </div>
            <div className="flex items-center justify-between p-2.5 rounded-xl bg-slate-900/70 border border-slate-800">
              <span className="text-slate-400">Database Dialect</span>
              <span className="font-mono text-slate-200">{health?.database_dialect ?? "—"}</span>
            </div>
            <div className="flex items-center justify-between p-2.5 rounded-xl bg-slate-900/70 border border-slate-800">
              <span className="text-slate-400">ML Backbone</span>
              <span className="font-mono text-cyan-300">{health?.ml_backbone ?? "—"}</span>
            </div>
            <div className="flex items-center justify-between p-2.5 rounded-xl bg-slate-900/70 border border-slate-800">
              <span className="text-slate-400">FAISS Indexed Vectors</span>
              <span className="font-mono text-slate-200">{health?.faiss_indexed_vectors ?? 0}</span>
            </div>
          </div>

          <a
            href={`${API_BASE_URL || "http://localhost:8000"}/docs`}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-2 text-xs font-medium text-cyan-400 hover:text-cyan-300 pt-1"
          >
            <Lock className="w-3.5 h-3.5" />
            Open FastAPI Swagger / OpenAPI Docs →
          </a>
        </GlassCard>
      </div>
    </div>
  );
}
