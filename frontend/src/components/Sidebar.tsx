import React from "react";
import { clsx } from "clsx";
import {
  Activity,
  BarChart3,
  Brain,
  Database,
  Globe2,
  History,
  Images,
  LayoutDashboard,
  ScanSearch,
  Settings,
  X,
} from "lucide-react";
import type { HealthResponse, NavModule } from "@/types/geointel";

interface SidebarProps {
  active: NavModule;
  onSelect: (m: NavModule) => void;
  health?: HealthResponse;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

const NAV_ITEMS: Array<{ id: NavModule; label: string; icon: React.ReactNode }> = [
  { id: "overview", label: "Overview", icon: <LayoutDashboard className="w-4 h-4" /> },
  { id: "analysis", label: "Image Analysis", icon: <ScanSearch className="w-4 h-4" /> },
  { id: "map", label: "Geolocation Map", icon: <Globe2 className="w-4 h-4" /> },
  { id: "similarity", label: "Similarity Explorer", icon: <Images className="w-4 h-4" /> },
  { id: "intelligence", label: "Prediction Intelligence", icon: <Brain className="w-4 h-4" /> },
  { id: "history", label: "Analysis History", icon: <History className="w-4 h-4" /> },
  { id: "datasets", label: "Dataset Center", icon: <Database className="w-4 h-4" /> },
  { id: "performance", label: "Model Performance", icon: <BarChart3 className="w-4 h-4" /> },
  { id: "settings", label: "Settings", icon: <Settings className="w-4 h-4" /> },
];

export function Sidebar({
  active,
  onSelect,
  health,
  mobileOpen,
  onCloseMobile,
}: SidebarProps) {
  const content = (
    <div className="flex flex-col h-full w-64 bg-[#080d1a]/95 backdrop-blur-xl border-r border-slate-800/80">
      <div className="px-5 py-5 flex items-center justify-between border-b border-slate-800/70">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-cyan-500 to-violet-600 flex items-center justify-center shadow-lg shadow-cyan-500/20">
            <Globe2 className="w-5 h-5 text-white" />
          </div>
          <div>
            <span className="font-display font-bold tracking-tight text-slate-50 text-base block leading-none">
              GEOINTEL
            </span>
            <span className="text-[10px] font-mono uppercase tracking-widest text-cyan-400">
              Visual GeoAI
            </span>
          </div>
        </div>
        <button
          onClick={onCloseMobile}
          className="lg:hidden p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800"
          aria-label="Close navigation"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto" aria-label="Primary Navigation">
        {NAV_ITEMS.map((item) => {
          const isActive = active === item.id;
          return (
            <button
              key={item.id}
              onClick={() => {
                onSelect(item.id);
                onCloseMobile();
              }}
              className={clsx(
                "w-full flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-sm font-medium transition-all",
                isActive
                  ? "bg-gradient-to-r from-cyan-500/15 to-violet-500/15 text-cyan-300 border border-cyan-500/30 shadow-sm"
                  : "text-slate-400 hover:text-slate-100 hover:bg-slate-800/50 border border-transparent"
              )}
            >
              <span className={isActive ? "text-cyan-400" : "text-slate-500"}>
                {item.icon}
              </span>
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="p-4 border-t border-slate-800/70">
        <div className="rounded-xl bg-slate-900/80 border border-slate-800/80 p-3 space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <span className="flex items-center gap-1.5 text-slate-300 font-medium">
              <Activity className="w-3.5 h-3.5 text-emerald-400" />
              System Status
            </span>
            <span
              className={clsx(
                "w-2 h-2 rounded-full",
                health?.status === "ok" ? "bg-emerald-400" : "bg-amber-400"
              )}
            />
          </div>
          <p className="text-[11px] font-mono text-slate-400 truncate">
            {health?.ml_backbone || "Connecting..."}
          </p>
          <p className="text-[11px] text-slate-500">
            FAISS Vectors: {health?.faiss_indexed_vectors ?? 0}
          </p>
        </div>
      </div>
    </div>
  );

  return (
    <>
      <aside className="hidden lg:block shrink-0">{content}</aside>
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-black/70 backdrop-blur-sm"
            onClick={onCloseMobile}
          />
          <div className="relative z-10">{content}</div>
        </div>
      )}
    </>
  );
}
