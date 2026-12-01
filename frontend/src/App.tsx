import React, { useState } from "react";
import { QueryClient, QueryClientProvider, useQuery } from "@tanstack/react-query";
import { AnimatePresence, motion } from "framer-motion";
import { Menu } from "lucide-react";
import { Sidebar } from "@/components/Sidebar";
import { api } from "@/lib/api";
import { AnalysisLabPage } from "@/pages/AnalysisLabPage";
import { DatasetCenterPage } from "@/pages/DatasetCenterPage";
import { GeolocationMapPage } from "@/pages/GeolocationMapPage";
import { HistoryPage } from "@/pages/HistoryPage";
import { ModelPerformancePage } from "@/pages/ModelPerformancePage";
import { OverviewPage } from "@/pages/OverviewPage";
import { PredictionIntelligencePage } from "@/pages/PredictionIntelligencePage";
import { SettingsPage } from "@/pages/SettingsPage";
import { SimilarityExplorerPage } from "@/pages/SimilarityExplorerPage";
import type { AnalysisResult, NavModule } from "@/types/geointel";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      retry: 1,
    },
  },
});

function GeoIntelShell() {
  const [activeNav, setActiveNav] = useState<NavModule>("overview");
  const [mobileOpen, setMobileOpen] = useState(false);
  const [currentAnalysis, setCurrentAnalysis] = useState<AnalysisResult | null>(null);

  const { data: health } = useQuery({
    queryKey: ["health"],
    queryFn: api.health,
    refetchInterval: 30000,
  });

  const handleOpenAnalysisById = async (analysisId: string) => {
    try {
      const res = await api.getAnalysis(analysisId);
      setCurrentAnalysis(res);
      setActiveNav("analysis");
    } catch {
      // handled gracefully
    }
  };

  return (
    <div className="min-h-screen flex bg-[#060913] text-slate-100 relative overflow-x-hidden">
      {/* Subtle radial background glow */}
      <div className="pointer-events-none fixed inset-0 overflow-hidden">
        <div className="absolute -top-40 -left-40 w-[520px] h-[520px] rounded-full bg-cyan-500/5 blur-3xl" />
        <div className="absolute top-1/3 -right-40 w-[520px] h-[520px] rounded-full bg-violet-600/5 blur-3xl" />
      </div>

      <Sidebar
        active={activeNav}
        onSelect={setActiveNav}
        health={health}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
      />

      <div className="flex-1 flex flex-col min-w-0 relative z-10">
        {/* Mobile Header */}
        <header className="lg:hidden flex items-center justify-between px-4 py-3 border-b border-slate-800/80 bg-[#080d1a]/90 backdrop-blur-md">
          <button
            onClick={() => setMobileOpen(true)}
            className="p-2 rounded-lg text-slate-300 hover:bg-slate-800"
            aria-label="Open navigation"
          >
            <Menu className="w-5 h-5" />
          </button>
          <span className="font-display font-bold tracking-tight text-sm text-slate-100">
            GEOINTEL
          </span>
          <span className="text-[10px] font-mono text-cyan-400">
            {health?.status === "ok" ? "ONLINE" : "CHECK"}
          </span>
        </header>

        <main className="flex-1 p-5 md:p-8 max-w-[1520px] w-full mx-auto">
          <AnimatePresence mode="wait">
            <motion.div
              key={activeNav}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.18 }}
            >
              {activeNav === "overview" && (
                <OverviewPage
                  onNavigate={setActiveNav}
                  onSelectAnalysis={handleOpenAnalysisById}
                />
              )}
              {activeNav === "analysis" && (
                <AnalysisLabPage
                  currentAnalysis={currentAnalysis}
                  onAnalysisComplete={setCurrentAnalysis}
                  onNavigate={setActiveNav}
                />
              )}
              {activeNav === "map" && (
                <GeolocationMapPage
                  currentAnalysis={currentAnalysis}
                  onNavigate={setActiveNav}
                />
              )}
              {activeNav === "similarity" && (
                <SimilarityExplorerPage
                  currentAnalysis={currentAnalysis}
                  onNavigate={setActiveNav}
                />
              )}
              {activeNav === "intelligence" && (
                <PredictionIntelligencePage
                  currentAnalysis={currentAnalysis}
                  onNavigate={setActiveNav}
                />
              )}
              {activeNav === "history" && (
                <HistoryPage onOpenAnalysis={handleOpenAnalysisById} />
              )}
              {activeNav === "datasets" && <DatasetCenterPage />}
              {activeNav === "performance" && <ModelPerformancePage />}
              {activeNav === "settings" && <SettingsPage />}
            </motion.div>
          </AnimatePresence>
        </main>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <GeoIntelShell />
    </QueryClientProvider>
  );
}
