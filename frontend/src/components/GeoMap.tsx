import React, { useEffect, useRef, useState } from "react";
import maplibregl from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import type { AlternativePrediction } from "@/types/geointel";

interface RegionPoint {
  country: string;
  country_code: string;
  record_count: number;
  latitude: number;
  longitude: number;
}

interface GeoMapProps {
  centerLat?: number | null;
  centerLon?: number | null;
  uncertaintyGeojson?: GeoJSON.Feature | null;
  uncertaintyRadiusKm?: number;
  granularity?: string;
  primaryLabel?: string;
  alternatives?: AlternativePrediction[];
  regionPoints?: RegionPoint[];
  heightClass?: string;
}

const DARK_RASTER_STYLE: maplibregl.StyleSpecification = {
  version: 8,
  sources: {
    "carto-dark": {
      type: "raster",
      tiles: [
        "https://a.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}.png",
        "https://b.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}.png",
        "https://c.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}.png",
      ],
      tileSize: 256,
      attribution: "&copy; OpenStreetMap contributors &copy; CARTO",
    },
  },
  layers: [
    {
      id: "carto-dark-layer",
      type: "raster",
      source: "carto-dark",
      minzoom: 0,
      maxzoom: 19,
    },
  ],
};

export function GeoMap({
  centerLat,
  centerLon,
  uncertaintyGeojson,
  uncertaintyRadiusKm,
  granularity = "region",
  primaryLabel,
  alternatives = [],
  regionPoints = [],
  heightClass = "h-[420px]",
}: GeoMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const markersRef = useRef<maplibregl.Marker[]>([]);
  const [cursorCoords, setCursorCoords] = useState<{ lat: number; lon: number } | null>(null);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    const map = new maplibregl.Map({
      container: containerRef.current,
      style: DARK_RASTER_STYLE,
      center: [centerLon ?? 10, centerLat ?? 25],
      zoom: centerLat != null ? (granularity === "local_estimate" ? 9 : 4.2) : 1.5,
    });

    map.addControl(new maplibregl.NavigationControl({ showCompass: true }), "top-right");

    map.on("mousemove", (e) => {
      setCursorCoords({
        lat: Number(e.lngLat.lat.toFixed(4)),
        lon: Number(e.lngLat.lng.toFixed(4)),
      });
    });

    mapRef.current = map;
    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    const syncLayers = () => {
      // Clear existing markers
      markersRef.current.forEach((m) => m.remove());
      markersRef.current = [];

      // Update uncertainty polygon
      if (map.getLayer("uncertainty-fill")) map.removeLayer("uncertainty-fill");
      if (map.getLayer("uncertainty-line")) map.removeLayer("uncertainty-line");
      if (map.getSource("uncertainty-src")) map.removeSource("uncertainty-src");

      if (uncertaintyGeojson) {
        map.addSource("uncertainty-src", {
          type: "geojson",
          data: uncertaintyGeojson,
        });
        map.addLayer({
          id: "uncertainty-fill",
          type: "fill",
          source: "uncertainty-src",
          paint: {
            "fill-color": granularity === "local_estimate" ? "#06b6d4" : "#8b5cf6",
            "fill-opacity": 0.18,
          },
        });
        map.addLayer({
          id: "uncertainty-line",
          type: "line",
          source: "uncertainty-src",
          paint: {
            "line-color": granularity === "local_estimate" ? "#22d3ee" : "#a78bfa",
            "line-width": 2,
            "line-dasharray": [3, 2],
          },
        });
      }

      // Primary prediction marker
      if (centerLat != null && centerLon != null) {
        const el = document.createElement("div");
        el.className =
          granularity === "local_estimate"
            ? "w-4 h-4 rounded-full bg-cyan-400 border-2 border-white shadow-lg shadow-cyan-500/50"
            : "w-5 h-5 rounded-full bg-violet-500/80 border-2 border-violet-200 shadow-lg shadow-violet-500/40";

        const popupText =
          granularity === "local_estimate"
            ? `<strong>${primaryLabel || "Estimated Location"}</strong><br/>Local estimate (±${uncertaintyRadiusKm ?? "?"} km)`
            : `<strong>${primaryLabel || "Estimated Region"}</strong><br/>Regional estimate (±${uncertaintyRadiusKm ?? "?"} km uncertainty area)`;

        const marker = new maplibregl.Marker({ element: el })
          .setLngLat([centerLon, centerLat])
          .setPopup(new maplibregl.Popup({ offset: 14 }).setHTML(popupText))
          .addTo(map);
        markersRef.current.push(marker);

        map.flyTo({
          center: [centerLon, centerLat],
          zoom: granularity === "local_estimate" ? 9 : granularity === "region" ? 4.8 : 3.2,
          duration: 900,
        });
      }

      // Alternative prediction markers
      alternatives.forEach((alt) => {
        if (alt.latitude == null || alt.longitude == null) return;
        const el = document.createElement("div");
        el.className = "w-3 h-3 rounded-full bg-amber-400/90 border border-white/80 cursor-pointer";
        const m = new maplibregl.Marker({ element: el })
          .setLngLat([alt.longitude, alt.latitude])
          .setPopup(
            new maplibregl.Popup({ offset: 10 }).setHTML(
              `<strong>Alt: ${alt.region}, ${alt.country}</strong><br/>Confidence: ${(alt.confidence * 100).toFixed(1)}%`
            )
          )
          .addTo(map);
        markersRef.current.push(m);
      });

      // Dataset region points
      regionPoints.forEach((rp) => {
        const el = document.createElement("div");
        el.className = "w-3 h-3 rounded-full bg-emerald-400/90 border border-slate-900 cursor-pointer";
        const m = new maplibregl.Marker({ element: el })
          .setLngLat([rp.longitude, rp.latitude])
          .setPopup(
            new maplibregl.Popup({ offset: 10 }).setHTML(
              `<strong>${rp.country} (${rp.country_code})</strong><br/>Reference Images: ${rp.record_count}`
            )
          )
          .addTo(map);
        markersRef.current.push(m);
      });
    };

    if (map.isStyleLoaded()) {
      syncLayers();
    } else {
      map.once("load", syncLayers);
    }
  }, [centerLat, centerLon, uncertaintyGeojson, uncertaintyRadiusKm, granularity, primaryLabel, alternatives, regionPoints]);

  return (
    <div className={`relative w-full ${heightClass} rounded-2xl overflow-hidden border border-slate-800/80 bg-[#080d1a]`}>
      <div ref={containerRef} className="w-full h-full" />
      <div className="absolute bottom-3 left-3 z-10 px-3 py-1.5 rounded-lg bg-[#060913]/85 backdrop-blur-md border border-slate-800 text-[11px] font-mono text-slate-300 flex items-center gap-3">
        <span>
          {cursorCoords ? `${cursorCoords.lat.toFixed(4)}°, ${cursorCoords.lon.toFixed(4)}°` : "Hover map for coordinates"}
        </span>
        {uncertaintyRadiusKm != null && (
          <span className="text-violet-300 border-l border-slate-700 pl-3">
            Uncertainty: ±{uncertaintyRadiusKm.toFixed(1)} km ({granularity})
          </span>
        )}
      </div>
    </div>
  );
}
