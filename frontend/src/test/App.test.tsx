import React from "react";
import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import App from "../App";

// Mock maplibre-gl since WebGL canvas is not available in jsdom
vi.mock("maplibre-gl", () => ({
  default: {
    Map: vi.fn(() => ({
      addControl: vi.fn(),
      on: vi.fn(),
      once: vi.fn(),
      remove: vi.fn(),
      isStyleLoaded: () => true,
      getLayer: () => null,
      getSource: () => null,
      addSource: vi.fn(),
      addLayer: vi.fn(),
      flyTo: vi.fn(),
    })),
    NavigationControl: vi.fn(),
    Marker: vi.fn(() => ({
      setLngLat: vi.fn().mockReturnThis(),
      setPopup: vi.fn().mockReturnThis(),
      addTo: vi.fn().mockReturnThis(),
      remove: vi.fn(),
    })),
    Popup: vi.fn(() => ({
      setHTML: vi.fn().mockReturnThis(),
    })),
  },
}));

describe("GEOINTEL Application", () => {
  it("renders sidebar navigation and overview dashboard", () => {
    render(<App />);
    expect(screen.getAllByText("GEOINTEL").length).toBeGreaterThan(0);
    expect(screen.getByText("Geospatial Intelligence Overview")).toBeInTheDocument();
    expect(screen.getByText("Image Analysis")).toBeInTheDocument();
    expect(screen.getByText("Dataset Center")).toBeInTheDocument();
    expect(screen.getByText("Model Performance")).toBeInTheDocument();
  });

  it("navigates to Image Analysis Lab and shows privacy notice", async () => {
    render(<App />);
    fireEvent.click(screen.getByText("Image Analysis"));
    expect(await screen.findByText("Visual Geolocation Inference")).toBeInTheDocument();
    expect(
      await screen.findByText(/EXIF stripped & faces\/individuals never identified/i)
    ).toBeInTheDocument();
  });

  it("navigates to Settings and shows privacy governance", async () => {
    render(<App />);
    fireEvent.click(screen.getByText("Settings"));
    expect(
      await screen.findByText("Platform Configuration & Privacy Controls")
    ).toBeInTheDocument();
    expect(
      await screen.findByText("Facial Recognition / Person Tracking")
    ).toBeInTheDocument();
  });
});
